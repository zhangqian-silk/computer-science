---
aside: false
pageClass: cs-article
---

# 分布式训练与并行策略：通信原语、ZeRO 与 5D 并行

当单个模型的静态训练状态与激活显存超过单张 GPU 的容量上限，或单卡完成全部训练 token 耗时不可接受时，必须将计算、数据与状态切分到多卡乃至多机集群上协同执行。**分布式训练的本质是一场硬件拓扑与通信账的约束优化：每一维并行策略都在用特定的集合通信开销，换取某类显存或计算瓶颈的释放。**

---

## 硬件互联拓扑与五大集合通信原语

理解并行策略的切分边界，必须先看清机器内部与机器之间的带宽鸿沟：

- **机内互联（NVLink / NVSwitch）**：同一台 8 卡服务器内 GPU 之间双向带宽可达数百 GB/s 至接近 TB/s 量级，延迟极低，适合高频、细粒度的跨卡同步。
- **机间互联（InfiniBand / RoCE RDMA）**：跨节点的网络带宽通常比机内 NVLink 低一个数量级，因此跨机通信必须保持低频、大块且尽可能与计算重叠（Overlap）。

分布式框架（如 PyTorch Distributed / NCCL）通过五种基础集合通信原语（Collective Primitives）完成张量交换：

| 通信原语 | 语义动作 | 典型归属场景 | 环状算法单卡通信量（$P$ 卡，张量大小 $M$） |
| --- | --- | --- | --- |
| **AllReduce** | 对各卡同名张量求和，并让每卡都拿到完整总和（数学上等价于 ReduceScatter + AllGather） | DDP 梯度同步、TP 层内输出归约 | $2 \cdot \frac{P-1}{P} M \approx 2M$ |
| **ReduceScatter** | 求和并将结果按卡切分，每张卡只保留属于自己的 $1/P$ 分片 | ZeRO-2/3 梯度归约分片、序列并行 | $\frac{P-1}{P} M \approx M$ |
| **AllGather** | 收集各卡持有的 $1/P$ 分片，在每张卡上拼回完整张量 | ZeRO-3 / FSDP 前向与反向前拉取完整权重 | $\frac{P-1}{P} M \approx M$ |
| **AllToAll** | 每张卡向其他每张卡各自发送不同切片（全局转置重排） | MoE 专家并行（EP）路由分发与回传 token | $\frac{P-1}{P} M \approx M$（受负载倾斜影响极大） |
| **Point-to-Point (Send/Recv)** | 相邻节点点对点传递单个激活或梯度张量 | 流水线并行（PP）跨阶段传递边界激活 | 仅边界激活体积，通信量最小 |

---

## 从 DDP 到 ZeRO / FSDP：用通信消除状态冗余

标准 **数据并行（DDP）** 在每张卡上保存一份完整模型权重、梯度与优化器状态，每卡处理不同的微批次数据，反向传播结束后通过一次 **AllReduce** 同步梯度（通信量约 $2\Phi$）。它实现简单、通信可与反向传播流水线重叠，但单卡显存占用丝毫没有下降——8 张卡存了 8 份一模一样的优化器状态。

DeepSpeed 提出的 **ZeRO（Zero Redundancy Optimizer）**[1]（以及 PyTorch 原生的 **FSDP**[2]）按切分彻底程度分三级逐步消除冗余，在通信量与单卡显存之间提供连续档位：

| 策略 | 分片对象（跨 $N_d$ 卡） | 静态显存（以混合精度 $16\Phi$ 计） | 每步通信量对比 DDP（$2\Phi$） | 核心机制 |
| --- | --- | --- | --- | --- |
| DDP | 无分片（全复制） | $16\Phi$ | $2\Phi$（AllReduce 梯度） | 最简单，无前向额外通信 |
| **ZeRO-1** | 仅切优化器状态（$12\Phi$） | $4\Phi + \frac{12\Phi}{N_d}$ | $2\Phi$（ReduceScatter + AllGather 权重） | **几乎零额外通信**，直接砍掉约 3/4 静态状态 |
| **ZeRO-2** | 切优化器状态 + 梯度 | $2\Phi + \frac{14\Phi}{N_d}$ | $2\Phi$ | 反向算出某层梯度即刻 ReduceScatter 并释放非本地分片 |
| **ZeRO-3 / FSDP** | 切优化器 + 梯度 + 模型参数 | $\frac{16\Phi}{N_d}$ | $3\Phi$（多一次前向或反向 AllGather 权重） | 算到哪一层才临时 AllGather 该层参数，算完即丢弃，支持与计算异步预取重叠 |

---

## 模型装不下单卡时的 5D 并行拼图

当单层参数或超长上下文激活连单卡都难以承载，或数据并行规模过大导致通信与全局批次受限时，需要沿模型的不同维度实施切分[3][4]：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 264" role="img" aria-labelledby="par-t par-d">
			<title id="par-t">5D 并行策略的切分维度与硬件拓扑放置原则</title>
			<desc id="par-d">展示五种并行维度的分工：张量并行 TP 与序列/上下文并行 SP/CP 因通信高频放在单机 NVLink 域内；流水线并行 PP 与数据并行 DP/FSDP 放在跨机网络域；专家并行 EP 将 MoE 路由后的 token 经 AllToAll 分发到各专家卡。</desc>
			<rect class="zone" x="16" y="18" width="384" height="228" rx="10"/>
			<text class="t-kicker t-br" x="32" y="40">INTRA-NODE · 单机高速互联域（NVLink / NVSwitch）</text>
			<rect class="card-accent" x="32" y="56" width="352" height="82" rx="8"/>
			<text class="t-b t-s t-br" x="48" y="78">TP（张量并行）+ SP（序列并行）</text>
			<text class="t-xs t-m" x="48" y="98">按列/行切分单层 Attention 与 FFN 矩阵（Megatron 范式）</text>
			<text class="t-xs t-m" x="48" y="118">每层触发 AllReduce / ReduceScatter，强依赖百 GB/s 机内带宽</text>
			<rect class="card" x="32" y="152" width="352" height="78" rx="8"/>
			<text class="t-b t-s" x="48" y="174">CP（上下文并行 · 超长序列）</text>
			<text class="t-xs t-m" x="48" y="194">沿序列长度 S 切分，配合 Ring Attention 环形传递 KV 块</text>
			<text class="t-xs t-m" x="48" y="214">解决 64K–1M 级长上下文激活显存爆炸</text>
			<rect class="zone-subtle" x="420" y="18" width="384" height="228" rx="10"/>
			<text class="t-kicker" x="436" y="40">INTER-NODE · 跨机网络域（IB / RoCE RDMA）</text>
			<rect class="card" x="436" y="56" width="352" height="52" rx="8"/>
			<text class="t-b t-s" x="452" y="76">PP（流水线并行）· 沿网络层数 L 切分</text>
			<text class="t-xs t-m" x="452" y="96">仅在阶段边界做轻量 P2P 传输，核心代价是调度气泡（Bubble）</text>
			<rect class="card" x="436" y="118" width="352" height="52" rx="8"/>
			<text class="t-b t-s" x="452" y="138">DP / FSDP（数据与状态分片并行）· 沿 Batch 切分</text>
			<text class="t-xs t-m" x="452" y="158">大块梯度/参数通信易与反向传播重叠，横向扩展最平稳</text>
			<rect class="card" x="436" y="180" width="352" height="50" rx="8"/>
			<text class="t-b t-s" x="452" y="200">EP（专家并行 · MoE 专属）· 按专家切分 FFN</text>
			<text class="t-xs t-m" x="452" y="219">经 AllToAll 路由分发 token，成败系于负载均衡与通信隐藏</text>
		</svg>
	</div>
	<figcaption>示意：5D 并行的硬件拓扑放置原则。通信越密集、粒度越细的并行维度（TP/SP）越应收缩在单机 NVLink 内部，跨机只放点对点（PP）或易重叠的大块通信（DP/FSDP）。</figcaption>
</figure>

### 1. 张量并行（TP）为什么只做极少次 AllReduce

Megatron-LM[3] 的经典切分利用了 FFN 与多头注意力的数学结构，避免了每步矩阵乘后都做全局同步：

- **FFN 切分**：将第一个升维矩阵 $W_{\text{up}}$（与 $W_{\text{gate}}$）**按列切分**到 $N_{\text{tp}}$ 张卡上；由于非线性激活函数是逐元素的，每张卡可在本地独立算完激活，无需任何通信；接着把降维矩阵 $W_{\text{down}}$ **按行切分**并在本地相乘，最后只需执行 **1 次 AllReduce 求和**即可得到与单卡完全一致的输出。
- **Attention 切分**：多头注意力的各个头天然独立，直接将头按列分到各卡算完后再经按行切分的 $W_O$ 做 **1 次 AllReduce**。
- **代价与边界**：每层前向和反向各需两次 AllReduce（位于主干串行路径上，难以完全隐藏），**工程上通常严格限制 TP $\le 8$（留在单机 NVLink 内部）**。

### 2. 流水线并行（PP）与气泡率

PP 把模型的 $L$ 层顺序切分成 $P$ 个阶段（Stage）放到不同节点上。朴素串行执行时，同一时刻只有 1 个节点在算、其余 $P-1$ 个节点都在空等。

通过把一个全局批次拆成 $M$ 个微批次连续注入，并采用 **1F1B（One Forward One Backward）**[4] 调度（先完成一次反向释放激活，再执行下一次前向），既控制了早阶段节点的激活堆积，又将流水线空闲 **气泡率（Bubble Fraction）** 压至：

$$
\text{Bubble Ratio} \approx \frac{P - 1}{M + P - 1}
$$

当微批次数 $M \gg P$ 时气泡显著缩小；更进阶的 Interleaved 1F1B 或 DeepSeek-V3 的 **DualPipe**[5] 进一步通过虚拟分段与双向流水线把通信和计算双向折叠。

### 3. 上下文并行（CP）与专家并行（EP）

- **上下文并行（CP）**：面向 $64\text{K}$ 以上超长序列，将输入按序列维切分到多卡，配合 **Ring Attention** 在计算当前局部块注意力的同时，通过环形通信异步预取下一张卡的 KV 分片。
- **专家并行（EP）**：面向 MoE 模型，每张卡只存放一部分 FFN 专家权重；路由器为每个 token 选出 Top-K 专家后，通过一次 **AllToAll** 把 token 发往对应专家所在卡算完，再一次 **AllToAll** 传回原卡。EP 的核心风险是 **热点专家倾斜（Load Imbalance）** 导致单卡成为全局木桶短板。

---

## 后训练的 RL 训推协同（系统新前线）

现代推理模型（如 GRPO / PPO 强化学习后训练）在系统架构上打破了“训练”与“推理”的楚河汉界。单次 RL 迭代包含两个截然相反的阶段：

- **Rollout 阶段（纯推理）**：用当前策略模型（Actor）对一批提示词并行采样出多条长思维链回答，本质是一个高吞吐推理引擎（通常由 vLLM / SGLang 承担），面临**变长生成长尾**（个别超长回答拖住整批进入下一阶段）。
- **Update 阶段（纯训练）**：收集奖励模型打分后，用 FSDP / Megatron 对策略模型做反向传播与参数更新，随后将新权重同步回 Rollout 推理引擎。

主流 RL 框架（如 verl[6]）的系统难点集中在**资源共置与权重重排**：若推理与训练分卡部署，两阶段交替空转导致 GPU 利用率减半；若共置在同一批卡上，则需在 Rollout 结束后迅速卸载推理 KV 缓存、切回训练并行布局并完成高速权重广播，同时规避显存碎片。

---

## 规模扩展决策顺序

规划多卡训练并行组合时，按复杂度与通信敏感度逐级引入：

1. **优先上 DDP / FSDP（ZeRO-1 → ZeRO-2 → ZeRO-3）**：配置最简，只要单层放得下且批次够大，FSDP 配合激活重计算往往能直接覆盖 7B–70B 的大多数场景。
2. **单卡连单层或激活仍吃紧时，在单机内开启 TP（+ SP）**：严格锁在机内高带宽域，优先选 TP = 2 / 4 / 8。
3. **跨多机且模型极大（70B+）时叠加 PP**：确保微批次数 $M$ 至少达到 $4P$ 以上以压低气泡率。
4. **超长上下文（64K+）开 CP，稀疏 MoE 模型开 EP**：针对各自专项瓶颈启用，不无故引入多余并行维度。

---

## 可复现验证清单

分布式并行涉及多进程状态一致性与底层网络拓扑，验证时应先确保语义等价、再测通信扩展效率：

- **集合通信带宽打标**：在多卡节点运行 `nccl-tests`（或单机多进程 Gloo 做语义基线），扫描从小消息（KB 级，延迟主导）到大消息（百 MB 级，带宽主导）的有效算法带宽（algbw / busbw），建立机内互联与跨机网络的真实量级认知。
- **DDP 与 FSDP 状态分片等价性验证**：固定相同随机种子与相同全局批次，在多卡上分别跑单卡基线、DDP 与 FSDP（ZeRO-2/3），校验一次参数更新后的权重数值误差在浮点容差内，并对比单卡显存峰值降幅与单步耗时变化。
- **并行调度与通信重叠观测**：借助 PyTorch Profiler 同时记录计算流（Compute Stream）与 NCCL 通信流（Communication Stream）时间线，识别暴露在关键路径上的同步等待与最慢 rank 木桶效应。

---

## 参考文献

- [1] [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (Rajbhandari et al., SC 2020)](https://arxiv.org/abs/1910.02054)：提出三阶段冗余状态消除（ZeRO-1/2/3）的显存与通信量理论分析。
- [2] [PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel (Zhao et al., VLDB 2023)](https://arxiv.org/abs/2304.11277)：详述 PyTorch 原生 FSDP 的通信重叠、预取与显存管理实现。
- [3] [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism (Shoeybi et al., 2019)](https://arxiv.org/abs/1909.08053)：提出针对 Transformer Attention 与 FFN 的经典列/行张量并行切分方式。
- [4] [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM (Narayanan et al., SC 2021)](https://arxiv.org/abs/2104.04473)：系统分析 3D 并行组合、1F1B 与 Interleaved 流水线调度气泡公式。
- [5] [The Ultra-Scale Playbook: Training LLMs on GPU Clusters (Hugging Face, 2025)](https://huggingface.co/spaces/nanotron/ultrascale-playbook)：覆盖从单卡显存账到 5D 并行与通信重叠的一线工程实战手册。
- [6] [HybridFlow: A Flexible and Efficient RLHF Framework (Sheng et al., EuroSys 2025)](https://arxiv.org/abs/2409.19256)：verl 原始论文，提出面向 RL 后训练训推协同的混合编程与资源重排引擎。
