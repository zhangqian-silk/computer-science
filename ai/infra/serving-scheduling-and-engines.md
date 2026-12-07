---
aside: false
pageClass: cs-article
---

# 在线推理调度与引擎架构：批处理、PD 分离与投机采样

单请求优化解决的是「如何让一条序列跑得快」，而在线推理引擎面对的是**长度高度不均、到达速率剧烈波动、且同时要求低首字延迟（TTFT）与平滑流式输出（TPOT）的并发流量**。现代推理引擎（如 vLLM、SGLang）的核心竞争力，集中在迭代级调度、两阶段资源解耦与投机解码三套机制。

---

## 核心延迟指标与 Goodput 口径

评估在线推理服务不能只看总吞吐（Total Tokens/s），吞吐提高往往伴随着尾延迟恶化。工程上以四项指标共同刻画服务质量：

- **TTFT（Time To First Token）**：从请求进入服务到客户端收到首个生成 token 的时间，主要由排队时间与 Prefill 耗时决定。
- **TPOT（Time Per Output Token） / ITL（Inter-Token Latency）**：相邻两个输出 token 之间的时间间隔，由每轮 Decode 迭代耗时决定，直接影响流式阅读体感。
- **E2E Latency（端到端延迟）**：$\text{TTFT} + (T_{\text{out}} - 1) \times \text{TPOT}$。
- **Goodput（有效吞吐）**：仅统计**同时满足 TTFT 与 TPOT SLO 阈值**的请求所贡献的吞吐，避免引擎通过牺牲长尾体验虚高总吞吐。

---

## 从静态批处理到连续批处理与 Chunked Prefill

推理引擎调度方式的演进，本质是在不断缩小调度的最小时间粒度：

1. **静态批处理（Request-level Static Batching）**：凑齐一批请求后同时开始执行，直到批次里**输出最长的那条请求**生成结束符，整批才一起退出。短请求完成后只能空跑填充位（Padding），GPU 算力与显存白白浪费。
2. **连续批处理（Iteration-level Continuous Batching）**[1]：Orca 将调度粒度从“整条请求”细化为“单次前向迭代”。每完成一轮 token 生成，已结束的请求立即退出并释放 KV 块，等待队列中的新请求立刻插槽补位，彻底消除短请求的尾等空转。
3. **分块预填充（Chunked Prefill）**[2]：连续批处理仍有一个典型痛点——当一条 $16\text{K}$ 的长 Prompt 请求插队进入 Prefill 时，单次前向耗时可达数百毫秒，导致同批里所有正在流式吐字的 Decode 请求集体卡顿（Generation Stall）。Sarathi-Serve 将长 Prefill 切分成固定预算的 token 块（如每轮最多处理 512 tokens），与当前所有 Decode 的单步 token **拼成同一批次混合执行**：既用 Prefill 块的算术强度顺带“搭便车”榨干计算单元，又把每轮迭代的最大耗时锁死在可控红线内。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 262" role="img" aria-labelledby="sched-t sched-d">
			<title id="sched-t">静态批处理、连续批处理与 Chunked Prefill 时间线对比</title>
			<desc id="sched-d">对比三种批调度策略在时间轴上的执行：静态批处理因长请求拖尾产生大面积空闲；连续批处理让新请求即时插队，但长 Prefill 会造成同批 Decode 停顿；Chunked Prefill 将长 Prefill 切片与 Decode 混批执行，平滑单步延迟。</desc>
			<text class="t-kicker" x="20" y="26">1. STATIC BATCHING · 静态批处理（短请求被迫等长请求）</text>
			<rect class="tok" x="20" y="36" width="120" height="22" rx="4"/><text class="t-xs" x="80" y="51" text-anchor="middle">Req A (短)</text>
			<rect class="tok-muted" x="144" y="36" width="220" height="22" rx="4"/><text class="t-xs t-m" x="254" y="51" text-anchor="middle">空转等待最慢请求</text>
			<rect class="tok" x="20" y="62" width="344" height="22" rx="4"/><text class="t-xs" x="192" y="77" text-anchor="middle">Req B (长输出)</text>
			<rect class="card-soft" x="380" y="36" width="420" height="48" rx="6"/>
			<text class="t-xs t-m" x="396" y="57">Req C 必须等整批完全结束才能入场</text>
			<text class="t-xs t-m" x="396" y="75">→ 吞吐低、短请求释放不了 KV 显存</text>
			<text class="t-kicker" x="20" y="112">2. CONTINUOUS BATCHING · 连续批处理（即时插队，但长 Prefill 阻塞同批 Decode）</text>
			<rect class="tok" x="20" y="122" width="120" height="22" rx="4"/><text class="t-xs" x="80" y="137" text-anchor="middle">Req A 结束释放</text>
			<rect class="tok-hi" x="144" y="122" width="144" height="22" rx="4"/><text class="t-xs t-b t-br" x="216" y="137" text-anchor="middle">Req C 长 Prefill</text>
			<rect class="tok" x="292" y="122" width="120" height="22" rx="4"/><text class="t-xs" x="352" y="137" text-anchor="middle">Req C Decode</text>
			<rect class="tok" x="20" y="148" width="120" height="22" rx="4"/><text class="t-xs" x="80" y="163" text-anchor="middle">Req B Decode</text>
			<rect class="tok-muted" x="144" y="148" width="144" height="22" rx="4"/><text class="t-xs t-m" x="216" y="163" text-anchor="middle">被 C 阻塞（ITL 尖刺）</text>
			<rect class="tok" x="292" y="148" width="120" height="22" rx="4"/><text class="t-xs" x="352" y="163" text-anchor="middle">Req B 继续 Decode</text>
			<rect class="card-soft" x="428" y="122" width="372" height="48" rx="6"/>
			<text class="t-xs t-m" x="444" y="143">消除空跑，吞吐大幅跃升</text>
			<text class="t-xs t-m" x="444" y="161">→ 仍存在长 Prompt 引发的队头阻塞</text>
			<text class="t-kicker t-br" x="20" y="198">3. CHUNKED PREFILL · 分块混批（长 Prefill 切片搭便车，锁死每轮耗时上界）</text>
			<rect class="tok-hi" x="20" y="208" width="76" height="40" rx="4"/><text class="t-xs t-b t-br" x="58" y="226" text-anchor="middle">C 块1</text><text class="t-xs t-m" x="58" y="241" text-anchor="middle">+ B₁</text>
			<rect class="tok-hi" x="102" y="208" width="76" height="40" rx="4"/><text class="t-xs t-b t-br" x="140" y="226" text-anchor="middle">C 块2</text><text class="t-xs t-m" x="140" y="241" text-anchor="middle">+ B₂</text>
			<rect class="tok-hi" x="184" y="208" width="76" height="40" rx="4"/><text class="t-xs t-b t-br" x="222" y="226" text-anchor="middle">C 块3</text><text class="t-xs t-m" x="222" y="241" text-anchor="middle">+ B₃</text>
			<rect class="tok" x="266" y="208" width="146" height="40" rx="4"/><text class="t-xs" x="339" y="232" text-anchor="middle">B 与 C 同步平滑 Decode</text>
			<rect class="card-accent" x="428" y="208" width="372" height="40" rx="6"/>
			<text class="t-xs t-b t-br" x="444" y="225">每轮 token 预算受控 → B 零卡顿，计算单元同时打满</text>
			<text class="t-xs t-m" x="444" y="241">代价：重复读取前缀权重次数随分块数略增，需权衡块大小</text>
		</svg>
	</div>
	<figcaption>示意：三种批处理调度的演进。Chunked Prefill 通过在单轮迭代内将切片 Prefill 与活跃 Decode 混批，同时缓解空转浪费与长尾 ITL 抖动。</figcaption>
</figure>

---

## Prefill-Decode 分离（PD 分离）

即使采用 Chunked Prefill，Prefill 与 Decode 在同一张卡上共置仍面临深层资源错配：

- **Prefill 是算力密集型**：偏好小张量并行度（减少通信）与高算力密度节点，且不需要长期持有大量 KV 显存；
- **Decode 是带宽与显存容量密集型**：偏好更大批大小、更高显存带宽与充裕 KV 池，在 MoE 等大模型上往往倾向采用与 Prefill 截然不同的并行策略（如更大规模的专家并行 EP）。

**PD 分离（Prefill-Decode Disaggregation）**[3] 将集群拆分为独立的 **Prefill 实例池**与 **Decode 实例池**：请求先在 Prefill 池算完提示词并生成首字，随后通过高速互联（NVLink / RDMA）把计算好的 KV Cache 传输给选定的 Decode 实例接管后续生成。

PD 分离并非无条件优于共置部署。它引入了**跨节点 KV 传输带宽开销、路由与两池扩缩容配比复杂度**；只有当集群规模足够大、输入提示词较长、且对 TTFT 与 TPOT 的双 SLO 干扰零容忍时，其收益才会显著超过架构复杂度。

---

## 投机采样（Speculative Decoding）与多 Token 预测

批处理与分离架构主要提升系统级并发吞吐，但**单条请求的 Decode 延迟上限仍被内存带宽锁死**——因为每读取一次完整大模型权重，只能产出 1 个 token。

**投机采样（Speculative Decoding）**[4] 巧妙利用了大模型「验证多个 token 几乎和生成 1 个 token 一样快」的硬件特性：

1. **草稿猜测（Drafting）**：用一个极小、极快的草稿模型（或模型自带的 Multi-Token Prediction, MTP 预测头[5]）连续串行猜出未来 $K$ 个候选 token（例如 $K = 4 \sim 5$）。
2. **并行验证（Verification）**：把这 $K$ 个候选 token 一次性拼成一个长度为 $K+1$ 的小批次送进目标大模型执行**单次前向验证**。因为大模型每读一遍权重可同时算出全部 $K+1$ 个位置的条件概率分布，**只需付出约 1 步 Decode 的显存搬运时间，即可并行验证 $K$ 步结果**。
3. **无偏拒绝采样（Rejection Sampling）**：逐位比对草稿分布与目标大模型分布，接受匹配的前缀并在首个拒绝位按残差分布重采样，**在数学上严格保证最终输出分布与纯目标大模型逐字采样完全等价**[4]，不损失任何生成质量。

投机采样的收益取决于**平均接受长度 $\alpha$** 与**当前系统的负载状态**：在低并发（Memory-bound）场景，它把空闲的 Tensor Core 算力白嫖成生成速度（常见 1.5×–2.5× 延迟加速）；而在极高并发下系统本身已逼近算力上限，额外验证开销反而可能拉低总吞吐。

---

## 现代推理引擎的三层核心骨架

剖析 vLLM[6] 或 SGLang[7] 这类生产级推理引擎源码时，不必陷入数百个模型适配文件，主干控制流高度集中在三个模块：

| 核心模块 | 职责边界 | 典型实现差异 |
| --- | --- | --- |
| **Scheduler（调度器）** | 维护 Waiting / Running / Swapped 队列，按 token 预算与剩余物理块数决定本轮迭代的混批清单与抢占策略 | 负责连续批处理、Chunked Prefill 预算切分与过载准入控制 |
| **KV Cache Manager（缓存管理器）** | 管理物理块池、逻辑块表、引用计数、写时复制与前缀缓存淘汰策略 | vLLM 采用按块哈希索引的 Automatic Prefix Caching；SGLang 采用前缀树 **RadixCache**，天然擅长多轮对话与树状采样复用 |
| **Model Runner & Worker（执行器）** | 按调度计划组装输入张量、块表与槽位映射，调用 PagedAttention / FlashInfer 核函数与 CUDA Graph 完成前向并采样 | 通过 **CUDA Graph** 捕获固定批大小的 Decode 计算图，消除 Python 侧与 CPU 核函数发射（Kernel Launch）开销 |

---

## 引擎调优决策阶梯

面向真实在线推理业务时，按改动成本与回报比从低到高逐级推进：

1. **开启连续批处理与 PagedAttention**（现代引擎默认开启）：先消除静态批空转与 KV 连续分配碎片。
2. **优化前缀命中（Prefix Caching / RadixAttention）**：整理 Prompt 结构，把不变的系统指令与工具定义放最前、动态时间戳放末尾，立竿见影压低长 Prompt 的 TTFT。
3. **打开 Chunked Prefill 与 CUDA Graph**：前者抹平长请求导致的 ITL 抖动，后者消除小模型或高并发 Decode 下的 CPU 发射瓶颈。
4. **按硬件与精度窗口引入量化（W4A16 / FP8）**：进一步拉高单卡并发上限与 Decode 速度。
5. **按负载特征择机启用投机采样或 PD 分离**：低并发追求极致单路速度上投机采样 / MTP；大集群长输入面临严苛双 SLO 时再引入 PD 分离。

---

## 可复现验证清单

在真实 GPU 推理引擎（如 vLLM 或 SGLang）上评估调度策略时，必须固定同一模型版本、同一随机种子与同一开放到达轨迹，避免用不同负载对比吞吐：

- **并发吞吐—延迟曲线**：拉起开源 7B 模型服务，在 1 / 8 / 32 / 64 并发梯度下记录 TTFT（P50/P99）、TPOT（P50/P99）、总吞吐与满足给定 SLO 的 Goodput，定位系统的拐点并发度。
- **调度开关消融**：构造「长共享系统提示词 + 长短混合请求」负载，依次开关 Prefix Caching（或 RadixAttention）与 Chunked Prefill，对比长请求插入瞬间活跃 Decode 请求的 ITL 尾延迟尖刺变化。
- **控制面与执行面调用链路追踪**：在单请求与混批请求下追踪一次迭代如何穿过 Scheduler 组批、KV BlockManager 分配块表、ModelRunner 组装元信息与 CUDA Graph 回放，建立清晰的代码级心智模型。

---

## 参考文献

- [1] [Orca: A Distributed Serving System for Transformer-Based Generative Models (Yu et al., OSDI 2022)](https://www.usenix.org/conference/osdi22/presentation/yu)：首次提出迭代级调度（Iteration-level Scheduling / Continuous Batching）思想。
- [2] [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve (Agrawal et al., OSDI 2024)](https://arxiv.org/abs/2403.02310)：提出 Chunked Prefill 与 Stall-free Batching，解决连续批处理下的长 Prefill 阻塞问题。
- [3] [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving (Zhong et al., OSDI 2024)](https://arxiv.org/abs/2401.09670)：系统论证 Prefill 与 Decode 分离架构及基于 Goodput 的资源配比方法。
- [4] [Fast Inference from Transformers via Speculative Decoding (Leviathan et al., ICML 2023)](https://arxiv.org/abs/2211.17192)：提出分布严格无偏的投机采样算法与拒绝采样证明。
- [5] [DeepSeek-V3 Technical Report (DeepSeek-AI, 2024)](https://arxiv.org/abs/2412.19437)：详述多 Token 预测（MTP）在训练增益与推理投机解码中的工程落地。
- [6] [vLLM Official Documentation](https://docs.vllm.ai/en/latest/)：vLLM 调度器、PagedAttention、Automatic Prefix Caching 与 Chunked Prefill 官方实现说明。
- [7] [SGLang Official Documentation](https://docs.sglang.ai/)：SGLang RadixAttention、结构化生成与引擎架构官方文档。
