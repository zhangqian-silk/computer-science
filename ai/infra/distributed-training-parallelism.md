---
pageClass: cs-article
---

# 分布式训练与并行策略：通信原语、ZeRO 与 5D 并行

当单个模型的静态训练状态（$16\Phi$ 字节）与前向激活超出单张 GPU 的显存容量，或单卡完成目标训练词元总量的耗时不可接受时，必须将计算、数据与状态切分到多卡乃至多机集群上协同执行。单次分布式训练迭代的端到端时间由三部分决定：

$$
T_{\text{step}} = T_{\text{compute}} + T_{\text{comm,exposed}} + T_{\text{bubble}}, \qquad T_{\text{comm}}(M) = \alpha_{\text{lat}} + \frac{M_{\text{wire}}}{B_{\text{link}}}
$$

其中 $T_{\text{comm,exposed}}$ 是未能与计算流水线重叠而暴露在关键路径上的集合通信时间，$T_{\text{bubble}}$ 为流水线并行引入的空闲气泡，通信耗时受链路固定延迟 $\alpha_{\text{lat}}$ 与物理带宽 $B_{\text{link}}$ 共同约束。分布式训练架构设计的核心，就是在**机内高带宽域**与**机间低带宽域**构成的层级硬件拓扑上，用特定集合通信代价精准置换某类显存或算力瓶颈。

---

## 硬件互联拓扑与五大集合通信原语

决定并行策略放置位置的物理前提，是单机内部与跨机网络之间高达一个数量级的带宽鸿沟：

- **机内互联（NVLink / NVSwitch）**：同一台 8 卡服务器内 GPU 之间点对点与全互联带宽可达数百 $\text{GB/s}$ 至接近 $\text{TB/s}$ 量级，延迟微秒级，可承受每层高频触发的同步通信。
- **机间互联（InfiniBand / RoCE RDMA）**：跨节点网络带宽通常远低于机内 NVLink，因此跨机通信必须保持低频、大块且尽可能与反向计算异步重叠（Overlap）。

分布式通信库（如 NCCL、Gloo）通过五种基础集合通信原语完成跨卡张量交换。设参与通信的卡数为 $P$、每张卡持有的消息总字节数为 $M$，在带宽最优的环状（Ring）算法下，各原语的单卡通信流量如下：

| 通信原语 | 语义动作 | 典型归属场景 | Ring 算法单卡流量（$P$ 卡，总大小 $M$） |
| --- | --- | --- | --- |
| **AllReduce** | 对各卡同名张量求和并让每卡获得完整总和（数学上等价于 `ReduceScatter + AllGather`） | 数据并行（DDP）梯度同步、张量并行（TP）层内归约 | $2 \cdot \frac{P-1}{P} M \approx 2M$ |
| **ReduceScatter** | 求和并将结果均分为 $P$ 份，每卡仅保留属于自己的 $1/P$ 分片 | ZeRO-2/3 梯度归约分片、序列并行（SP） | $\frac{P-1}{P} M \approx M$ |
| **AllGather** | 收集各卡持有的 $1/P$ 分片，在每张卡上拼回完整张量 | ZeRO-3 / FSDP 前向与反向前临时拉取完整权重 | $\frac{P-1}{P} M \approx M$ |
| **AllToAll** | 每张卡向其余各卡分别发送不同切片（全局转置重排） | 混合专家（MoE）专家并行（EP）路由分发与回传 | $\frac{P-1}{P} M \approx M$（极易受负载倾斜拖慢） |
| **Point-to-Point（Send/Recv）** | 相邻阶段点对点传递单个激活或梯度张量 | 流水线并行（PP）跨阶段边界传输 | 仅边界激活体积，通信总量最小 |

评测通信带宽时需区分两个口径：**算法带宽** $\text{algbw} = M / t$，以及反映底层网卡物理吞吐的**总线带宽** $\text{busbw} = \text{algbw} \cdot \frac{2(P-1)}{P}$（以 AllReduce 为例）。校验集群健康度应以 `busbw` 对照硬件标称双向链路带宽。

---

## 从 DDP 到 ZeRO / FSDP：用通信消除状态冗余

标准**数据并行**（DDP，Distributed Data Parallel）在每张卡上复制一份完整权重、梯度与优化器状态，各卡处理不同微批次数据，反向传播结束后通过一次 AllReduce 同步梯度（单卡通信量约 $2\Phi$，以低精度计为 $4\Phi$ 字节）。DDP 梯度分桶（Bucketing）可与反向传播高度重叠，但 $N_d$ 张卡存了 $N_d$ 份完全相同的优化器状态，单卡显存毫无缩减。

DeepSpeed 提出的 **ZeRO（Zero Redundancy Optimizer）**[1] 与 PyTorch 原生 **完全分片数据并行（FSDP，Fully Sharded Data Parallel）**[2] 抓住「`AllReduce = ReduceScatter + AllGather`」这一恒等分解，分三级切分冗余状态：

| 策略 | 分片对象（跨 $N_d$ 卡） | 静态显存（混合精度 $16\Phi$ 字节计） | 每步相对通信量（以 DDP = $2\Phi$ 为基准） | 核心机制与代价 |
| --- | --- | --- | --- | --- |
| DDP | 无分片（全复制） | $16\Phi$ | $2\Phi$（AllReduce 梯度） | 最简单，无前向通信，单卡显存零下降 |
| **ZeRO-1** | 仅切优化器状态（$12\Phi$：主权重+动量方差） | $4\Phi + \frac{12\Phi}{N_d}$ | $2\Phi$（ReduceScatter 梯度 + AllGather 更新后权重） | **几乎零额外通信**，直接消除约 $3/4$ 静态冗余 |
| **ZeRO-2** | 切优化器状态 + 梯度 | $2\Phi + \frac{14\Phi}{N_d}$ | $2\Phi$ | 反向算出某层梯度即刻 ReduceScatter 并释放非本地分片 |
| **ZeRO-3 / FSDP** | 切优化器 + 梯度 + 模型参数 | $\frac{16\Phi}{N_d}$ | $3\Phi$（前向与反向各多一次按层 AllGather 权重） | 算到哪一层才临时 AllGather 该层完整参数，算完即丢弃；可通过异步预取隐藏大部通信 |

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 236" role="img" aria-labelledby="zr-t zr-d">
			<title id="zr-t">DDP 与 ZeRO-1/2/3 单卡静态显存切分对比示意</title>
			<desc id="zr-d">对比 4 卡数据并行下 DDP、ZeRO-1、ZeRO-2 与 ZeRO-3/FSDP 单卡持有的静态状态构成：DDP 全量持有 16Phi；ZeRO-1 将 12Phi 优化器状态切为 1/4；ZeRO-2 进一步切分梯度；ZeRO-3 将参数、梯度与优化器全部切分为 1/4，仅在当前计算层临时聚合完整权重。</desc>
			<rect class="zone-subtle" x="16" y="16" width="788" height="204" rx="10"/>
			<text class="t-kicker t-ctx" x="32" y="38">SINGLE-GPU STATIC MEMORY（以 4 卡混合精度 16Φ 字节为基准）</text>
			<text class="t-xs t-b t-ink" x="32" y="74">DDP（16Φ）</text>
			<rect class="r-ctx" x="160" y="56" width="70" height="26" rx="4"/><text class="t-xs t-ink" x="195" y="73" text-anchor="middle">W (2Φ)</text>
			<rect class="r-ctx" x="234" y="56" width="70" height="26" rx="4"/><text class="t-xs t-ink" x="269" y="73" text-anchor="middle">G (2Φ)</text>
			<rect class="tok-bd" x="308" y="56" width="420" height="26" rx="4"/><text class="t-xs t-b t-bd" x="518" y="73" text-anchor="middle">FP32 主权重 + AdamW m, v（12Φ · 4 卡全冗余）</text>
			<text class="t-xs t-b t-ink" x="32" y="114">ZeRO-1（7Φ）</text>
			<rect class="r-ctx" x="160" y="96" width="70" height="26" rx="4"/><text class="t-xs t-ink" x="195" y="113" text-anchor="middle">W (2Φ)</text>
			<rect class="r-ctx" x="234" y="96" width="70" height="26" rx="4"/><text class="t-xs t-ink" x="269" y="113" text-anchor="middle">G (2Φ)</text>
			<rect class="r-ctx-hi" x="308" y="96" width="105" height="26" rx="4"/><text class="t-xs t-b t-ctx" x="360" y="113" text-anchor="middle">Opt 1/4 (3Φ)</text>
			<text class="t-xs t-m" x="428" y="113">通信量与 DDP 相同（2Φ）</text>
			<text class="t-xs t-b t-ink" x="32" y="154">ZeRO-2（5.5Φ）</text>
			<rect class="r-ctx" x="160" y="136" width="70" height="26" rx="4"/><text class="t-xs t-ink" x="195" y="153" text-anchor="middle">W (2Φ)</text>
			<rect class="r-ctx-hi" x="234" y="136" width="28" height="26" rx="4"/><text class="t-xs t-ctx" x="248" y="153" text-anchor="middle">G/4</text>
			<rect class="r-ctx-hi" x="266" y="136" width="105" height="26" rx="4"/><text class="t-xs t-b t-ctx" x="318" y="153" text-anchor="middle">Opt 1/4 (3Φ)</text>
			<text class="t-xs t-m" x="386" y="153">反向逐层 ReduceScatter 后即刻释放梯度</text>
			<text class="t-xs t-b t-ok" x="32" y="194">ZeRO-3 / FSDP（4Φ）</text>
			<rect class="r-ok" x="160" y="176" width="28" height="26" rx="4"/><text class="t-xs t-ok" x="174" y="193" text-anchor="middle">W/4</text>
			<rect class="r-ok" x="192" y="176" width="28" height="26" rx="4"/><text class="t-xs t-ok" x="206" y="193" text-anchor="middle">G/4</text>
			<rect class="r-ok" x="224" y="176" width="105" height="26" rx="4"/><text class="t-xs t-b t-ok" x="276" y="193" text-anchor="middle">Opt 1/4 (3Φ)</text>
			<text class="t-xs t-b t-ok" x="344" y="193">总静态降至 16Φ/N_d；代价：通信增至 3Φ（前/反向按层 AllGather）</text>
		</svg>
	</div>
	<figcaption>示意：4 卡环境下 DDP 与 ZeRO 三级分片的单卡静态显存缩减轨迹。ZeRO-1/2 几乎不增加总通信量，ZeRO-3/FSDP 以多 50% 的通信换取近乎线性的显存扩展。</figcaption>
</figure>

FSDP 能否高效隐藏额外 $1\Phi$ 权重拉取通信，取决于「单层计算时间是否大于单层权重 AllGather 时间」：当微批次足够大、计算时间充裕时，可在计算第 $\ell$ 层时异步预取第 $\ell + 1$ 层权重实现近乎完全重叠；但当跨机规模极大而单卡微批过小时，AllGather 通信会暴露在关键路径上导致扩展效率骤降，此时常改用 **混合分片（HSDP，Hybrid Sharded Data Parallel）**——单机内 ZeRO-3 分片、跨机间 DDP 同步梯度。

---

## 5D 并行拼图与硬件拓扑放置

当单层权重本身装不进单卡，或超长上下文激活、稀疏专家架构使纯数据并行捉襟见肘时，需沿模型的不同轴叠加多维并行策略[3][4]：

### 1. 张量并行（TP）与序列并行（SP）

Megatron-LM[3] 提出的**张量并行**（TP，Tensor Parallelism）利用前馈网络与多头注意力的分块矩阵代数结构，将单层内必要的全局同步压至最低：

$$
Y = [X A_1,\; X A_2] \begin{bmatrix} B_1 \\ B_2 \end{bmatrix} = X A_1 B_1 + X A_2 B_2
$$

- **前馈网络切分**：第一个升维矩阵 $A$（如 `fc1` 或 `W_gate / W_up`）**按列切分**到 $N_{\text{tp}}$ 张卡上；由于 GELU / SiLU 是逐元素非线性，各卡可在本地独立算完激活，零通信；第二个降维矩阵 $B$ **按行切分**并在本地相乘得到部分和，最后仅做 **1 次 AllReduce 求和**即还原出与单卡数学完全一致的输出。
- **注意力切分**：各注意力头天然独立，直接将 $n_{\text{head}}$ 个头按列均分到各卡算完，再经按行切分的 $W_O$ 做 **1 次 AllReduce**。
- **序列并行（SP，Sequence Parallelism）**：纯 TP 仍会在 LayerNorm、残差与 Dropout 处保留完整的重复激活；SP 将这些逐位置操作的输入沿序列维 $T$ 切分到各 TP 卡上，把原本的 AllReduce 拆回等价的 `ReduceScatter + AllGather`（总通信量不变），彻底消除非矩阵层的激活冗余。

由于每层前向与反向均须触发同步通信且紧贴关键路径，**工程上通常将 TP 严格约束在单机 NVLink 内部（$N_{\text{tp}} \le 8$）**。

### 2. 流水线并行（PP）与气泡率公式

**流水线并行**（PP，Pipeline Parallelism）沿网络层数 $L$ 将模型顺序切分为 $P$ 个阶段（Stage）分置不同节点，相邻阶段之间仅以轻量 P2P 传递边界激活与梯度，极其适合跨机部署。

朴素串行执行时，任何时刻仅 1 个阶段在算、其余 $P-1$ 个阶段全在空等。将单步全局批次拆分为 $M$ 个微批次连续注入，并采用 **1F1B（One Forward One Backward）**[4] 调度（稳态下每完成一次反向释放一份激活，立即执行下一次前向），既将首阶段滞留的激活份数封顶在 $P$ 份，又将流水线空闲**气泡率**（Bubble Fraction）压低至：

$$
\text{Bubble}_{\text{1F1B}} = \frac{P - 1}{M + P - 1}
$$

若进一步采用交错调度（Interleaved 1F1B），每张卡负责 $v$ 个非连续虚拟阶段，气泡率再缩小为 $\frac{P - 1}{v M + P - 1}$（代价是 P2P 通信次数增至 $v$ 倍）；DeepSeek-V3 提出的 **DualPipe**[5] 则通过双向同时注入微批次，将前向与反向的计算通信双向折叠以进一步消除气泡。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 248" role="img" aria-labelledby="tp-t tp-d">
			<title id="tp-t">Megatron-LM 张量并行列切+行切与 1F1B 流水线调度示意</title>
			<desc id="tp-d">左侧展示 2 路张量并行下 FFN 的列切分矩阵 A1/A2、各自本地激活与行切分矩阵 B1/B2 相乘后仅做 1 次 AllReduce 汇总；右侧展示 3 阶段 1F1B 流水线的时间轴，区分预热、稳态交替与排空阶段的气泡分布。</desc>
			<defs>
				<marker id="tp-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tp-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="388" height="216" rx="10"/>
			<text class="t-kicker t-model" x="32" y="38">TP = 2 · FFN 列切 + 行切（仅 1 次 AllReduce）</text>
			<rect class="r-user" x="30" y="96" width="52" height="54" rx="6"/>
			<text class="t-xs t-b t-user" x="56" y="120" text-anchor="middle">输入 X</text>
			<text class="t-xs t-m" x="56" y="138" text-anchor="middle">广播</text>
			<path class="ln" d="M82 112L108 78" marker-end="url(#tp-ah)"/>
			<path class="ln" d="M82 134L108 168" marker-end="url(#tp-ah)"/>
			<rect class="r-exec" x="112" y="54" width="184" height="58" rx="6"/>
			<text class="t-xs t-b t-exec" x="124" y="74">GPU 0：列切 A₁ → GELU → 行切 B₁</text>
			<text class="t-xs t-mono t-ink" x="124" y="96">局部和 Y₀ = GELU(XA₁)·B₁</text>
			<rect class="r-exec" x="112" y="136" width="184" height="58" rx="6"/>
			<text class="t-xs t-b t-exec" x="124" y="156">GPU 1：列切 A₂ → GELU → 行切 B₂</text>
			<text class="t-xs t-mono t-ink" x="124" y="178">局部和 Y₁ = GELU(XA₂)·B₂</text>
			<path class="ln-model" d="M296 84L322 112" marker-end="url(#tp-ah-mod)"/>
			<path class="ln-model" d="M296 164L322 136" marker-end="url(#tp-ah-mod)"/>
			<rect class="r-model" x="324" y="92" width="68" height="62" rx="6"/>
			<text class="t-xs t-b t-model" x="358" y="114" text-anchor="middle">AllReduce</text>
			<text class="t-xs t-mono t-model" x="358" y="136" text-anchor="middle">Y₀ + Y₁</text>
			<rect class="zone-subtle" x="420" y="16" width="384" height="216" rx="10"/>
			<text class="t-kicker t-obs" x="436" y="38">PP = 3 · 1F1B 流水线调度（M 个微批次压低气泡）</text>
			<text class="t-xs t-b t-ink" x="436" y="80">Stage 0</text>
			<rect class="r-ctx" x="492" y="64" width="34" height="24" rx="3"/><text class="t-xs t-ctx" x="509" y="80" text-anchor="middle">F₁</text>
			<rect class="r-ctx" x="530" y="64" width="34" height="24" rx="3"/><text class="t-xs t-ctx" x="547" y="80" text-anchor="middle">F₂</text>
			<rect class="r-ctx" x="568" y="64" width="34" height="24" rx="3"/><text class="t-xs t-ctx" x="585" y="80" text-anchor="middle">F₃</text>
			<rect class="r-model" x="606" y="64" width="38" height="24" rx="3"/><text class="t-xs t-b t-model" x="625" y="80" text-anchor="middle">B₁</text>
			<rect class="r-ctx" x="648" y="64" width="34" height="24" rx="3"/><text class="t-xs t-ctx" x="665" y="80" text-anchor="middle">F₄</text>
			<rect class="r-model" x="686" y="64" width="38" height="24" rx="3"/><text class="t-xs t-b t-model" x="705" y="80" text-anchor="middle">B₂</text>
			<rect class="r-model" x="728" y="64" width="38" height="24" rx="3"/><text class="t-xs t-b t-model" x="747" y="80" text-anchor="middle">B₃</text>
			<text class="t-xs t-b t-ink" x="436" y="122">Stage 1</text>
			<rect class="tok-bd" x="492" y="106" width="34" height="24" rx="3"/><text class="t-xs t-bd" x="509" y="122" text-anchor="middle">空</text>
			<rect class="r-ctx" x="530" y="106" width="34" height="24" rx="3"/><text class="t-xs t-ctx" x="547" y="122" text-anchor="middle">F₁</text>
			<rect class="r-ctx" x="568" y="106" width="34" height="24" rx="3"/><text class="t-xs t-ctx" x="585" y="122" text-anchor="middle">F₂</text>
			<rect class="r-model" x="606" y="106" width="38" height="24" rx="3"/><text class="t-xs t-b t-model" x="625" y="122" text-anchor="middle">B₁</text>
			<rect class="r-ctx" x="648" y="106" width="34" height="24" rx="3"/><text class="t-xs t-ctx" x="665" y="122" text-anchor="middle">F₃</text>
			<rect class="r-model" x="686" y="106" width="38" height="24" rx="3"/><text class="t-xs t-b t-model" x="705" y="122" text-anchor="middle">B₂</text>
			<rect class="r-ctx" x="728" y="106" width="34" height="24" rx="3"/><text class="t-xs t-ctx" x="745" y="122" text-anchor="middle">F₄</text>
			<text class="t-xs t-b t-ink" x="436" y="164">Stage 2</text>
			<rect class="tok-bd" x="492" y="148" width="72" height="24" rx="3"/><text class="t-xs t-bd" x="528" y="164" text-anchor="middle">预热气泡</text>
			<rect class="r-ctx" x="568" y="148" width="34" height="24" rx="3"/><text class="t-xs t-ctx" x="585" y="164" text-anchor="middle">F₁</text>
			<rect class="r-model" x="606" y="148" width="38" height="24" rx="3"/><text class="t-xs t-b t-model" x="625" y="164" text-anchor="middle">B₁</text>
			<rect class="r-ctx" x="648" y="148" width="34" height="24" rx="3"/><text class="t-xs t-ctx" x="665" y="164" text-anchor="middle">F₂</text>
			<rect class="r-model" x="686" y="148" width="38" height="24" rx="3"/><text class="t-xs t-b t-model" x="705" y="164" text-anchor="middle">B₂</text>
			<rect class="r-ctx" x="728" y="148" width="34" height="24" rx="3"/><text class="t-xs t-ctx" x="745" y="164" text-anchor="middle">F₃</text>
			<text class="t-xs t-m" x="436" y="206">经验要求微批次数 M ≥ 4P，将空闲气泡压低至 20% 以下</text>
		</svg>
	</div>
	<figcaption>示意：左侧为 Megatron-LM 2 路张量并行的列/行切分结构（中间激活零通信，末尾 1 次归约）；右侧为 1F1B 流水线调度通过一前一后交替控制激活滞留并压缩空闲气泡。</figcaption>
</figure>

### 3. 上下文并行（CP）与专家并行（EP）

- **上下文并行（CP，Context Parallelism）**：面向 $64\text{K} \sim 1\text{M}$ 超长序列，将输入沿序列长度维 $T$ 切分到多卡，借助 **Ring Attention** 在计算当前局部块注意力的同时通过环形通信异步预取下一张卡的 KV 切片；注意因果掩码会导致后半段序列计算量远高于前半段，需采用头尾对称交错（Zigzag）切分以平衡各卡算力负载。
- **专家并行（EP，Expert Parallelism）**：面向混合专家（MoE）模型，将不同 FFN 专家分散到不同卡上；路由器为每个词元选出 Top-K 专家后，经一次 **AllToAll** 将词元发往目标专家卡计算，再经一次 **AllToAll** 传回原卡。EP 的核心风险在于热点专家倾斜（Load Imbalance），需借助辅助均衡损失或无辅助损失偏置调节避免单卡成为木桶短板。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 264" role="img" aria-labelledby="par-t par-d">
			<title id="par-t">5D 并行策略的切分维度与硬件拓扑放置原则</title>
			<desc id="par-d">展示五种并行维度的硬件拓扑分工：张量并行 TP、序列并行 SP 与上下文并行 CP 因通信高频放在单机 NVLink 高速互联域；流水线并行 PP、数据/分片并行 DP/FSDP 与大规模专家并行 EP 放在跨机 RDMA 网络域。</desc>
			<rect class="zone" x="16" y="18" width="384" height="228" rx="10"/>
			<text class="t-kicker t-model" x="32" y="40">INTRA-NODE · 单机高速互联域（NVLink / NVSwitch）</text>
			<rect class="r-model" x="32" y="56" width="352" height="82" rx="8"/>
			<text class="t-b t-s t-model" x="48" y="78">TP（张量并行）+ SP（序列并行）</text>
			<text class="t-xs t-ink" x="48" y="98">按列/行切分单层 Attention 与 FFN 矩阵（Megatron 范式）</text>
			<text class="t-xs t-m" x="48" y="118">每层触发 AllReduce / ReduceScatter，强依赖百 GB/s 机内带宽</text>
			<rect class="r-ctx-hi" x="32" y="152" width="352" height="78" rx="8"/>
			<text class="t-b t-s t-ctx" x="48" y="174">CP（上下文并行 · 超长序列）</text>
			<text class="t-xs t-ink" x="48" y="194">沿序列长度 T 交错切分，配合 Ring Attention 环形传 KV 块</text>
			<text class="t-xs t-m" x="48" y="214">解决 64K–1M 级长上下文激活显存爆炸</text>
			<rect class="zone-subtle" x="420" y="18" width="384" height="228" rx="10"/>
			<text class="t-kicker t-exec" x="436" y="40">INTER-NODE · 跨机网络域（IB / RoCE RDMA）</text>
			<rect class="r-obs" x="436" y="56" width="352" height="52" rx="8"/>
			<text class="t-b t-s t-obs" x="452" y="76">PP（流水线并行）· 沿网络层数 L 切分</text>
			<text class="t-xs t-ink" x="452" y="96">仅在阶段边界做轻量 P2P 传输，核心代价是调度气泡</text>
			<rect class="r-ok" x="436" y="118" width="352" height="52" rx="8"/>
			<text class="t-b t-s t-ok" x="452" y="138">DP / FSDP（数据与状态分片并行）· 沿 Batch 切分</text>
			<text class="t-xs t-ink" x="452" y="158">大块梯度/参数通信易与反向传播重叠，横向扩展最平稳</text>
			<rect class="r-exec" x="436" y="180" width="352" height="50" rx="8"/>
			<text class="t-b t-s t-exec" x="452" y="200">EP（专家并行 · MoE 专属）· 按专家切分 FFN</text>
			<text class="t-xs t-ink" x="452" y="219">经 AllToAll 路由分发词元，成败系于负载均衡与通信隐藏</text>
		</svg>
	</div>
	<figcaption>示意：5D 并行的硬件拓扑放置原则。通信越密集、粒度越细的并行维度（TP/SP）越应收缩在单机 NVLink 内部，跨机仅放置点对点（PP）或大块易重叠通信（DP/FSDP）。</figcaption>
</figure>

---

## 后训练的强化学习（RL）训推协同

面向推理模型的强化学习（RL，Reinforcement Learning）后训练（如 PPO、GRPO）在系统架构上打破了训练与推理的隔离。单次 RL 迭代在两个计算形态完全对立的阶段间切换：

- **Rollout 阶段（纯推理）**：策略模型（Actor）对一批提示词并行生成多条长思维链回答，本质由 vLLM / SGLang 等高吞吐推理引擎执行，面临严重的**变长输出长尾**（少数超长思维链拖住整批进入下一阶段）。
- **Update 阶段（纯训练）**：依据奖励模型或规则验证打分，用 FSDP / Megatron 对策略模型执行反向传播与权重更新，再将新权重同步给 Rollout 引擎。

主流 RL 框架（如 verl[6] 的 HybridEngine）的核心难题在于**显存共置与权重重排（Resharding）**：若训推物理分卡，两阶段交替空转令集群利用率腰斩；若共置在同一批 GPU 上，须在 Rollout 结束后迅速释放推理 KV 池、唤醒训练优化器状态，更新完毕后再将训练时的 FSDP/PP 分片布局高速重排广播回推理的 TP 布局。

---

## 工程边界与常见失效对照

规划多卡并行应遵循「先 FSDP/ZeRO，再机内 TP+SP，再跨机 PP，最后按长序列或 MoE 专项启用 CP/EP」的渐进顺序。验证分布式实现时，必须先固定种子与全局批次核对单卡与多卡一步更新后的权重数值等价性，再用 Profiler 检查通信流与计算流是否真实重叠。

| 常见现象 | 核心根因 | 排查与工程对策 |
| --- | --- | --- |
| 将 TP 跨出单机（如 TP=16 跨两台 8 卡机）后训练速度暴跌 | 每层两次同步 AllReduce 落在低带宽跨机网卡上，关键路径完全被通信主导 | 严格限制 TP 留在单机 NVLink 域内（$\le 8$），跨机改用 PP 或 HSDP/FSDP |
| 开启 PP 后 GPU 平均利用率低于 60% | 全局微批次数 $M$ 过小导致气泡率 $(P-1)/(M+P-1)$ 过高，或各阶段层数划分不均（首末层含 Embedding/lm_head） | 提高微批次数至 $M \ge 4P$、采用 Interleaved 1F1B，并减少首末 Stage 承载的普通层数 |
| FSDP 跨多机扩展时出现明显“锯齿状”停顿 | 单卡微批过小导致 AllGather 耗时超过单层计算时间，通信暴露在关键路径上 | 改用 HSDP（机内分片、跨机 DDP）、启用前向异步 Prefetch 并适当增大微批 |
| CP 长序列训练中最后一张卡耗时远高于第一张卡 | 因果掩码为下三角，顺序切分使后半段卡承担数倍注意力计算量 | 启用头尾配对的 Zigzag 序列切分，使每张卡同时持有对称的前段与后段切片 |
| MoE 专家并行出现单卡 OOM 或全局卡顿 | 路由崩塌导致大量词元涌向少数热点专家，引发 AllToAll 尾延迟与显存倾斜 | 核查专家负载分布统计，启用负载均衡正则或容量因子（Capacity Factor）保护 |
| 多卡梯度同步后损失曲线与单卡基线明显不符 | 各 rank 未对损失按正确有效词元数归约，或数据采样器缺少不同 rank 随机种子偏移 | 固定全局批次做 1 步单卡 vs 多卡数值等价性回归，核对 `DistributedSampler` 与梯度平均口径 |

---

## 参考文献

- [1] [Rajbhandari 等：ZeRO: Memory Optimizations Toward Training Trillion Parameter Models（SC 2020）](https://arxiv.org/abs/1910.02054)：提出三阶段冗余状态消除（ZeRO-1/2/3）的显存与通信量理论分析。
- [2] [Zhao 等：PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel（VLDB 2023）](https://arxiv.org/abs/2304.11277)：详述 PyTorch 原生 FSDP 的分片生命周期、通信重叠预取与显存管理设计。
- [3] [Shoeybi 等：Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism（2019）](https://arxiv.org/abs/1909.08053)：提出面向 Transformer Attention 与 FFN 的经典列/行张量并行切分方案。
- [4] [Narayanan 等：Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM（SC 2021）](https://arxiv.org/abs/2104.04473)：系统推导 3D 并行组合与 1F1B / Interleaved 流水线调度气泡公式。
- [5] [Hugging Face：The Ultra-Scale Playbook: Training LLMs on GPU Clusters（2025）](https://huggingface.co/spaces/nanotron/ultrascale-playbook)：覆盖从单卡显存账、集合通信到 5D 并行与通信重叠的一线工程实战手册。
- [6] [Sheng 等：HybridFlow: A Flexible and Efficient RLHF Framework（EuroSys 2025）](https://arxiv.org/abs/2409.19256)：verl 原始论文，提出面向强化学习后训练训推协同的混合执行与权重重排引擎。
