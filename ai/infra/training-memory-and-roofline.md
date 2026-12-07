---
aside: false
pageClass: cs-article
---

# 单卡训练显存账与 Roofline 性能模型

在单张 GPU 上训练大语言模型，首要工程问题不是调参，而是算清两笔账：**一次优化步的显存峰值由哪些状态叠加而成**，以及**当前算子受限于计算速度还是显存搬运带宽**。掌握这两套模型，混合精度、激活重计算与 FlashAttention 的取舍都能直接由公式推出。

---

## 单卡训练的四块显存账

设模型参数量为 $\Phi$。一次完整的混合精度 AdamW 训练步（BF16/FP16 计算 + FP32 主权重与优化器状态）在显存中同时存在四类对象：

1. **模型权重（Weights）**：前向与反向使用的低精度副本占 $2\Phi$ 字节；为避免微小梯度更新在低精度下被截断归零，优化器需维护一份 FP32 主权重（Master Weights），占 $4\Phi$ 字节[1]。
2. **梯度（Gradients）**：反向传播累积的梯度通常存为低精度（$2\Phi$ 字节）或 FP32（$4\Phi$ 字节，视框架配置而定）。
3. **优化器状态（Optimizer States）**：AdamW 为每个参数维护一阶动量 $m$ 与二阶方差 $v$，均以 FP32 存储，合计占 $8\Phi$ 字节。
4. **激活值（Activations）**：前向传播中为反向求导保留的中间张量，不取决于参数量 $\Phi$，而是随批次大小 $B$、序列长度 $S$、层数 $L$ 与隐藏维 $d$ 动态膨胀。

**在不算激活值与框架碎片的前提下，混合精度 AdamW 训练的静态状态就高达每参数 $16$ 至 $18$ 字节**（以 $2\Phi$ 权重 + $2\Phi$ 梯度 + $4\Phi$ 主权重 + $8\Phi$ 动量方差计为 $16\Phi$ 字节）。对一个 $7\text{B}$ 参数模型，仅静态状态就需要约 $112\text{ GB}$（约 $104.3\text{ GiB}$），远超单张 24 GB 或 80 GB GPU 的容量。

| 显存组成部分 | 常见精度（混合精度 AdamW） | 单参数 / 规模公式 | 7B 模型静态算例 | 生命周期 |
| --- | --- | --- | --- | --- |
| 模型权重（计算副本） | BF16 / FP16 | $2\Phi$ | $14\text{ GB}$ | 整个训练常驻 |
| 梯度 | BF16 / FP32 | $2\Phi \sim 4\Phi$ | $14 \sim 28\text{ GB}$ | 反向开始至优化器步结束 |
| FP32 主权重 | FP32 | $4\Phi$ | $28\text{ GB}$ | 整个训练常驻 |
| AdamW 一阶/二阶矩 | FP32 × 2 | $8\Phi$ | $56\text{ GB}$ | 整个训练常驻 |
| 前向激活值 | BF16 | 线性项 $O(BSdL)$ + 二次项 $O(BN_qS^2L)$ | 随 $B, S$ 剧烈变化 | 前向产生，反向逐层释放 |

---

## 显存峰值的时间轴与梯度累积

显存 OOM 往往发生在某一瞬间，分析时必须看时间轴而非稳态平均值：

- **前向末尾达到激活峰值**：逐层保存的中间激活全部在内存中存活，紧接着进入反向传播逐层释放并写入梯度。
- **首次迭代与优化器步存在隐藏尖峰**：第一次迭代会触发 CUDA 上下文初始化与 cuBLAS 算法搜寻；优化器更新阶段可能分配临时类型转换缓冲。
- **梯度累积（Gradient Accumulation）的真实作用**：将全局批次拆成 $a$ 个微批次（Microbatch）串行前向/反向并累加梯度，仅在第 $a$ 步调用一次优化器更新。它把单步**激活峰值**降至原来的 $1/a$，但**无法减少静态的权重、梯度与优化器占用**。

---

## Roofline 性能模型：算力受限还是带宽受限

Roofline 模型[2]用两个硬件指标与一个算法指标刻画所有算子的性能上界：

- **硬件峰值算力 $\pi$**（FLOPs/s）与 **显存峰值带宽 $\beta$**（Bytes/s），两者的比值 $I_{\text{ridge}} = \pi / \beta$（FLOPs/Byte）称为**拐点算术强度（Ridge Point）**。
- **算子算术强度 $I$**（Arithmetic Intensity）：该算子每从 HBM 搬运 1 字节数据所执行的浮点运算次数。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 264" role="img" aria-labelledby="roof-t roof-d">
			<title id="roof-t">Roofline 模型：带宽受限区、拐点与算力受限区</title>
			<desc id="roof-d">横轴为算术强度 FLOPs/Byte，纵轴为实测算力性能 FLOPs/s。在拐点左侧，性能受显存带宽斜线限制，Element-wise 归一化、Softmax 与小批量 Decode 落在此处；在拐点右侧，性能触及硬件峰值算力水平顶棚，大批量矩阵乘与长提示词 Prefill 落在此处。</desc>
			<defs>
				<marker id="rf-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone-subtle" x="62" y="24" width="326" height="186" rx="0"/>
			<text class="t-kicker" x="78" y="46">MEMORY-BOUND · 显存带宽受限区</text>
			<text class="t-kicker t-br" x="406" y="46">COMPUTE-BOUND · 算力受限区</text>
			<line class="ln" x1="62" y1="210" x2="778" y2="210" marker-end="url(#rf-ah)"/>
			<line class="ln" x1="62" y1="210" x2="62" y2="20" marker-end="url(#rf-ah)"/>
			<line class="ln-soft dash" x1="388" y1="24" x2="388" y2="210"/>
			<path class="ln-br" d="M62 210L388 68L760 68"/>
			<circle class="f-br" cx="388" cy="68" r="4.5"/>
			<rect class="lbl-chip" x="310" y="78" width="156" height="24" rx="4"/>
			<text class="t-xs t-b t-br" x="388" y="94" text-anchor="middle">拐点 I_ridge = π / β</text>
			<text class="t-xs t-m" x="150" y="138" transform="rotate(-23.5 150 138)">斜率 = HBM 带宽 β</text>
			<text class="t-xs t-b t-br" x="640" y="58" text-anchor="middle">硬件峰值算力 π（Tensor Core）</text>
			<circle class="hollow" cx="152" cy="178" r="5"/>
			<text class="t-xs" x="164" y="182">RMSNorm / Softmax / 激活</text>
			<circle class="hollow" cx="256" cy="134" r="5"/>
			<text class="t-xs" x="268" y="138">小批量 Decode（GEMV）</text>
			<circle class="f-br" cx="556" cy="96" r="5"/>
			<text class="t-xs t-b" x="568" y="100">训练大批量 GEMM / Prefill</text>
			<circle class="hollow" cx="634" cy="128" r="5"/>
			<text class="t-xs t-m" x="646" y="132">FlashAttention（分块拉高 I）</text>
			<text class="t-xs t-m" x="420" y="242" text-anchor="middle">算术强度 I = FLOPs / HBM Bytes（对数坐标定性示意）</text>
			<text class="t-xs t-m" x="24" y="116" text-anchor="middle" transform="rotate(-90 24 116)">实测性能 (FLOPs/s)</text>
		</svg>
	</div>
	<figcaption>定性示意：Roofline 模型将算子划分为带宽受限与算力受限两类。提升带宽受限算子性能的唯一路径是减少 HBM 读写（如算子融合与低比特），堆算力无法带来收益。</figcaption>
</figure>

以常见数据中心 GPU 的量级为例，BF16 Tensor Core 峰值算力常达数百 TFLOPs/s，而 HBM 带宽约 $1 \sim 3\text{ TB/s}$，拐点 $I_{\text{ridge}}$ 往往高达 **$150 \sim 300\text{ FLOPs/Byte}$**。这意味着：

- **大矩阵乘法（GEMM）** 在矩阵三个维度足够大时数据复用率极高，容易跨过拐点进入算力受限区；
- **逐元素操作（RMSNorm、RoPE、Softmax、残差加）** 每个数读出来只做几次运算就写回 HBM，算术强度仅 $1 \sim 10$，**永远被 HBM 带宽锁死**。

---

## 单卡三大核心减压机制

理解显存账与 Roofline 后，现代单卡训练的三项标配技术各司其职，逻辑一目了然。

### 1. 混合精度：为什么 BF16 取代了 FP16

FP16 仅有 5 位指数，最大可表示数值仅约 $65,504$，训练中梯度极易下溢归零或上溢成 `NaN`，必须配合动态 **Loss Scaling** 维护缩放因子[1]。

**BF16 保留了与 FP32 相同的 8 位指数**（动态范围几乎一致），仅将尾数从 23 位裁至 7 位。它直接省去 Loss Scaling 的工程脆弱性，成为现代支持 Ampere/Ada/Hopper 架构 GPU 训练的默认精度；FP32 主权重仍需保留，以承接学习率乘以梯度后的极小增量更新。

### 2. Activation Checkpointing（激活重计算）

如果模型有 $L$ 层且每层都保存全部前向激活，激活显存随层数呈 $O(L)$ 线性增长。**激活重计算（Gradient / Activation Checkpointing）**[3] 只保存每个 Transformer 块（或子区间）的边界输入，在反向传播进入该块时，临时重新执行一次前向计算还原内部激活。

- **收益**：在最常见的“逐层检查点”策略下，激活显存从保存层内所有中间张量骤降至仅保存每层入口张量，通常可将总激活占用压低一个数量级。
- **代价**：多付出约 **一次额外的前向计算**（占原本“1 次前向 + 2 次反向算力”的约 $1/3$，即总计算量增加约 $33\%$），换取更大批次或更长上下文的容纳空间。

### 3. FlashAttention：用片上 SRAM 消除 $O(S^2)$ 显存墙

标准注意力实现先计算 $P = \text{Softmax}(QK^\top / \sqrt{D})$ 并把形状为 $[B, N_q, S, S]$ 的大矩阵完整写回慢速 HBM，再读出来乘以 $V$。当序列长度达到 $32\text{K}$ 时，单层单头该矩阵即达十亿级元素，既撑爆激活显存，又让算子沦为严重的带宽受限。

**FlashAttention**[4][5] 的数学结果与标准注意力完全等价，它通过两项硬件感知技巧消除中间矩阵落盘：

- **分块计算（Tiling）**：按块将 $Q, K, V$ 从 HBM 载入 GPU 极快但容量极小的片上共享内存（SRAM），在片上完成当前块的局部点积与加权累加，仅把最终结果写回 HBM。
- **在线 Softmax（Online Softmax）**：无需先扫描完整行再求全局最大值与指数和；每处理一个新 $K$ 块，动态维护当前运行最大值 $m$ 与归一化分母 $\ell$，并对已有累加输出做精确的重缩放修正。
- **反向重算**：反向传播不保存 $O(S^2)$ 的注意力矩阵，只保存每行很小的统计量 $(m, \ell)$，在片上临时重算当前块权重，从而把注意力显存复杂度从 **$O(S^2)$ 降至 $O(S)$**，并因大幅减少 HBM 读写而在实际硬件上跑得更快。

---

## 工程选型顺序（单卡 OOM / 算力不满排查）

当单卡训练出现显存溢出或吞吐偏低时，按改动代价从低到高逐级推进：

| 观察现象 | 优先对策 | 解决的瓶颈 | 额外代价 |
| --- | --- | --- | --- |
| 显存吃紧且尚在使用 FP32 | 切至 BF16 混合精度 | 权重与激活显存减半，启用 Tensor Core | 需保留 FP32 主权重 |
| 长序列时显存按平方暴涨 | 启用 PyTorch SDPA / FlashAttention-2 | 消除 $O(S^2)$ 注意力激活与 HBM 往返 | 依赖 sm_80+ 硬件（如 L4/A100） |
| 静态状态放得下，激活撑爆显存 | 减小 microbatch + 梯度累积 | 线性压低单步激活峰值 | 单步矩阵变窄可能略降算力利用率 |
| 批次已缩至 1 仍报激活 OOM | 开启 Activation Checkpointing | 以重算换激活空间 | 总训练时间增加约 20%–33% |
| 静态参数 + 优化器本身放不下 | 参数高效微调（LoRA）或切入多卡分片 | 不更新全量参数或跨卡分片状态 | 改变优化空间或引入跨卡通信 |

---

## 可复现验证清单

单卡显存峰值与核函数占空比高度依赖真实的 CUDA 缓存分配器与硬件执行单元（CPU 语义验证无法替代 GPU 性能证据），在具备 BF16 与 FlashAttention-2 支持的 NVIDIA GPU（如 Ampere / Ada / Hopper 架构）上可按以下三步完成定量验证：

- **显存账对平**：在固定模型尺寸与序列长度下执行数步训练，分别记录 `torch.cuda.max_memory_allocated()` 与 `max_memory_reserved()`，与「静态状态 $16\Phi$ + 估算激活」逐项核对，拆分出对齐、缓存碎片与临时 workspace 的真实占比。
- **三项减压开关消融**：在长序列配置（如 $S = 2048, 4096$）下依次对比「FP32 基线」「BF16」「BF16 + SDPA（FlashAttention）」「BF16 + SDPA + Activation Checkpointing」四组的显存峰值与单步耗时，量化计算换显存的实际时间代价。
- **Profiler 火焰图取证**：通过 `torch.profiler` 导出时间线跟踪文件，观测 Tensor Core GEMM、逐元素算子与 Host-Device 同步空洞的耗时占比，定位真正的性能瓶颈。

---

## 参考文献

- [1] [Mixed Precision Training (Micikevicius et al., ICLR 2018)](https://arxiv.org/abs/1710.03740)：系统提出 FP32 主权重、低精度前反向计算与 Loss Scaling 混合精度训练范式。
- [2] [Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures (Williams et al., UC Berkeley Technical Report, 2008)](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html)：提出用算术强度、带宽斜线与算力顶棚联合分析程序瓶颈的 Roofline 模型。
- [3] [Training Deep Nets with Sublinear Memory Cost (Chen et al., 2016)](https://arxiv.org/abs/1604.06174)：提出以重计算换取亚线性激活内存占用的 Activation Checkpointing 方法。
- [4] [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (Dao et al., NeurIPS 2022)](https://arxiv.org/abs/2205.14135)：提出结合 SRAM 分块与 Online Softmax 的 IO 感知精确注意力算法。
- [5] [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning (Dao, ICLR 2024)](https://arxiv.org/abs/2307.08691)：改进序列维度并行度与 Warp 划分，进一步逼近 GPU Tensor Core 利用率上限。
- [6] [PyTorch Autograd & CUDA Memory Management Documentation](https://docs.pytorch.org/docs/stable/notes/cuda.html)：PyTorch 官方对 CUDA 缓存分配器、`allocated`/`reserved` 口径与显存快照诊断工具的说明。
