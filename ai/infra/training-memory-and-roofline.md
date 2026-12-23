---
pageClass: cs-article
---

# 单卡训练显存账与 Roofline 性能模型

在单张图形处理器（GPU，Graphics Processing Unit）上训练大语言模型（LLM，Large Language Model），系统瓶颈由空间与时间两个硬约束共同界定：一次优化步的显存峰值不得超过片外高带宽显存（HBM，High Bandwidth Memory）容量上限 $M_{\text{HBM}}$，且每个算子的执行速率受硬件峰值算力与显存带宽构成的双折线上界约束：

$$
M_{\text{peak}} = M_{\text{weight}} + M_{\text{grad}} + M_{\text{opt}} + M_{\text{act}} + M_{\text{temp}} \le M_{\text{HBM}}, \qquad P(I) = \min\!\left(\pi,\; \beta \cdot I\right)
$$

围绕这两条约束方程，单卡训练的全部核心优化——混合精度、梯度累积、激活重计算与 IO 感知注意力——都可以沿**显存账分解**、**时间轴峰值行为**、**Roofline 算术强度**与**定向减压机制**四个正交维度推导出来。

---

## 单卡训练的四块显存账

设模型总参数量为 $\Phi$。一次标准混合精度（BF16/FP16 计算 + FP32 主权重与优化器状态）的 AdamW 训练步，在显存中并存四类主对象与少量框架临时缓冲[1]：

1. **模型权重（Weights）**：前向与反向计算使用的低精度权重占 $2\Phi$ 字节；为避免学习率乘以梯度后的极小更新量在 16 位尾数下舍入归零，优化器额外维护一份 FP32 主权重（Master Weights），占 $4\Phi$ 字节。
2. **梯度（Gradients）**：反向传播累积的梯度占 $2\Phi$ 字节（低精度梯度）或 $4\Phi$ 字节（FP32 梯度累积，视框架配置而定）。
3. **优化器状态（Optimizer States）**：AdamW 为每个参数维护一阶动量 $m$ 与二阶方差 $v$，均以 FP32 存储，合计占 $8\Phi$ 字节。
4. **前向激活值（Activations）**：前向传播中为反向链式求导保留的中间张量，不取决于参数量 $\Phi$，而是随微批大小 $B$、序列长度 $T$、层数 $L$ 与隐藏宽度 $d_{\text{model}}$ 动态膨胀。

**在尚未计入激活值与框架内存池碎片的前提下，混合精度 AdamW 训练的静态常驻状态已高达每参数 $16$ 至 $18$ 字节**（以 $2\Phi$ 权重 + $2\Phi$ 梯度 + $4\Phi$ 主权重 + $8\Phi$ 一二阶矩计为 $16\Phi$）。对一个 $7\text{B}$ 稠密模型，仅静态状态就需要约 $112\text{ GB}$（约 $104.3\text{ GiB}$），远超单张 24 GB 或 80 GB GPU 的物理容量。

| 显存组成部分 | 混合精度 AdamW 口径 | 规模公式（字节） | 7B 模型算例 | 生命周期 |
| --- | --- | --- | --- | --- |
| 模型计算权重 | BF16 / FP16 | $2\Phi$ | $14\text{ GB}$ | 整个训练常驻 |
| 梯度 | BF16 / FP32 | $2\Phi \sim 4\Phi$ | $14 \sim 28\text{ GB}$ | 反向开始至优化器步结束 |
| FP32 主权重 | FP32 | $4\Phi$ | $28\text{ GB}$ | 整个训练常驻 |
| AdamW 一阶/二阶矩 | FP32 × 2 | $8\Phi$ | $56\text{ GB}$ | 整个训练常驻 |
| 前向激活值 | BF16（无重算标准注意力） | $L \cdot B T d_{\text{model}}\!\left(34 + \frac{5 n_{\text{head}} T}{d_{\text{model}}}\right)$[4] | 随 $B, T$ 剧烈膨胀 | 前向逐层堆积，反向逐层释放 |

观察激活显存公式中的括号项 $34 + 5 n_{\text{head}} T / d_{\text{model}}$，可以看到两个截然不同的增长区段：
- **短序列区（$5 n_{\text{head}} T \ll 34 d_{\text{model}}$）**：激活主要由各线性层、归一化与前馈网络输入决定，随序列长度 $T$ 呈线性增长 $O(L B T d_{\text{model}})$。
- **长序列区（$T$ 达数千至数万）**：标准注意力显式保存的分数与 Softmax 权重矩阵 $[B, n_{\text{head}}, T, T]$ 占据主导，激活总量随 $T^2$ 平方级暴涨，很快击穿显存天花板。

---

## 显存峰值的时间轴与梯度累积

显存溢出（OOM，Out of Memory）总是发生在整个迭代周期中瞬时占用最高的那个时刻，分析时必须追踪时间轴而非静态均值：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 256" role="img" aria-labelledby="mem-t-tl mem-d-tl">
			<title id="mem-t-tl">单步训练显存时间轴与梯度累积对比示意</title>
			<desc id="mem-d-tl">横轴为单次优化步的执行阶段：静态状态（权重与优化器）全程占据底层基线；前向传播过程中激活显存随层数逐层攀升，在末层输出与损失计算处达到全局峰值；进入反向传播后激活逐层释放而梯度渐次生成；末尾优化器步产生短暂临时缓冲。虚线展示梯度累积将单步激活峰值压缩为原来的 1/a，但静态基线完全不变。</desc>
			<defs>
				<marker id="mem-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<line class="ln" x1="56" y1="210" x2="784" y2="210" marker-end="url(#mem-ah)"/>
			<line class="ln" x1="56" y1="210" x2="56" y2="20" marker-end="url(#mem-ah)"/>
			<rect class="r-ctx" x="58" y="138" width="700" height="70" rx="0"/>
			<text class="t-xs t-b t-ctx" x="408" y="178" text-anchor="middle">静态常驻基线：权重 (2Φ) + FP32 主权重 (4Φ) + AdamW 状态 (8Φ) ≈ 14Φ（梯度累积无法压缩）</text>
			<path class="ln-bd" d="M58 138 L340 42 L386 42 L610 116 L710 108 L758 138"/>
			<path class="ln-ok dash" d="M58 138 L340 104 L386 104 L610 120 L710 112 L758 138"/>
			<line class="ln-soft dash" x1="364" y1="24" x2="364" y2="210"/>
			<line class="ln-soft dash" x1="610" y1="24" x2="610" y2="210"/>
			<circle class="f-bd" cx="364" cy="42" r="4.5"/>
			<rect class="r-bd-soft" x="256" y="20" width="216" height="22" rx="4"/>
			<text class="t-xs t-b t-bd" x="364" y="35" text-anchor="middle">全局峰值：末层激活 + Logits 损失</text>
			<rect class="r-ok" x="150" y="92" width="176" height="22" rx="4"/>
			<text class="t-xs t-b t-ok" x="238" y="107" text-anchor="middle">虚线：梯度累积后激活降为 1/a</text>
			<text class="t-xs t-b t-ink" x="210" y="230" text-anchor="middle">1. Forward（逐层存激活）</text>
			<text class="t-xs t-b t-ink" x="488" y="230" text-anchor="middle">2. Backward（释激活 + 写梯度）</text>
			<text class="t-xs t-b t-ink" x="688" y="230" text-anchor="middle">3. Optimizer Step</text>
			<text class="t-xs t-m" x="22" y="118" text-anchor="middle" transform="rotate(-90 22 118)">显存占用</text>
		</svg>
	</div>
	<figcaption>定性示意：单步训练显存随时间演化的轮廓。静态状态决定下界，前向末尾的激活与大词表交叉熵 Logits 共同构成尖峰；梯度累积只削低激活山峰，不改变静态底座。</figcaption>
</figure>

时间轴还揭示了三类容易被静态公式漏算的瞬时峰值：

- **大词表输出层尖峰**：最终线性层输出形状为 $[B, T, \lvert\mathcal{V}\rvert]$。当词表高达 $150\,000$、$B \cdot T = 8\,192$ 时，单这一份 FP32 交叉熵 Logits 张量就高达近 $5\text{ GB}$，往往成为最后一根压垮显存的稻草。
- **首次迭代与缓存分配器预留**：PyTorch CUDA 缓存分配器区分 `allocated`（张量真实占用）与 `reserved`（向驱动申请保留的内存池总量）[7]；频繁变长序列会造成池内内存碎片，使 `reserved` 显著高于 `allocated`。
- **梯度累积（Gradient Accumulation）的准确边界**：将目标全局批次拆分为 $a$ 个微批次串行前向/反向并原地累加梯度，仅在第 $a$ 次调用优化器步。它把单步**激活峰值严格压低为原来的 $1/a$**，在数学上等价于大批量梯度（前提是无跨样本统计层如 BatchNorm），但**丝毫不能减少 $16\Phi$ 的静态参数、梯度与优化器状态**。

---

## Roofline 性能模型：算力受限还是带宽受限

确定程序放得进显存后，决定训练快慢的核心模型是 **Roofline 模型**[2]。它仅用两个硬件指标与一个算法指标刻画一切算子的性能天花板：

- **硬件峰值算力 $\pi$**（单位 $\text{FLOPs/s}$）与 **HBM 峰值带宽 $\beta$**（单位 $\text{Bytes/s}$），两者之比称为硬件**拐点算术强度（Ridge Point）**：

$$
I_{\text{ridge}} = \frac{\pi}{\beta} \quad (\text{FLOPs/Byte})
$$

- **算子算术强度（Arithmetic Intensity）$I$**：该算子每从 HBM 搬运 $1$ 字节数据所执行的浮点运算次数：

$$
I = \frac{\text{FLOPs}}{\text{Bytes}_{\text{HBM read}} + \text{Bytes}_{\text{HBM write}}}
$$

当 $I < I_{\text{ridge}}$ 时，算子落在斜线区，称为**显存带宽受限（Memory-bound）**，计算单元大量时间在空等数据送达；只有当 $I \ge I_{\text{ridge}}$ 时，算子才进入水平顶棚区，称为**算力受限（Compute-bound）**，能真正发挥张量核心（Tensor Core）算力。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 264" role="img" aria-labelledby="roof-t roof-d">
			<title id="roof-t">Roofline 模型：带宽受限区、拐点与算力受限区</title>
			<desc id="roof-d">横轴为算术强度 FLOPs/Byte，纵轴为实测算力性能 FLOPs/s。拐点左侧性能受显存带宽斜线限制，归一化、Softmax 与小批量 Decode 落在此处；拐点右侧触及硬件峰值算力顶棚，大批量矩阵乘与长序列 Prefill 落在此处；算子融合与分块将算子向右推过拐点。</desc>
			<defs>
				<marker id="rf-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="rf-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone-subtle" x="62" y="24" width="326" height="186" rx="0"/>
			<text class="t-kicker t-wn" x="78" y="46">MEMORY-BOUND · 显存带宽受限区</text>
			<text class="t-kicker t-model" x="406" y="46">COMPUTE-BOUND · 算力受限区</text>
			<line class="ln" x1="62" y1="210" x2="778" y2="210" marker-end="url(#rf-ah)"/>
			<line class="ln" x1="62" y1="210" x2="62" y2="20" marker-end="url(#rf-ah)"/>
			<line class="ln-soft dash" x1="388" y1="24" x2="388" y2="210"/>
			<path class="ln-model" d="M62 210L388 68L760 68"/>
			<circle class="f-model" cx="388" cy="68" r="4.5"/>
			<rect class="r-model" x="310" y="78" width="156" height="24" rx="4"/>
			<text class="t-xs t-b t-model" x="388" y="94" text-anchor="middle">拐点 I_ridge = π / β</text>
			<text class="t-xs t-wn" x="150" y="138" transform="rotate(-23.5 150 138)">斜率 = HBM 带宽 β</text>
			<text class="t-xs t-b t-model" x="640" y="58" text-anchor="middle">硬件峰值算力 π（Tensor Core）</text>
			<circle class="f-wn" cx="146" cy="180" r="5"/>
			<text class="t-xs t-ink" x="158" y="184">LayerNorm / Softmax / 激活</text>
			<circle class="f-wn" cx="246" cy="138" r="5"/>
			<text class="t-xs t-ink" x="258" y="142">小批量 Decode（GEMV）</text>
			<circle class="f-ok" cx="556" cy="94" r="5"/>
			<text class="t-xs t-b t-ok" x="568" y="98">大批量训练 GEMM / Prefill</text>
			<path class="ln-ok dash" d="M262 162 L494 128" marker-end="url(#rf-ah-ok)"/>
			<rect class="r-ok" x="316" y="140" width="136" height="20" rx="4"/>
			<text class="t-xs t-b t-ok" x="384" y="154" text-anchor="middle">分块与融合拉高 I</text>
			<circle class="f-ok" cx="504" cy="126" r="5"/>
			<text class="t-xs t-ink" x="516" y="130">FlashAttention（消除 HBM 往返）</text>
			<text class="t-xs t-m" x="420" y="242" text-anchor="middle">算术强度 I = FLOPs / HBM Bytes（对数坐标定性示意）</text>
			<text class="t-xs t-m" x="24" y="116" text-anchor="middle" transform="rotate(-90 24 116)">实测性能 (FLOPs/s)</text>
		</svg>
	</div>
	<figcaption>定性示意：Roofline 模型将算子划分为带宽受限与算力受限两类。提升带宽受限算子性能的唯一路径是减少 HBM 读写（算子融合、分块或低比特），盲目堆砌算力无法带来收益。</figcaption>
</figure>

### 矩阵乘与逐元素算子的算术强度定量推导

以矩阵乘法 $C = A B$ 为例，其中 $A \in \mathbb{R}^{M \times K}$、$B \in \mathbb{R}^{K \times N}$、单元素占 $b$ 字节。总浮点乘加次数为 $2MNK$，理想最少 HBM 搬运量为读写三个矩阵 $b(MK + KN + MN)$，因此其算术强度为：

$$
I_{\text{GEMM}} = \frac{2MNK}{b\,(MK + KN + MN)}
$$

从该式可立即看出两种极端形态的本质差异：
- **训练大批量投影（$M = B \cdot T$ 很大，且 $K, N \sim d_{\text{model}}$）**：当 $M = N = K = 4\,096$、BF16（$b = 2$）时，$I_{\text{GEMM}} = \frac{2 \times 4096}{3 \times 2} \approx 1\,365\text{ FLOPs/Byte}$，远超现代数据中心 GPU 约 $150 \sim 300\text{ FLOPs/Byte}$ 的拐点 $I_{\text{ridge}}$，稳居算力受限区。
- **单步向量乘（$M = 1$）与逐元素算子**：当 $M = 1$ 时，$MK + MN \ll KN$，分母由读取整张权重矩阵 $b KN$ 主导，算术强度坍缩为 $I_{\text{GEMV}} \approx \frac{2}{b} \le 1\text{ FLOP/Byte}$；而 RMSNorm、RoPE、Softmax 等逐元素操作每读一个数只做数次算术即写回 HBM，算术强度常在 $1 \sim 10$ 之间，**永远受限于 HBM 带宽**。

训练整网的总浮点计算量也可直接由该模型估算：单次前向传播每个参数参与约 $2$ 次浮点运算（乘与加），反向传播需同时求输入梯度与权重梯度，消耗约前向的 $2$ 倍算力，因此无重算时单步总计算量近似为：

$$
\text{FLOPs}_{\text{step}} \approx 6\,\Phi\,B\,T
$$

其中单次前向约 $2\Phi B T$、反向约 $4\Phi B T$。将实际每步吞吐换算出的有效算力除以硬件标称峰值 $\pi$，即得到衡量训练集群效率的黄金指标——**模型算力利用率（MFU，Model FLOPs Utilization）**。

---

## 单卡三大核心减压机制

理解显存四块账与 Roofline 约束后，现代单卡训练的三项标配技术各司其职，且代价边界高度清晰：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 218" role="img" aria-labelledby="red-t red-d">
			<title id="red-t">单卡三大减压机制的定向作用与代价对照</title>
			<desc id="red-d">三列卡片分别展示混合精度 BF16、激活重计算与 FlashAttention 各自缩减的目标显存项及对应的计算或硬件代价。</desc>
			<rect class="r-model" x="16" y="20" width="250" height="178" rx="10"/>
			<text class="t-kicker t-model" x="32" y="42">1. MIXED PRECISION · 混合精度</text>
			<text class="t-b t-s t-ink" x="32" y="64">BF16 计算 + FP32 主权重</text>
			<text class="t-xs t-ink" x="32" y="90">• 权重副本与激活显存直接减半</text>
			<text class="t-xs t-ink" x="32" y="110">• 激活 Tensor Core，算力翻数倍</text>
			<text class="t-xs t-m" x="32" y="130">• 8 位指数免去 Loss Scaling</text>
			<rect class="card-soft" x="30" y="148" width="222" height="36" rx="6"/>
			<text class="t-xs t-b t-model" x="42" y="170">代价：仍须保留 FP32 主权重与优化器</text>
			<rect class="r-exec" x="284" y="20" width="252" height="178" rx="10"/>
			<text class="t-kicker t-exec" x="300" y="42">2. CHECKPOINTING · 激活重算</text>
			<text class="t-b t-s t-ink" x="300" y="64">只存层边界，反向临时重算</text>
			<text class="t-xs t-ink" x="300" y="90">• 激活峰值常压低一个数量级</text>
			<text class="t-xs t-ink" x="300" y="110">• 选择性重算只弃高显存低算力项</text>
			<text class="t-xs t-m" x="300" y="130">• 换取更大微批或更长序列容纳力</text>
			<rect class="card-soft" x="298" y="148" width="224" height="36" rx="6"/>
			<text class="t-xs t-b t-exec" x="310" y="170">代价：多 1 次前向（6Φ→8Φ，约 +33%）</text>
			<rect class="r-ok" x="554" y="20" width="250" height="178" rx="10"/>
			<text class="t-kicker t-ok" x="570" y="42">3. FLASHATTENTION · IO 感知</text>
			<text class="t-b t-s t-ink" x="570" y="64">SRAM 分块 + Online Softmax</text>
			<text class="t-xs t-ink" x="570" y="90">• 彻底消除 [B, H, T, T] HBM 落盘</text>
			<text class="t-xs t-ink" x="570" y="110">• 注意力激活由 O(T²) 降至 O(T)</text>
			<text class="t-xs t-m" x="570" y="130">• 减少 HBM 往返，算得反而更快</text>
			<rect class="card-soft" x="568" y="148" width="222" height="36" rx="6"/>
			<text class="t-xs t-b t-ok" x="580" y="170">代价：依赖专用分块核与片上 SRAM</text>
		</svg>
	</div>
	<figcaption>示意：三项单卡减压机制的作用靶点互补。混合精度兼顾省显存与提速，激活重计算以约三分之一算力换显存，FlashAttention 借助片上高速存储同时消除二次显存墙与带宽瓶颈。</figcaption>
</figure>

### 1. 混合精度：为什么 BF16 取代了 FP16

FP32、FP16 与 BF16 的比特分配直接决定了三者的动态范围与精度边界：

| 浮点格式 | 符号位 | 指数位 | 尾数位 | 最大正数范围 | 训练稳定性特征 |
| --- | :---: | :---: | :---: | :---: | --- |
| FP32 | 1 | 8 | 23 | $\approx 3.4 \times 10^{38}$ | 精度与范围最稳，但显存占用翻倍且无法走低精度 Tensor Core |
| FP16 | 1 | 5 | 10 | $65\,504$ | 指数窄，梯度极易下溢归零或上溢 `NaN`，必须配合动态 Loss Scaling[1] |
| BF16 | 1 | 8 | 7 | $\approx 3.4 \times 10^{38}$ | **与 FP32 同等动态范围**，省去 Loss Scaling；仅需 FP32 主权重承接微小参数更新 |

### 2. 激活重计算（Activation Checkpointing）

若模型有 $L$ 层且全量保存中间激活，激活显存随 $L$ 线性累积。**激活重计算**[3]在前向阶段只保留每个 Transformer 块（或检查点区间）的入口张量，丢弃块内所有中间激活；反向传播到达该块时，临时重跑一次块内前向还原所需激活再求导。

- **计算代价定量**：原本每步总算力约 $6\Phi B T$（前向 $2\Phi B T$ + 反向 $4\Phi B T$）；全块重计算多付出一次前向 $2\Phi B T$，总算力升至 $8\Phi B T$（理论增幅 $33\%$）。
- **选择性激活重计算（Selective Checkpointing）**[4]：只丢弃「显存极大、算力极小」的注意力激活与逐元素操作结果，保留大矩阵乘线性层输出，常能以不到 $10\%$ 的额外算力换回超过 $70\%$ 的激活显存削减。

### 3. FlashAttention：片上分块消除 $O(T^2)$ 显存墙

标准注意力先将分数与概率矩阵 $P = \operatorname{softmax}(QK^\top / \sqrt{d_{\text{head}}}) \in \mathbb{R}^{B \times n_{\text{head}} \times T \times T}$ 完整写回慢速 HBM，再读出乘以 $V$。长序列下不仅触发 $O(T^2)$ 激活爆炸，更因多次 HBM 往返使整个注意力算子跌入严重的带宽受限区。

**FlashAttention**[5][6] 在数学上与标准注意力严格等价，依靠两项硬件感知机制彻底绕过中间矩阵落盘：
- **分块计算（Tiling）**：按块大小 $(B_r, B_c)$ 将 $Q, K, V$ 切片载入 GPU 极快但容量受限的片上共享内存（SRAM，Static Random-Access Memory），在片上完成局部点积与累加，仅把最终输出写回 HBM，将 HBM 访存复杂度从 $O(T^2)$ 压至 $O(T^2 d_{\text{head}}^2 / M_{\text{SRAM}})$。
- **在线 Softmax 与反向重算**：逐块扫描 $K, V$ 时动态维护每行的运行最大值 $m$ 与归一化分母 $\ell$，对已有输出累加器做精确指数重缩放；反向传播仅保存极小的每行统计量 $(m, \ell)$ 在片上重算局部权重，从而将注意力激活显存从 **$O(T^2)$ 降至 $O(T)$**。

---

## 工程边界与常见失效对照

单卡训练显存与核函数占空比高度依赖真实硬件分配器与 Tensor Core 调度（CPU 语义验证无法替代 GPU 实测证据）。当单卡出现 OOM 或 MFU 偏低时，按改动代价从低到高排查，并对照以下典型失效模式：

| 常见现象 | 核心根因 | 排查与工程对策 |
| --- | --- | --- |
| 显存吃紧且尚在使用纯 FP32 | 权重与激活均占 4 字节，且未触发 Tensor Core | 优先切至 BF16 混合精度（保留 FP32 主权重）；老架构无 BF16 时再启用 FP16 + 动态 Loss Scaling |
| 序列长度翻倍后显存暴涨远超 2 倍 | 走入标准注意力路径，显式保存了 $O(T^2)$ 中间权重矩阵 | 启用 PyTorch SDPA（FlashAttention-2 后端）消除二次激活落盘 |
| 开大梯度累积后依然 OOM | 梯度累积只压低激活峰值，静态状态 $16\Phi$ 仍超单卡容量 | 检查 $16\Phi$ 基线；静态超限时须改用参数高效微调（LoRA）或引入多卡状态分片（ZeRO / FSDP） |
| 批次缩至 1 后仍在末层爆显存 | 大词表交叉熵 `logits` $[B, T, \lvert\mathcal{V}\rvert]$ 在 FP32 下瞬时峰值过大 | 启用分块融合交叉熵（Chunked / Fused Cross-Entropy），避免整张大词表 Logits 实体化 |
| `allocated` 未满却报 CUDA OOM | 变长输入导致缓存分配器内存池碎片化，`reserved` 逼近物理上限 | 统一按桶对齐序列长度、开启 `expandable_segments` 分配策略并查看显存快照[7] |
| GPU 利用率标高但 MFU 极低 | 大量细碎逐元素小算子（带宽受限）或频繁 CPU-GPU 同步空洞 | 用 `torch.profiler` 拉取时间线，消除循环内 `.item()` 同步并启用 `torch.compile` 融合小算子 |

---

## 参考文献

- [1] [Micikevicius 等：Mixed Precision Training（ICLR 2018）](https://arxiv.org/abs/1710.03740)：系统提出 FP32 主权重、低精度前反向计算与 Loss Scaling 混合精度训练范式。
- [2] [Williams 等：Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures（UC Berkeley Technical Report, 2008）](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html)：提出以算术强度、带宽斜线与算力顶棚联合刻画计算瓶颈的 Roofline 模型。
- [3] [Chen 等：Training Deep Nets with Sublinear Memory Cost（2016）](https://arxiv.org/abs/1604.06174)：提出以重计算换取亚线性激活内存占用的 Activation Checkpointing 方法。
- [4] [Korthikanti 等：Reducing Activation Recomputation in Large Transformer Models（MLSys 2023）](https://arxiv.org/abs/2205.05198)：推导 Transformer 逐层激活显存精确公式并提出选择性激活重计算与序列并行。
- [5] [Dao 等：FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness（NeurIPS 2022）](https://arxiv.org/abs/2205.14135)：提出结合片上 SRAM 分块与 Online Softmax 的 IO 感知精确注意力算法。
- [6] [Dao：FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning（ICLR 2024）](https://arxiv.org/abs/2307.08691)：改进序列维度并行度与线程束划分，进一步逼近 GPU Tensor Core 算力上界。
- [7] [PyTorch 官方文档：CUDA Semantics & Memory Management](https://docs.pytorch.org/docs/stable/notes/cuda.html)：PyTorch 官方对 CUDA 缓存分配器、`allocated`/`reserved` 口径、内存碎片治理与显存快照的权威说明。
