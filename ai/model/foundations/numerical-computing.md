---
pageClass: cs-article
---

# 数值计算

数学上完全等价的两段表达式，在有限位宽的浮点硬件上经常算出截然不同的结果：舍入误差、指数上溢与下溢、并行归约顺序以及低精度量化都会改写实际数值。将**数学公式正确**、**有限精度稳定**与**工程结果可复现**三个层次拆开，才能在训练发散或算子对不齐时快速定位根因。

---

## 浮点布局与范围

IEEE 754 风格的二进制浮点数用符号位 $s \in \{0, 1\}$、偏移指数 $e$（位宽 $E$、偏置 $\text{bias} = 2^{E-1} - 1$）和尾数（位宽 $M$，隐藏前导位 $1$）编码规格化实数：

$$
x = (-1)^s \times 2^{e - \text{bias}} \times \left(1 + \sum_{k=1}^{M} b_k 2^{-k}\right)
$$

其中**指数位宽 $E$ 决定动态范围**（能表示多大与多小的数，防止上溢 `Inf` 与下溢 `0`），**尾数位宽 $M$ 决定局部相对精度**（相邻两数之间的最小相对间隔，即机器精度 $\epsilon_{\text{mach}} = 2^{-M}$）。深度学习常用的五种低精度与标准浮点格式在位宽分配上做出了完全不同的取舍 [1][2]：

| 格式 | 总位宽 | 符号 / 指数 / 尾数 | 指数偏置 | 最大有限值 | 最小正规格化数 | 机器精度 $\epsilon$ | 典型角色 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| FP32 | 32 bit | 1 / 8 / 23 | 127 | $3.40 \times 10^{38}$ | $1.18 \times 10^{-38}$ | $2^{-23} \approx 1.19 \times 10^{-7}$ | 主权重、累加器与参考基准 |
| TF32 | 19 bit（乘加） | 1 / 8 / 10 | 127 | $3.40 \times 10^{38}$ | $1.18 \times 10^{-38}$ | $2^{-10} \approx 9.77 \times 10^{-4}$ | Tensor Core 矩阵乘内部截断模式（非存储 dtype） |
| FP16 | 16 bit | 1 / 5 / 10 | 15 | $65\,504$ | $6.10 \times 10^{-5}$ | $2^{-10} \approx 9.77 \times 10^{-4}$ | 推理与混合精度训练（需配合梯度缩放） |
| BF16 [1] | 16 bit | 1 / 8 / 7 | 127 | $3.39 \times 10^{38}$ | $1.18 \times 10^{-38}$ | $2^{-7} \approx 7.81 \times 10^{-3}$ | 现代大模型训练与推理默认格式 |
| FP8 E4M3 [2] | 8 bit | 1 / 4 / 3 | 7 | $448$ | $2^{-6} \approx 0.0156$ | $2^{-3} = 0.125$ | 前向激活与权重（重局部精度，不保留 `Inf`） |
| FP8 E5M2 [2] | 8 bit | 1 / 5 / 2 | 15 | $57\,344$ | $6.10 \times 10^{-5}$ | $2^{-2} = 0.25$ | 反向梯度（复用 FP16 指数宽，重动态范围） |

两个极简数值足以说明指数与尾数的权衡：第一，数值 $65\,536 = 2^{16}$ 在 FP16 中直接**上溢为 `Inf`**（上限仅 $65\,504$），而在 BF16 中游刃有余；第二，计算 $1.0 + 2^{-8} = 1.00390625$ 时，FP16 拥有 10 位尾数能精确表示该增量，而 BF16 仅有 7 位尾数（$\epsilon = 2^{-7} = 0.0078125$），$2^{-8}$ 正好落在舍入边界会被向偶数舍入吞成 $1.0$——这也解释了为什么 BF16 训练中极小的参数更新仍必须累加在 FP32 主权重上。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 326" role="img" aria-labelledby="nc-t-bits nc-d-bits">
			<title id="nc-t-bits">FP32、FP16、BF16 与 FP8（E4M3 / E5M2）按位等比例位宽布局对照</title>
			<desc id="nc-d-bits">五条左对齐、按每比特等宽绘制的浮点位布局色带直观对比动态范围与精度取舍：黄色 1 比特为符号位，橙色为决定动态范围的指数位，蓝色为决定精度的尾数位。垂直虚线对齐第 8 指数位右界，一眼可见 BF16 完整保留与 FP32 等宽的 8 位指数（范围均达 3.4e38）而裁短尾数至 7 位；FP16 仅留 5 位指数（上限 65504）换取 10 位尾数；FP8 拆为 4 位指数 3 位尾数的 E4M3（前向精度优先）与 5 位指数 2 位尾数的 E5M2（梯度范围优先）。</desc>
			<text class="t-kicker" x="24" y="26">BIT-EXACT FLOATING POINT LAYOUT · 每格严格等宽（1 bit = 16 px），直观呈现动态范围 vs 局部精度</text>
			<rect class="r-user" x="152" y="38" width="16" height="14" rx="2"/><text class="t-xs t-user t-sb" x="174" y="49">符号位 S（正负）</text>
			<rect class="r-exec" x="292" y="38" width="16" height="14" rx="2"/><text class="t-xs t-exec t-sb" x="314" y="49">指数位 E（动态范围）</text>
			<rect class="r-ctx" x="458" y="38" width="16" height="14" rx="2"/><text class="t-xs t-ctx t-sb" x="480" y="49">尾数位 M（局部精度）</text>
			<line class="ln-exec dash" x1="296" y1="62" x2="296" y2="294"/>
			<text class="t-xs t-exec t-sb" x="296" y="310" text-anchor="middle">8 位指数对齐线（FP32 与 BF16 同动态范围）</text>
			<text class="t-s t-b t-ink" x="24" y="92">FP32 (32b)</text>
			<rect class="r-user" x="152" y="70" width="16" height="32" rx="3"/><text class="t-xs t-mono t-user" x="160" y="90" text-anchor="middle">1</text>
			<rect class="r-exec" x="168" y="70" width="128" height="32" rx="3"/><text class="t-xs t-mono t-b t-exec" x="232" y="90" text-anchor="middle">E = 8 bit</text>
			<rect class="r-ctx" x="296" y="70" width="368" height="32" rx="3"/><text class="t-xs t-mono t-b t-ctx" x="480" y="90" text-anchor="middle">M = 23 bit（ε ≈ 1.2e-7）</text>
			<text class="t-xs t-mono t-m" x="684" y="83">max ≈ 3.40 × 10³⁸</text>
			<text class="t-xs t-m" x="684" y="99">高精度参考与主权重累加</text>
			<text class="t-s t-b t-ink" x="24" y="138">BF16 (16b)</text>
			<rect class="r-user" x="152" y="116" width="16" height="32" rx="3"/><text class="t-xs t-mono t-user" x="160" y="136" text-anchor="middle">1</text>
			<rect class="r-exec" x="168" y="116" width="128" height="32" rx="3"/><text class="t-xs t-mono t-b t-exec" x="232" y="136" text-anchor="middle">E = 8 bit</text>
			<rect class="r-ctx" x="296" y="116" width="112" height="32" rx="3"/><text class="t-xs t-mono t-b t-ctx" x="352" y="136" text-anchor="middle">M = 7 bit</text>
			<text class="t-xs t-mono t-ok t-sb" x="684" y="129">max ≈ 3.39 × 10³⁸</text>
			<text class="t-xs t-m" x="684" y="145">与 FP32 同指数宽 · 极难溢出</text>
			<text class="t-s t-b t-ink" x="24" y="184">FP16 (16b)</text>
			<rect class="r-user" x="152" y="162" width="16" height="32" rx="3"/><text class="t-xs t-mono t-user" x="160" y="182" text-anchor="middle">1</text>
			<rect class="r-exec" x="168" y="162" width="80" height="32" rx="3"/><text class="t-xs t-mono t-b t-exec" x="208" y="182" text-anchor="middle">E = 5</text>
			<rect class="r-ctx" x="248" y="162" width="160" height="32" rx="3"/><text class="t-xs t-mono t-b t-ctx" x="328" y="182" text-anchor="middle">M = 10 bit</text>
			<text class="t-xs t-mono t-bd t-sb" x="684" y="175">max = 65 504</text>
			<text class="t-xs t-m" x="684" y="191">尾数更细 · 训练易下溢需缩放</text>
			<text class="t-s t-b t-ink" x="24" y="230">FP8 E4M3</text>
			<rect class="r-user" x="152" y="208" width="16" height="32" rx="3"/><text class="t-xs t-mono t-user" x="160" y="228" text-anchor="middle">1</text>
			<rect class="r-exec" x="168" y="208" width="64" height="32" rx="3"/><text class="t-xs t-mono t-b t-exec" x="200" y="228" text-anchor="middle">E=4</text>
			<rect class="r-ctx" x="232" y="208" width="48" height="32" rx="3"/><text class="t-xs t-mono t-b t-ctx" x="256" y="228" text-anchor="middle">M=3</text>
			<text class="t-xs t-mono t-m" x="684" y="221">max = 448（无 Inf）</text>
			<text class="t-xs t-m" x="684" y="237">前向权重与激活（需配 scale）</text>
			<text class="t-s t-b t-ink" x="24" y="276">FP8 E5M2</text>
			<rect class="r-user" x="152" y="254" width="16" height="32" rx="3"/><text class="t-xs t-mono t-user" x="160" y="274" text-anchor="middle">1</text>
			<rect class="r-exec" x="168" y="254" width="80" height="32" rx="3"/><text class="t-xs t-mono t-b t-exec" x="208" y="274" text-anchor="middle">E = 5</text>
			<rect class="r-ctx" x="248" y="254" width="32" height="32" rx="3"/><text class="t-xs t-mono t-b t-ctx" x="264" y="274" text-anchor="middle">2</text>
			<text class="t-xs t-mono t-m" x="684" y="267">max = 57 344</text>
			<text class="t-xs t-m" x="684" y="283">反向梯度（复用 FP16 范围）</text>
		</svg>
	</div>
	<figcaption>示意：五种浮点格式按真实位宽等比例排列——BF16 截断 FP32 尾数而保住 8 位指数，FP8 则拆分为偏精度的 E4M3 与偏范围的 E5M2 协同配合。</figcaption>
</figure>

---

## Safe Softmax 与 LogSumExp

指数函数 $\exp(z)$ 极易突破浮点上限：FP16 在 $z > 11.09$ 时即上溢，FP32 在 $z > 88.72$ 时也会变成 `Inf`。直接按定义计算 $\operatorname{softmax}(z)$ 时，一旦单个分数偏大，就会算出 `Inf / Inf = NaN`。

**Safe Softmax** 利用平移不变性，先沿归约轴减去最大值 $m = \max_j z_j$，再求指数：

$$
\operatorname{softmax}(z_i) = \frac{\exp(z_i - m)}{\sum_{j=1}^{C} \exp(z_j - m)}, \qquad m = \max_j z_j
$$

分子分母同乘常数 $e^{-m}$ 严格相消，所有指数输入被压入 $(-\infty, 0]$，保证 $\exp(z_j - m) \in (0, 1]$ 且至少有一项等于 $1$，彻底杜绝上溢和分母为零。代入具体数值 $z = (1000, 1001)$：直接求 $\exp(1000)$ 在 FP32 中直接溢出为 `Inf`；减去 $m = 1001$ 后化为 $(-1, 0)$，计算 $e^{-1} \approx 0.3679$ 与 $e^0 = 1$，精确得到概率 $(0.2689, 0.7311)$。

计算交叉熵损失 $-\log p_y$ 时，切忌先算 $\operatorname{softmax}$ 再取对数：若某正确类别的预测概率下溢至 $0$，$\log(0)$ 会直接产生 $-\infty$。工程上统一融合为 **LogSumExp** 形式：

$$
-\log p_y = -z_y + \operatorname{logsumexp}(z), \qquad \operatorname{logsumexp}(z) = m + \log \sum_{j=1}^{C} \exp(z_j - m)
$$

该式在保持数学恒等的同时，消除了中间概率的下溢风险。需要注意：如果输入本身已含 `NaN`，或者注意力掩码把整行都设为 $-\infty$，稳定公式无法修复非法输入，须在算子边界明确定义输出行为。

在长序列注意力中，经典 Safe Softmax 需要两次扫描整行分数（第一次找全局 $m$，第二次累加分母），被迫把完整的 $N \times N$ 矩阵写回显存。**在线 Softmax（Online Softmax）** [3] 通过递推维护局部最大值 $m_i$ 与局部归一化因子 $d_i$：

$$
m_i = \max(m_{i-1}, z_i), \qquad d_i = d_{i-1} \cdot \exp(m_{i-1} - m_i) + \exp(z_i - m_i)
$$

每当遇到更大的新峰值 $m_i > m_{i-1}$，只需乘以重缩放因子 $\exp(m_{i-1} - m_i)$ 即可即时修正历史累计和。这正是 FlashAttention [4] 能在片上 SRAM 内分块完成精确注意力计算而不物化完整分数矩阵的数值基石。

---

## 混合精度与缩放

混合精度训练（Mixed Precision Training）[5] 的核心不是把全部张量粗暴降成同一低精度，而是按数值敏感度**分职责分配精度**：

- **权重与激活计算**：使用 FP16、BF16 或 FP8 执行核心矩阵乘法（GEMM），成倍提升 Tensor Core 吞吐并减半激活带宽；
- **矩阵乘内部累加与归约**：点积累加、LayerNorm 均值方差统计与 Softmax 归一化使用 FP32，防止长维度累加引入系统性舍入漂移；
- **主权重与优化器状态**：保留一份 FP32 主权重（Master Weights）及 FP32 优化器矩估计，防止「大权重加小更新」在低精度下被直接舍入吞掉。

当使用 **FP16** 训练时，由于最小正规格化数仅为 $6.10 \times 10^{-5}$（次规格化下限约 $5.96 \times 10^{-8}$），大量有效反向梯度会直接下溢为零，导致网络停滞。**动态损失缩放（Dynamic Loss Scaling）** [5] 通过三步解决这一问题：前向算出标量损失后先乘以大缩放因子 $S$（例如 $S = 2^{16}$），使反向传播得到的所有梯度同步放大 $S$ 倍并移入 FP16 可表示区间；反向完成后在 FP32 中除以 $S$ 还原真实梯度；更新前经过非有限值检测门禁——若无 `Inf` 或 `NaN`，则正常更新主权重并在连续稳定若干步后倍增 $S$；一旦检测到上溢，立即跳过本步参数更新并将 $S$ 减半。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 302" role="img" aria-labelledby="nc-t-amp nc-d-amp">
			<title id="nc-t-amp">FP16 混合精度训练与动态梯度缩放回路</title>
			<desc id="nc-d-amp">展示混合精度训练单步循环：FP32 主权重先转为 FP16 参与前向计算得到损失，经乘以缩放系数 S 将微小梯度整体推入 FP16 可表示区间后执行 FP16 反向传播，得到放大梯度 S·g；随后转回 FP32 并除以 S 还原，进入 Inf/NaN 检验闸门：若全部有限则绿色路径更新 FP32 主权重并在连续无溢时增大 S；若检出溢出则红色路径直接跳过本步更新并把 S 减半后重试下一批。</desc>
			<defs>
				<marker id="nc-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="nc-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="nc-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="nc-ah-ex" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="28">DYNAMIC LOSS SCALING · 将极小 FP16 梯度推入可表示区间，并在更新前拦截上溢</text>
			<path class="ln" d="M148 118 H188" marker-end="url(#nc-ah-m)"/>
			<path class="ln-exec" d="M324 118 H364" marker-end="url(#nc-ah-ex)"/>
			<path class="ln-exec" d="M484 118 H524" marker-end="url(#nc-ah-ex)"/>
			<path class="ln" d="M644 118 H684" marker-end="url(#nc-ah-m)"/>
			<path class="ln-ok" d="M776 92 V56 H86 V84" marker-end="url(#nc-ah-ok)"/>
			<path class="ln-bd" d="M776 164 V244 H424 V166" marker-end="url(#nc-ah-bd)"/>
			<rect class="r-ctx" x="24" y="88" width="124" height="68" rx="8"/>
			<text class="t-s t-b t-ctx" x="86" y="114" text-anchor="middle">FP32 主权重</text>
			<text class="t-xs t-m" x="86" y="134" text-anchor="middle">与优化器状态</text>
			<rect class="r-model" x="192" y="88" width="132" height="68" rx="8"/>
			<text class="t-s t-b t-model" x="258" y="114" text-anchor="middle">FP16 前向</text>
			<text class="t-xs t-m" x="258" y="134" text-anchor="middle">转低精度算损失 L</text>
			<rect class="r-exec" x="368" y="88" width="116" height="68" rx="8"/>
			<text class="t-s t-b t-exec" x="426" y="112" text-anchor="middle">乘缩放 × S</text>
			<text class="t-xs t-mono t-exec" x="426" y="132" text-anchor="middle">L_s = S · L</text>
			<text class="t-xs t-m" x="426" y="148" text-anchor="middle">拉升小梯度防归零</text>
			<rect class="r-model" x="528" y="88" width="116" height="68" rx="8"/>
			<text class="t-s t-b t-model" x="586" y="112" text-anchor="middle">FP16 反向</text>
			<text class="t-xs t-mono t-m" x="586" y="132" text-anchor="middle">输出 S · g</text>
			<text class="t-xs t-m" x="586" y="148" text-anchor="middle">随后 FP32 除 S</text>
			<rect class="r-obs" x="688" y="84" width="188" height="76" rx="10"/>
			<text class="t-s t-b t-obs" x="782" y="112" text-anchor="middle">Inf / NaN 检验闸门</text>
			<text class="t-xs t-m" x="782" y="132" text-anchor="middle">扫描还原后的 FP32 梯度</text>
			<text class="t-xs t-ok" x="782" y="150" text-anchor="middle">正常放行 · 溢出即截停</text>
			<rect class="r-ok" x="318" y="40" width="276" height="30" rx="6"/>
			<text class="t-xs t-b t-ok" x="456" y="59" text-anchor="middle">全部有限 ✓ → 更新 FP32 权重（稳定后 S×2）</text>
			<rect class="r-bd-soft" x="478" y="226" width="268" height="36" rx="6"/>
			<text class="t-xs t-b t-bd" x="612" y="248" text-anchor="middle">检出 Inf/NaN ✕ → 跳过更新，令 S ← S / 2</text>
		</svg>
	</div>
	<figcaption>示意：FP16 混合精度靠动态损失缩放避免微小梯度下溢，并在参数更新前设门禁拦截上溢；BF16 凭借与 FP32 相同的指数范围，通常省去该缩放回路。</figcaption>
</figure>

采用 BF16 训练时，其指数位宽与 FP32 一致，常规梯度不会因动态范围不足而下溢，一般无需动态损失缩放（仍需监控极端发散产生的 `NaN`）。而在 FP8 训练中，由于 4 位或 5 位指数的动态窗口极窄，通常要对每个张量或每个微块（Block）实时维护独立的缩放系数（Per-Tensor / Block-Wise Scaling），把数值分布严密映射在 FP8 有效区间内 [2]。

---

## 量化误差与粒度

整数量化把连续浮点分布映射到离散整数格点。最常见的对称线性量化定义为：

$$
q = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{x}{s}\right),\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = s \cdot q
$$

其中 $s > 0$ 为缩放因子（Scale），对于有符号 INT8 常取 $q_{\min} = -127$、$q_{\max} = 127$。量化误差直接受限于动态范围内的**离群值（Outlier）**。

举一个直观例子：某通道中 $99\%$ 的激活值落在 $[-1, 1]$，但存在一个离群值 $x_{\max} = 127$。若按整个张量共用一个缩放因子 $s = 127 / 127 = 1.0$，那么 $[-1, 1]$ 区间内所有精细数值都会被粗暴舍入到 $\{-1, 0, 1\}$ 三个整数，信息几乎毁灭；若改用**按通道（Per-Channel）**或**按分组（Group-Wise，例如每 128 个元素共享一组 scale）**量化，常规通道取 $s \approx 1 / 127 \approx 0.0079$，离群通道单独承担大缩放系数，有效量化精度立即恢复两个数量级，代价只是增加少量缩放元数据存储与解量化核函数开销。

评估量化方案不能只看语言模型的困惑度（PPL），还应同步覆盖长上下文召回、结构化格式输出与极端边界输入，并核验运行时核函数是否真正走到了目标低精度计算路径而非回退到反量化 FP16 计算。

---

## 非结合性与复现

有限精度浮点加法**不满足结合律**：

$$
(a + b) + c \ne a + (b + c)
$$

在 FP32 中验证一个极简反例：取 $a = 10^8$、$b = 1.0$、$c = -10^8$。由于 FP32 仅有 23 位尾数（约 7 位有效十进制数字），先算 $a + b = 10^8 + 1.0$ 时，$1.0$ 低于 $10^8$ 的最低有效位间距（$8.0$）而被直接舍去，结果仍是 $10^8$，再加 $c$ 得 $0.0$；若先算 $b + c$ 或 $a + c = 0.0$ 再加 $b$，则精确得到 $1.0$。

并行归约、不同批大小、不同 GPU 卡数或不同版本的底层矩阵乘核函数都会改变元素累加次序，因此分布式训练的数值差异是物理常态。工程上应按三个层级界定可复现性 [6]：

- **按位可复现（Bitwise Reproducibility）**：每次运行每个比特完全一致，通常要求锁死硬件型号、驱动、线程数、确定性算子与所有随机种子，常伴随明显吞吐折损；
- **数值容差可复现（Numerical Reproducibility）**：两次实现或不同精度路径的输出满足混合容差判据：

$$
|a - b| \le \text{atol} + \text{rtol} \cdot |b|
$$

其中接近零的区域由绝对容差 $\text{atol}$ 兜底，大数值区域由相对容差 $\text{rtol}$ 控制比例误差；

- **统计可复现（Statistical Reproducibility）**：多组随机种子下的训练收敛曲线与评测指标落在稳定置信区间内，这是大规模分布式训练最现实的验收标准。

开发自定义低精度算子或排查数值漂移时，最稳妥的做法是先在 CPU 上用 FP64 或 FP32 写出无优化参考实现，再对目标 GPU 低精度核函数逐层执行混合容差比对。仅凭「生成文本表面一致」无法提前暴露隐蔽的精度退化，过宽的容差同样会掩盖索引错位或掩码漏写。

---

## 参考文献

- [1] [Kalamkar et al. (2019) A Study of BFLOAT16 for Deep Learning Training](https://arxiv.org/abs/1905.12322)：分析 BF16 与 FP32 共享 8 位指数的动态范围优势及在深度学习训练中的收敛特性。
- [2] [Micikevicius et al. (2022) FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)：定义 FP8 的 E4M3 与 E5M2 双格式分工及缩放管理机制。
- [3] [Milakov & Gimelshtein (2018) Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)：推导单遍扫描递推更新局部最大值与分母的在线 Softmax 算法。
- [4] [Dao et al. (2022) FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)：基于在线 Softmax 分块重缩放实现片上精确注意力计算。
- [5] [Micikevicius et al. (2018) Mixed Precision Training](https://arxiv.org/abs/1710.03740)：提出 FP32 主权重、低精度前反向计算与损失缩放相结合的混合精度训练方法。
- [6] [PyTorch Documentation: Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)：说明并行浮点非结合性、确定性算子开关与跨平台可复现边界。
