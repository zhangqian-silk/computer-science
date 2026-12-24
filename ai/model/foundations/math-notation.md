---
pageClass: cs-article
---

# 数学与符号约定

数学公式的核心价值在于从符号还原出精确的张量计算、维度匹配与归约方向，而不止于标记论文中的变量名。阅读任意机器学习或深度学习推导时，先确认输出类型，再核对输入形状与归约轴，能提前拦截绝大多数转置错误与口径混淆。

---

## 排版与对象分级

行内公式使用 `$...$`，例如隐状态向量 $h_t \in \mathbb{R}^{d_h}$；承载核心定义或计算流程的公式使用独立公式块 `$$...$$`：

$$
h_t = \tanh(W_x x_t + W_h h_{t-1} + b)
$$

公式排版遵循五项基本规则：

- 多字符算子与函数使用正体，例如 $\operatorname{softmax}$、$\operatorname{PPL}$、$\exp$；
- 自然语言标签、物理单位与特殊词元使用正体文本，例如 $128\text{ KiB}$、$\text{<EOS>}$；
- 向量与矩阵转置统一写作 $x^\top$、$K^\top$，避免与序列长度 $T$ 混淆；
- 大数值千位之间使用细空格，例如 $100\,000$；
- 关键公式给出输入输出形状、归约轴及最小数值核对。

不同数学对象通过字形和大小写区分，向量不额外加粗，避免长推导中同时混排 $\boldsymbol{x}$ 与 $x$：

| 对象 | 记法规则 | 示例 |
| --- | --- | --- |
| 标量 | 小写拉丁字母或希腊字母 | $t, n, d, \eta, \tau$ |
| 向量 | 小写字母，由上下文或形状声明确定 | $x_t, h_t, q_i \in \mathbb{R}^d$ |
| 矩阵与批量张量 | 大写拉丁字母 | $X, W, Q, K, V$ |
| 集合 | 花体大写字母 | 词表 $\mathcal{V}$、数据集 $\mathcal{D}$ |
| 函数与算子 | 带参数的符号或正体名称 | $f_\theta(x)$、$\operatorname{softmax}(z)$ |

集合与矩阵避免共用同一字母。词表固定写作花体 $\mathcal{V}$，其规模写作 $|\mathcal{V}|$；大写 $V$ 在注意力推导中专指 Value 矩阵。

---

## 索引与张量维度

张量首次出现时直接声明完整形状。以三维隐藏状态为例：

$$
X \in \mathbb{R}^{B \times T \times d_{\text{model}}}
$$

该记法表示一个批次包含 $B$ 条序列，每条序列有 $T$ 个位置，每个位置由 $d_{\text{model}}$ 维实数向量表示。若取 $B=2$、$T=128$、$d_{\text{model}}=768$，则该张量共包含 $2 \times 128 \times 768 = 196\,608$ 个标量元素。

| 符号 | 约定含义 |
| --- | --- |
| $i, j$ | 通用位置、样本或候选索引，取值范围随公式声明 |
| $t$ | 时间步或自回归词元（Token）位置 |
| $\ell$ | 网络层索引；表示局部损失时写作带参数的 $\ell(\cdot)$ |
| $B$ | 批大小（Batch Size） |
| $\mathcal{B}$ | 单个小批量样本集合，满足 $|\mathcal{B}| = B$ |
| $T$ | 时间序列或语言序列长度 |
| $n$ | 一般元素数量或非时间序列长度 |
| $n_q, n_k$ | 注意力机制中 Query 与 Key 的位置数量 |
| $n_{\text{head}}$ | Query 注意力头数 |
| $n_{\text{kv}}$ | Key 与 Value 注意力头数（用于区分分组查询注意力）[1] |
| $d$ | 局部推导中的通用特征维度 |
| $d_{\text{model}}$ | 模型主干隐藏宽度 |
| $d_{\text{head}}$ | 单个注意力头的通道维度 |
| $d_{\text{ff}}$ | 前馈网络中间层宽度 |
| $d_x, d_h$ | 循环网络的输入维度与隐藏状态维度 |

$T$ 与 $n$ 均可表示序列长度，但同一推导只选定一种主记法：涉及时间递推或自回归概率时优先用 $T$，讨论通用矩阵乘法或集合元素数时可用 $n$。注意力头数统一写为 $n_{\text{head}}$ 而非 $H$，防止与隐藏状态矩阵 $H$ 重名。

---

## 序列、概率与损失

离散语言序列与模型中间状态按以下记法区分：

| 符号 | 含义 |
| --- | --- |
| $w_t$ | 第 $t$ 个离散语言词元 |
| $x_t$ | 第 $t$ 个输入特征向量 |
| $y_t, \hat{y}_t$ | 第 $t$ 个监督目标与模型预测 |
| $h_t$ | 第 $t$ 个位置的隐藏状态向量 |
| $H = [h_1^\top; \ldots; h_n^\top]$ | 按行堆叠的逐位置隐藏状态矩阵，形状为 $n \times d$ |
| $c_t$ | 局部上下文向量或循环单元细胞状态（使用前须声明） |

单个向量默认按列向量参与矩阵乘法。矩阵按行存放逐位置特征时，行堆叠写作 $[h_1^\top; \ldots; h_n^\top]$；从嵌入表 $E \in \mathbb{R}^{|\mathcal{V}| \times d}$ 查出的第 $i$ 行 $E[i]$ 若代入列向量公式，需取转置。特殊控制词元在正文中写作 `<BOS>`、`<EOS>`、`<PAD>`、`<UNK>`，进入公式时写为 $\text{<BOS>}$ 等正体形式。

概率分布、未归一化打分（Logits）与优化目标严格分层。事件与条件概率使用大写 $P$，例如自回归语言建模的条件分布：

$$
P(w_t \mid w_{<t})
$$

归一化后的离散概率向量使用小写 $p$，未归一化实数分数使用 $z$：

$$
p_i = \frac{\exp(z_i)}{\sum_{j=1}^{|\mathcal{V}|} \exp(z_j)}
$$

其中 $z_i \in \mathbb{R}$ 是第 $i$ 个候选词元的分数，$p_i \in (0, 1)$ 是对应概率且满足 $\sum_i p_i = 1$。例如取三分类分数 $z = (2, 1, 0)$，计算 $\exp(z) \approx (7.389, 2.718, 1.000)$，求和得 $11.107$，归一化后 $p \approx (0.665, 0.245, 0.090)$。

| 符号 | 含义 |
| --- | --- |
| $z$ | Logits，未经归一化的实数分数 |
| $p_i$ | 第 $i$ 个候选类别或词元的概率 |
| $P(A \mid B)$ | 给定条件 $B$ 时事件 $A$ 的条件概率 |
| $\ell(\cdot)$ | 单样本或单位置的局部损失 |
| $\mathcal{L}$ | 整个序列、批次或数据集上的聚合目标 |
| $\theta$ | 模型中全部可训练参数的集合 |
| $\eta$ | 学习率（Learning Rate） |
| $\tau$ | Softmax 或对比学习中的温度系数（Temperature） |

无额外说明时，$\log$ 默认表示自然对数 $\ln$；以 2 为底时显式写作 $\log_2$。聚合损失必须写明是求和还是求平均：

$$
\mathcal{L}_{\text{sum}} = \sum_{t=1}^{T} \ell_t, \qquad \mathcal{L}_{\text{mean}} = \frac{1}{T} \sum_{t=1}^{T} \ell_t
$$

假设一条长度为 $T = 4$ 的序列在各位置的局部交叉熵损失为 $(1.2, 0.8, 1.6, 0.4)$，则 $\mathcal{L}_{\text{sum}} = 4.0$ 而 $\mathcal{L}_{\text{mean}} = 1.0$。跨批次或跨序列长度对比负对数似然（NLL，Negative Log-Likelihood）、困惑度（PPL，Perplexity）与训练损失时，必须同步注明归一化单位。

---

## 线性算子与注意力

常用向量与矩阵运算统一记法如下：

| 记法 | 含义 |
| --- | --- |
| $u^\top v$ | 向量内积 |
| $AB$ | 矩阵乘法（要求相邻内维相等） |
| $a \odot b$ | 逐元素乘积（Hadamard 积） |
| $[a; b]$ | 沿特征维拼接 |
| $\|x\|_2$ | 欧几里得 $L_2$ 范数 |
| $\mathbb{1}[A]$ | 指示函数：条件 $A$ 成立取 $1$，否则取 $0$ |
| $\max(a, 0)$ | 标量取最大值；向量输入时逐元素作用 |
| $\arg\max_i z_i$ | 使 $z_i$ 达到最大值的索引 $i$ |

线性投影的合法性直接由相邻维度决定。设输入 $X \in \mathbb{R}^{n \times d_{\text{model}}}$，投影矩阵 $W^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$，则：

$$
Q = X W^Q \in \mathbb{R}^{n \times d_k}
$$

缩放点积注意力（Scaled Dot-Product Attention）[2] 是现代序列模型中最核心的组合算子，涉及矩阵 $Q \in \mathbb{R}^{n_q \times d_k}$、$K \in \mathbb{R}^{n_k \times d_k}$、$V \in \mathbb{R}^{n_k \times d_v}$ 以及可见性掩码（Mask）$M \in \{0, -\infty\}^{n_q \times n_k}$：

$$
S = \frac{Q K^\top}{\sqrt{d_k}} + M, \qquad A = \operatorname{softmax}(S), \qquad H = A V
$$

其中 $S \in \mathbb{R}^{n_q \times n_k}$ 为缩放后的注意力打分矩阵，$A \in \mathbb{R}^{n_q \times n_k}$ 为归一化权重矩阵，$\alpha_{ij} = A_{ij}$ 表示第 $i$ 个 Query 对第 $j$ 个 Key 的分配权重，$H \in \mathbb{R}^{n_q \times d_v}$ 为加权聚合输出。无额外声明时，$\operatorname{softmax}$ 固定沿每个 Query 对应的 Key 轴（即 $S$ 的每一行）执行归约，使 $\sum_{j=1}^{n_k} \alpha_{ij} = 1$。掩码元素 $M_{ij} = -\infty$ 会使 $\exp(S_{ij}) = 0$，从而屏蔽该位置；若整行全为 $-\infty$，标准 Softmax 未定义，需由实现层显式处理。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 296" role="img" aria-labelledby="mn-t-attn mn-d-attn">
			<title id="mn-t-attn">缩放点积注意力的张量维度对齐与行归约示意</title>
			<desc id="mn-d-attn">以几何比例矩阵块展示缩放点积注意力的完整形状变换：左侧 Q 矩阵 [n_q, d_k] 与 K 转置矩阵 [d_k, n_k] 消去共享内维 d_k 并除以根号 d_k、叠加因果掩码得到打分矩阵 S [n_q, n_k]；中间突出 S 的单行沿 n_k 轴执行行归一化（含右侧被屏蔽的负无穷位置），使该行权重之和为 1 得到矩阵 A；右侧 A 与 V 矩阵 [n_k, d_v] 消去共享内维 n_k，输出与 Q 行数一致、与 V 列数一致的矩阵 H [n_q, d_v]。</desc>
			<defs>
				<marker id="mn-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mn-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mn-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="28">01 · 内维 d_k 消去（打分）</text>
			<text class="t-kicker t-model" x="348" y="28">02 · 沿 Key 轴行归一化</text>
			<text class="t-kicker t-ok" x="620" y="28">03 · 内维 n_k 消去（聚合）</text>
			<line class="ln-soft dash" x1="318" y1="38" x2="318" y2="274"/>
			<line class="ln-soft dash" x1="596" y1="38" x2="596" y2="274"/>
			<rect class="r-user" x="28" y="100" width="84" height="108" rx="6"/>
			<text class="t-b t-lg t-user" x="70" y="148" text-anchor="middle">Q</text>
			<text class="t-xs t-mono t-m" x="70" y="168" text-anchor="middle">n_q × d_k</text>
			<text class="t-xs t-m" x="16" y="158" text-anchor="middle">n_q</text>
			<text class="t-xs t-b t-exec" x="70" y="92" text-anchor="middle">d_k</text>
			<text class="t-lg t-m" x="128" y="158" text-anchor="middle">×</text>
			<rect class="r-ctx" x="144" y="64" width="124" height="72" rx="6"/>
			<text class="t-b t-lg t-ctx" x="206" y="96" text-anchor="middle">Kᵀ</text>
			<text class="t-xs t-mono t-m" x="206" y="116" text-anchor="middle">d_k × n_k</text>
			<text class="t-xs t-b t-exec" x="134" y="104" text-anchor="end">d_k</text>
			<text class="t-xs t-m" x="206" y="56" text-anchor="middle">n_k</text>
			<path class="ln-exec dash" d="M70 76 C70 54 124 54 124 88"/>
			<text class="t-xs t-exec" x="98" y="48" text-anchor="middle">内维对齐</text>
			<path class="ln" d="M276 154 H336" marker-end="url(#mn-ah-m)"/>
			<text class="t-xs t-m" x="306" y="142" text-anchor="middle">/√d_k + M</text>
			<rect class="zone" x="348" y="88" width="176" height="128" rx="8"/>
			<text class="t-xs t-mono t-m" x="436" y="78" text-anchor="middle">S / A [n_q × n_k]</text>
			<rect class="tok-ok" x="360" y="100" width="34" height="24" rx="3"/>
			<rect class="tok-bd" x="400" y="100" width="34" height="24" rx="3"/>
			<text class="t-xs t-bd" x="417" y="116" text-anchor="middle">-∞</text>
			<rect class="tok-bd" x="440" y="100" width="34" height="24" rx="3"/>
			<text class="t-xs t-bd" x="457" y="116" text-anchor="middle">-∞</text>
			<rect class="tok-bd" x="480" y="100" width="34" height="24" rx="3"/>
			<text class="t-xs t-bd" x="497" y="116" text-anchor="middle">-∞</text>
			<rect class="r-model" x="356" y="129" width="162" height="32" rx="4"/>
			<rect class="tok-model" x="360" y="133" width="34" height="24" rx="3"/>
			<text class="t-xs t-model" x="377" y="149" text-anchor="middle">α₁</text>
			<rect class="tok-model" x="400" y="133" width="34" height="24" rx="3"/>
			<text class="t-xs t-model" x="417" y="149" text-anchor="middle">α₂</text>
			<rect class="tok-bd" x="440" y="133" width="34" height="24" rx="3"/>
			<text class="t-xs t-bd" x="457" y="149" text-anchor="middle">0</text>
			<rect class="tok-bd" x="480" y="133" width="34" height="24" rx="3"/>
			<text class="t-xs t-bd" x="497" y="149" text-anchor="middle">0</text>
			<rect class="tok-ok" x="360" y="166" width="34" height="24" rx="3"/>
			<rect class="tok-ok" x="400" y="166" width="34" height="24" rx="3"/>
			<rect class="tok-ok" x="440" y="166" width="34" height="24" rx="3"/>
			<rect class="tok-bd" x="480" y="166" width="34" height="24" rx="3"/>
			<text class="t-xs t-bd" x="497" y="182" text-anchor="middle">-∞</text>
			<path class="ln-model" d="M360 228 H512" marker-end="url(#mn-ah-mod)"/>
			<text class="t-xs t-model t-sb" x="436" y="248" text-anchor="middle">softmax 沿行归约：∑_j α_ij = 1</text>
			<text class="t-xs t-m" x="436" y="264" text-anchor="middle">每个 Query 独立分配对 Key 的权重</text>
			<path class="ln-model" d="M528 152 H608" marker-end="url(#mn-ah-mod)"/>
			<text class="t-xs t-m" x="568" y="142" text-anchor="middle">× V</text>
			<rect class="r-obs" x="620" y="64" width="96" height="120" rx="6"/>
			<text class="t-b t-lg t-obs" x="668" y="120" text-anchor="middle">V</text>
			<text class="t-xs t-mono t-m" x="668" y="140" text-anchor="middle">n_k × d_v</text>
			<text class="t-xs t-m" x="668" y="56" text-anchor="middle">d_v</text>
			<path class="ln-ok" d="M722 152 H772" marker-end="url(#mn-ah-ok)"/>
			<text class="t-xs t-ok" x="747" y="142" text-anchor="middle">=</text>
			<rect class="r-ok" x="778" y="100" width="96" height="108" rx="6"/>
			<text class="t-b t-lg t-ok" x="826" y="148" text-anchor="middle">H</text>
			<text class="t-xs t-mono t-m" x="826" y="168" text-anchor="middle">n_q × d_v</text>
			<text class="t-xs t-ok" x="826" y="232" text-anchor="middle">输出保留 n_q 行</text>
			<text class="t-xs t-m" x="826" y="248" text-anchor="middle">每行维度为 d_v</text>
		</svg>
	</div>
	<figcaption>示意：矩阵乘法消去共享内维（先消 d_k，再消 n_k），而 Softmax 沿 Key 轴逐行归一化，决定输出矩阵的行语义与加权方向。</figcaption>
</figure>

---

## 梯度与局部符号

标量损失 $\mathcal{L}$ 对参数矩阵 $W$ 的梯度写作与 $W$ 同形状的偏导记法：

$$
\frac{\partial \mathcal{L}}{\partial W} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}
$$

当链式法则涉及多个连续中间变量时，可用上横线表示反向传播到该变量的伴随梯度（Adjoint）：

$$
\bar{h}_t \equiv \frac{\partial \mathcal{L}}{\partial h_t}
$$

上横线在此处表示梯度简写而非均值；采用该记法时，须在推导起点明确写出等价定义。

部分希腊字母与短拉丁字母常在不同专题承担不同角色，使用时在首次出现处声明作用域，且同一推导内不复写换义：

| 符号 | 常见局部含义 |
| --- | --- |
| $\alpha$ | 注意力权重、低秩适配缩放系数或插值比例 |
| $\lambda$ | 权重衰减系数、正则项权重或回退插值权重 |
| $\gamma$ | 归一化缩放参数、折扣因子或判定阈值 |
| $r$ | 低秩矩阵秩（Rank）或排序位次 |
| $k$ | Top-K 采样数、负样本数或稀疏连接数 |

温度系数优先保留给 $\tau$；枚举类下标可用 $\kappa$ 等符号。遇到混合专家（MoE，Mixture of Experts）的专家总数 $E$ 或低秩分解矩阵 $A, B$ 等专题符号时，局部定义优先并显式给出形状或整数范围。

---

## 从公式还原计算

形状检查是验证公式正确性的必要门槛，但不能单独保证语义正确。

以投影 $Q = X W^Q$ 为例：若 $X$ 形状为 $[n, d_{\text{model}}]$、$W^Q$ 形状为 $[d_{\text{model}}, d_k]$，输出 $Q$ 保持 $n$ 行，说明这一步只对每个位置独立做线性映射，尚未跨位置混合信息。直到下一步计算 $Q K^\top \in \mathbb{R}^{n \times n}$，任意两个位置的特征才发生两两交互。

再检查 $H = \operatorname{softmax}(Q K^\top / \sqrt{d_k}) V$：当 $n_q = n_k = n$ 时，把 $\operatorname{softmax}$ 误写成沿列归一化，输出矩阵依然是 $n \times d_v$，代码也不会报维度错，但含义已从「每个 Query 为所有 Key 分配和为 1 的读取权重」扭曲为「每个 Key 向所有 Query 瓜分份额」，整个读取语义完全错位。

阅读或推导任意新公式时，按以下顺序逐项核对即可避免隐性错误：

1. 确认输出对象的类型与形状（标量、向量、矩阵或概率分布）；
2. 逐个核对输入张量的形状与相邻维度是否对齐；
3. 查明求和、$\operatorname{softmax}$ 或归一化究竟沿哪一根轴归约；
4. 区分哪些张量是输入数据、哪些是可训练参数、哪些是无梯度超参数；
5. 检查训练期反向传播路径以及推理期需要常驻缓存的状态；
6. 确认公式是否省略了批次维 $B$、头维 $n_{\text{head}}$、偏置项 $b$ 或边界掩码 $M$；
7. 核对复杂度记号度量的是连接数、浮点运算量（FLOPs）、显存占用还是实际墙钟延迟。

在保证核心计算不变的前提下，局部推导可以省略批次维 $B$ 或偏置项 $b$，但需明确说明省略前提，让公式既保持简洁又随时能还原出可运行的张量实现。

---

## 参考文献

- [1] [Ainslie et al. (2023) GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)：区分 Query 头数与 KV 头数，界定分组查询注意力的头数参数口径。
- [2] [Vaswani et al. (2017) Attention Is All You Need](https://arxiv.org/abs/1706.03762)：确立缩放点积注意力 $Q, K, V, d_k$ 记法与多头注意力维度拆分约定。
