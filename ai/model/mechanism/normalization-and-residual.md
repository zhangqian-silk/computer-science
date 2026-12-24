---
pageClass: cs-article
---

# 归一化、残差与 Dropout

深层 Transformer 动辄堆叠数十至上百层，每层包含多头注意力与前馈网络两个子层。如果没有结构性的信号稳定机制，激活幅值与反向梯度在数十次非线性复合后会迅速爆炸或衰减至零。

**残差连接（Residual Connection）**提供跨层直通的恒等路径 [1]，**归一化（Normalization）**沿特征维度钳制每个词元的表示尺度 [2][3]，**Dropout** 则在训练期以随机置零抑制过拟合 [4]。三者的排列顺序与数值性质共同决定了深层网络能否稳定收敛。

---

## LayerNorm 与 RMSNorm

Transformer 中的归一化沿单个词元的隐藏特征维 $d$ 独立归约，不跨批次也不跨序列位置混合样本，因此天然不受变长序列和小批量规模的影响 [2]。

### 数学定义与统计量差异

对单个词元隐藏向量 $x \in \mathbb{R}^d$，**层归一化（LayerNorm）**先减去均值实现去中心化，再除以标准差实现缩放，最后经可学习增益 $\gamma \in \mathbb{R}^d$ 与偏置 $\beta \in \mathbb{R}^d$ 恢复表达自由度 [2]：

$$
\mu = \frac{1}{d}\sum_{i=1}^{d} x_i, \qquad \sigma^2 = \frac{1}{d}\sum_{i=1}^{d}(x_i - \mu)^2
$$

$$
\operatorname{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
$$

其中 $\epsilon > 0$ 防止分母趋近于零。**均方根归一化（RMSNorm）**则观察到 LayerNorm 稳定训练的主要功劳来自重缩放不变性而非去中心化，直接省去均值计算与平移项 [3]：

$$
\operatorname{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}}
$$

### 数值算例与不变性对比

设 $d = 2$、$\gamma = (1, 1)$、$\beta = (0, 0)$ 且忽略 $\epsilon$，取输入向量 $x = (1, 3)$：

- **LayerNorm**：均值 $\mu = 2$、方差 $\sigma^2 = 1$，输出为 $(-1, 1)$。若给所有分量同加常数 $10$ 变为 $(11, 13)$，输出仍精确为 $(-1, 1)$，具备**平移不变性**。
- **RMSNorm**：均方值 $(1^2 + 3^2)/2 = 5$，均方根为 $\sqrt{5} \approx 2.236$，输出为 $(0.447, 1.342)$。若整体加常数变为 $(11, 13)$，输出变为 $(0.913, 1.079)$，保留了非零均值信息，但对正比例缩放 $c x$（$c > 0$）仍严格保持**缩放不变性**。

需要注意两点容易混淆的细节：其一，忽略 $\gamma$ 时，未仿射 RMSNorm 输出的 $L_2$ 范数为 $\sqrt{d}$ 而非 $1$，它不是单位球面投影；其二，由于可学习参数 $\gamma, \beta$ 的存在，最终输出的统计均值与方差并不固定为 $0$ 和 $1$。由于 RMSNorm 省去了均值归约与偏置参数、在语言模型深层网络中收敛质量与 LayerNorm 相当，已成为现代大语言模型的主流选择 [3]。

---

## Pre-LN 与 Post-LN 的梯度流

设 $F(\cdot)$ 表示一个子层（注意力或前馈网络），归一化与残差加法有两种经典组合顺序 [1][5]：

| 结构 | 前向公式 | 反向雅可比矩阵 $\partial y / \partial x$ | 深层训练特性 |
| --- | --- | --- | --- |
| **Post-LN** | $y = \operatorname{Norm}(x + F(x))$ | $J_{\operatorname{Norm}}(x + F(x))\bigl(I + J_F(x)\bigr)$ | 顶层梯度较大、底层梯度经多层 $J_{\operatorname{Norm}}$ 调制，强依赖学习率预热（Warmup） |
| **Pre-LN** | $y = x + F(\operatorname{Norm}(x))$ | $I + J_F(\operatorname{Norm}(x)) J_{\operatorname{Norm}}(x)$ | 残差主干保留无遮挡恒等项 $I$，梯度直达底层，深层训练显著稳定 |

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 348" role="img" aria-labelledby="nr-t-ln nr-d-ln">
			<title id="nr-t-ln">Post-LN 与 Pre-LN 的残差主干、梯度通道及 QK-Norm 位置对比</title>
			<desc id="nr-d-ln">左右双轨剖面对比两种残差归一化结构：左侧 Post-LN 在残差相加之后再经外侧归一化，虚线标注的反向梯度每经过一层都被归一化雅可比矩阵连续调制；右侧 Pre-LN 将归一化移入子层分支前端，主干保持无阻直通的恒等高速公路使梯度直传底层，同时在注意力分支内部标出 QK-Norm 在点积前钳制查询与键幅值的作用点。</desc>
			<defs>
				<marker id="nr-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="nr-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="nr-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-bd" x="24" y="28">01 · POST-LN（主干每次叠加后必经 Norm 闸口）</text>
			<text class="t-kicker t-ok" x="488" y="28">02 · PRE-LN（残差主干恒等直通 + 局部 QK-Norm）</text>
			<line class="ln-soft dash" x1="460" y1="36" x2="460" y2="324"/>
			<path class="ln" d="M96 300 V174" marker-end="url(#nr-ah)"/>
			<path class="ln" d="M96 256 H226 V228" marker-end="url(#nr-ah)"/>
			<path class="ln" d="M226 184 V156 H116" marker-end="url(#nr-ah)"/>
			<path class="ln" d="M96 138 V116"/>
			<path class="ln" d="M96 72 V48" marker-end="url(#nr-ah)"/>
			<path class="ln-bd dash" d="M62 56 V294" marker-end="url(#nr-ah-bd)"/>
			<rect class="r-ctx" x="52" y="302" width="88" height="28" rx="5"/><text class="t-xs t-mono t-ctx t-b" x="96" y="320" text-anchor="middle">输入 x_ℓ</text>
			<rect class="r-model" x="156" y="184" width="140" height="44" rx="7"/><text class="t-xs t-b t-model" x="226" y="204" text-anchor="middle">子层 F(x)</text><text class="t-xs t-m" x="226" y="220" text-anchor="middle">Attention / FFN</text>
			<circle class="card" cx="96" cy="156" r="16"/><text class="t-s t-b t-ink" x="96" y="161" text-anchor="middle">+</text>
			<rect class="r-bd" x="48" y="74" width="96" height="40" rx="7"/><text class="t-xs t-b t-bd" x="96" y="98" text-anchor="middle">Norm 闸口</text>
			<text class="t-xs t-bd t-sb" x="226" y="90" text-anchor="middle">反向梯度逐层连乘 J_Norm</text>
			<text class="t-xs t-m" x="226" y="108" text-anchor="middle">输出幅值有界，但初始化梯度易失衡</text>
			<text class="t-xs t-bd" x="42" y="182" text-anchor="end">∂L/∂x</text>
			<path class="ln-ok" d="M556 300 V116" marker-end="url(#nr-ah-ok)"/>
			<path class="ln-ok" d="M556 84 V48" marker-end="url(#nr-ah-ok)"/>
			<path class="ln" d="M556 268 H694 V250"/>
			<path class="ln" d="M694 210 V184" marker-end="url(#nr-ah)"/>
			<path class="ln" d="M694 128 V100 H576" marker-end="url(#nr-ah)"/>
			<path class="ln-ok dash" d="M522 56 V294" marker-end="url(#nr-ah-ok)"/>
			<rect class="r-ctx" x="512" y="302" width="88" height="28" rx="5"/><text class="t-xs t-mono t-ctx t-b" x="556" y="320" text-anchor="middle">输入 x_ℓ</text>
			<rect class="r-ok" x="644" y="212" width="100" height="36" rx="7"/><text class="t-xs t-b t-ok" x="694" y="234" text-anchor="middle">RMSNorm</text>
			<rect class="r-model" x="614" y="128" width="160" height="54" rx="7"/><text class="t-xs t-b t-model" x="694" y="148" text-anchor="middle">子层 F(Norm(x))</text>
			<rect class="r-exec" x="630" y="156" width="128" height="20" rx="4"/><text class="t-xs t-b t-exec" x="694" y="170" text-anchor="middle">内部可选 QK-Norm</text>
			<circle class="card" cx="556" cy="100" r="16"/><text class="t-s t-b t-ink" x="556" y="105" text-anchor="middle">+</text>
			<text class="t-xs t-ok t-sb" x="840" y="100" text-anchor="middle">主干恒等直通</text>
			<text class="t-xs t-m" x="840" y="118" text-anchor="middle">梯度直达底层</text>
			<text class="t-xs t-m" x="840" y="232" text-anchor="middle">全栈末端需补</text>
			<text class="t-xs t-m" x="840" y="250" text-anchor="middle">Final Norm</text>
			<text class="t-xs t-ok" x="504" y="182" text-anchor="end">恒等 I</text>
		</svg>
	</div>
	<figcaption>示意：Post-LN 让梯度每层都穿过归一化雅可比矩阵；Pre-LN 将残差主干留作无遮挡恒等通路，同时可在注意力投影后加 QK-Norm 稳定点积尺度。</figcaption>
</figure>

### 残差流稳定与深层表征退化

将 $L$ 层 Pre-LN 展开，最终表示写作初始嵌入与全部子层输出之和：

$$
x_L = x_0 + \sum_{\ell=0}^{L-1} F_\ell\bigl(\operatorname{Norm}(x_\ell)\bigr)
$$

反向传播时，损失对浅层 $x_0$ 的梯度始终包含直接加性项 $\partial \mathcal{L} / \partial x_L$，不随层数指数消失 [5]。这也是百层规模大语言模型几乎一致采用 Pre-LN（并在整个网络最末端补一层 Final Norm 控制输出尺度）的根本原因。

然而 Pre-LN 并非全无代价：随着层数加深，残差主干的方差按层数累加增大，深层子层输入先被归一化压缩、其输出加回巨大残差主干时相对贡献越来越小，容易出现「深层近似恒等、表征多样性减弱」的现象。因此工程上常配合残差分支的缩小初始化（例如输出投影按 $1/\sqrt{2L}$ 缩放），在稳定梯度与保持深层有效更新之间取得平衡。

### QK-Norm 尺度约束

当模型参数规模与训练吞吐继续放大时，即便采用 Pre-LN，在训练中后期仍可能出现**注意力分数尖峰与损失突刺（Loss Spike）**。根源在于查询与键的投影权重范数持续增长，导致 $q_i^\top k_j / \sqrt{d_k}$ 的幅值远超预期，$\operatorname{softmax}$ 塌缩为近似 one-hot 分布，注意力熵骤降并引发梯度失控 [6][7]。

**QK-Norm** 在计算点积之前、对每个头的查询与键向量各自施加一次独立的 LayerNorm 或 RMSNorm [6][7]：

$$
\hat{q}_i = \operatorname{Norm}(q_i), \qquad \hat{k}_j = \operatorname{Norm}(k_j), \qquad S_{ij} = \frac{\hat{q}_i^\top \hat{k}_j}{\sqrt{d_k}}
$$

这一操作从数学上钳制了 $q_i$ 与 $k_j$ 的范数上界，防止点积分数随训练步数无限膨胀，显著降低了大规模训练与多模态对齐中注意力发散的风险 [7]。

---

## Dropout 与阶段差异

**Dropout** 在训练前向中以丢弃概率 $p \in [0, 1)$ 随机屏蔽神经元激活，强迫网络不依赖单一脆弱通路。为了使推理期关闭随机性时无需额外缩放权重，现代实现普遍采用**反向缩放（Inverted Dropout）**[4]：

$$
m_i \sim \operatorname{Bernoulli}(1 - p), \qquad \tilde{x}_i = \frac{m_i x_i}{1 - p}
$$

满足条件期望守恒 $\mathbb{E}[\tilde{x}_i \mid x_i] = x_i$。需要注意的是，这一等式仅保证单层激活的期望不变，经过后续非线性层后，整个网络的输出期望并不严格相等。

训练与推理的阶段切换由此带来两项基本约束：

- **模式显式隔离**：推理与评测必须关闭 Dropout，否则同一输入会给出随机抖动的输出分布。
- **大规模预训练中的演进**：当预训练语料高达数万亿词元、大多数样本仅遍历一次（单轮训练）时，模型本身已很少对单条训练样本过拟合，因此许多现代大语言模型在预训练阶段将 Dropout 设为 $0$，仅在数据量有限的微调或特定小模型场景重新启用。

---

## 参考文献

- [1] [He et al. (2016) Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)：提出残差恒等连接，解决深层网络退化与梯度传播障碍。
- [2] [Ba et al. (2016) Layer Normalization](https://arxiv.org/abs/1607.06450)：提出沿单样本特征维度的层归一化机制。
- [3] [Zhang & Sennrich (2019) Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)：提出去除均值重中心化的 RMSNorm 并验证其重缩放不变性与效率优势。
- [4] [Srivastava et al. (2014) Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html)：提出随机失活正则化方法及训练/推理期尺度对齐原理。
- [5] [Xiong et al. (2020) On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)：从理论上分析 Pre-LN 与 Post-LN 在初始化阶段的梯度尺度差异及学习率预热需求。
- [6] [Henry et al. (2020) Query-Key Normalization for Transformers](https://arxiv.org/abs/2010.04245)：提出对查询与键施加归一化以约束注意力点积尺度。
- [7] [Dehghani et al. (2023) Scaling Vision Transformers to 22 Billion Parameters](https://arxiv.org/abs/2302.05442)：在大规模模型训练中验证 QK-Norm 对抑制注意力 logits 增长与消除训练发散的关键作用。
