---
pageClass: cs-article
---

# 位置表示

全可见自注意力只计算词元内容的两两相似度，对输入顺序完全等变：把句子里的词打乱重排，输出只是按同样方式重排。**位置表示（Positional Encoding）**的任务是把词序与距离信息注入注意力计算，使模型能够区分「谁在前、谁在后、相隔多远」。

位置信息并非只能以「加在输入向量上」这一种方式存在。按注入切面与几何结构划分，主流路线落在三个位置：**输入层绝对位置、打分层相对偏置，以及查询键内积中的旋转相位** [1][2][3][4][5]。

---

## 位置信息的三个注入点

从输入词向量到注意力分数矩阵，位置信号可以在三条互不相同的路径介入计算：

| 注入切面 | 代表方法 | 编码关系 | 长度扩展时的直接约束 |
| --- | --- | --- | --- |
| **输入嵌入相加** | 正弦余弦编码 [1]、可学习绝对位置 | 绝对位置索引 $t$ | 可学习表存在硬索引上限；固定波形会产生未训练相位组合 |
| **分数矩阵加偏置** | T5 相对分桶 [3]、ALiBi 线性惩罚 [5] | 相对距离 $i - j$ | 远距落入共享桶，或受持续增强的线性惩罚压制 |
| **Q/K 向量旋转** | 旋转位置编码 RoPE [4] | 绝对旋转产生相对相位差 | 超出训练长度后高低频相位关系偏离分布 |

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 320" role="img" aria-labelledby="pe-t-inject pe-d-inject">
			<title id="pe-t-inject">三类位置编码注入点与 ALiBi 多头斜率衰减曲线</title>
			<desc id="pe-d-inject">左侧沿自注意力前向路径标出三个位置注入切面：输入嵌入层叠加绝对位置向量、Q 与 K 投影后施加旋转位置编码、分数矩阵处叠加 T5 分桶或 ALiBi 距离偏置；右侧坐标系展示 ALiBi 不同注意力头的斜率射线随相对距离增大呈不同斜率线性衰减，陡斜率头聚焦近邻，缓斜率头保留远距连接。</desc>
			<defs>
				<marker id="pe-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="pe-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="pe-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="24" y="28">01 · 位置信息的三处注入切面</text>
			<text class="t-kicker t-exec" x="546" y="28">02 · ALiBi 多头线性衰减斜率（−m_h · Δ）</text>
			<line class="ln-soft dash" x1="520" y1="36" x2="520" y2="296"/>
			<path class="ln" d="M120 144 H168" marker-end="url(#pe-ah)"/>
			<path class="ln" d="M276 144 H324" marker-end="url(#pe-ah)"/>
			<path class="ln" d="M432 144 H472" marker-end="url(#pe-ah)"/>
			<path class="ln-ctx" d="M72 224 V178" marker-end="url(#pe-ah)"/>
			<path class="ln-model" d="M222 224 V178" marker-end="url(#pe-ah-mod)"/>
			<path class="ln-exec" d="M378 224 V178" marker-end="url(#pe-ah-exec)"/>
			<rect class="card" x="24" y="114" width="96" height="60" rx="8"/>
			<text class="t-xs t-b t-ink" x="72" y="140" text-anchor="middle">词嵌入 X</text>
			<text class="t-xs t-m" x="72" y="158" text-anchor="middle">输入层</text>
			<rect class="card" x="172" y="114" width="104" height="60" rx="8"/>
			<text class="t-xs t-b t-ink" x="224" y="140" text-anchor="middle">Q / K 投影</text>
			<text class="t-xs t-m" x="224" y="158" text-anchor="middle">内积前</text>
			<rect class="card" x="328" y="114" width="104" height="60" rx="8"/>
			<text class="t-xs t-b t-ink" x="380" y="140" text-anchor="middle">分数 QKᵀ/√d</text>
			<text class="t-xs t-m" x="380" y="158" text-anchor="middle">Softmax 前</text>
			<rect class="r-ok" x="476" y="122" width="28" height="44" rx="6"/>
			<text class="t-xs t-b t-ok" x="490" y="148" text-anchor="middle">α</text>
			<rect class="r-ctx" x="18" y="228" width="112" height="58" rx="7"/>
			<text class="t-xs t-b t-ctx" x="74" y="250" text-anchor="middle">切面 A · 相加</text>
			<text class="t-xs t-m" x="74" y="269" text-anchor="middle">正弦 / 可学习</text>
			<rect class="r-model" x="166" y="228" width="116" height="58" rx="7"/>
			<text class="t-xs t-b t-model" x="224" y="250" text-anchor="middle">切面 B · 旋转</text>
			<text class="t-xs t-m" x="224" y="269" text-anchor="middle">RoPE 相位调制</text>
			<rect class="r-exec" x="320" y="228" width="120" height="58" rx="7"/>
			<text class="t-xs t-b t-exec" x="380" y="250" text-anchor="middle">切面 C · 偏置</text>
			<text class="t-xs t-m" x="380" y="269" text-anchor="middle">T5 分桶 / ALiBi</text>
			<line class="ln" x1="572" y1="74" x2="886" y2="74" marker-end="url(#pe-ah)"/>
			<line class="ln" x1="572" y1="264" x2="572" y2="56" marker-end="url(#pe-ah)"/>
			<text class="t-xs t-m" x="562" y="78" text-anchor="end">0</text>
			<text class="t-xs t-m" x="562" y="168" text-anchor="end">−4</text>
			<text class="t-xs t-m" x="562" y="254" text-anchor="end">−8</text>
			<text class="t-xs t-m" x="886" y="64" text-anchor="end">距离 Δ = i − j →</text>
			<text class="t-xs t-m" x="578" y="286">0</text>
			<text class="t-xs t-m" x="676" y="286" text-anchor="middle">8</text>
			<text class="t-xs t-m" x="780" y="286" text-anchor="middle">16</text>
			<text class="t-xs t-m" x="876" y="286" text-anchor="end">24</text>
			<line class="ln-ok" x1="572" y1="74" x2="876" y2="112"/>
			<line class="ln-model" x1="572" y1="74" x2="876" y2="178"/>
			<line class="ln-bd" x1="572" y1="74" x2="778" y2="254"/>
			<text class="t-xs t-ok t-sb" x="876" y="104" text-anchor="end">缓斜率 m = 1/16（长距头）</text>
			<text class="t-xs t-model t-sb" x="876" y="170" text-anchor="end">中斜率 m = 1/4（中距头）</text>
			<text class="t-xs t-bd t-sb" x="786" y="252" text-anchor="start">陡斜率 m = 1/2</text>
			<text class="t-xs t-m" x="786" y="268" text-anchor="start">（局部近邻头）</text>
		</svg>
	</div>
	<figcaption>示意：三类位置编码分别作用于输入嵌入、Q/K 几何与分数矩阵；右侧 ALiBi 用不同衰减斜率为各注意力头分配由近及远的感受野先验。</figcaption>
</figure>

---

## 绝对位置编码

最直接的方案是在网络最底层为每个绝对索引 $t$ 分配一个位置向量 $p_t \in \mathbb{R}^{d_{\text{model}}}$，并与词嵌入 $x_t$ 直接相加得到 $z_t = x_t + p_t$。采用相加而非拼接，可以保持隐藏维度和残差接口不变，后续线性层仍能从不同子方向分别读出内容与位置信息。

### 正弦余弦编码的线性平移性质

原始 Transformer 采用固定几何级数频率的正弦余弦函数构造 $p_t$ [1]：

$$
p_t(2r) = \sin(t \omega_r), \qquad p_t(2r + 1) = \cos(t \omega_r), \qquad \omega_r = 10000^{-2r / d_{\text{model}}}
$$

其中 $r \in \{0, 1, \ldots, d_{\text{model}}/2 - 1\}$ 为频率对索引。高频维度（$r$ 较小）每移动一个词元相位就快速翻转，用于分辨近邻次序；低频维度（$r$ 较大）波长可达数万词元，用于定位全局区段。

正弦编码并非单纯的坐标标签。对任意单一频率对 $p_t^{(r)} = [\sin(t\omega_r),\, \cos(t\omega_r)]^\top$，向后平移 $k$ 步后满足：

$$
p_{t+k}^{(r)} = \begin{bmatrix} \cos(k\omega_r) & \sin(k\omega_r) \\ -\sin(k\omega_r) & \cos(k\omega_r) \end{bmatrix} p_t^{(r)}
$$

这一变换矩阵只依赖相对位移 $k$、与起点 $t$ 无关，使线性层在理论上能够提取相对偏移。然而位置向量在底层与词向量混合后，经过多层非线性变换，这一线性关系难以在深层纯净保留。

### 可学习绝对位置与截断上限

可学习绝对位置把 $\{p_0, \ldots, p_{L_{\max}-1}\}$ 设为与词表类似的嵌入参数表随训练更新。它在预设长度内拟合灵活，但存在两条硬边界：一方面，位置索引严格受限于预分配的表长 $L_{\max}$，越界位置没有训练过的参数；另一方面，两个词元之间的相对关系只能通过大量样本间接学习，无法自然共享「相隔 3 个词」这一平移规律。

---

## 相对位置偏置

语言建模与句法分析往往更依赖两词元的**相对距离** $i - j$ 而非绝对序号。早期工作将相对表示直接加入键与值投影 [2]，随后演化出结构更简洁、直接加在注意力分数矩阵上的相对位置偏置：

$$
S_{ij}^{(h)} = \frac{(q_i^{(h)})^\top k_j^{(h)}}{\sqrt{d_k}} + b^{(h)}(i - j)
$$

其中 $b^{(h)}(\cdot)$ 为第 $h$ 个头在相对位移 $i - j$ 上的标量偏置。这种做法直接调节注意力权重，不污染被聚合的值向量 $v_j$。

### T5 对数分桶偏置

T5 为每个注意力头学习一张固定数量的偏置标量表（例如 32 个桶），并将相对距离按**近距精确、远距对数合并**的规则映射到对应桶位 [3]。例如距离 $0 \sim 7$ 各自独占一桶，更远的距离按对数间隔逐渐并入更宽的桶，超过最大阈值后全部落入最后一个远距桶。

这一设计带来了良好的参数复用与近距精度，同时对超出训练长度的文本具备一定的平滑兜底能力；其局限在于超过分桶上限的远距位置共享同一标量偏置，模型无法再从偏置本身分辨它们之间的细粒度距离差异。

### ALiBi 线性距离惩罚

**ALiBi（Attention with Linear Biases）**彻底去掉可学习位置参数，直接在因果注意力分数上减去与距离成正比的线性惩罚 [5]：

$$
S_{ij}^{(h)} = \frac{(q_i^{(h)})^\top k_j^{(h)}}{\sqrt{d_k}} - m_h (i - j), \qquad j \le i
$$

其中 $m_h > 0$ 是预先指定的头专属斜率，对 $n_{\text{head}}$ 个头通常取几何级数。以 $n_{\text{head}} = 8$ 为例，斜率依次为 $2^{-1}, 2^{-2}, \ldots, 2^{-8}$（即 $1/2, 1/4, \ldots, 1/256$）。

以查询位置 $i = 20$、键位置 $j = 4$（距离 $\Delta = 16$）为例：最陡头（$m_1 = 1/2$）在分数上直接扣减 $8.0$，等效将注意力压缩为局部窗口；最缓头（$m_8 = 1/256$）仅扣减 $0.0625$，仍允许跨长距读取远端内容。由于惩罚函数形式与总长度无关，ALiBi 天然不存在位置表越界问题，但固定的近距衰减先验也会持续压低极远距离上的精确检索得分，在长程强依赖任务上需要结合具体目标权衡。

---

## 机制选择与索引一致性

除输入层相加与分数层加偏置外，现代自回归大语言模型最普遍采用的第三条路径是**旋转位置编码（RoPE）**[4]：在每层内积前对 $q_i, k_j$ 做二维平面旋转，使内积自然成为相对位移 $i - j$ 的函数，既不引入额外分数查表，又能直接写入自回归键值缓存。

无论采用哪一种机制，在工程与建模中都必须保证**位置索引语义在全链路严格一致**：

- **文档拼接与填充对齐**：多段独立文本打包进同一训练样本时，是否重置位置编号会直接改变跨段相对距离；跳过 `<PAD>` 与连续编号产生的坐标也不相同。
- **增量缓存偏移对齐**：自回归推理中，历史键在写入缓存时已经绑定了对应的位置坐标或旋转相位，后续新词元的查询必须从准确的历史长度偏移量接续，否则相对位移关系会整体错位。

---

## 参考文献

- [1] [Vaswani et al. (2017) Attention Is All You Need](https://arxiv.org/abs/1706.03762)：提出固定正弦余弦绝对位置编码并指出其线性平移性质。
- [2] [Shaw et al. (2018) Self-Attention with Relative Position Representations](https://arxiv.org/abs/1803.02155)：首次将裁剪后的相对位置向量引入自注意力键与值交互。
- [3] [Raffel et al. (2020) Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683)：在 T5 中提出共享对数分桶相对位置偏置。
- [4] [Su et al. (2021) RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)：提出通过二维旋转矩阵在 Q/K 内积中编码相对位置。
- [5] [Press et al. (2022) Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409)：提出无参数的 ALiBi 线性距离偏置及多头几何斜率设计。
