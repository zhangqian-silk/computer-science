---
pageClass: cs-article
---

# 旋转位置编码 RoPE

绝对位置编码容易与词义混杂且难以迁移相对距离，相对位置偏置则需在分数矩阵上逐对查表。**旋转位置编码（RoPE，Rotary Position Embedding）**用纯几何操作统一了二者：在每层注意力计算内积前，按词元的绝对位置分别旋转查询与键向量，使两者的内积严格只通过相对位移引入位置信息 [1]。

这种「绝对变换、相对内积」的代数性质，不仅省去了分数矩阵上的额外偏置项，还天然兼容自回归键值缓存，成为现代解码器大语言模型的标准位置表示方案。

---

## 二维旋转矩阵与复数视角

设单头维度 $d_{\text{head}}$ 为偶数，RoPE 将向量两两配对拆分为 $d_{\text{head}}/2$ 个独立的二维平面。对第 $r$ 个二维子空间（$r = 0, 1, \ldots, d_{\text{head}}/2 - 1$），定义位置 $t$ 对应的二维正交旋转矩阵：

$$
R_r(t) = \begin{bmatrix} \cos(t \theta_r) & -\sin(t \theta_r) \\ \sin(t \theta_r) & \cos(t \theta_r) \end{bmatrix}
$$

其中 $\theta_r$ 是该二维平面的角频率。将位置 $m$ 的查询分量 $q_m^{(r)} \in \mathbb{R}^2$ 与位置 $n$ 的键分量 $k_n^{(r)} \in \mathbb{R}^2$ 分别施加旋转，得到 $\tilde{q}_m^{(r)} = R_r(m) q_m^{(r)}$ 与 $\tilde{k}_n^{(r)} = R_r(n) k_n^{(r)}$。

### 相对位移不变性推导

正交旋转矩阵满足转置即逆以及角度可加性，即 $R_r(m)^\top R_r(n) = R_r(-m) R_r(n) = R_r(n - m)$。因此旋转后的内积自动消去绝对坐标，仅保留相对位移 $n - m$ [1]：

$$
\left(\tilde{q}_m^{(r)}\right)^\top \tilde{k}_n^{(r)} = \left(q_m^{(r)}\right)^\top R_r(m)^\top R_r(n) k_n^{(r)} = \left(q_m^{(r)}\right)^\top R_r(n - m) k_n^{(r)}
$$

在复平面下，这一关系更加一目了然。把二维实向量 $(u_1, u_2)$ 看作复数 $z = u_1 + \mathrm{i} u_2$，施加旋转矩阵等价于乘以单位复指数 $e^{\mathrm{i} t \theta_r}$。两向量旋转后的实内积恰好等于复共轭乘积的实部：

$$
\operatorname{Re}\!\left[\left(q e^{\mathrm{i} m \theta_r}\right)^* \left(k e^{\mathrm{i} n \theta_r}\right)\right] = \operatorname{Re}\!\left[q^* k \, e^{\mathrm{i}(n - m)\theta_r}\right]
$$

**同时平移查询与键不会改变位置相位差。** 需要强调的是，内积依然同时依赖内容向量 $q$ 与 $k$。令 $\delta = (n - m)\theta_r$，展开一般二维向量 $q = (q_1, q_2)$、$k = (k_1, k_2)$ 的旋转内积为：

$$
q^\top R(\delta) k = (q_1 k_1 + q_2 k_2)\cos\delta + (q_2 k_1 - q_1 k_2)\sin\delta
$$

只有当内容同向时内积才退化为单纯的余弦衰减；在真实模型中，位置旋转负责调制内容向量的相对夹角，而非强加单调的距离惩罚。

### 二维相位手算算例

取单个二维平面、角频率 $\theta = \pi / 2$，并设未旋转内容向量均为 $q = k = [1, 0]^\top$：

- **同位置（$m = 0, n = 0$）**：$\tilde{q} = [1, 0]^\top$，$\tilde{k} = [1, 0]^\top$，内积为 $1$。
- **相隔 1 步（$m = 0, n = 1$）**：$\tilde{k} = [0, 1]^\top$，内积为 $0$。
- **相隔 2 步（$m = 0, n = 2$）**：$\tilde{k} = [-1, 0]^\top$，内积为 $-1$。
- **共同平移 1 步（$m = 1, n = 1$）**：两者同步旋转至 $[0, 1]^\top$，内积仍精确等于 $1$。

---

## 多频率几何与尺度分工

单个二维平面以周期 $2\pi / \theta_r$ 循环往复，无法独立分辨超过一个周期的距离。RoPE 沿用几何级数给所有二维对分配跨度极大的角频率 [1]：

$$
\theta_r = b^{-2r / d_{\text{head}}}, \qquad \lambda_r = \frac{2\pi}{\theta_r} = 2\pi \, b^{2r / d_{\text{head}}}
$$

其中基频超参数 $b$（RoPE Base）在经典配置中取 $10\,000$，长上下文模型常将其上调至 $500\,000$ 乃至更高以拉长低频周期 [2]。

把每个二维平面想象成一枚转速不同的钟表指针，整组维度便构成一套覆盖短中长程的**多尺度相位编码器**：

- **高频维度（$r \approx 0$）**：$\theta_0 = 1$ 弧度/步，波长仅 $\lambda_0 = 2\pi \approx 6.28$ 个词元，相邻词元间相位差异显著，敏锐捕捉局部词序与短语搭配。
- **低频维度（$r \approx d_{\text{head}}/2 - 1$）**：在 $b = 10\,000$、$d_{\text{head}} = 128$ 时，最低频波长约为 $6.28 \times 10\,000 \approx 62\,832$ 个词元，整段上下文内仅缓慢偏转小角度，用于表达宏观相对前后关系。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 320" role="img" aria-labelledby="rope-t-clock rope-d-clock">
			<title id="rope-t-clock">RoPE 二维复平面旋转与多频率钟表尺度分工</title>
			<desc id="rope-d-clock">左侧展示二维复平面圆盘上位置 m 的查询向量与位置 n 的键向量各自按绝对角度旋转，两者间夹角严格等于相对位移乘角频率，共同平移不改夹角；右侧并列三枚转速逐级减慢的频率钟表，高频指针几步转满一圈负责近邻分辨，中频负责段落过渡，低频指针跨数万步缓慢移动负责全局远距定位。</desc>
			<defs>
				<marker id="rope-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="rope-ah-user" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="rope-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="rope-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-model" x="24" y="28">01 · 二维子空间旋转（内积只取决于 Δ = n − m）</text>
			<text class="t-kicker t-ctx" x="456" y="28">02 · 多频率钟表（同一组维度覆盖短中长尺度）</text>
			<line class="ln-soft dash" x1="428" y1="36" x2="428" y2="296"/>
			<circle class="r-model-ring" cx="212" cy="176" r="96"/>
			<line class="ln-soft" x1="100" y1="176" x2="324" y2="176"/>
			<line class="ln-soft" x1="212" y1="64" x2="212" y2="288"/>
			<path class="ln-exec" d="M212 176 L292 128" marker-end="url(#rope-ah-user)"/>
			<path class="ln-ctx" d="M212 176 L154 96" marker-end="url(#rope-ah-ctx)"/>
			<path class="ln-model" d="M248 154 A42 42 0 0 0 187 142" marker-end="url(#rope-ah-mod)"/>
			<text class="t-xs t-b t-exec" x="298" y="122">q̃_m = R(m)q</text>
			<text class="t-xs t-m" x="298" y="138">角 m·θ_r</text>
			<text class="t-xs t-b t-ctx" x="148" y="88" text-anchor="end">k̃_n = R(n)k</text>
			<text class="t-xs t-m" x="148" y="104" text-anchor="end">角 n·θ_r</text>
			<rect class="lbl-chip" x="172" y="114" width="84" height="22" rx="4"/>
			<text class="t-xs t-b t-model" x="214" y="129" text-anchor="middle">Δ = (n−m)θ_r</text>
			<text class="t-xs t-m" x="212" y="302" text-anchor="middle">m、n 同加偏移量，两向量同转且夹角不变</text>
			<rect class="zone" x="456" y="64" width="136" height="214" rx="10"/>
			<text class="t-xs t-b t-bd" x="524" y="88" text-anchor="middle">高频维度 r = 0</text>
			<circle class="card" cx="524" cy="154" r="44"/>
			<line class="ln-soft" x1="524" y1="112" x2="524" y2="120"/>
			<line class="ln-soft" x1="566" y1="154" x2="558" y2="154"/>
			<line class="ln-soft" x1="524" y1="196" x2="524" y2="188"/>
			<line class="ln-soft" x1="482" y1="154" x2="490" y2="154"/>
			<path class="ln-bd" d="M524 154 L554 134" marker-end="url(#rope-ah)"/>
			<path class="ln-bd dash" d="M542 124 A34 34 0 0 1 552 174"/>
			<text class="t-xs t-mono t-ink" x="524" y="224" text-anchor="middle">λ ≈ 6.3 词元</text>
			<text class="t-xs t-m" x="524" y="244" text-anchor="middle">转速最快</text>
			<text class="t-xs t-m" x="524" y="262" text-anchor="middle">辨识局部近邻</text>
			<rect class="zone" x="610" y="64" width="136" height="214" rx="10"/>
			<text class="t-xs t-b t-model" x="678" y="88" text-anchor="middle">中频维度 r ≈ d/4</text>
			<circle class="card" cx="678" cy="154" r="44"/>
			<line class="ln-soft" x1="678" y1="112" x2="678" y2="120"/>
			<line class="ln-soft" x1="720" y1="154" x2="712" y2="154"/>
			<line class="ln-soft" x1="678" y1="196" x2="678" y2="188"/>
			<line class="ln-soft" x1="636" y1="154" x2="644" y2="154"/>
			<path class="ln-model" d="M678 154 L678 118" marker-end="url(#rope-ah-mod)"/>
			<path class="ln-model dash" d="M678 122 A32 32 0 0 1 702 134"/>
			<text class="t-xs t-mono t-ink" x="678" y="224" text-anchor="middle">λ ≈ 628 词元</text>
			<text class="t-xs t-m" x="678" y="244" text-anchor="middle">中速过渡</text>
			<text class="t-xs t-m" x="678" y="262" text-anchor="middle">衔接句子与段落</text>
			<rect class="zone" x="764" y="64" width="136" height="214" rx="10"/>
			<text class="t-xs t-b t-ok" x="832" y="88" text-anchor="middle">低频维度 r → d/2</text>
			<circle class="card" cx="832" cy="154" r="44"/>
			<line class="ln-soft" x1="832" y1="112" x2="832" y2="120"/>
			<line class="ln-soft" x1="874" y1="154" x2="866" y2="154"/>
			<line class="ln-soft" x1="832" y1="196" x2="832" y2="188"/>
			<line class="ln-soft" x1="790" y1="154" x2="798" y2="154"/>
			<path class="ln-ok" d="M832 154 L832 118" marker-end="url(#rope-ah)"/>
			<path class="ln-ok" d="M832 154 L842 120"/>
			<text class="t-xs t-mono t-ink" x="832" y="224" text-anchor="middle">λ ≈ 62.8k 词元</text>
			<text class="t-xs t-m" x="832" y="244" text-anchor="middle">极慢偏转</text>
			<text class="t-xs t-m" x="832" y="262" text-anchor="middle">锚定长程跨度</text>
		</svg>
	</div>
	<figcaption>示意：RoPE 对每个二维分量对施加绝对位置旋转，靠正交不变性在内积中自动产出相对位移，并借助几何级数频率同时覆盖局部与全局尺度。</figcaption>
</figure>

标准语言模型只对查询 $Q$ 与键 $K$ 施加 RoPE，不对值 $V$ 旋转。这样位置仅调制注意力匹配几何，保持聚合后的特征空间稳定。

---

## KV Cache 兼容与工程实现约束

自回归解码时，每个历史位置 $t$ 的键向量完成旋转 $\tilde{k}_t = R(t) k_t$ 后即可直接存入键值缓存。当新词元到达位置 $m$ 时，只需对新查询做一次旋转 $\tilde{q}_m = R(m) q_m$，与缓存中所有历史键做点积便自然恢复出准确的相对位移 $t - m$，**无需在每一步重写或重算历史缓存**。

实现与部署中必须守住三条容易出错的边界：

- **二维配对布局与权重强绑定**：将长度为 $d_{\text{head}}$ 的向量切为二维对有两种常见方式——相邻元素配对 $(x_0, x_1), (x_2, x_3)$，以及前后半区配对 $(x_0, x_{d/2}), (x_1, x_{d/2+1})$（即 `rotate-half`）。两种方式在数学上等价于通道置换，但一旦权重按某一种布局完成训练，推理侧必须严格采用同一配对方式，否则形状无误而语义错乱。
- **预填充与解码索引同源**：缓存中保存的键已固化各自的位置角度与频率表。若更改基频 $b$、位置缩放因子，或修改前缀偏移却只重算新查询而不更新历史键，相对相位差就会瞬间错位。
- **外推的固有边界**：尽管旋转函数对任意正整数位置都有定义，一旦推理长度远超训练窗口，低频维度进入训练阶段从未见过的旋转扇区，跨频段的相位组合也会偏离已学分布，需要通过位置插值或分频缩放进一步扩展有效窗口 [2][3]。

---

## 参考文献

- [1] [Su et al. (2021) RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)：提出 RoPE 二维旋转矩阵、复数等价形式及相对位移不变性推导。
- [2] [Xiong et al. (2024) Effective Long-Context Scaling of Foundation Models](https://arxiv.org/abs/2309.16039)：系统研究调高 RoPE 基频（ABF）对长程相位分布与长上下文微调效果的影响。
- [3] [Chen et al. (2023) Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)：分析 RoPE 超出训练长度后的外推退化机理并提出位置插值。
