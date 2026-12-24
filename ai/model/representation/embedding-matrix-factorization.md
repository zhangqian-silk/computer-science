---
pageClass: cs-article
---

# 嵌入的矩阵分解视角

带负采样的跳字模型（SGNS，Skip-gram with Negative Sampling）、平移正点互信息（SPPMI，Shifted Positive Pointwise Mutual Information）分解与 GloVe 看似源自两条截然不同的路线——前者靠滑动窗口在线随机采样，后两者直接操作全局共现统计矩阵——但三者在数学上共享同一条共现统计主线 [1][2]。

理解这一统一视角须守住一个关键前提： **「隐式矩阵分解」不等于有限维随机梯度训练严格收敛到某次截断 SVD。** 只有在先解除低秩约束、把每个词对内积视作可独立优化的自由标量时，才能求得 SGNS 的闭式理想值；一旦施加共享的 $d$ 维向量结构，所有词对彼此耦合，损失函数形态与权重分配就会导向不同的低维折中 [1]。

---

## 共现与三条线索

设词表为 $\mathcal{V}$，滑动窗口扫描语料后得到词—上下文共现计数矩阵：$\#(w, c)$ 为词 $w$ 与上下文 $c$ 共现的次数，边缘计数记为 $\#(w) = \sum_{c \in \mathcal{V}} \#(w, c)$ 与 $\#(c) = \sum_{w \in \mathcal{V}} \#(w, c)$，全部训练词对总数为 $|\mathcal{C}| = \sum_{w, c} \#(w, c)$。

点互信息（PMI，Pointwise Mutual Information）度量词对联合出现概率相对独立假设基线的对数偏离 [3]：

$$
\operatorname{PMI}(w, c) = \log \frac{P(w, c)}{P(w)\, P(c)} = \log \frac{\#(w, c)\, |\mathcal{C}|}{\#(w)\, \#(c)}
$$

三条经典路线从同一张共现计数表分岔，各自以不同目标逼近低秩词向量矩阵 $W, U \in \mathbb{R}^{|\mathcal{V}| \times d}$：

- **SGNS**（隐式分解）：按词对二分类随机优化，在指定噪声分布与逐对松弛下，理想内积等于平移后的 PMI [1][4]。
- **SPPMI + SVD**（显式截断分解）：显式构造矩阵并将负值与零共现截断为 0，再求平方重建误差下的最优低秩分解 [1]。
- **GloVe**（非零加权回归）：跳过全部零共现格，直接对非零共现的对数计数做带偏置的加权最小二乘回归 [2]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 338" role="img" aria-labelledby="mf-t-unify mf-d-unify">
			<title id="mf-t-unify">从词—上下文共现矩阵分岔出 SGNS、SPPMI-SVD 与 GloVe 三条矩阵分解路线</title>
			<desc id="mf-d-unify">左侧绘制稀疏的词—上下文共现计数网格（含高频格、低频格与零共现空格），向右分岔为三条平行轨道：上轨 SGNS 经局部二分类隐式逼近 PMI-log k；中轨 SPPMI 先平移并硬截断负值为 0，再做显式截断 SVD 低秩分解 M ≈ WUᵀ；下轨 GloVe 跳过零格，用加权最小二乘回归 log X_ij 与偏置；三轨右侧汇向共同的低秩因子矩阵 W（|V|×d）与 Uᵀ（d×|V|）。</desc>
			<defs>
				<marker id="mf-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mf-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mf-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mf-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-user" x="24" y="28">CO-OCCURRENCE #(w, c)</text>
			<text class="t-kicker t-m" x="272" y="28">THREE OBJECTIVES · 目标与零项处理分岔</text>
			<text class="t-kicker t-ok" x="720" y="28">LOW-RANK FACTORS</text>
			<path class="ln-model" d="M214 146 C244 146 244 82 270 82" marker-end="url(#mf-ah-mod)"/>
			<path class="ln-ctx" d="M214 166 H270" marker-end="url(#mf-ah-ctx)"/>
			<path class="ln-ok" d="M214 186 C244 186 244 252 270 252" marker-end="url(#mf-ah-ok)"/>
			<path class="ln-model" d="M642 82 C676 82 676 146 714 146" marker-end="url(#mf-ah-mod)"/>
			<path class="ln-ctx" d="M642 166 H714" marker-end="url(#mf-ah-ctx)"/>
			<path class="ln-ok" d="M642 252 C676 252 676 186 714 186" marker-end="url(#mf-ah-ok)"/>
			<rect class="zone" x="24" y="56" width="188" height="224" rx="8"/>
			<text class="t-xs t-mono t-m" x="92" y="80" text-anchor="middle">solid</text>
			<text class="t-xs t-mono t-m" x="136" y="80" text-anchor="middle">gas</text>
			<text class="t-xs t-mono t-m" x="180" y="80" text-anchor="middle">water</text>
			<text class="t-xs t-mono t-b t-ink" x="34" y="114">ice</text>
			<rect class="r-ctx-hi" x="74" y="94" width="38" height="32" rx="4"/><text class="t-xs t-mono t-b t-ctx" x="93" y="114" text-anchor="middle">190</text>
			<rect class="tok-muted" x="118" y="94" width="38" height="32" rx="4"/><text class="t-xs t-mono t-m" x="137" y="114" text-anchor="middle">0</text>
			<rect class="r-ctx" x="162" y="94" width="38" height="32" rx="4"/><text class="t-xs t-mono t-ink" x="181" y="114" text-anchor="middle">300</text>
			<text class="t-xs t-mono t-b t-ink" x="30" y="160">steam</text>
			<rect class="tok-muted" x="74" y="140" width="38" height="32" rx="4"/><text class="t-xs t-mono t-m" x="93" y="160" text-anchor="middle">22</text>
			<rect class="r-ctx-hi" x="118" y="140" width="38" height="32" rx="4"/><text class="t-xs t-mono t-b t-ctx" x="137" y="160" text-anchor="middle">780</text>
			<rect class="r-ctx" x="162" y="140" width="38" height="32" rx="4"/><text class="t-xs t-mono t-ink" x="181" y="160" text-anchor="middle">220</text>
			<text class="t-xs t-mono t-b t-ink" x="34" y="206">rock</text>
			<rect class="r-ctx" x="74" y="186" width="38" height="32" rx="4"/><text class="t-xs t-mono t-ink" x="93" y="206" text-anchor="middle">95</text>
			<rect class="tok-muted" x="118" y="186" width="38" height="32" rx="4"/><text class="t-xs t-mono t-m" x="137" y="206" text-anchor="middle">0</text>
			<rect class="tok-muted" x="162" y="186" width="38" height="32" rx="4"/><text class="t-xs t-mono t-m" x="181" y="206" text-anchor="middle">0</text>
			<text class="t-xs t-m" x="118" y="246" text-anchor="middle">高度稀疏 · |V|×|V|</text>
			<text class="t-xs t-m" x="118" y="264" text-anchor="middle">0 格占绝大多数</text>
			<rect class="r-model" x="274" y="48" width="366" height="68" rx="9"/>
			<text class="t-s t-b t-model" x="292" y="72">SGNS · 局部词对 Logistic 采样</text>
			<text class="t-xs t-mono t-ink" x="292" y="92">v_wᵀu_c* = PMI(w, c) − log k（一元噪声松弛）</text>
			<text class="t-xs t-m" x="292" y="108">不显式建矩阵 · 零共现负项推向 −∞</text>
			<rect class="r-ctx" x="274" y="132" width="366" height="68" rx="9"/>
			<text class="t-s t-b t-ctx" x="292" y="156">SPPMI + SVD · 显式硬截断低秩分解</text>
			<text class="t-xs t-mono t-ink" x="292" y="176">M_wc = max(PMI(w, c) − log k, 0) ≈ W Uᵀ</text>
			<text class="t-xs t-m" x="292" y="192">负值与零项硬截成 0 · 平方重建误差最优</text>
			<rect class="r-ok" x="274" y="216" width="366" height="68" rx="9"/>
			<text class="t-s t-b t-ok" x="292" y="240">GloVe · 非零项加权最小二乘回归</text>
			<text class="t-xs t-mono t-ink" x="292" y="260">f(X_ij)(w_iᵀw̃_j + b_i + b̃_j − log X_ij)²</text>
			<text class="t-xs t-m" x="292" y="276">仅遍历 X_ij &gt; 0 · 偏置吸收边缘频次</text>
			<rect class="zone" x="718" y="64" width="180" height="206" rx="9"/>
			<text class="t-xs t-b t-ink" x="808" y="88" text-anchor="middle">低秩乘积 W · Uᵀ</text>
			<rect class="r-ok" x="736" y="106" width="44" height="114" rx="5"/>
			<text class="t-xs t-b t-ok" x="758" y="158" text-anchor="middle">W</text>
			<text class="t-xs t-mono t-m" x="758" y="176" text-anchor="middle">|V|×d</text>
			<text class="t-s t-b t-m" x="794" y="164" text-anchor="middle">×</text>
			<rect class="r-obs" x="808" y="128" width="76" height="44" rx="5"/>
			<text class="t-xs t-b t-obs" x="846" y="148" text-anchor="middle">Uᵀ</text>
			<text class="t-xs t-mono t-m" x="846" y="164" text-anchor="middle">d×|V|</text>
			<text class="t-xs t-m" x="808" y="248" text-anchor="middle">d ≪ |V| 迫使词对耦合</text>
			<text class="t-xs t-m" x="34" y="316">三者共享同一原始共现统计，但在零项处理、误差权重与低秩约束上优化不同的数学对象</text>
		</svg>
	</div>
	<figcaption>示意：SGNS、SPPMI-SVD 与 GloVe 均源自词—上下文共现矩阵，但分别经由隐式二分类、显式截断分解与非零加权回归求得低秩词向量。</figcaption>
</figure>

---

## SGNS 理想内积推导

### 全局期望目标

记词 $w$ 的输入向量为 $v_w \in \mathbb{R}^d$、上下文 $c$ 的输出向量为 $u_c \in \mathbb{R}^d$，负样本数为 $k$，噪声分布为 $P_n(\cdot)$，$\sigma$ 为 Sigmoid 函数。将单对负采样目标累加到全部语料窗口，得到 SGNS 需要最大化的全局期望目标 [1][4][5]：

$$
\mathcal{L}_{\text{SGNS}} = \sum_{w \in \mathcal{V}} \sum_{c \in \mathcal{V}} \#(w, c) \left[ \log \sigma(v_w^\top u_c) + k \sum_{c_N \in \mathcal{V}} P_n(c_N) \log \sigma(-v_w^\top u_{c_N}) \right]
$$

交换第二项的求和顺序，利用 $\sum_{c} \#(w, c) = \#(w)$，可以把同一对 $(w, c)$ 对应的正项与负项合并：

$$
\mathcal{L}_{\text{SGNS}} = \sum_{w \in \mathcal{V}} \sum_{c \in \mathcal{V}} \left[ \#(w, c) \log \sigma(v_w^\top u_c) + k\, \#(w) P_n(c) \log \sigma(-v_w^\top u_c) \right]
$$

注意这里的 $\#(w)$ 是中心词 $w$ 实际参与生成的训练词对总数，经过动态窗口或高频子采样后，不一定严格等于原始文本词频 [1]。

### 闭式驻点与 PMI

暂时放开低秩维度限制，令标量 $x = v_w^\top u_c$ 对每对 $(w, c)$ 独立取值。当 $\#(w, c) > 0$ 且噪声系数 $k\, \#(w) P_n(c) > 0$ 时，对局部目标 $\ell_{wc}(x)$ 求导并置零（利用 $\frac{\mathrm{d}}{\mathrm{d}x}\log\sigma(x) = 1 - \sigma(x)$ 与 $\frac{\mathrm{d}}{\mathrm{d}x}\log\sigma(-x) = -\sigma(x)$）：

$$
\frac{\partial \ell_{wc}}{\partial x} = \#(w, c)\bigl(1 - \sigma(x)\bigr) - k\, \#(w) P_n(c)\, \sigma(x) = 0
$$

解得最优 Sigmoid 概率与对应的 Logit 闭式解：

$$
\sigma(x^*) = \frac{\#(w, c)}{\#(w, c) + k\, \#(w) P_n(c)},
\qquad
x^* = \log \frac{\#(w, c)}{k\, \#(w) P_n(c)}
$$

将训练词对的上下文边缘分布记为 $P(c) = \#(c) / |\mathcal{C}|$，代入 $\operatorname{PMI}(w, c)$ 的定义，立刻得到一般噪声分布下的精确关系：

$$
x^* = \operatorname{PMI}(w, c) - \log k + \log \frac{P(c)}{P_n(c)}
$$

当噪声分布恰好取作一元边缘分布 $P_n(c) = P(c)$ 时，最后一项为零，即得 Levy 与 Goldberg 给出的经典核心等式 [1]：

$$
v_w^\top u_c = \operatorname{PMI}(w, c) - \log k
$$

以具体数值验证：设语料总词对 $|\mathcal{C}| = 10\,000$，中心词出现 $\#(w) = 200$ 次，上下文出现 $\#(c) = 100$ 次，二者共现 $\#(w, c) = 20$ 次，负样本数 $k = 5$ 且取一元边缘噪声：

$$
\operatorname{PMI}(w, c) = \log \frac{20 \times 10\,000}{200 \times 100} = \log 10 \approx 2.303
$$

此时该词对的理想内积并非 $2.303$，而是向下平移 $\log 5 \approx 1.609$ 后的 $x^* \approx 0.693$。

### 噪声与低秩耦合

上述闭式推导隐藏着两条常被忽略的前提，直接决定工程解读的边界：

- **非一元噪声引入上下文相关偏移**：实际 word2vec 采用 $3/4$ 次幂平滑噪声 $P_n(c) \propto \#(c)^{3/4}$ [5]，此时修正项 $\log(P(c)/P_n(c))$ 随上下文词频变化，高频上下文获得更正的偏移、低频上下文获得更负的偏移，不再是全表统一的常数平移 $-\log k$ [1]。
- **有限维向量制造全局耦合**：真实训练的向量维度 $d$ 远小于 $|\mathcal{V}|$，矩阵 $W U^\top$ 的秩至多为 $d$，无法同时精确命中所有词对的 $x^*$。随机梯度下降在低秩约束下，会优先拟合共现计数 $\#(w, c)$ 更大的高频词对，并允许罕见词对承受更大偏差 [1][4]。

---

## SPPMI 截断与显式分解

### 负值截断的动机

对于从未在窗口中共现的词对（$\#(w, c) = 0$），SGNS 全局目标中的正项系数为零，局部损失简化为 $k\, \#(w) P_n(c) \log \sigma(-x)$。该函数在 $x \to -\infty$ 时单调趋近上确界 0，没有有限驻点；同样，直接计算 PMI 会把全部零共现格映射为 $-\infty$，且低于独立假设基线的偶发共现会产生大量负值。

若直接存储一张 $|\mathcal{V}| \times |\mathcal{V}|$ 的稠密非零矩阵，内存与分解开销都无法承受。因此 Levy 与 Goldberg 将平移后的 PMI 在零处硬截断，定义稀疏的显式目标矩阵 SPPMI [1]：

$$
\operatorname{SPPMI}_k(w, c) = \max\!\bigl(\operatorname{PMI}(w, c) - \log k,\; 0\bigr)
$$

截断既消除了 $-\infty$ 奇点，又保留了共现矩阵的天然稀疏性，使大词表的显式稀疏矩阵分解成为可能。

### SVD 与 SGNS 差异

对稀疏矩阵 $M_{wc} = \operatorname{SPPMI}_k(w, c)$ 执行截断奇异值分解（Truncated SVD）：

$$
M \approx W_d \Sigma_d U_d^\top,
\qquad
W = W_d \Sigma_d^{p},\quad U = U_d \Sigma_d^{1-p}
$$

其中 $\Sigma_d$ 为前 $d$ 个最大奇异值构成的对角阵，对称权重 $p = 0.5$ 在类比与词相似度评测中通常表现更稳健 [1]。

**显式 SPPMI-SVD 与 SGNS 优化的并不是同一个目标。** 两者存在两重结构性分歧：

- **负值处理不同**：若某词对的平移 PMI 等于 $-2$，SPPMI 会把它硬截断成 $0$，而 SGNS 仍在 Logistic 损失下保留负内积压力；即便把维度 $d$ 放大到满秩，拟合 $0$ 也不会变成拟合 $-2$。
- **误差权重不同**：截断 SVD 最小化的是全矩阵所有元素等权的 Frobenius 范数平方误差 $\|M - W U^\top\|_F^2$；SGNS 的二阶展开权重正比于词对观测计数 $\#(w, c)$，天然更看重高频正共现格的拟合精度。

因此，词向量空间涌现出的线性类比结构（如 $\vec{\text{king}} - \vec{\text{man}} + \vec{\text{woman}} \approx \vec{\text{queen}}$）可由共现对数比值的加减特性解释，但不能把 SGNS 直接等同于「在线跑了一遍 SPPMI 的 SVD」 [1]。

---

## GloVe 比值建模

### 概率比值推导

GloVe（Global Vectors）不经过负采样，而是从共现条件概率的**比值**直接推出内积目标 [2]。记词 $j$ 出现在词 $i$ 上下文中的全局共现次数为 $X_{ij}$，行和为 $X_i = \sum_k X_{ik}$，条件概率为 $P(j \mid i) = X_{ij} / X_i$。

原论文用热力学词汇 `ice` 与 `steam` 说明：单个条件概率容易被常用词本身的频率淹没，真正稳定编码语义区分度的是两个条件概率的比值（下表保留原论文 Table 1 的舍入值与报告比值；直接用舍入列相除会有微小尾差） [2]：

| 探测上下文词 $w_j$ | $P(j \mid \text{ice})$ | $P(j \mid \text{steam})$ | 比值 $P(j \mid \text{ice}) / P(j \mid \text{steam})$ | 语义区分力 |
| --- | --- | --- | --- | --- |
| `solid` | $1.9 \times 10^{-4}$ | $2.2 \times 10^{-5}$ | **8.9** | 强偏向 `ice` |
| `gas` | $6.6 \times 10^{-5}$ | $7.8 \times 10^{-4}$ | **$8.5 \times 10^{-2}$** | 强偏向 `steam` |
| `water` | $3.0 \times 10^{-3}$ | $2.2 \times 10^{-3}$ | $1.36$ | 两者均相关，比值近 1 |
| `fashion` | $1.7 \times 10^{-5}$ | $1.8 \times 10^{-5}$ | $0.96$ | 两者均无关，比值近 1 |

为了在向量空间中用线性差值直接编码这一比值，GloVe 要求正值连续函数 $F$ 满足：

$$
F\!\left((w_i - w_k)^\top \tilde{w}_j\right) = \frac{P(j \mid i)}{P(j \mid k)}
$$

若要求减法与除法同态（$F(a - b) = F(a) / F(b)$），自然导出指数函数 $F(a) = \exp(a)$（常数缩放系数吸收进向量参数），于是有：

$$
w_i^\top \tilde{w}_j = \log P(j \mid i) = \log X_{ij} - \log X_i
$$

为恢复中心词与上下文词之间的对称性，将仅依赖单个词的项 $\log X_i$ 吸收进标量偏置 $b_i$，并对称补入上下文偏置 $\tilde{b}_j$，得到 GloVe 的回归核心形式 [2]：

$$
w_i^\top \tilde{w}_j + b_i + \tilde{b}_j \approx \log X_{ij}
$$

### 加权回归与对比

由于 $\log 0$ 未定义，GloVe 的最终目标函数严格限制在非零共现集合 $X_{ij} > 0$ 上求和，并引入分段权重函数 $f(X_{ij})$ 压制极稀有共现噪音、同时给极高频共现封顶 [2]：

$$
J_{\text{GloVe}} = \sum_{\substack{1 \le i, j \le |\mathcal{V}| \\ X_{ij} > 0}} f(X_{ij}) \left(w_i^\top \tilde{w}_j + b_i + \tilde{b}_j - \log X_{ij}\right)^2
$$

$$
f(x) =
\begin{cases}
(x / x_{\max})^\alpha, & 0 < x < x_{\max} \\
1, & x \ge x_{\max}
\end{cases}
$$

原论文经验取值 $\alpha = 0.75$、$x_{\max} = 100$。例如共现 1 次的偶发词对权重仅为 $(1/100)^{0.75} \approx 0.032$，共现 100 次及以上的稳定搭配权重封顶为 $1.0$。

将三条矩阵分解线索放在同一坐标系下，可以一目了然地看清各自的取舍：

| 路线 | 优化形式 | 内积逼近的目标量 | 零共现项处理 | 误差加权方式 |
| --- | --- | --- | --- | --- |
| **SGNS** [1][5] | 滑动窗口词对 Logistic 二分类 | $\operatorname{PMI}(w, c) - \log k$（一元噪声松弛下） | 作为随机负例把内积推向负值 | 隐式按共现计数与噪声频次加权 |
| **SPPMI + SVD** [1] | 显式稀疏矩阵截断奇异值分解 | $\max(\operatorname{PMI}(w, c) - \log k,\; 0)$ | 硬截断为 $0$ 保留稀疏性 | 全矩阵元素等权平方误差 |
| **GloVe** [2] | 非零项带偏置加权最小二乘 | $\log X_{ij} - b_i - \tilde{b}_j$ | 直接排除出求和集合 | 分段幂函数 $f(X_{ij})$ 抑制低频、封顶高频 |

三条路线证明了一个共同结论：静态词向量的几何结构归根结底是对数共现统计的低秩压缩，而决定最终向量品质的，往往是噪声分布、截断方式、窗口宽度与低频加权这些看似细微的统计设定 [1][2]。

---

## 参考文献

- [1] [Levy & Goldberg (2014) · Neural Word Embedding as Implicit Matrix Factorization](https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization)：推导 SGNS 逐词对闭式解与平移 PMI 的关系，并提出显式 SPPMI 矩阵分解对照实验。
- [2] [Pennington, Socher & Manning (2014) · GloVe: Global Vectors for Word Representation](https://aclanthology.org/D14-1162/)：从共现条件概率比值导出对数双线性模型与非零加权最小二乘目标。
- [3] [Church & Hanks (1990) · Word Association Norms, Mutual Information, and Lexicography](https://aclanthology.org/J90-1003/)：最早将点互信息（PMI）引入语料库词汇关联度统计分析。
- [4] [Goldberg & Levy (2014) · word2vec Explained: Deriving Mikolov et al.'s Negative-Sampling Word-Embedding Method](https://arxiv.org/abs/1402.3722)：清晰拆解负采样目标如何从 Skip-gram Softmax 演化而来及其与 NCE 的区别。
- [5] [Mikolov et al. (2013) · Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546)：提出 SGNS 负采样及 $3/4$ 次幂平滑噪声分布的原始训练配方。
