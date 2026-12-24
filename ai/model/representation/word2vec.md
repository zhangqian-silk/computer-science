---
pageClass: cs-article
---

# word2vec

word2vec 将词表示学习的重心从昂贵的整句联合概率建模转向高效的局部共现预测，从而在数十亿词规模语料上训练出可复用的静态词向量 [1][2]。理解其设计必须把两条正交轴分开：**预测结构**（CBOW 与 Skip-gram）决定输入与监督目标的方向，**训练近似**（负采样与分层 Softmax）决定如何规避全词表归一化开销，二者不可混列为四种并列模型。

---

## 窗口与高频子采样

给定长度为 $T$ 的分词序列 $w_1, w_2, \ldots, w_T$，以中心位置 $t$ 和窗口半径 $m$ 截取局部上下文多重集：

$$
\mathcal{C}_t = [w_{t-m}, \ldots, w_{t-1}, w_{t+1}, \ldots, w_{t+m}]
$$

窗口碰到句首或句尾时自动截断。以短句「猫 喜欢 吃 鱼」且 $m = 1$ 为例，两种结构从同一窗口提取出的监督样本截然不同：

| 中心词 $w_t$ | 上下文 $\mathcal{C}_t$ | CBOW 训练样本 | Skip-gram 训练样本 |
| --- | --- | --- | --- |
| `喜欢` | `[猫, 吃]` | `[猫, 吃] → 喜欢` | `(喜欢, 猫)`、`(喜欢, 吃)` |
| `吃` | `[喜欢, 鱼]` | `[喜欢, 鱼] → 吃` | `(吃, 喜欢)`、`(吃, 鱼)` |

$\mathcal{C}_t$ 按出现位置保留重复词而非去重集合——同一个词在窗口两侧各出现一次，就会贡献两次特征或两个训练对。原始实现还会在每个中心位置动态随机采样实际窗口半径 $m' \in \{1, \ldots, m\}$，使距离更近的词以更高概率形成监督对，相当于施加了隐式距离加权 [1]。

极高频功能词（如「的」「the」「in」）贡献海量低信息共现对。word2vec 在构造窗口前按词频执行**高频子采样**，以概率 $P_{\text{discard}}(w)$ 随机丢弃语料中的词 $w$ [2]：

$$
P_{\text{discard}}(w) = \max\!\left(0,\; 1 - \sqrt{\frac{t}{f(w)}}\right)
$$

其中 $f(w)$ 为词 $w$ 在语料中的相对出现频率，$t$ 为频率阈值（原论文取 $t = 10^{-5}$）。例如某功能词频率 $f(w) = 0.01$ 时，丢弃概率高达 $1 - \sqrt{10^{-5}/10^{-2}} \approx 96.8\%$；而低频词 $f(w) \le 10^{-5}$ 则完全保留。子采样不仅把训练速度提升数倍，还移除了夹在实词之间的高频虚词，实质上拓宽了有效语义窗口并显著改善稀有词表示质量 [2]。

---

## CBOW 与 Skip-gram 架构

### 两种监督方向

设词表为 $\mathcal{V}$，每个词 $w \in \mathcal{V}$ 拥有输入向量 $v_w \in \mathbb{R}^d$ 与输出向量 $u_w \in \mathbb{R}^d$。

**连续词袋模型（CBOW，Continuous Bag-of-Words）**先将上下文词的输入向量求均值得到隐藏状态 $h_t$，再以全词表 Softmax 预测中心词 $w_t$ [1]：

$$
h_t = \frac{1}{|\mathcal{C}_t|} \sum_{w \in \mathcal{C}_t} v_w,
\qquad
P(w_t \mid \mathcal{C}_t) = \frac{\exp(u_{w_t}^\top h_t)}{\sum_{w \in \mathcal{V}} \exp(u_w^\top h_t)}
$$

**跳字模型（Skip-gram）**反转监督方向：输入单个中心词 $w_t$，独立预测窗口内的每一个上下文词 $w_{t+j}$，最大化整段语料的对数似然 [1]：

$$
\max_{\theta} \sum_{t=1}^{T} \sum_{\substack{-m \le j \le m \\ j \ne 0,\; 1 \le t+j \le T}} \log P(w_{t+j} \mid w_t),
\qquad
P(w_o \mid w_c) = \frac{\exp(u_{w_o}^\top v_{w_c})}{\sum_{w \in \mathcal{V}} \exp(u_w^\top v_{w_c})}
$$

两者在吞吐与稀有词敏感度上形成互补：

| 架构 | 输入形式 | 预测目标 | 每窗口梯度次数 | 核心权衡 |
| --- | --- | --- | --- | --- |
| **CBOW** | 多个上下文词向量均值 | 单个中心词 | 1 次 | 平均操作抹平词序并稀释稀有词贡献，但训练快、高频词收敛稳 |
| **Skip-gram** | 单个中心词向量 | 窗口内每个上下文词 | 最多 $2m$ 次 | 训练对数量成倍增加、计算更慢，但稀有词每次出现可获多次独立监督 |

### 双架构对称对比

在相同的窗口半径下，CBOW 与 Skip-gram 共享同一套局部语境边界，差别仅在于信息流向的汇聚与发散：CBOW 将多个邻词压成一个均值向量再做单次判别，Skip-gram 则由中心词一分为多地逐一预测周围邻居。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 324" role="img" aria-labelledby="w2v-t-arch w2v-d-arch">
			<title id="w2v-t-arch">CBOW 多对一汇聚与 Skip-gram 一对多发散双架构对称对比</title>
			<desc id="w2v-d-arch">左右对称双面板锁定同一水平行坐标：左侧 CBOW 将上下文词 w_{t-2}、w_{t-1}、w_{t+1}、w_{t+2} 的输入向量汇聚至均值池化节点 h_t，经输出投影预测唯一中心词 w_t；右侧 Skip-gram 反向从单个中心词输入向量 v_{w_t} 出发，向四个方向独立发散预测全部上下文词，直观呈现二者样本数与稀有词梯度密度的差异。</desc>
			<defs>
				<marker id="w2v-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="w2v-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="w2v-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="420" height="292" rx="10"/>
			<text class="t-kicker t-ctx" x="34" y="40">CBOW · 上下文汇聚预测中心词（多对一）</text>
			<path class="ln-ctx" d="M114 82 C154 82 154 148 188 154" marker-end="url(#w2v-ah-ctx)"/>
			<path class="ln-ctx" d="M114 134 C150 134 156 158 188 160" marker-end="url(#w2v-ah-ctx)"/>
			<path class="ln-ctx" d="M114 190 C150 190 156 168 188 166" marker-end="url(#w2v-ah-ctx)"/>
			<path class="ln-ctx" d="M114 242 C154 242 154 176 188 172" marker-end="url(#w2v-ah-ctx)"/>
			<path class="ln-ok" d="M276 162 H324" marker-end="url(#w2v-ah-ok)"/>
			<rect class="r-user" x="34" y="64" width="78" height="36" rx="6"/><text class="t-xs t-mono t-b t-user" x="73" y="86" text-anchor="middle">w_(t-2)</text>
			<rect class="r-user" x="34" y="116" width="78" height="36" rx="6"/><text class="t-xs t-mono t-b t-user" x="73" y="138" text-anchor="middle">w_(t-1)</text>
			<rect class="r-user" x="34" y="172" width="78" height="36" rx="6"/><text class="t-xs t-mono t-b t-user" x="73" y="194" text-anchor="middle">w_(t+1)</text>
			<rect class="r-user" x="34" y="224" width="78" height="36" rx="6"/><text class="t-xs t-mono t-b t-user" x="73" y="246" text-anchor="middle">w_(t+2)</text>
			<rect class="r-ctx-hi" x="192" y="128" width="84" height="68" rx="9"/>
			<text class="t-xs t-b t-ctx" x="234" y="156" text-anchor="middle">均值池化</text>
			<text class="t-xs t-mono t-m" x="234" y="176" text-anchor="middle">hₜ = mean</text>
			<rect class="r-ok" x="328" y="138" width="88" height="48" rx="8"/>
			<text class="t-xs t-mono t-b t-ok" x="372" y="160" text-anchor="middle">wₜ</text>
			<text class="t-xs t-m" x="372" y="176" text-anchor="middle">1 次预测</text>
			<text class="t-xs t-m" x="34" y="290">单次前向平滑上下文，吞吐高但忽略词序</text>
			<rect class="zone" x="464" y="16" width="420" height="292" rx="10"/>
			<text class="t-kicker t-model" x="482" y="40">SKIP-GRAM · 中心词发散预测上下文（一对多）</text>
			<path class="ln-model" d="M572 162 H618" marker-end="url(#w2v-ah-mod)"/>
			<path class="ln-model" d="M706 154 C742 148 742 82 782 82" marker-end="url(#w2v-ah-mod)"/>
			<path class="ln-model" d="M706 160 C740 158 746 134 782 134" marker-end="url(#w2v-ah-mod)"/>
			<path class="ln-model" d="M706 166 C740 168 746 190 782 190" marker-end="url(#w2v-ah-mod)"/>
			<path class="ln-model" d="M706 172 C742 176 742 242 782 242" marker-end="url(#w2v-ah-mod)"/>
			<rect class="r-user" x="482" y="138" width="88" height="48" rx="8"/>
			<text class="t-xs t-mono t-b t-user" x="526" y="160" text-anchor="middle">wₜ</text>
			<text class="t-xs t-m" x="526" y="176" text-anchor="middle">中心词</text>
			<rect class="r-model" x="622" y="128" width="84" height="68" rx="9"/>
			<text class="t-xs t-b t-model" x="664" y="156" text-anchor="middle">查表映射</text>
			<text class="t-xs t-mono t-m" x="664" y="176" text-anchor="middle">v_(wₜ)</text>
			<rect class="r-ok" x="786" y="64" width="78" height="36" rx="6"/><text class="t-xs t-mono t-b t-ok" x="825" y="86" text-anchor="middle">w_(t-2)</text>
			<rect class="r-ok" x="786" y="116" width="78" height="36" rx="6"/><text class="t-xs t-mono t-b t-ok" x="825" y="138" text-anchor="middle">w_(t-1)</text>
			<rect class="r-ok" x="786" y="172" width="78" height="36" rx="6"/><text class="t-xs t-mono t-b t-ok" x="825" y="194" text-anchor="middle">w_(t+1)</text>
			<rect class="r-ok" x="786" y="224" width="78" height="36" rx="6"/><text class="t-xs t-mono t-b t-ok" x="825" y="246" text-anchor="middle">w_(t+2)</text>
			<text class="t-xs t-m" x="482" y="290">每窗生成 2m 个独立词对，稀有词梯度更充分</text>
		</svg>
	</div>
	<figcaption>示意：CBOW 将多个上下文词向量求均值后预测中心词，Skip-gram 由单个中心词分别预测窗口内每个邻居。</figcaption>
</figure>

---

## 负采样与分层 Softmax

完整 Softmax 的分母必须遍历整个词表 $\mathcal{V}$，单步训练代价为 $O(|\mathcal{V}| d)$。当词表达到数十万乃至上百万词时，每步更新几乎全部消耗在归一化分母上。word2vec 给出两套降低单步复杂度的替代方案 [2]。

### 负采样与单步梯度

负采样（Negative Sampling，与 Skip-gram 组合简称 SGNS）直接放弃全词表多分类，将每个真实共现词对 $(w_c, w_o)$ 改写为 $1$ 个正例与 $k$ 个随机噪声负例的二分类判别损失 [2]：

$$
\ell(w_c, w_o) = -\log \sigma(s^+) - \sum_{i=1}^{k} \log \sigma(-s_i^-)
$$

其中 $\sigma(z) = 1 / (1 + e^{-z})$ 为 Sigmoid 函数，$s^+ = u_{w_o}^\top v_{w_c}$ 为正词对内积得分，$s_i^- = u_{w_i}^\top v_{w_c}$ 为第 $i$ 个噪声词对的内积得分，噪声词 $w_i$ 独立采自平滑一元分布：

$$
P_n(w) = \frac{C(w)^{3/4}}{\sum_{w' \in \mathcal{V}} C(w')^{3/4}}
$$

指数 $3/4$ 在保持高频词覆盖与抬升低频词曝光之间取得折中 [2]。每一步只需更新中心词、1 个正上下文词与 $k$ 个负词（常取 $k \in [5, 20]$），单步计算量从 $O(|\mathcal{V}| d)$ 降至 $O((k+1) d)$。

对正负内积得分及中心词向量 $v_{w_c}$ 分别求偏导，可得一步更新的精确力学方向：

$$
\frac{\partial \ell}{\partial s^+} = \sigma(s^+) - 1,
\qquad
\frac{\partial \ell}{\partial s_i^-} = \sigma(s_i^-)
$$

$$
\frac{\partial \ell}{\partial v_{w_c}} = \bigl(\sigma(s^+) - 1\bigr) u_{w_o} + \sum_{i=1}^{k} \sigma(s_i^-) u_{w_i}
$$

取具体数值验证：假设初始化阶段所有内积都接近 $0$，则 $\sigma(0) = 0.5$。对正样本（「吃」，「鱼」），$\partial \ell / \partial s^+ = -0.5$，梯度下降沿 $+0.5\, u_{\text{鱼}}$ 方向把 $v_{\text{吃}}$ 拉向 $u_{\text{鱼}}$；对负样本「桌子」与「天空」，$\partial \ell / \partial s_i^- = +0.5$，梯度下降沿 $-0.5\, u_{\text{桌子}}$ 与 $-0.5\, u_{\text{天空}}$ 方向把 $v_{\text{吃}}$ 推离噪声输出向量。随着大量窗口反复拉近共现邻居、推离随机噪声，共享相似上下文的词自然汇聚到同一方向。

**负采样改变的是优化目标本身，而不是精确近似完整 Softmax。** 第一，采样到的负词可能在语料其他位置与中心词真实共现，二分类标签只区分「本次数据词对」与「本次噪声抽样」；第二，Sigmoid 输出不是词表上的归一化概率分布，不能将多步 Sigmoid 乘积当作句子困惑度（PPL）报告；第三，在逐词对内积独立且噪声等于边缘分布的松弛条件下，SGNS 的理想最优内积等于平移点互信息 $v_w^\top u_c = \operatorname{PMI}(w, c) - \log k$ [3]。

### 分层 Softmax

分层 Softmax（Hierarchical Softmax）保留严格的归一化概率分布定义，将全部 $|\mathcal{V}|$ 个词组织成一棵以词频构建的霍夫曼（Huffman）二叉树，词本身位于叶子节点，内部节点各携带一条参数向量 [2][4]。

预测目标词 $w$ 等价于从根节点出发，沿唯一路径 $n(w, 1), \ldots, n(w, L(w))$ 连续完成 $L(w) - 1$ 次二分类左右转向决策：

$$
P(w \mid v_{w_c}) = \prod_{j=1}^{L(w)-1} \sigma\!\left(\llbracket n(w, j+1) = \text{ch}(n(w, j)) \rrbracket \cdot u'_{n(w, j)}{}^\top v_{w_c}\right)
$$

其中 $\llbracket \cdot \rrbracket \in \{+1, -1\}$ 标识下一步走向左子还是右子，$u'_{n(w, j)}$ 为路径上第 $j$ 个内部节点的向量。因为每个内部节点两分支概率和恒为 1，全部叶子概率之和严格等于 1。高频词在霍夫曼树中位于更浅路径，单步平均计算量由 $O(|\mathcal{V}| d)$ 降为 $O(d \log |\mathcal{V}|)$。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 290" role="img" aria-labelledby="w2v-t-grad w2v-d-grad">
			<title id="w2v-t-grad">负采样的向量推拉力学与分层 Softmax 的霍夫曼树路径路由</title>
			<desc id="w2v-d-grad">左侧展示 SGNS 单步梯度力学：中心词向量 v_吃 在正样本吸引力 (1-σ(s+))u_鱼 作用下向右上方靠近，同时被两个随机噪声词 u_桌子 与 u_天空 以排斥力 σ(s-)u_i 推离，单步仅更新 k+1 个向量；右侧展示分层 Softmax 的霍夫曼二叉树结构，预测目标词仅沿高亮的左-右-左路径计算 3 次内部节点二分类，将全词表扫描降为对数深度。</desc>
			<defs>
				<marker id="w2v-g-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="w2v-g-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="w2v-g-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="420" height="258" rx="10"/>
			<text class="t-kicker t-ok" x="34" y="40">NEGATIVE SAMPLING · 单步 O(k+1) 向量推拉</text>
			<line class="ln-ok" x1="210" y1="156" x2="318" y2="92" marker-end="url(#w2v-g-ok)"/>
			<line class="ln-bd dash" x1="210" y1="156" x2="108" y2="106" marker-end="url(#w2v-g-bd)"/>
			<line class="ln-bd dash" x1="210" y1="156" x2="122" y2="216" marker-end="url(#w2v-g-bd)"/>
			<circle class="r-model" cx="210" cy="156" r="24"/>
			<text class="t-xs t-b t-model" x="210" y="160" text-anchor="middle">v_吃</text>
			<circle class="r-ok" cx="348" cy="80" r="24"/>
			<text class="t-xs t-b t-ok" x="348" y="84" text-anchor="middle">u_鱼</text>
			<circle class="r-bd" cx="84" cy="96" r="22"/>
			<text class="t-xs t-b t-bd" x="84" y="100" text-anchor="middle">u_桌子</text>
			<circle class="r-bd" cx="98" cy="226" r="22"/>
			<text class="t-xs t-b t-bd" x="98" y="230" text-anchor="middle">u_天空</text>
			<text class="t-xs t-ok t-sb" x="262" y="108">拉近 +(1−σ)</text>
			<text class="t-xs t-bd" x="144" y="114">推远</text>
			<text class="t-xs t-bd" x="150" y="210">推远 −σ</text>
			<text class="t-xs t-m" x="34" y="256">非归一化二分类目标，不构成词表概率分布</text>
			<rect class="zone" x="464" y="16" width="420" height="258" rx="10"/>
			<text class="t-kicker t-ctx" x="482" y="40">HIERARCHICAL SOFTMAX · 霍夫曼树 O(log|V|)</text>
			<line class="ln-model" x1="674" y1="78" x2="594" y2="128" marker-end="url(#w2v-g-mod)"/>
			<line class="ln-soft" x1="674" y1="78" x2="754" y2="128"/>
			<line class="ln-soft" x1="594" y1="148" x2="534" y2="194"/>
			<line class="ln-model" x1="594" y1="148" x2="654" y2="194" marker-end="url(#w2v-g-mod)"/>
			<line class="ln-model" x1="654" y1="214" x2="616" y2="240" marker-end="url(#w2v-g-mod)"/>
			<line class="ln-soft" x1="654" y1="214" x2="704" y2="240"/>
			<circle class="r-model" cx="674" cy="70" r="14"/><text class="t-xs t-mono t-b t-model" x="674" y="74" text-anchor="middle">n₁</text>
			<circle class="r-model" cx="594" cy="138" r="14"/><text class="t-xs t-mono t-b t-model" x="594" y="142" text-anchor="middle">n₂</text>
			<circle class="tok-muted" cx="754" cy="138" r="14"/><text class="t-xs t-m" x="754" y="142" text-anchor="middle">高频</text>
			<circle class="tok-muted" cx="534" cy="204" r="14"/><text class="t-xs t-m" x="534" y="208" text-anchor="middle">叶</text>
			<circle class="r-model" cx="654" cy="204" r="14"/><text class="t-xs t-mono t-b t-model" x="654" y="208" text-anchor="middle">n₃</text>
			<rect class="r-ok" x="576" y="236" width="66" height="24" rx="5"/><text class="t-xs t-b t-ok" x="609" y="252" text-anchor="middle">目标词 w</text>
			<circle class="tok-muted" cx="712" cy="248" r="11"/>
			<text class="t-xs t-model t-sb" x="616" y="96">左 σ</text>
			<text class="t-xs t-model t-sb" x="642" y="170">右 1−σ</text>
			<text class="t-xs t-m" x="748" y="206">路径概率连乘</text>
			<text class="t-xs t-m" x="748" y="224">∑ P(w) 严格 = 1</text>
		</svg>
	</div>
	<figcaption>示意：负采样用 k+1 次向量推拉替代全词表归一化，分层 Softmax 沿霍夫曼树路径连乘二分类概率保持严格分布归一化。</figcaption>
</figure>

---

## 两套参数与边界

word2vec 训练过程中同时维护输入矩阵（词作为条件时的向量 $v_w$）与输出矩阵（词作为预测目标时的向量 $u_w$）。即使词表完全相同，两套参数也承担不同角色，并不要求逐行相等。

更重要的是，训练目标只约束两套向量的内积 $u_c^\top v_w$。对任意可逆线性变换矩阵 $A \in \mathbb{R}^{d \times d}$，做同步变换：

$$
v'_w = A v_w,
\qquad
u'_c = A^{-\top} u_c
$$

所有词对内积严格保持不变（$u'_c{}^\top v'_w = u_c^\top A^{-1} A v_w = u_c^\top v_w$），但单套空间内的欧氏距离与余弦夹角却会被 $A$ 拉伸或旋转。因此导出词向量前必须明确选用策略——工程上通常直接导出输入矩阵 $v_w$，或在相似度任务中取两套向量的和 $v_w + u_w$（等价于综合条件与目标两个视角的对称表示），并对导出向量做 $L_2$ 归一化以支持点积近邻检索。

在应用边界上，word2vec 结构紧凑、CPU 即可高效训练与查表，适合轻量级领域词表以及电商/推荐中的序列化行为嵌入（如 item2vec）。同时它有四项固有局限：

- **一词多义坍缩**：同一词形在所有语境中共用唯一静态向量，无法随句子语义动态切换。
- **未登录词盲区**：封闭词表无法直接编码训练期未见词（FastText 通过将词拆解为字符 $n$-gram 向量求和来缓解这一问题 [5]）。
- **忽略词序与长程结构**：滑动窗口只统计局部词袋共现，无法分辨主宾互换或否定修饰。
- **继承语料偏差**：词频分布、采样噪声与数据偏见会直接刻进向量几何结构中，类比线性关系（如 $\vec{\text{king}} - \vec{\text{man}} + \vec{\text{woman}} \approx \vec{\text{queen}}$）属于局部统计涌现的经验性质，并非损失函数的显式代数约束 [1][3]。

---

## 参考文献

- [1] [Mikolov et al. (2013) · Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)：提出 CBOW 与 Skip-gram 两种局部上下文词向量架构及词类比评估基准。
- [2] [Mikolov et al. (2013) · Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546)：引入负采样（含 $3/4$ 次幂噪声分布）、分层 Softmax 与高频词子采样机制。
- [3] [Levy & Goldberg (2014) · Neural Word Embedding as Implicit Matrix Factorization](https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization)：证明 SGNS 在松弛条件下隐式分解平移点互信息矩阵，揭示负采样与共现统计的数学联系。
- [4] [Morin & Bengio (2005) · Hierarchical Probabilistic Neural Network Language Model](https://proceedings.mlr.press/r5/morin05a.html)：提出基于二叉树的分层 Softmax 以将词表输出层复杂度由线性降至对数级。
- [5] [Bojanowski et al. (2017) · Enriching Word Vectors with Subword Information](https://aclanthology.org/Q17-1010/)：FastText 通过字符 $n$-gram 子词求和扩展 Skip-gram，解决形态丰富语言与未登录词表示问题。
