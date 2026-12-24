---
pageClass: cs-article
---

# 前馈网络与门控激活

在每个 Transformer 层中，注意力子层负责沿序列维度搬运和汇聚上下文信息，紧随其后的**前馈网络（FFN，Feed-Forward Network）**则对每个位置独立执行非线性通道重组 [1]。在标准稠密解码器中，FFN 往往占据整层约三分之二的参数量与矩阵计算量，是模型存储静态知识与非线性表达能力的主要载体。

从原始两层感知机到现代主流的门控线性单元（SwiGLU / GeGLU），FFN 的演进围绕两个核心问题展开：**如何通过输入依赖的门控机制增强通道交互，以及如何理解升维—激活—降维背后的键值记忆结构** [2][3][4][5]。

---

## 标准逐位置前馈网络

对单个词元的隐藏向量 $x \in \mathbb{R}^{d_{\text{model}}}$，标准两层 FFN 先将其线性升维至宽中间层 $d_{\text{ff}}$，经逐元素非线性激活函数 $\phi$ 筛选后，再降维投影回模型宽度 [1]：

$$
\operatorname{FFN}(x) = W_2 \, \phi(W_1 x + b_1) + b_2
$$

其中 $W_1 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$、$W_2 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$，经典配置取扩展倍率 $d_{\text{ff}} = 4 d_{\text{model}}$。省略偏置项时，单层参数量为 $2 d_{\text{model}} d_{\text{ff}} = 8 d_{\text{model}}^2$。

「逐位置（Position-wise）」指同一层中所有序列位置共享同一套权重 $(W_1, W_2)$，且位置 $i$ 的输出仅取决于位置 $i$ 的当前向量，不在该子层内与其他位置直接交互。这并不意味着 FFN 缺乏上下文视野——进入 FFN 的 $x_i$ 刚刚经过注意力子层的上下文汇聚，FFN 的职责正是在高维特征空间内对这份融合后的表示做非线性提炼。若去掉非线性 $\phi$，连续两次矩阵乘会坍缩为单一线性变换 $W_2 W_1 x$，中间升维将失去意义。

---

## 门控线性单元与 SwiGLU

### 门控变体与双支通道流

早期 Transformer 使用 $\operatorname{ReLU}(a) = \max(0, a)$，随后广泛采用更平滑的 $\operatorname{GELU}(a) = a \Phi(a)$（其中 $\Phi$ 为标准正态累积分布函数）[2]。门控线性单元（GLU，Gated Linear Unit）进一步把单路激活拆成两条独立线性支路：一条经过非线性形成**输入依赖的动态门阀**，另一条保持线性特征，两者逐元素相乘后再降维输出 [3][4]：

$$
\operatorname{GatedFFN}(x) = W_o \Bigl(\phi(W_g x) \odot (W_u x)\Bigr)
$$

其中门投影 $W_g \in \mathbb{R}^{d_{\text{gate}} \times d_{\text{model}}}$、值投影 $W_u \in \mathbb{R}^{d_{\text{gate}} \times d_{\text{model}}}$、输出投影 $W_o \in \mathbb{R}^{d_{\text{model}} \times d_{\text{gate}}}$，$\odot$ 表示逐元素乘积。按门支路激活函数的不同，演化出三类常见变体 [4]：

| 名称 | 门支路函数 $\phi(a)$ | 结构特征 |
| --- | --- | --- |
| **GLU**[3] | $\sigma(a) = 1 / (1 + e^{-a})$ | 原始 Sigmoid 门控，输出落在 $(0, 1)$ 区间，易在两端梯度饱和 |
| **GeGLU**[4] | $\operatorname{GELU}(a) = a \Phi(a)$ | 平滑允许小幅负响应，缓解死神经元问题 |
| **SwiGLU**[4] | $\operatorname{SiLU}(a) = a \sigma(a)$ | 兼顾平滑非单调性与良好梯度流，成为现代大模型默认配置 |

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 344" role="img" aria-labelledby="ffn-t-glu ffn-d-glu">
			<title id="ffn-t-glu">标准 FFN 与 SwiGLU 双支门控通道流对比</title>
			<desc id="ffn-d-glu">上下双轨对比两种前馈结构在等参数预算下的通道数据流：上轨为标准 FFN，输入向量单路升维至 4 倍宽度经激活函数后直接降维回模型宽度；下轨为 SwiGLU，输入分叉为两条宽度约为 8/3 倍模型宽度的平行支路，上支经 SiLU 形成输入依赖门控系数，与下支线性特征在逐元素乘节点相乘调制后再经输出投影汇总，兼顾双线性交互与等参数效率。</desc>
			<defs>
				<marker id="ffn-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ffn-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ffn-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="24" y="28">01 · 标准 FFN（2 组投影：W₁、W₂，中间宽度 4d，总参数 8d²）</text>
			<path class="ln" d="M126 76 H204" marker-end="url(#ffn-ah)"/>
			<path class="ln" d="M356 76 H430" marker-end="url(#ffn-ah)"/>
			<path class="ln" d="M562 76 H636" marker-end="url(#ffn-ah)"/>
			<path class="ln-ok" d="M774 76 H818" marker-end="url(#ffn-ah-ok)"/>
			<rect class="r-ctx" x="24" y="52" width="100" height="48" rx="7"/>
			<text class="t-xs t-b t-ctx" x="74" y="72" text-anchor="middle">输入 x</text>
			<text class="t-xs t-mono t-m" x="74" y="90" text-anchor="middle">宽 d</text>
			<rect class="r-model" x="208" y="48" width="146" height="56" rx="7"/>
			<text class="t-xs t-b t-model" x="281" y="72" text-anchor="middle">升维 W₁x</text>
			<text class="t-xs t-mono t-m" x="281" y="90" text-anchor="middle">d → 4d（键匹配）</text>
			<rect class="r-obs" x="434" y="52" width="126" height="48" rx="7"/>
			<text class="t-xs t-b t-obs" x="497" y="72" text-anchor="middle">非线性 φ</text>
			<text class="t-xs t-m" x="497" y="90" text-anchor="middle">ReLU / GELU</text>
			<rect class="r-model" x="640" y="48" width="132" height="56" rx="7"/>
			<text class="t-xs t-b t-model" x="706" y="72" text-anchor="middle">降维 W₂</text>
			<text class="t-xs t-mono t-m" x="706" y="90" text-anchor="middle">4d → d（值合成）</text>
			<rect class="r-ok" x="822" y="52" width="74" height="48" rx="7"/>
			<text class="t-xs t-b t-ok" x="859" y="72" text-anchor="middle">输出 y</text>
			<text class="t-xs t-mono t-m" x="859" y="90" text-anchor="middle">宽 d</text>
			<line class="ln-soft dash" x1="24" y1="126" x2="896" y2="126"/>
			<text class="t-kicker t-model" x="24" y="154">02 · SwiGLU 门控前馈（3 组投影：W_g、W_u、W_o，等参数宽度 d_gate = 8d / 3，总参数 8d²）</text>
			<path class="ln" d="M126 244 C162 244 162 198 198 198" marker-end="url(#ffn-ah)"/>
			<path class="ln" d="M126 244 C162 244 162 290 198 290" marker-end="url(#ffn-ah)"/>
			<path class="ln-model" d="M342 198 H398" marker-end="url(#ffn-ah-mod)"/>
			<path class="ln-model" d="M510 198 C544 198 548 232 564 238" marker-end="url(#ffn-ah-mod)"/>
			<path class="ln" d="M342 290 C490 290 546 270 564 252" marker-end="url(#ffn-ah)"/>
			<path class="ln" d="M600 244 H640" marker-end="url(#ffn-ah)"/>
			<path class="ln-ok" d="M776 244 H818" marker-end="url(#ffn-ah-ok)"/>
			<rect class="r-ctx" x="24" y="220" width="100" height="48" rx="7"/>
			<text class="t-xs t-b t-ctx" x="74" y="240" text-anchor="middle">输入 x</text>
			<text class="t-xs t-mono t-m" x="74" y="258" text-anchor="middle">宽 d</text>
			<rect class="r-exec" x="202" y="174" width="138" height="48" rx="7"/>
			<text class="t-xs t-b t-exec" x="271" y="194" text-anchor="middle">门支路 W_g x</text>
			<text class="t-xs t-mono t-m" x="271" y="212" text-anchor="middle">d → 8d/3</text>
			<rect class="r-obs" x="402" y="174" width="106" height="48" rx="7"/>
			<text class="t-xs t-b t-obs" x="455" y="194" text-anchor="middle">SiLU(a)</text>
			<text class="t-xs t-mono t-m" x="455" y="212" text-anchor="middle">a · σ(a)</text>
			<rect class="r-ctx-hi" x="202" y="266" width="138" height="48" rx="7"/>
			<text class="t-xs t-b t-ctx" x="271" y="286" text-anchor="middle">值支路 W_u x</text>
			<text class="t-xs t-mono t-m" x="271" y="304" text-anchor="middle">线性特征 8d/3</text>
			<circle class="r-model" cx="580" cy="244" r="18"/>
			<text class="t-lg t-b t-model" x="580" y="249" text-anchor="middle">⊙</text>
			<rect class="r-model" x="644" y="216" width="130" height="56" rx="7"/>
			<text class="t-xs t-b t-model" x="709" y="240" text-anchor="middle">降维 W_o</text>
			<text class="t-xs t-mono t-m" x="709" y="258" text-anchor="middle">8d/3 → d</text>
			<rect class="r-ok" x="822" y="220" width="74" height="48" rx="7"/>
			<text class="t-xs t-b t-ok" x="859" y="240" text-anchor="middle">输出 y</text>
			<text class="t-xs t-mono t-m" x="859" y="258" text-anchor="middle">宽 d</text>
		</svg>
	</div>
	<figcaption>示意：标准 FFN 通过单路升维与激活提取特征；SwiGLU 在等参数预算下把中间宽度调至 8d/3 并引入双支逐元素乘积，实现输入依赖的二阶通道调制。</figcaption>
</figure>

### 等参数宽度与双线性算例

由于门控结构包含三组权重矩阵（总参数 $3 d_{\text{model}} d_{\text{gate}}$），在相同中间宽度下会比两投影 FFN 多出 $50\%$ 参数与计算。为了在公平预算下比较表达效率，令 $3 d_{\text{model}} d_{\text{gate}} = 8 d_{\text{model}}^2$，得到经典等参数中间宽度 [4]：

$$
d_{\text{gate}} = \frac{8}{3} d_{\text{model}} \approx 2.67 \, d_{\text{model}}
$$

实践中通常会将该数值向上取整至硬件友好的倍数（如 $128$ 或 $256$ 的整数倍）。实证表明，在匹配总参数与浮点计算量的条件下，SwiGLU 与 GeGLU 持续优于标准 ReLU 和 GELU 前馈层 [4]。

通过一个二维手算例子可以直观看到门控的调制机理：设对某个输入向量，门支路输出 $a = W_g x = (0, 2)$，值支路输出 $b = W_u x = (3, -1)$。经 $\operatorname{SiLU}$ 变换：

$$
\operatorname{SiLU}(0) = 0, \qquad \operatorname{SiLU}(2) = \frac{2}{1 + e^{-2}} \approx 1.762
$$

两支路逐元素相乘得到 $u = (0 \cdot 3,\; 1.762 \cdot (-1)) = (0,\; -1.762)$。可以看到，第一通道尽管值支路响应高达 $3$，仍被门阀彻底关闭；第二通道则因门值大于 $1$ 而被反向放大。**SwiGLU 的门值既非概率也无 $[0, 1]$ 上下界**，它本质上构成关于输入 $x$ 的双线性乘性交互。求导可见两支路梯度互为系数：

$$
\frac{\partial u_i}{\partial a_i} = \phi'(a_i) b_i, \qquad \frac{\partial u_i}{\partial b_i} = \phi(a_i)
$$

门支路与特征支路在反向传播中相互调制，使网络能够按当前上下文精细筛选被激活的特征维度。

---

## 键值记忆视角

除了将其视为通用非线性函数逼近器，另一条富有洞见的理解框架把 FFN 视作**未归一化的神经网络键值记忆（Key-Value Memory）**[5]。将第一层矩阵 $W_1$ 按行拆为 $d_{\text{ff}}$ 个记忆键向量 $k_1, \ldots, k_{d_{\text{ff}}} \in \mathbb{R}^{d_{\text{model}}}$，将第二层矩阵 $W_2$ 按列拆为 $d_{\text{ff}}$ 个对应的值向量 $v_1, \ldots, v_{d_{\text{ff}}} \in \mathbb{R}^{d_{\text{model}}}$，标准 FFN 可以精确改写为：

$$
\operatorname{FFN}(x) = \sum_{j=1}^{d_{\text{ff}}} \phi(k_j^\top x) \, v_j
$$

这一形式与注意力机制高度同构，但服务于截然不同的记忆维度：

| 对比维度 | 自注意力（Self-Attention） | 前馈网络（FFN） |
| --- | --- | --- |
| **记忆来源** | 当前输入序列中的动态上下文词元（工作记忆） | 训练期固化在权重矩阵 $W_1, W_2$ 中的参数（长期知识记忆） |
| **匹配与激活** | $q^\top k_j$ 经 $\operatorname{softmax}$ 竞争归一化，总和恒为 $1$ | $k_j^\top x$ 经独立非线性或门控激发，各槽位可同时稀疏激活 |
| **记忆容量尺度** | 随上下文长度 $n$ 动态扩展 | 由中间宽度 $d_{\text{ff}}$ 与层数决定，也是混合专家（MoE）扩容的核心标的 |

实证研究表明，浅层 FFN 的记忆键往往响应浅层词法与局部短语模式，而深层 FFN 的键倾向匹配抽象语义与事实属性，对应的值向量则直接向残差流注入指向目标词元的概率偏移 [5]。这也解释了为何在大模型扩容时，将稠密 FFN 拆分为多个条件激活专家能够大幅增加知识容量而不成比例拉高单词元计算量。

---

## 参考文献

- [1] [Vaswani et al. (2017) Attention Is All You Need](https://arxiv.org/abs/1706.03762)：确立 Transformer 中逐位置两层前馈网络标准结构。
- [2] [Hendrycks & Gimpel (2016) Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415)：提出平滑概率门控式激活函数 GELU。
- [3] [Dauphin et al. (2017) Language Modeling with Gated Convolutional Networks](https://arxiv.org/abs/1612.08083)：提出门控线性单元（GLU）以双支乘性交互增强序列建模表达。
- [4] [Shazeer (2020) GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)：提出 SwiGLU 与 GeGLU 变体并确立 $d_{\text{gate}} = \frac{8}{3}d_{\text{model}}$ 的等参数对比方法。
- [5] [Geva et al. (2021) Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913)：揭示 FFN 两层权重矩阵与键值记忆槽之间的数学同构及层次语义分工。
