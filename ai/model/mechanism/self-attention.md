---
pageClass: cs-article
---

# Self-Attention

当注意力机制的查询、键与值全部投影自同一条输入序列时，模型便获得在序列内部任意两位置间直接交换信息的能力。**自注意力**（Self-Attention）中的「Self」限定的是数据来源同一性，既不意味着每个词元只读取自身，也不意味着三组投影共享权重 [1]。

经过一层自注意力，每个位置的静态词向量都会融合全局或前缀上下文，转化为依赖语境的动态表示。围绕这一过程，核心问题集中在四处：单头与多头投影结构、可见性与因果掩码、排列等变性与感受野，以及 $O(n^2 d)$ 的复杂度边界。

---

## 单头与多头自注意力

设输入序列表示为 $X \in \mathbb{R}^{n \times d_{\text{model}}}$，其中 $n$ 为序列长度，$d_{\text{model}}$ 为隐藏维度。单头自注意力先用三组独立权重矩阵 $W^Q, W^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$ 与 $W^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$ 将同一输入映射到三个语义空间：

$$
Q = X W^Q, \qquad K = X W^K, \qquad V = X W^V
$$

再按缩放点积与掩码矩阵 $M \in \{0, -\infty\}^{n \times n}$ 计算输出序列 $H \in \mathbb{R}^{n \times d_v}$ [1]：

$$
H = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V
$$

分数矩阵 $QK^\top \in \mathbb{R}^{n \times n}$ 等价于一张以词元为顶点的有向加权图：第 $i$ 行记录位置 $i$ 对所有位置的依赖强度。由于 $W^Q, W^K, W^V$ 彼此独立，同一词元可以以某组特征去匹配上文（$q_i$），以另一组特征接受他人检索（$k_i$），被命中后再交出第三组特征（$v_i$）。

多头自注意力将单次大投影拆为 $n_{\text{head}}$ 组并行子空间（通常取 $d_{\text{head}} = d_{\text{model}} / n_{\text{head}}$），各头独立形成交互图后拼接并经 $W^O \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$ 线性融合。这样同一层内既能有头聚焦紧邻修饰关系，也能有头跨越长距建立主谓或指代关联。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 324" role="img" aria-labelledby="sa-t-mha sa-d-mha">
			<title id="sa-t-mha">多头自注意力投影分流与因果掩码矩阵结构</title>
			<desc id="sa-d-mha">左侧展示长度为 4 的输入序列 X 经独立线性投影拆分为两个并行注意力头子空间，各自产出不同侧重的匹配分布后经 W_O 融合；右侧展示 4 乘 4 因果掩码矩阵，下三角包含对角线为合法可见区域并携带归一化权重，右上严格上三角置为负无穷以阻断未来词元信息泄漏。</desc>
			<defs>
				<marker id="sa-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sa-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sa-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="24" y="28">01 · 多头子空间并行投影</text>
			<text class="t-kicker t-model" x="564" y="28">02 · 因果掩码矩阵（n = 4，j ≤ i 可见）</text>
			<line class="ln-soft dash" x1="538" y1="36" x2="538" y2="300"/>
			<path class="ln" d="M126 164 C156 164 158 106 188 106" marker-end="url(#sa-ah)"/>
			<path class="ln" d="M126 164 C156 164 158 224 188 224" marker-end="url(#sa-ah)"/>
			<path class="ln-model" d="M372 106 C398 106 398 152 422 152" marker-end="url(#sa-ah-mod)"/>
			<path class="ln-model" d="M372 224 C398 224 398 176 422 176" marker-end="url(#sa-ah-mod)"/>
			<rect class="r-ctx" x="24" y="88" width="100" height="152" rx="8"/>
			<text class="t-s t-b t-ctx" x="74" y="114" text-anchor="middle">输入 X</text>
			<rect class="tok" x="38" y="126" width="72" height="22" rx="4"/>
			<text class="t-xs t-mono t-ink" x="74" y="141" text-anchor="middle">x₁</text>
			<rect class="tok" x="38" y="152" width="72" height="22" rx="4"/>
			<text class="t-xs t-mono t-ink" x="74" y="167" text-anchor="middle">x₂</text>
			<rect class="tok" x="38" y="178" width="72" height="22" rx="4"/>
			<text class="t-xs t-mono t-ink" x="74" y="193" text-anchor="middle">x₃</text>
			<rect class="tok" x="38" y="204" width="72" height="22" rx="4"/>
			<text class="t-xs t-mono t-ink" x="74" y="219" text-anchor="middle">x₄</text>
			<rect class="r-model" x="192" y="56" width="178" height="100" rx="8"/>
			<text class="t-xs t-b t-model" x="281" y="78" text-anchor="middle">Head 1（Q₁, K₁, V₁）</text>
			<text class="t-xs t-m" x="281" y="96" text-anchor="middle">宽 d_head · 偏重局部修饰</text>
			<rect class="tok-model" x="210" y="110" width="32" height="28" rx="4"/>
			<rect class="tok-model" x="248" y="110" width="32" height="28" rx="4"/>
			<rect class="tok" x="286" y="110" width="32" height="28" rx="4"/>
			<rect class="tok" x="324" y="110" width="32" height="28" rx="4"/>
			<rect class="r-obs" x="192" y="174" width="178" height="100" rx="8"/>
			<text class="t-xs t-b t-obs" x="281" y="196" text-anchor="middle">Head 2（Q₂, K₂, V₂）</text>
			<text class="t-xs t-m" x="281" y="214" text-anchor="middle">宽 d_head · 偏重长距指代</text>
			<rect class="tok-ok" x="210" y="228" width="32" height="28" rx="4"/>
			<rect class="tok" x="248" y="228" width="32" height="28" rx="4"/>
			<rect class="tok" x="286" y="228" width="32" height="28" rx="4"/>
			<rect class="tok-ok" x="324" y="228" width="32" height="28" rx="4"/>
			<rect class="r-ok" x="426" y="114" width="90" height="100" rx="8"/>
			<text class="t-xs t-b t-ok" x="471" y="146" text-anchor="middle">Concat</text>
			<text class="t-xs t-b t-ink" x="471" y="168" text-anchor="middle">× Wᴼ</text>
			<text class="t-xs t-m" x="471" y="192" text-anchor="middle">输出 H</text>
			<text class="t-xs t-m" x="646" y="64" text-anchor="middle">k₁</text>
			<text class="t-xs t-m" x="708" y="64" text-anchor="middle">k₂</text>
			<text class="t-xs t-m" x="770" y="64" text-anchor="middle">k₃</text>
			<text class="t-xs t-m" x="832" y="64" text-anchor="middle">k₄</text>
			<text class="t-xs t-m" x="600" y="102" text-anchor="end">q₁</text>
			<text class="t-xs t-m" x="600" y="152" text-anchor="end">q₂</text>
			<text class="t-xs t-m" x="600" y="202" text-anchor="end">q₃</text>
			<text class="t-xs t-m" x="600" y="252" text-anchor="end">q₄</text>
			<rect class="r-ok" x="618" y="76" width="56" height="44" rx="5"/>
			<text class="t-xs t-mono t-ok t-b" x="646" y="102" text-anchor="middle">1.00</text>
			<rect class="r-bd-soft dash" x="680" y="76" width="56" height="44" rx="5"/>
			<text class="t-xs t-mono t-bd" x="708" y="102" text-anchor="middle">−∞</text>
			<rect class="r-bd-soft dash" x="742" y="76" width="56" height="44" rx="5"/>
			<text class="t-xs t-mono t-bd" x="770" y="102" text-anchor="middle">−∞</text>
			<rect class="r-bd-soft dash" x="804" y="76" width="56" height="44" rx="5"/>
			<text class="t-xs t-mono t-bd" x="832" y="102" text-anchor="middle">−∞</text>
			<rect class="r-ctx" x="618" y="126" width="56" height="44" rx="5"/>
			<text class="t-xs t-mono t-ink" x="646" y="152" text-anchor="middle">α₂₁</text>
			<rect class="r-ok" x="680" y="126" width="56" height="44" rx="5"/>
			<text class="t-xs t-mono t-ok" x="708" y="152" text-anchor="middle">α₂₂</text>
			<rect class="r-bd-soft dash" x="742" y="126" width="56" height="44" rx="5"/>
			<text class="t-xs t-mono t-bd" x="770" y="152" text-anchor="middle">−∞</text>
			<rect class="r-bd-soft dash" x="804" y="126" width="56" height="44" rx="5"/>
			<text class="t-xs t-mono t-bd" x="832" y="152" text-anchor="middle">−∞</text>
			<rect class="r-ctx" x="618" y="176" width="56" height="44" rx="5"/>
			<text class="t-xs t-mono t-ink" x="646" y="202" text-anchor="middle">α₃₁</text>
			<rect class="r-ctx" x="680" y="176" width="56" height="44" rx="5"/>
			<text class="t-xs t-mono t-ink" x="708" y="202" text-anchor="middle">α₃₂</text>
			<rect class="r-ok" x="742" y="176" width="56" height="44" rx="5"/>
			<text class="t-xs t-mono t-ok" x="770" y="202" text-anchor="middle">α₃₃</text>
			<rect class="r-bd-soft dash" x="804" y="176" width="56" height="44" rx="5"/>
			<text class="t-xs t-mono t-bd" x="832" y="202" text-anchor="middle">−∞</text>
			<rect class="r-ctx" x="618" y="226" width="56" height="44" rx="5"/>
			<text class="t-xs t-mono t-ink" x="646" y="252" text-anchor="middle">α₄₁</text>
			<rect class="r-ctx" x="680" y="226" width="56" height="44" rx="5"/>
			<text class="t-xs t-mono t-ink" x="708" y="252" text-anchor="middle">α₄₂</text>
			<rect class="r-ctx" x="742" y="226" width="56" height="44" rx="5"/>
			<text class="t-xs t-mono t-ink" x="770" y="252" text-anchor="middle">α₄₃</text>
			<rect class="r-ok" x="804" y="226" width="56" height="44" rx="5"/>
			<text class="t-xs t-mono t-ok" x="832" y="252" text-anchor="middle">α₄₄</text>
			<text class="t-xs t-m" x="739" y="294" text-anchor="middle">每行归一化前加掩码：屏蔽项退出 Softmax 分母</text>
		</svg>
	</div>
	<figcaption>示意：多头自注意力把同一输入投射到多个并行匹配子空间；因果掩码在归一化前将严格上三角置为负无穷，确保位置 i 只读取前缀与自身。</figcaption>
</figure>

---

## 可见性与因果掩码

自注意力允许的交互拓扑完全由掩码矩阵 $M$ 定义。最关键的顺序约束出现在自回归语言模型中：生成第 $i$ 个词元时，位置 $i$ 只能看见当前及之前的词元，不能偷看任何未来位置 $j > i$。对应的**因果掩码**（Causal Mask）定义为：

$$
M_{ij} = \begin{cases} 0, & j \le i \\ -\infty, & j > i \end{cases}
$$

**掩码必须在 $\operatorname{softmax}$ 之前以加法施加，绝不能在归一化之后再把未来权重清零。** 若先对整行求 $\operatorname{softmax}$ 再清零 $j > i$ 的条目，未来词元的指数项已经进入过分母，既压低了合法前缀的权重，又破坏了剩余权重之和等于 $1$ 的概率约束。

按模型架构划分，三类常见掩码模式对应不同的可见范围：

| 模式 | 可见范围 | 典型架构与用途 |
| --- | --- | --- |
| **双向掩码** | 全部非填充位置互见（仅屏蔽 `<PAD>`） | 编码器理解与语义表征任务 |
| **因果掩码** | 下三角可见（$j \le i$），严格上三角屏蔽 | 自回归语言模型训练与生成 |
| **前缀双向掩码** | 输入前缀区内部双向可见，生成区维持因果下三角 | 条件生成与指令前缀编码 |

以 $n = 4$ 的因果序列为例，假设位置 $2$ 对全部 $4$ 个位置的原始缩放分数为 $[1.0, 2.0, 5.0, 3.0]$。加上因果掩码 $[0, 0, -\infty, -\infty]$ 后，第 $3, 4$ 项退出分母，位置 $2$ 的有效权重为 $\operatorname{softmax}([1.0, 2.0]) \approx [0.269, 0.731]$。尽管训练时整条序列同时送入矩阵计算，改变位置 $3$ 或 $4$ 的输入词元不会对位置 $1, 2$ 的输出产生任何数值影响。

---

## 排列等变性与增量缓存

脱离位置编码且不加方向性掩码时，全局自注意力对输入序列满足**排列等变性**（Permutation Equivariance）。对任意置换矩阵 $\Pi \in \{0, 1\}^{n \times n}$，重排输入行等价于按相同顺序重排输出行：

$$
\operatorname{SelfAttn}(\Pi X) = \Pi \operatorname{SelfAttn}(X)
$$

这是因为 $\Pi X W^Q (\Pi X W^K)^\top = \Pi (Q K^\top) \Pi^\top$，行归一化与右乘 $\Pi V$ 保持置换同步传递。这也说明全可见自注意力本身对顺序盲视，必须靠显式位置机制或固定因果掩码来打破对称性。

从路径长度看，全局自注意力在一层内即可建立任意两位置间长度为 $1$ 的直接通路，克服了循环网络依赖逐步递推带来的长程衰减 [1]。但在训练与推理两个阶段，计算形态显著分化：

- **训练与前缀并行阶段**：整段序列已知，全部 $n$ 个位置的 $Q, K, V$ 与交互矩阵可一次性并行计算。
- **自回归逐词生成阶段**：因果掩码保证了历史位置 $1, \ldots, t-1$ 的键与值不再受新词元 $x_t$ 影响。因此第 $t$ 步只需为最新位置投影出 $q_t, k_t, v_t$，将新键值追加到缓存 $K_{\le t} = [K_{<t}; k_t]$ 与 $V_{\le t} = [V_{<t}; v_t]$ 后，计算单行查询 $q_t K_{\le t}^\top$ 并聚合 $V_{\le t}$ 即可。

---

## $O(n^2 d)$ 复杂度边界

全局自注意力的计算与中间状态成本由线性投影和两两交互两部分构成。设序列长度为 $n$、模型宽度为 $d = d_{\text{model}}$ 且 $n_{\text{head}} d_{\text{head}} = d$，按一次乘加计为 $2$ 次浮点运算（FLOPs），一层多头自注意力的主导算量如下：

$$
\operatorname{FLOPs}_{\text{proj}} = 8 n d^2, \qquad \operatorname{FLOPs}_{\text{attn}} = 4 n^2 d
$$

其中 $8 n d^2$ 来自 $Q, K, V$ 与输出 $W^O$ 四次 $[n, d] \times [d, d]$ 投影，$4 n^2 d$ 来自 $Q K^\top$ 与权重乘 $V$ 两次与序列长度平方成正比的交互矩阵运算。完整时间复杂度写作：

$$
O(n d^2 + n^2 d)
$$

当序列较短（$n \ll d$）时，计算由 $O(n d^2)$ 的投影项主导；一旦序列拉长越过 $n \approx 2d$ 的拐点，二次项 $O(n^2 d)$ 便迅速成为决定性瓶颈。取 $d = 4\,096$ 为例：

| 序列长度 $n$ | 投影计算量 $8 n d^2$ | 交互计算量 $4 n^2 d$ | 交互项占比 |
| ---: | ---: | ---: | ---: |
| $1\,024$ | $1.37 \times 10^{11}$ | $1.72 \times 10^{10}$ | $11.1\%$ |
| $8\,192$ | $1.10 \times 10^{12}$ | $1.10 \times 10^{12}$ | $50.0\%$ |
| $32\,768$ | $4.40 \times 10^{12}$ | $1.76 \times 10^{13}$ | $80.0\%$ |

显式实例化分数矩阵还需要 $O(n_{\text{head}} n^2)$ 的中间存储空间。工程上的精确分块算法（如 FlashAttention [2]）通过在线归一化消除中间 $n \times n$ 矩阵的显式落盘，将额外存储压至 $O(n)$，但数学上仍计算全部 $n^2$ 对交互，总浮点运算阶数依然是 $O(n^2 d)$。若要从根本上改写二次连接阶数，必须缩减交互图边数（稀疏注意力）或更换递推状态机制。

---

## 参考文献

- [1] [Vaswani et al. (2017) Attention Is All You Need](https://arxiv.org/abs/1706.03762)：定义多头自注意力、因果掩码与 $O(n^2 d)$ 全局交互路径。
- [2] [Dao et al. (2022) FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)：证明精确注意力可在不改变 $O(n^2 d)$ 数学结果的前提下消除中间矩阵的二次存储开销。
