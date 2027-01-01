---
pageClass: cs-article
---

# 模型检测

**模型检测（Model Checking）**是在有限状态迁移系统 $TS$ 上自动判定时序逻辑公式 $\varphi$ 是否成立（$TS \models \varphi$）的算法体系。[1][3] 它将验证问题转化为状态图搜索、自动机语言空性判定或逻辑公式可满足性求解；若性质成立，则给出模型域内的全空间保证；若性质不成立，则自动构造一条精确的反例路径。

---

## 显式搜索与自动机理论方法

在显式状态模型检测（Explicit-State Model Checking）中，状态被逐个表示并存放在内存或指纹哈希表中。针对不同类别的时序性质，核心算法分为两条路径：

- **不变性与死锁的广度优先搜索（BFS）**：从初始态集合 $I$ 按层展开迁移图，使用已访问集合 `Visited` 去重，对每个新到达状态校验不变量 $P$ 与后继非空性；按层扩展保证首次撞到的违规节点天然对应步数最短的有限坏前缀反例。[4]
- **LTL 的 Büchi 自动机乘积法**：由 Moshe Vardi 与 Pierre Wolper 奠基的自动机理论方法，将任意 LTL 公式（同时涵盖安全性与活性）的模型检测统一归约为图上的环路检测问题。[1]

具体而言，首先将待检性质取反后的公式 $\neg\varphi$ 编译为一台非确定性 **Büchi 自动机（NBA，Nondeterministic Büchi Automaton）** $\mathcal{A}_{\neg\varphi}$，它接受且仅接受所有**违反** $\varphi$ 的无限迹（即无限次经过接受状态集 $F$ 的路径）；随后构造系统与该自动机的同步乘积 $TS \otimes \mathcal{A}_{\neg\varphi}$。于是判定 $TS \models \varphi$ 严格等价于**语言空性检验（Emptiness Check）**：[1]

$$
TS \models \varphi \iff \mathcal{L}(TS \otimes \mathcal{A}_{\neg\varphi}) = \varnothing
$$

当且仅当积自动机中存在从初始态可达、且包含至少一个接受状态 $q \in F$ 的有向环时，语言非空；该路径前缀与环路拼成的套索轨迹即为违反 $\varphi$ 的反例。工程检测器通常使用嵌套深度优先搜索（Nested DFS）或 Tarjan 强连通分量算法在线性时间 $O(|S| \cdot |\mathcal{A}_{\neg\varphi}|)$ 内完成空性检验。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 288" role="img" aria-labelledby="fm-mc-t-buchi fm-mc-d-buchi">
			<title id="fm-mc-t-buchi">LTL 的 Büchi 自动机乘积模型检测流水线</title>
			<desc id="fm-mc-d-buchi">左侧上方输入有限状态迁移系统 TS，左侧下方将 LTL 性质取反 ¬φ 编译为 Büchi 自动机 A_¬φ；两者汇入中间构造乘积自动机并执行 Nested DFS 语言空性检验；右侧分叉为两个结果：无可达接受环则证明 TS ⊨ φ 成立，找到经过双圈接受态的有向环则输出套索反例轨迹。</desc>
			<defs>
				<marker id="fm-mc-b-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-mc-b-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-mc-b-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="r-ctx" x="24" y="34" width="188" height="84" rx="8"/>
			<text class="t-kicker t-ctx" x="40" y="54">SYSTEM MODEL</text>
			<text class="t-s t-b t-ink" x="40" y="76">状态迁移系统 TS</text>
			<text class="t-xs t-m" x="40" y="96">产生全部迹 Traces(TS)</text>
			<rect class="r-model" x="24" y="166" width="188" height="84" rx="8"/>
			<text class="t-kicker t-model" x="40" y="186">NEGATED SPEC</text>
			<text class="t-s t-b t-ink" x="40" y="208">Büchi 自动机 A¬φ</text>
			<text class="t-xs t-m" x="40" y="228">接受全部违反 φ 的无限迹</text>
			<path class="ln" d="M212 76C252 76 252 126 292 126" marker-end="url(#fm-mc-b-ah)"/>
			<path class="ln" d="M212 208C252 208 252 158 292 158" marker-end="url(#fm-mc-b-ah)"/>
			<rect class="r-obs" x="298" y="84" width="232" height="116" rx="10"/>
			<text class="t-kicker t-obs" x="414" y="106" text-anchor="middle">PRODUCT &amp; EMPTINESS</text>
			<text class="t-b t-ink" x="414" y="130" text-anchor="middle">乘积 TS ⊗ A¬φ</text>
			<text class="t-xs t-m" x="414" y="152" text-anchor="middle">Nested DFS / SCC 搜索</text>
			<text class="t-xs t-mono t-obs t-sb" x="414" y="178" text-anchor="middle">是否存在可达接受环？</text>
			<path class="ln-ok" d="M530 118C568 118 568 76 606 76" marker-end="url(#fm-mc-b-ok)"/>
			<path class="ln-bd" d="M530 166C568 166 568 208 606 208" marker-end="url(#fm-mc-b-bd)"/>
			<text class="t-xs t-ok t-sb" x="568" y="70" text-anchor="middle">语言为空</text>
			<text class="t-xs t-bd t-sb" x="568" y="232" text-anchor="middle">找到接受环</text>
			<rect class="r-ok" x="612" y="38" width="224" height="76" rx="8"/>
			<text class="t-s t-b t-ok" x="724" y="68" text-anchor="middle">验证成立：TS ⊨ φ</text>
			<text class="t-xs t-m" x="724" y="92" text-anchor="middle">L(TS ⊗ A¬φ) = ∅</text>
			<rect class="r-bd" x="612" y="156" width="224" height="104" rx="8"/>
			<text class="t-s t-b t-bd" x="724" y="180" text-anchor="middle">输出套索反例轨迹</text>
			<circle class="r-ctx" cx="654" cy="218" r="11"/><text class="t-xs t-m" x="654" y="222" text-anchor="middle">q₀</text>
			<path class="ln-bd" d="M665 218L716 218" marker-end="url(#fm-mc-b-bd)"/>
			<circle class="r-bd-soft" cx="732" cy="218" r="13"/>
			<circle class="r-bd" cx="732" cy="218" r="9"/>
			<text class="t-xs t-b t-bd" x="732" y="222" text-anchor="middle">qF</text>
			<path class="ln-bd" d="M745 218L788 218" marker-end="url(#fm-mc-b-bd)"/>
			<circle class="r-bd-soft" cx="802" cy="218" r="11"/><text class="t-xs t-bd" x="802" y="222" text-anchor="middle">q₂</text>
			<path class="ln-bd" d="M802 229C802 252 732 252 732 234" marker-end="url(#fm-mc-b-bd)"/>
		</svg>
	</div>
	<figcaption>Vardi-Wolper 自动机理论模型检测：将 LTL 满足性转化为乘积自动机上的可达接受环检测，双圈节点 qF 代表 Büchi 接受状态。</figcaption>
</figure>

---

## CTL 不动点标记与符号模型检测

与 LTL 的自动机乘积法不同，CTL 模型检测按公式语法树自底向上计算每个子公式的满足状态集 $\mathrm{Sat}(\Phi) = \{s \in S \mid s \models \Phi\}$，算法时间复杂度仅与状态数和公式长度成线性关系 $O((|S| + |{\to}|) \cdot |\Phi|)$。

定义存在前驱算子 $\mathrm{Pre}_{\exists}(Z) = \{s \in S \mid \mathrm{Post}(s) \cap Z \neq \varnothing\}$，利用完备格上的 Knaster-Tarski 不动点定理，核心分支时序算子均可严格表为最小不动点 $\mu$ 或最大不动点 $\nu$ 的有限步迭代：

$$
\begin{aligned}
\mathrm{Sat}(\mathbf{E}\mathbf{F}\,a) &= \mu Z.\; \big(\mathrm{Sat}(a) \cup \mathrm{Pre}_{\exists}(Z)\big) \\
\mathrm{Sat}(\mathbf{E}\mathbf{G}\,a) &= \nu Z.\; \big(\mathrm{Sat}(a) \cap \mathrm{Pre}_{\exists}(Z)\big)
\end{aligned}
$$

计算 $\mathbf{E}\mathbf{F}\,a$ 时从空集 $Z_0 = \varnothing$ 起不断并入能一步抵达 $Z_i$ 的前驱态，单调递增直至 $Z_{k+1} = Z_k$；计算 $\mathbf{E}\mathbf{G}\,a$ 时则从全集 $\mathrm{Sat}(a)$ 起不断剥离“没有任何后继留在 $Z_i$ 中”的状态，单调递减直至收敛。

当并发系统的状态规模超过显式内存极限时，**符号模型检测（Symbolic Model Checking）**不再逐个枚举节点，而是将整个状态集合 $Z \subseteq S$ 与迁移关系 $T \subseteq S \times S$ 编码为布尔变量向量上的特征函数，并用 Randal Bryant 提出的**有序二元决策图（OBDD，Ordered Binary Decision Diagram）**紧凑表示。[2] OBDD 通过固定变量序、合并同构子图和消除冗余决策节点，使布尔函数拥有规范压缩形态；整个不动点迭代过程中的交、并、补与前驱计算全部直接在 OBDD 图上批量完成，使硬件与协议可检状态规模突破 $10^{20}$ 以上。[2]

---

## 状态空间爆炸与现代归约算法

模型检测的根本计算瓶颈是**状态空间爆炸（State Space Explosion）**：组合系统的状态总数随状态变量数与并发分量数呈指数级增长：

$$
|S| \le \prod_{i=1}^{m} |D_i|
$$

为了在不牺牲严格性的前提下压缩待探索空间，领域内发展出四类相互正交的核心算法技术：

| 技术路线 | 核心数学机理 | 典型适用场景与边界 |
| --- | --- | --- |
| 偏序规约（POR） | 利用独立动作可交换性，在每个状态仅展开代表动作子集（Ample Set） | 异步并发协议与多线程程序；需保证被裁剪动作不影响待检原子命题 |
| 对称规约 | 利用进程标识置换群下的状态图自同构，将同一等价轨道折叠为单个商状态 | 同构多节点集群协议；理想压缩倍数为 $n!$，要求规约公式自身对称 |
| 有界模型检测（BMC） | 将前 $k$ 步是否存在反例展开为命题逻辑公式交给 SAT/SMT 求解器 [3] | 擅长快速搜出深层反例；单用有界步数无法证明无错，常配 $k$-归纳扩展 |
| 抽象精化（CEGAR） | 从粗粒度过近似抽象起步，利用伪反例迭代提取新谓词细化抽象模型 | 无限或超大整数状态空间程序；在谓词收敛缓慢时可能经历多轮精化 |

其中**有界模型检测（BMC，Bounded Model Checking）**[3]放弃了构造全局 OBDD，转而将系统从初始态起展开 $k$ 步的违规存在性直接编码为 SAT 判定公式：

$$
\Phi_k \triangleq I(s_0) \land \left(\bigwedge_{i=0}^{k-1} T(s_i, s_{i+1})\right) \land \left(\bigvee_{i=0}^{k} \neg P(s_i)\right)
$$

若 $\Phi_k$ 可满足，则求解器返回的布尔赋值直接还原出长度不超过 $k$ 的精确反例。

对于状态域极大乃至无限的系统，**反例引导抽象精化（CEGAR，Counterexample-Guided Abstraction Refinement）**构成了自动抽象验证的标准闭环：先构造行为超集（过近似）抽象模型 $\hat{M}$，保证只要 $\hat{M} \models \varphi$ 则原系统 $M \models \varphi$ 必然成立；若 $\hat{M}$ 报出反例 $\hat{\pi}$，再检验 $\hat{\pi}$ 在具体系统 $M$ 中是否真实可行——若可行则输出真反例终止，若不可行（因抽象过粗产生的伪反例）则从分叉点提取新的区分谓词细化抽象进入下一轮。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 272" role="img" aria-labelledby="fm-mc-t-cegar fm-mc-d-cegar">
			<title id="fm-mc-t-cegar">反例引导抽象精化（CEGAR）自动迭代闭环</title>
			<desc id="fm-mc-d-cegar">具体系统 M 经抽象模块生成过近似抽象模型 M_hat 送入模型检测器。若无反例则直接亮绿证明 M ⊨ φ 成立；若吐出抽象反例 π_hat 则送入可行性检查器：在具体系统中可行则亮红输出真实反例，若为伪反例则由精化模块提取新谓词回流更新抽象模型，进入下一轮迭代。</desc>
			<defs>
				<marker id="fm-mc-c-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-mc-c-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-mc-c-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-mc-c-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="r-ctx" x="24" y="42" width="156" height="68" rx="8"/>
			<text class="t-kicker t-ctx" x="40" y="62">CONCRETE</text>
			<text class="t-s t-b t-ink" x="40" y="84">具体系统 M</text>
			<text class="t-xs t-m" x="40" y="100">经谓词集抽象为 M̂</text>
			<path class="ln" d="M180 76L238 76" marker-end="url(#fm-mc-c-ah)"/>
			<rect class="r-model" x="244" y="42" width="180" height="68" rx="8"/>
			<text class="t-kicker t-model" x="260" y="62">MODEL CHECKER</text>
			<text class="t-s t-b t-ink" x="260" y="84">检测过近似 M̂ ⊨ φ</text>
			<text class="t-xs t-m" x="260" y="100">Traces(M) ⊆ Traces(M̂)</text>
			<path class="ln-ok" d="M424 62L668 62" marker-end="url(#fm-mc-c-ok)"/>
			<text class="t-xs t-ok t-sb" x="546" y="54" text-anchor="middle">无反例（过近似安全）</text>
			<rect class="r-ok" x="674" y="36" width="162" height="52" rx="8"/>
			<text class="t-s t-b t-ok" x="755" y="60" text-anchor="middle">证明成立</text>
			<text class="t-xs t-m" x="755" y="78" text-anchor="middle">M ⊨ φ</text>
			<path class="ln-wn" d="M334 110L334 166" marker-end="url(#fm-mc-c-wn)"/>
			<text class="t-xs t-wn t-sb" x="346" y="144">检出抽象反例 π̂</text>
			<rect class="r-obs" x="244" y="172" width="212" height="68" rx="8"/>
			<text class="t-kicker t-obs" x="260" y="192">FEASIBILITY CHECK</text>
			<text class="t-s t-b t-ink" x="260" y="214">模拟检查 π̂ 在 M 中是否可行</text>
			<text class="t-xs t-m" x="260" y="230">常借助 SMT 求解路径条件</text>
			<path class="ln-bd" d="M456 206L668 206" marker-end="url(#fm-mc-c-bd)"/>
			<text class="t-xs t-bd t-sb" x="562" y="198" text-anchor="middle">在 M 中真实可行</text>
			<rect class="r-bd" x="674" y="180" width="162" height="52" rx="8"/>
			<text class="t-s t-b t-bd" x="755" y="204" text-anchor="middle">输出真实反例</text>
			<text class="t-xs t-m" x="755" y="222" text-anchor="middle">M ⊭ φ</text>
			<path class="ln-wn" d="M244 206L102 206L102 116" marker-end="url(#fm-mc-c-wn)"/>
			<text class="t-xs t-wn t-sb" x="102" y="228" text-anchor="middle">伪反例 → 提取新谓词细化抽象</text>
		</svg>
	</div>
	<figcaption>CEGAR 迭代闭环：利用过近似抽象保持可靠性，一旦检出伪反例便自动补充区分谓词消除失真，逐步逼近精确结论。</figcaption>
</figure>

---

## 参考文献

- [1] [Moshe Y. Vardi, Pierre Wolper：An Automata-Theoretic Approach to Automatic Program Verification](https://www.cs.rice.edu/~vardi/papers/lics86.pdf)：奠定 LTL 规约编译为 Büchi 自动机并归约为乘积语言空性检验的里程碑论文（LICS, 1986）。
- [2] [Randal E. Bryant：Graph-Based Algorithms for Boolean Function Manipulation](https://www.cs.cmu.edu/~bryant/pubdir/ieeetc86.pdf)：提出有序二元决策图（OBDD）及其规范化操作算法，为符号模型检测奠定数据结构基础（IEEE TC, 1986）。
- [3] [Armin Biere 等：Symbolic Model Checking without BDDs](https://fmv.jku.at/papers/BiereCimattiClarkeZhu-TACAS99.pdf)：提出有界模型检测（BMC）并将 $k$ 步展开归约为 SAT 可满足性问题的奠基论文（TACAS, 1999）。
- [4] [Leslie Lamport：Specifying Systems](https://lamport.azurewebsites.net/tla/book.html)：显式状态模型检测器 TLC 的搜索机制、对称规约与状态空间约束。
