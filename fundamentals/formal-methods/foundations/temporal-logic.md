---
pageClass: cs-article
---

# 时序逻辑

命题逻辑与一阶逻辑刻画单个瞬时状态上的静态真值，却无法直接陈述“某一条件在所有未来时刻恒成立”或“每次进入等待区后最终必然进入临界区”这类跨时间演化的性质。**时序逻辑（Temporal Logic）**在经典逻辑中引入时间模态算子，使反应式系统、硬件电路与并发协议的行为规约得以写成可机械判定的形式公式。[1][3]

根据对时间流逝结构的数学刻画不同，时序逻辑分化为两大核心体系：**线性时间逻辑（Linear-Time Logic）**将一次执行看作单一的无限状态序列，**分支时间逻辑（Branching-Time Logic）**则将系统的全部可能执行展开为一棵不断分叉的无限计算树。

---

## 线性时间性质：安全性与活性

设 $\Sigma = 2^{\mathrm{AP}}$ 为原子命题子集构成的字母表，一条无限迹记作 $\sigma = A_0 A_1 A_2 \cdots \in \Sigma^\omega$。任何**线性时间性质（LT Property）**都是无限字集合的一个子集 $P \subseteq \Sigma^\omega$。记 $\mathrm{Pref}(\sigma) \subseteq \Sigma^*$ 为 $\sigma$ 全部有限前缀的集合。

Leslie Lamport 首先将并发系统的行为性质划分为**安全性（Safety）**与**活性（Liveness）**两类，随后 Bowen Alpern 与 Fred B. Schneider 给出了精确的集合论与拓扑刻画：[1][2]

- **安全性（坏事永不发生）**：任意不在 $P$ 中的无限迹 $\sigma$，必存在一个有限坏前缀 $\hat{\sigma} \in \mathrm{Pref}(\sigma)$，使得无论在 $\hat{\sigma}$ 后面拼接什么无限后缀 $\sigma'$，结果都不再属于 $P$：

$$
\forall \sigma \in \Sigma^\omega \setminus P,\quad \exists \hat{\sigma} \in \mathrm{Pref}(\sigma),\quad \forall \sigma' \in \Sigma^\omega,\quad \hat{\sigma}\sigma' \notin P
$$

- **活性（好事最终发生）**：任意有限前缀 $\hat{\sigma} \in \Sigma^*$ 都总能找到至少一种无限延拓使其进入 $P$，即任何有限历史都不会永久剥夺性质成立的可能：

$$
\forall \hat{\sigma} \in \Sigma^*,\quad \exists \sigma' \in \Sigma^\omega,\quad \hat{\sigma}\sigma' \in P
$$

Alpern 与 Schneider 进一步证明了形式化验证中最重要的基础分解定理——在无限字空间的 Cantor 拓扑下，安全性质等价于闭集，活性性质等价于稠密集，且**任意线性时间性质 $P$ 均可表示为一条安全性质与一条活性性质的交集**：[2]

$$
P = P_{\text{safe}} \cap P_{\text{live}}
$$

这一数学结构直接决定了两类性质在反例形态上的根本分野：安全违背总能由一条**有限路径前缀**在首次越界时当场证实；活性违背则必须呈现为一条**无限执行轨迹**——在有限状态系统中，它必然是一段前缀接上一个永不触及目标态的闭合环（套索形态）。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 256" role="img" aria-labelledby="fm-tl-t-sl fm-tl-d-sl">
			<title id="fm-tl-t-sl">安全性反例与活性反例的轨迹拓扑形态对照</title>
			<desc id="fm-tl-d-sl">上轨展示安全性违背反例：从初始态 s0 经有限步抵达红色违规态 s3（如两进程同时处于临界区），有限坏前缀即刻确立失败。下轨展示活性违背反例：经前缀 s0 到 s2 后进入橙色套索循环 s2-s3-s4，持续停留在等待区而永远无法抵达右侧目标临界区态。</desc>
			<defs>
				<marker id="fm-tl-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-tl-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-tl-ah-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-bd" x="28" y="28">SAFETY VIOLATION · 有限坏前缀（Cantor 拓扑闭集补）</text>
			<circle class="r-ctx" cx="64" cy="68" r="18"/>
			<text class="t-xs t-math t-b t-ink" x="64" y="72" text-anchor="middle">s₀</text>
			<path class="ln" d="M82 68L164 68" marker-end="url(#fm-tl-ah)"/>
			<circle class="r-ctx" cx="188" cy="68" r="18"/>
			<text class="t-xs t-math t-b t-ink" x="188" y="72" text-anchor="middle">s₁</text>
			<path class="ln" d="M206 68L288 68" marker-end="url(#fm-tl-ah)"/>
			<circle class="r-ctx" cx="312" cy="68" r="18"/>
			<text class="t-xs t-math t-b t-ink" x="312" y="72" text-anchor="middle">s₂</text>
			<path class="ln-bd" d="M330 68L412 68" marker-end="url(#fm-tl-ah-bd)"/>
			<circle class="r-bd" cx="436" cy="68" r="20"/>
			<text class="t-xs t-math t-b t-bd" x="436" y="72" text-anchor="middle">s₃</text>
			<line class="ln-bd" x1="472" y1="50" x2="472" y2="86"/>
			<text class="t-s t-b t-bd" x="492" y="64">有限坏前缀即刻确立违背</text>
			<text class="t-xs t-m" x="492" y="82">例如 s₃ 满足 crit₁ ∧ crit₂，任意延拓皆无法挽回</text>
			<line class="ln-soft dash" x1="28" y1="118" x2="832" y2="118"/>
			<text class="t-kicker t-wn" x="28" y="144">LIVENESS VIOLATION · 无限套索轨迹（永不触及目标）</text>
			<circle class="r-ctx" cx="64" cy="190" r="18"/>
			<text class="t-xs t-math t-b t-ink" x="64" y="194" text-anchor="middle">s₀</text>
			<path class="ln" d="M82 190L164 190" marker-end="url(#fm-tl-ah)"/>
			<circle class="r-ctx" cx="188" cy="190" r="18"/>
			<text class="t-xs t-math t-b t-ink" x="188" y="194" text-anchor="middle">s₁</text>
			<path class="ln-wn" d="M206 190L288 190" marker-end="url(#fm-tl-ah-wn)"/>
			<circle class="r-wn" cx="312" cy="190" r="18"/>
			<text class="t-xs t-math t-b t-wn" x="312" y="194" text-anchor="middle">s₂</text>
			<path class="ln-wn" d="M330 190L412 190" marker-end="url(#fm-tl-ah-wn)"/>
			<circle class="r-wn" cx="436" cy="190" r="18"/>
			<text class="t-xs t-math t-b t-wn" x="436" y="194" text-anchor="middle">s₃</text>
			<path class="ln-wn" d="M454 190L536 190" marker-end="url(#fm-tl-ah-wn)"/>
			<circle class="r-wn" cx="560" cy="190" r="18"/>
			<text class="t-xs t-math t-b t-wn" x="560" y="194" text-anchor="middle">s₄</text>
			<path class="ln-wn" d="M560 208C560 242 312 242 312 214" marker-end="url(#fm-tl-ah-wn)"/>
			<text class="t-xs t-wn t-sb" x="436" y="246" text-anchor="middle">无限套索环（例如进程持续处于 wait₁ 而饥饿）</text>
			<rect class="r-ok" x="652" y="166" width="176" height="48" rx="8" opacity="0.55"/>
			<text class="t-s t-b t-ok" x="740" y="186" text-anchor="middle">目标态 crit₁</text>
			<text class="t-xs t-m" x="740" y="204" text-anchor="middle">套索环中永不出现</text>
		</svg>
	</div>
	<figcaption>安全性与活性的拓扑与反例对照：安全违背定格于有限坏前缀，活性违背在有限状态图中必然表现为无限循环的套索轨迹。</figcaption>
</figure>

---

## 线性时序逻辑（LTL）

**线性时序逻辑（LTL，Linear Temporal Logic）**在命题逻辑之上只增加两个基础时序算子——**下一步 $\bigcirc$（Next）**与**直到 $\mathcal{U}$（Until）**，完整语法由如下文法生成：

$$
\varphi ::= \mathrm{true} \mid a \mid \neg \varphi \mid \varphi_1 \land \varphi_2 \mid \bigcirc \varphi \mid \varphi_1 \,\mathcal{U}\, \varphi_2 \qquad (a \in \mathrm{AP})
$$

记无限迹 $\sigma$ 从第 $i$ 步开始的后缀为 $\sigma[i..]$，核心时序算子的语义递归定义如下：

$$
\begin{aligned}
\sigma \models \bigcirc \varphi &\iff \sigma[1..] \models \varphi \\
\sigma \models \varphi_1 \,\mathcal{U}\, \varphi_2 &\iff \exists j \ge 0,\; \big(\sigma[j..] \models \varphi_2 \land \forall 0 \le i < j,\; \sigma[i..] \models \varphi_1\big)
\end{aligned}
$$

由此可严格推导出最常用的三个衍生算子：

- **最终（Eventually）**：$\Diamond \varphi \triangleq \mathrm{true} \,\mathcal{U}\, \varphi$（存在某个未来时刻 $j \ge 0$ 使 $\varphi$ 成立）。
- **总是（Always / Globally）**：$\Box \varphi \triangleq \neg \Diamond \neg \varphi$（对一切时刻 $i \ge 0$ 皆有 $\varphi$ 成立）。
- **弱直到（Weak Until）**：$\varphi_1 \,\mathcal{W}\, \varphi_2 \triangleq (\varphi_1 \,\mathcal{U}\, \varphi_2) \lor \Box \varphi_1$（允许 $\varphi_2$ 永不发生，但前提是 $\varphi_1$ 永远保持成立）。

状态迁移系统 $TS$ 满足 LTL 公式 $\varphi$（记作 $TS \models \varphi$），当且仅当 $TS$ 的**每一条**初始迹都满足 $\varphi$，即 $\mathrm{Traces}(TS) \subseteq \mathrm{Words}(\varphi)$。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 284" role="img" aria-labelledby="fm-tl-t-ltl fm-tl-d-ltl">
			<title id="fm-tl-t-ltl">线性时序逻辑四种核心算子的时间轴语义</title>
			<desc id="fm-tl-d-ltl">四行垂直对齐同一条离散时间序列 s0 至 s5。第一行 □P 要求全部节点满足 P；第二行 ◇P 要求至少存在某节点（如 s3）满足 P；第三行 P U Q 要求在 s3 满足 Q 之前 s0 至 s2 连续满足 P；第四行 □(P 推出 ◇Q) 要求每次出现 P 节点后方必对应出现一个 Q 节点。</desc>
			<text class="t-kicker" x="28" y="26">LTL FORMULA</text>
			<text class="t-kicker" x="240" y="26" text-anchor="middle">s₀</text>
			<text class="t-kicker" x="348" y="26" text-anchor="middle">s₁</text>
			<text class="t-kicker" x="456" y="26" text-anchor="middle">s₂</text>
			<text class="t-kicker" x="564" y="26" text-anchor="middle">s₃</text>
			<text class="t-kicker" x="672" y="26" text-anchor="middle">s₄</text>
			<text class="t-kicker" x="780" y="26" text-anchor="middle">s₅</text>
			<text class="t-b t-ink" x="28" y="66">□ P</text>
			<text class="t-xs t-m" x="76" y="66">始终成立</text>
			<line class="ln-ok" x1="240" y1="62" x2="780" y2="62"/>
			<circle class="r-ok" cx="240" cy="62" r="14"/><text class="t-xs t-b t-ok" x="240" y="66" text-anchor="middle">P</text>
			<circle class="r-ok" cx="348" cy="62" r="14"/><text class="t-xs t-b t-ok" x="348" y="66" text-anchor="middle">P</text>
			<circle class="r-ok" cx="456" cy="62" r="14"/><text class="t-xs t-b t-ok" x="456" y="66" text-anchor="middle">P</text>
			<circle class="r-ok" cx="564" cy="62" r="14"/><text class="t-xs t-b t-ok" x="564" y="66" text-anchor="middle">P</text>
			<circle class="r-ok" cx="672" cy="62" r="14"/><text class="t-xs t-b t-ok" x="672" y="66" text-anchor="middle">P</text>
			<circle class="r-ok" cx="780" cy="62" r="14"/><text class="t-xs t-b t-ok" x="780" y="66" text-anchor="middle">P</text>
			<text class="t-b t-ink" x="28" y="130">◇ P</text>
			<text class="t-xs t-m" x="76" y="130">最终成立</text>
			<line class="ln-soft" x1="240" y1="126" x2="780" y2="126"/>
			<circle class="hollow" cx="240" cy="126" r="11"/>
			<circle class="hollow" cx="348" cy="126" r="11"/>
			<circle class="hollow" cx="456" cy="126" r="11"/>
			<circle class="r-model" cx="564" cy="126" r="15"/><text class="t-xs t-b t-model" x="564" y="130" text-anchor="middle">P</text>
			<circle class="hollow" cx="672" cy="126" r="11"/>
			<circle class="hollow" cx="780" cy="126" r="11"/>
			<text class="t-b t-ink" x="28" y="194">P U Q</text>
			<text class="t-xs t-m" x="76" y="194">持续直到</text>
			<line class="ln-ctx" x1="240" y1="190" x2="564" y2="190"/>
			<line class="ln-soft" x1="564" y1="190" x2="780" y2="190"/>
			<circle class="r-ctx" cx="240" cy="190" r="14"/><text class="t-xs t-b t-ctx" x="240" y="194" text-anchor="middle">P</text>
			<circle class="r-ctx" cx="348" cy="190" r="14"/><text class="t-xs t-b t-ctx" x="348" y="194" text-anchor="middle">P</text>
			<circle class="r-ctx" cx="456" cy="190" r="14"/><text class="t-xs t-b t-ctx" x="456" y="194" text-anchor="middle">P</text>
			<circle class="r-ok" cx="564" cy="190" r="15"/><text class="t-xs t-b t-ok" x="564" y="194" text-anchor="middle">Q</text>
			<circle class="hollow" cx="672" cy="190" r="11"/>
			<circle class="hollow" cx="780" cy="190" r="11"/>
			<text class="t-b t-ink" x="28" y="258">□(P → ◇Q)</text>
			<text class="t-xs t-m" x="116" y="258">响应性</text>
			<line class="ln-soft" x1="240" y1="254" x2="780" y2="254"/>
			<path class="ln-model dash" d="M348 240C384 220 420 220 456 240"/>
			<path class="ln-model dash" d="M564 240C636 218 708 218 780 240"/>
			<circle class="hollow" cx="240" cy="254" r="11"/>
			<circle class="r-user" cx="348" cy="254" r="14"/><text class="t-xs t-b t-user" x="348" y="258" text-anchor="middle">P</text>
			<circle class="r-ok" cx="456" cy="254" r="14"/><text class="t-xs t-b t-ok" x="456" y="258" text-anchor="middle">Q</text>
			<circle class="r-user" cx="564" cy="254" r="14"/><text class="t-xs t-b t-user" x="564" y="258" text-anchor="middle">P</text>
			<circle class="hollow" cx="672" cy="254" r="11"/>
			<circle class="r-ok" cx="780" cy="254" r="14"/><text class="t-xs t-b t-ok" x="780" y="258" text-anchor="middle">Q</text>
		</svg>
	</div>
	<figcaption>LTL 四种核心算子在同一条离散路径上的语义直觉：阴影节点标明必须成立的状态时刻，虚弧线表达跨步响应关系。</figcaption>
</figure>

以下五种复合公式构成了时序规约中最经典的性质模式：

| 性质模式 | LTL 公式 | 类别 | 典型含义 |
| --- | --- | --- | --- |
| 不变性 | $\Box P$ | 安全性 | 互斥条件 $\Box\neg(\text{crit}_1 \land \text{crit}_2)$ 在全部可达状态恒成立 |
| 可达性 | $\Diamond P$ | 活性 | 系统最终必然进入目标集合 $P$ |
| 响应性 | $\Box(P \to \Diamond Q)$ | 活性 | 每次请求或等待 $\text{wait}_i$ 最终必然获得授权 $\text{crit}_i$ |
| 持久性 | $\Diamond\Box P$ | 活性 | 经过有限步演化后，系统永久稳定在集合 $P$ 中 |
| 无限频发 | $\Box\Diamond P$ | 活性 | 事件 $P$ 在无限执行过程中反复出现、永不枯竭 |

---

## 分支时序逻辑（CTL 与 CTL*）

**计算树逻辑（CTL，Computation Tree Logic）**站在分叉时间树的视角，严格区分**状态公式（State Formula）**与**路径公式（Path Formula）**，强制每个时序算子前都紧跟一个路径量词 $\mathbf{A}$（所有从当前状态出发的路径）或 $\mathbf{E}$（至少存在一条从当前状态出发的路径）：

$$
\begin{aligned}
\Phi &::= \mathrm{true} \mid a \mid \neg \Phi \mid \Phi_1 \land \Phi_2 \mid \mathbf{E}\psi \mid \mathbf{A}\psi \\
\psi &::= \bigcirc \Phi \mid \Phi_1 \,\mathcal{U}\, \Phi_2
\end{aligned}
$$

若解除“路径量词与时序算子必须成对交替”的限制，允许路径公式自由嵌套布尔连接词与时序算子，就得到同时严格包含 LTL 与 CTL 的超集逻辑 **CTL\***。

LTL 与 CTL 的表达能力互不包含：

- **CTL 独有能力**：公式 $\mathbf{A}\mathbf{G}\,\mathbf{E}\mathbf{F}\,\mathrm{Init}$（“沿着任意执行到达的任何状态，都总还存在一条分支能重置回初始态”）要求在路径中途切换回树节点询问分支存在性，LTL 无法表达。
- **LTL 独有能力**：持久性公式 $\Diamond\Box a$ 以及强公平性条件（如 $\Box\Diamond a \to \Box\Diamond b$）在纯 CTL 中不存在等价公式。

在理论谱系中，更上层的**模态 $\mu$-演算（Modal $\mu$-Calculus）**通过最小不动点算子 $\mu Z$ 与最大不动点算子 $\nu Z$ 统一涵盖 CTL\*，成为众多符号模型检测算法的底层代数骨架。

---

## 公平性与行为时序逻辑（TLA）

验证任意活性性质时，若不对并发调度施加约束，总存在退化的反例轨迹——例如某进程一直处于就绪态，但调度器永远选择执行其他进程或停顿，从而合法地破坏“最终进入临界区”。为了排除这类不现实的调度饥饿，时序逻辑将**公平性（Fairness）**显式表达为轨迹前提，按强度分为三档：[3][4]

- **无条件公平（Unconditional Fairness）**：$\Box\Diamond A$（动作 $A$ 无限次被执行）。
- **强公平（Strong Fairness）**：只要动作 $A$ 无限次处于启用状态，就必须无限次被执行；在行为时序逻辑（TLA，Temporal Logic of Actions）中记作：

$$
\mathrm{SF}_v(A) \triangleq \Box\Diamond\langle A \rangle_v \lor \Diamond\Box\neg\mathrm{Enabled}\langle A \rangle_v
$$

- **弱公平（Weak Fairness）**：只要动作 $A$ 从某一刻起持续保持启用不断开，就必须最终被执行；在 TLA 中记作：

$$
\mathrm{WF}_v(A) \triangleq \Box\Diamond\langle A \rangle_v \lor \Box\Diamond\neg\mathrm{Enabled}\langle A \rangle_v
$$

其中 $\langle A \rangle_v \triangleq A \land (v' \neq v)$ 表示动作 $A$ 确实改变了状态向量 $v$。三者之间存在严格的逻辑蕴含链：无条件公平 $\implies$ 强公平 $\implies$ 弱公平。弱公平足以排除无人竞争时的调度饥饿，强公平则用于刻画存在资源竞争（启用条件断续开关）的公平仲裁。

将初始状态谓词、单步迁移关系与公平性合取，便得到 TLA 体系中将“系统本身”也写成一条时序逻辑公式的经典形式：[3][4]

$$
\mathrm{Spec} \triangleq \mathrm{Init} \land \Box[\mathrm{Next}]_v \land \mathrm{Fairness}
$$

其中 $[\mathrm{Next}]_v \triangleq \mathrm{Next} \lor (v' = v)$ 显式允许状态向量保持不变的停顿步（Stuttering Steps）。由于 TLA 刻意省略了破坏停顿不变性的 $\bigcirc$（Next）算子，高低两层规约之间的精化关系得以直接表达为同一逻辑体系内的蕴含式 $\mathrm{Spec}_{\text{low}} \implies \mathrm{Spec}_{\text{high}}$。[3]

---

## 参考文献

- [1] [Leslie Lamport：Proving the Correctness of Multiprocess Programs](https://lamport.azurewebsites.net/pubs/proving.pdf)：正式区分安全性与活性两类并发程序性质的奠基论文（IEEE TSE, 1977）。
- [2] [Bowen Alpern, Fred B. Schneider：Defining Liveness](https://www.cs.cornell.edu/fbs/publications/DefLiveness.pdf)：给出安全性与活性的集合论与拓扑定义，并证明任意性质可分解为安全性与活性之交（Information Processing Letters, 1985）。
- [3] [Leslie Lamport：The Temporal Logic of Actions](https://lamport.azurewebsites.net/tla/tla.html)：提出 TLA 行为时序公式、停顿不变性与弱/强公平性形式的原始论文（ACM TOPLAS, 1994）。
- [4] [Leslie Lamport：Specifying Systems](https://lamport.azurewebsites.net/tla/book.html)：TLA+ 时序逻辑、公平性假设与安全性/活性规约的系统教材。
