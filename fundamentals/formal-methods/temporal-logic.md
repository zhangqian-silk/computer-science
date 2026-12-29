---
pageClass: cs-article
---

# 时序逻辑

经典命题逻辑和一阶逻辑只能判断**某一个瞬间状态**是否为真（例如“此刻两个节点没有同时持有写锁”），却无法直接表达跨时间步的行为承诺（例如“收到提交请求后，系统最终一定会落到已提交或已回滚，且不会永远反复重试”）。**时序逻辑（Temporal Logic）**在普通逻辑之上引入时间模态算子，使整条执行轨迹的性质都能写成精确、无歧义的公式。[3][4]

给定状态迁移系统产生的一条无限执行轨迹 $\pi = s_0, s_1, s_2, \dots$，记 $\pi^i = s_i, s_{i+1}, \dots$ 为从第 $i$ 步开始的后缀轨迹。时序逻辑的核心任务，就是定义 $\pi \models \varphi$（轨迹 $\pi$ 满足时序公式 $\varphi$）的严格真值条件。

---

## 安全性与活性

在并发与分布式验证中，所有轨迹性质首先按失效形态切为两大正交类别：**安全性（Safety）**与**活性（Liveness）**。[1][2]

- **安全性（坏事永不发生）**：如果一条轨迹违反了安全性质，那么一定存在某个**有限长度的坏前缀**，一旦走到这一步，后面无论怎么补救都不可能再挽回。例如“旧版本写入者与新版本写入者绝不同时放行”“终态已提交后永不回退”。
- **活性（好事最终发生）**：无论系统前面已经走了多长的有限前缀，理论上总还存在某种延拓让性质最终成立。例如“任意步骤崩溃重启后，系统最终收敛到已提交或已回滚”“等待锁的进程最终能够获得锁”。

Bowen Alpern 与 Fred B. Schneider 证明了形式化验证中最重要的基础分解定理之一——**任意轨迹性质 $P$ 都可以表示为一条安全性质与一条活性性质的交集**：[2]

$$
P = P_{\text{safe}} \cap P_{\text{live}}
$$

这一分解直接决定了两种性质在反例形态和检测算法上的本质差异：安全性的反例永远是一条**有限路径**，广度优先搜索一撞到违规状态就能立刻停机报出最短步骤；而活性的反例必须是一条**无限执行轨迹**——在有限状态机中，它必然呈现为“一段前缀 + 一个无限打转的环”，即套索（Lasso）形态。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 256" role="img" aria-labelledby="fm-tl-t-sl fm-tl-d-sl">
			<title id="fm-tl-t-sl">安全性反例与活性反例的轨迹形态对照</title>
			<desc id="fm-tl-d-sl">上轨展示安全性违背反例：从初始态 s0 经有限步到达红色违规态 s3 后即刻确立失败，后续无法挽回。下轨展示活性违背反例：经前缀 s0 到 s2 进入由 s2、s3、s4 构成的闭合橙色套索循环，永远不进入目标终态。</desc>
			<defs>
				<marker id="fm-tl-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-tl-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-tl-ah-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-bd" x="28" y="28">SAFETY VIOLATION · 有限坏前缀（一旦越界永不可挽回）</text>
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
			<text class="t-s t-b t-bd" x="492" y="64">违规成立（最短反例）</text>
			<text class="t-xs t-m" x="492" y="82">例如 s₃ 出现双写者并存，无需再看后续步</text>
			<line class="ln-soft dash" x1="28" y1="118" x2="832" y2="118"/>
			<text class="t-kicker t-wn" x="28" y="144">LIVENESS VIOLATION · 无限套索循环（始终不达目标态）</text>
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
			<text class="t-xs t-wn t-sb" x="436" y="246" text-anchor="middle">无限循环环（活锁 / 饥饿）</text>
			<rect class="r-ok" x="652" y="166" width="176" height="48" rx="8" opacity="0.55"/>
			<text class="t-s t-b t-ok" x="740" y="186" text-anchor="middle">目标态 Q</text>
			<text class="t-xs t-m" x="740" y="204" text-anchor="middle">环内永远不可到达</text>
		</svg>
	</div>
	<figcaption>安全性与活性在反例结构上的根本分界：安全违背定格于有限前缀，活性违背表现为永不抵达目标态的无限套索循环。</figcaption>
</figure>

---

## 线性时序逻辑算子

**线性时序逻辑（LTL，Linear Temporal Logic）**把系统的一条执行看作离散的线性时间序列，通过四个基本时序算子组合出几乎全部常见的并发性质：

$$
\begin{aligned}
\pi \models \bigcirc \varphi &\iff \pi^1 \models \varphi \\
\pi \models \Box \varphi &\iff \forall i \ge 0,\; \pi^i \models \varphi \\
\pi \models \Diamond \varphi &\iff \exists i \ge 0,\; \pi^i \models \varphi \\
\pi \models \varphi \,\mathcal{U}\, \psi &\iff \exists j \ge 0,\; (\pi^j \models \psi \land \forall 0 \le i < j,\; \pi^i \models \varphi)
\end{aligned}
$$

四个算子之间存在明确的代数约简关系：$\Diamond \varphi \equiv \mathrm{true} \,\mathcal{U}\, \varphi$，$\Box \varphi \equiv \neg\Diamond\neg\varphi$，即“总是成立”等价于“永远不会出现不成立的时刻”。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 284" role="img" aria-labelledby="fm-tl-t-ops fm-tl-d-ops">
			<title id="fm-tl-t-ops">线性时序逻辑四种核心算子的时间轴语义</title>
			<desc id="fm-tl-d-ops">四行对齐同一条离散时间轴 s0 到 s5。第一行展示 Always(P)，全部状态节点满足 P；第二行展示 Eventually(P)，在 s3 处满足 P；第三行展示 P Until Q，从 s0 到 s2 持续满足 P 直至 s3 满足 Q；第四行展示响应性 Always(P 推出 Eventually Q)，每次出现 P 节点后方必对应出现一个 Q 节点。</desc>
			<text class="t-kicker" x="28" y="26">FORMULA</text>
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
	<figcaption>四种常用 LTL 算子在同一条离散轨迹上的直观语义：阴影圆点标出必须成立的状态位置，虚弧线表示请求与响应的跨步因果配对。</figcaption>
</figure>

在实际状态机规约中，绝大多数业务与协议要求都落在这五个复合模式里：

| 时序模式 | 算子写法 | 性质类别 | 状态机工程语义示例 |
| --- | --- | --- | --- |
| 不变性 | $\Box P$ | 安全性 | 任意时刻最多只有一个写入方持有租约 |
| 可达性 | $\Diamond P$ | 活性 | 启动割接后最终能够进入终态 |
| 响应性 | $\Box(P \to \Diamond Q)$ | 活性 | 每次发起退款请求后，最终必返回成功或明确失败 |
| 最终稳定 | $\Diamond\Box P$ | 活性 | 节点拓扑停止变化后，路由表最终稳定并保持一致 |
| 无限频发 | $\Box\Diamond P$ | 活性 | 后台心跳调度器持续存活，无限次触发探活检查 |

---

## 分支时间视角与 CTL

LTL 站在“单条执行轨迹”的视角，判定系统满足 $\varphi$ 意味着**从初始态出发的所有可能轨迹都满足 $\varphi$**。另一大分支是**计算树逻辑（CTL，Computation Tree Logic）**，它把系统的全部可能执行展开成一棵无限分叉树，并显式引入路径量词：

- $\mathbf{A}$（All paths）：从当前节点分叉出去的**每一条**路径都满足后续时序算子。
- $\mathbf{E}$（Exists a path）：从当前节点出发**至少存在一条**路径满足后续时序算子。

LTL 与 CTL 的表达能力互不包含。例如“无论系统运行到哪里，总存在一条路径能够重新回到初始态”可写成 CTL 公式 $\mathbf{A}\mathbf{G}\,\mathbf{E}\mathbf{F}\,\mathrm{Init}$，这在 LTL 中无法表达，因为 LTL 不能在轨迹中途切换去询问“是否存在另一条分支”；反过来，表达公平性与最终稳定的 LTL 公式 $\Diamond\Box P$ 在纯 CTL 中也无法等价写出。在分布式与状态机规约里，由于需要高频书写公平性假设，工程界更普遍采用基于线性时间的 LTL 或 TLA 体系。[3][4]

---

## 公平性与 TLA 行为公式

如果直接拿一个状态迁移系统去验证活性性质（例如 $\Box(\text{Requested} \to \Diamond \text{Done})$），模型检测器几乎一定会瞬间报出反例：系统完全可以在进入 `Requested` 之后，永远只执行停顿步或只调度其他无关进程，从而合法地永远不走到 `Done`。

为了排除这种“调度器故意饿死某动作”的退化轨迹，必须在规约里显式写出**公平性（Fairness）**假设。TLA 将公平性精准区分为弱公平与强公平两档：[3][4]

$$
\mathrm{WF}_v(A) \triangleq \Box\Diamond\langle A \rangle_v \lor \Box\Diamond\neg\mathrm{Enabled}\langle A \rangle_v
$$

$$
\mathrm{SF}_v(A) \triangleq \Box\Diamond\langle A \rangle_v \lor \Diamond\Box\neg\mathrm{Enabled}\langle A \rangle_v
$$

其中 $\langle A \rangle_v \equiv A \land (v' \neq v)$ 表示动作 $A$ 确实执行并改变了状态变量 $v$。两者的差别可以用同一把互斥锁一刀切开：

- **弱公平 $\mathrm{WF}_v(A)$**：如果动作 $A$ 从某一刻起**持续不断**保持启用，就必须最终被执行一次。适用于不与别人抢锁的独立后台推进步骤（例如定时刷盘或重试线程）。
- **强公平 $\mathrm{SF}_v(A)$**：即使动作 $A$ 的启用条件断断续续、时开时关（例如一把锁被其他进程反复抢占又释放），只要它**无限次重新变为启用**，就必须最终轮到它执行一次。

把初始态、单步迁移与公平性合取起来，就得到行为时序逻辑（TLA，Temporal Logic of Actions）的标准系统规约公式：[3][4]

$$
\mathrm{Spec} \triangleq \mathrm{Init} \land \Box[\mathrm{Next}]_v \land \mathrm{Fairness}
$$

其中 $[\mathrm{Next}]_v \equiv \mathrm{Next} \lor (v' = v)$ 显式允许状态保持不变的停顿步。这一看似多余的“允许不动”设计，是让高层抽象规约与底层多步实现能够建立严格精化关系的关键前提。[3]

---

## 参考文献

- [1] [Leslie Lamport：Proving the Correctness of Multiprocess Programs](https://lamport.azurewebsites.net/pubs/proving.pdf)：正式区分安全性（Safety）与活性（Liveness）两类并发程序性质的奠基论文（IEEE TSE, 1977）。
- [2] [Bowen Alpern, Fred B. Schneider：Defining Liveness](https://www.cs.cornell.edu/fbs/publications/DefLiveness.pdf)：严格刻画安全性与活性拓扑定义，并证明任意性质可分解为安全性与活性之交（Information Processing Letters, 1985）。
- [3] [Leslie Lamport：The Temporal Logic of Actions](https://lamport.azurewebsites.net/tla/tla.html)：提出 TLA 行为公式、停顿不变性与弱/强公平性形式的原始论文（ACM TOPLAS, 1994）。
- [4] [Leslie Lamport：Specifying Systems](https://lamport.azurewebsites.net/tla/book.html)：TLA+ 时序算子、公平性假设与活性验证实战指南。
