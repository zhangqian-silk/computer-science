---
pageClass: cs-article
---

# 状态迁移系统

无论是单机里的任务调度器、持久化升级流程，还是多节点共识协议，进入形式化推理之前都需要先翻译成同一种数学骨架——**状态迁移系统（Transition System）**。它剥离编程语言语法和硬件细节，只保留系统在不同时刻处于何种状态，以及允许通过哪些动作从当前状态走到下一个状态。[1]

一个标准的状态迁移系统定义为六元组：

$$
M = (S, S_0, A, \to, \mathrm{AP}, L)
$$

其中各个符号承担明确职责：

- $S$：系统全部可能状态的集合；若系统由状态变量 $v_1, \dots, v_m$ 刻画且各自取值域为 $D_i$，则状态空间大小为 $|S| = \prod_{i=1}^{m} |D_i|$。
- $S_0 \subseteq S$：初始状态集合，描述系统刚启动时的合法起点。
- $A$：原子动作集合，每个动作代表一次不可再分的步进操作。
- $\to \subseteq S \times A \times S$：状态迁移关系，记作 $s \xrightarrow{a} s'$，表示在状态 $s$ 下执行动作 $a$ 可到达次态 $s'$。
- $\mathrm{AP}$ 与 $L: S \to 2^{\mathrm{AP}}$：原子命题集合与标记函数，声明在每个状态 $s$ 中有哪些基本事实为真（例如“写入门控处于开启状态”或“版本已提交”）。

为了贯穿全篇，下面以一个真实常见的**双阶段升代割接状态机**为例：系统要把持久化数据从旧代际切到新代际，核心变量只有四个——当前阶段 `phase`（`Idle`、`Prepared`、`Committed`、`RolledBack`）、生效代际 `gen`（`1` 或 `2`）、写门控 `write_open`（布尔值）以及持久化标记 `journal`（`None`、`Prep`、`Done`）。这四个变量的笛卡尔积大小仅为 $4 \times 2 \times 2 \times 3 = 48$，却足以表达升代、提交、崩溃重启与回滚之间的全部安全约束。

---

## 状态空间与原子边界

把一段真实代码抽象成迁移系统时，最关键的建模决策是**确定动作的原子粒度**：一次动作 $s \xrightarrow{a} s'$ 在模型中被视为瞬间完成，中间不允许其他并发进程插队，也不允许在半途发生进程崩溃。[1]

如果把跨越多次落盘的操作草率合并成一条动作，模型就会掩盖真实的崩溃窗口；反之，如果把纯内存局部变量赋值逐行拆成独立动作，状态空间会迅速膨胀却带不来任何新的并发语义。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 284" role="img" aria-labelledby="fm-ts-t-atom fm-ts-d-atom">
			<title id="fm-ts-t-atom">原子粒度切分与真实落盘崩溃窗口透视</title>
			<desc id="fm-ts-d-atom">上方展示过度粗粒度的单步动作模型，把整个升代提交看成不可分割的一跳，掩盖了中间失效状态；下方放大透视真实执行链路，按持久化边界切分为写日志、刷盘重命名、开放新写入三个原子动作，中间清晰暴露出两个进程崩溃裂隙。</desc>
			<defs>
				<marker id="fm-ts-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-ts-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="28" y="28">COARSE ABSTRACTION · 过粗抽象（掩盖崩溃窗口）</text>
			<rect class="r-ctx" x="28" y="42" width="128" height="44" rx="8"/>
			<text class="t-s t-b t-ink" x="92" y="69" text-anchor="middle">Prepared (v1)</text>
			<path class="ln" d="M156 64L684 64" marker-end="url(#fm-ts-ah)"/>
			<rect class="lbl-chip" x="316" y="48" width="212" height="30" rx="6"/>
			<text class="t-xs t-m" x="422" y="67" text-anchor="middle">合并为单一原子动作 CommitAll</text>
			<rect class="r-ok" x="692" y="42" width="140" height="44" rx="8"/>
			<text class="t-s t-b t-ink" x="762" y="69" text-anchor="middle">Committed (v2)</text>
			<path class="ln-soft dash" d="M422 80L422 118" marker-end="url(#fm-ts-ah)"/>
			<text class="t-xs t-m" x="434" y="104">放大真实落盘步骤</text>
			<text class="t-kicker t-exec" x="28" y="134">REAL PERSISTENCE BOUNDARY · 按真实落盘边界切分原子动作</text>
			<rect class="r-exec" x="28" y="144" width="176" height="58" rx="8"/>
			<text class="t-s t-b t-ink" x="116" y="168" text-anchor="middle">动作 1：写提交标记</text>
			<text class="t-xs t-mono t-m" x="116" y="188" text-anchor="middle">journal' = Done</text>
			<path class="ln" d="M204 173L336 173" marker-end="url(#fm-ts-ah)"/>
			<path class="ln-bd dash" d="M270 173L270 226" marker-end="url(#fm-ts-ah-bd)"/>
			<rect class="r-bd" x="212" y="230" width="116" height="36" rx="6"/>
			<text class="t-xs t-b t-bd" x="270" y="252" text-anchor="middle">崩溃窗口 A</text>
			<rect class="r-exec" x="344" y="144" width="176" height="58" rx="8"/>
			<text class="t-s t-b t-ink" x="432" y="168" text-anchor="middle">动作 2：切换生效代际</text>
			<text class="t-xs t-mono t-m" x="432" y="188" text-anchor="middle">gen' = 2</text>
			<path class="ln" d="M520 173L652 173" marker-end="url(#fm-ts-ah)"/>
			<path class="ln-bd dash" d="M586 173L586 226" marker-end="url(#fm-ts-ah-bd)"/>
			<rect class="r-bd" x="528" y="230" width="116" height="36" rx="6"/>
			<text class="t-xs t-b t-bd" x="586" y="252" text-anchor="middle">崩溃窗口 B</text>
			<rect class="r-ok" x="660" y="144" width="172" height="58" rx="8"/>
			<text class="t-s t-b t-ink" x="746" y="168" text-anchor="middle">动作 3：重开写门控</text>
			<text class="t-xs t-mono t-m" x="746" y="188" text-anchor="middle">write_open' = TRUE</text>
		</svg>
	</div>
	<figcaption>动作原子边界的选取：只有把每次真实持久化落盘、加锁释放或外部通信切为独立动作，模型才能暴露出介于两步之间的崩溃重启窗口。</figcaption>
</figure>

工程建模中划分原子动作遵循一条直接准则：**凡是外部观察者能看到中间结果的位置（数据库事务提交、文件原子重命名、释放互斥锁、发送网络消息），都必须成为动作切分点**；纯内存的临时计算若不共享给其他执行流，则合并到相邻动作内部。

---

## 动作启用条件与非确定性

在状态迁移系统中，动作并不是无条件触发的。每条动作 $a$ 通常拆成两部分：判定当前状态是否允许执行的前置守卫，称为**启用条件（Enabling Condition / Guard）**，以及描述状态变量如何变化的**次态关系（Next-State Relation）**。[1][3]

用逻辑谓词写出来，状态 $s$ 下动作 $a$ 启用，当且仅当存在至少一个后继状态 $s'$ 满足迁移关系：

$$
\mathrm{Enabled}(a, s) \iff \exists s' \in S,\; s \xrightarrow{a} s'
$$

当同一个状态 $s$ 同时满足多个动作的启用条件时，系统便出现**非确定性（Nondeterminism）**。形式化建模刻意保留而非消除非确定性，因为它同时刻画了两类不可预测的真实行为：

- **并发调度非确定性**：两个独立进程都处于就绪态时，模型不假设操作系统按固定顺序调度，而是允许任意一方先走一步。
- **环境故障非确定性**：网络丢包、消息重排、超时重试和进程随时崩溃，在迁移系统中都是随时处于启用态的环境动作，从而把“最坏的运气”全部纳入状态图。[2]

---

## 并发交错与执行轨迹

从任意初始状态 $s_0 \in S_0$ 出发，沿迁移关系不断前进，就得到一条**执行轨迹（Trace）**：

$$
\pi = s_0 \xrightarrow{a_1} s_1 \xrightarrow{a_2} s_2 \xrightarrow{a_3} \cdots
$$

单线程程序只需顺着控制流看一条或少数几条轨迹；而并发系统的核心复杂性来自**交错语义（Interleaving Semantics）**——多个并发实体各自的原子步可以按任意合法偏序交错排列。

假设有 $n$ 个互不阻塞的并发进程，每个进程按顺序执行 $k$ 个原子步，则它们合并产生的不同交错路径总数由多项式系数决定：

$$
N_{\text{interleave}}(n, k) = \frac{(nk)!}{(k!)^n}
$$

代入很小的数字就能看出增长速度：当 $n = 2, k = 4$ 时，共有 $\frac{8!}{(4!)^2} = 70$ 条交错路径；当进程数仅增加到 $n = 3, k = 4$ 时，路径数骤增至 $\frac{12!}{(4!)^3} = 34{,}650$ 条。这也是为什么人工画一两张时序图几乎必然漏掉并发缺陷。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 840 300" role="img" aria-labelledby="fm-ts-t-grid fm-ts-d-grid">
			<title id="fm-ts-t-grid">双进程并发积图与竞态交错路径</title>
			<desc id="fm-ts-d-grid">左侧以二维网格呈现进程 A（横轴）与进程 B（纵轴）的联合状态空间，每个交点代表二元组状态 (sA, sB)。绿色折线展示先完结 A 再执行 B 的安全交错路径；红色折线展示两步交替进入右上角红色非法竞态状态的危险交错。右侧列出两条路径对应的时间步对比。</desc>
			<defs>
				<marker id="fm-ts-g-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-ts-g-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="36" y="28">PRODUCT GRAPH · 联合状态网格 (sA, sB)</text>
			<text class="t-xs t-m" x="148" y="48" text-anchor="middle">A0 初始</text>
			<text class="t-xs t-m" x="268" y="48" text-anchor="middle">A1 读旧值</text>
			<text class="t-xs t-m" x="388" y="48" text-anchor="middle">A2 写新代</text>
			<text class="t-xs t-m" x="108" y="76" text-anchor="end">B0 初始</text>
			<text class="t-xs t-m" x="108" y="160" text-anchor="end">B1 读旧值</text>
			<text class="t-xs t-m" x="108" y="244" text-anchor="end">B2 回写旧代</text>
			<line class="ln-soft" x1="148" y1="72" x2="388" y2="72"/>
			<line class="ln-soft" x1="148" y1="156" x2="388" y2="156"/>
			<line class="ln-soft" x1="148" y1="240" x2="388" y2="240"/>
			<line class="ln-soft" x1="148" y1="72" x2="148" y2="240"/>
			<line class="ln-soft" x1="268" y1="72" x2="268" y2="240"/>
			<line class="ln-soft" x1="388" y1="72" x2="388" y2="240"/>
			<rect class="r-bd-soft" x="348" y="208" width="80" height="60" rx="8"/>
			<text class="t-xs t-b t-bd" x="388" y="262" text-anchor="middle">旧值覆盖新代</text>
			<path class="ln-ok" d="M148 72L268 72L388 72L388 148" marker-end="url(#fm-ts-g-ok)"/>
			<path class="ln-bd" d="M148 72L148 156L268 156L388 156L388 228" marker-end="url(#fm-ts-g-bd)"/>
			<circle class="r-ctx-hi" cx="148" cy="72" r="7"/>
			<circle class="hollow" cx="268" cy="72" r="5"/>
			<circle class="r-ok" cx="388" cy="72" r="6"/>
			<circle class="hollow" cx="148" cy="156" r="5"/>
			<circle class="r-wn" cx="268" cy="156" r="6"/>
			<circle class="r-ok" cx="388" cy="156" r="6"/>
			<circle class="hollow" cx="148" cy="240" r="5"/>
			<circle class="hollow" cx="268" cy="240" r="5"/>
			<circle class="r-bd" cx="388" cy="240" r="7"/>
			<text class="t-xs t-b t-ctx" x="130" y="62" text-anchor="end">s₀</text>
			<rect class="r-ok" x="492" y="56" width="320" height="84" rx="8"/>
			<text class="t-s t-b t-ok" x="510" y="80">安全交错（绿色路径）</text>
			<text class="t-xs t-ink" x="510" y="102">A 先完成读与写升代，B 随后读取时</text>
			<text class="t-xs t-m" x="510" y="122">看到新代际并拒绝回写旧值，安全终止</text>
			<rect class="r-bd" x="492" y="164" width="320" height="92" rx="8"/>
			<text class="t-s t-b t-bd" x="510" y="188">竞态交错（红色路径）</text>
			<text class="t-xs t-ink" x="510" y="210">B 先读到旧代际后被挂起，A 完成升代，</text>
			<text class="t-xs t-ink" x="510" y="230">B 恢复执行直接覆盖写回，破坏单调不变量</text>
			<text class="t-xs t-m" x="510" y="248">触发点位于中间态 (A1, B1) 之后的交错分支</text>
		</svg>
	</div>
	<figcaption>双进程并发交错的几何视图：同一组原子操作因调度顺序不同，在联合状态网格中走出安全分支与覆盖旧值的竞态分支。</figcaption>
</figure>

把并发系统画成状态图后，就能直观理解为什么形式化建模关注“所有可达状态”而非“典型正常流程”：只要初始态出发存在哪怕一条通往红色格子的边，系统在并发下就不安全。

---

## 死锁与合法终态

迁移系统中另一类常见结构性质是**死锁（Deadlock）**。形式上，状态 $s$ 的后继集合记作：

$$
\mathrm{post}(s) = \{ s' \in S \mid \exists a \in A,\; s \xrightarrow{a} s' \}
$$

当系统从 $S_0$ 可达某个状态 $s$ 且满足 $\mathrm{post}(s) = \varnothing$ 时，系统既没有合法动作可走，也无法继续推进，这就构成迁移系统意义上的死锁。[1]

工程建模时必须严格区分两种无动作推进的情形：

- **意外僵死**：例如割接写到一半崩溃后，恢复程序既不满足继续提交的条件，也不满足回滚条件，导致系统永久卡死在中间态，这是必须暴露出来的真实缺陷。
- **预期终态**：例如任务进入 `Completed` 或割接进入 `Committed` 后本来就不再变化。如果在建模时把预期终态直接写成 $\mathrm{post}(s) = \varnothing$，自动死锁检测器会将其误报为死锁；标准做法是为合法终态显式补充一条保持状态不变的自环停顿步 $s \to s$，使“正常结束”与“非法卡死”在状态图里泾渭分明。[1][3]

---

## 参考文献

- [1] [Leslie Lamport：Specifying Systems](https://lamport.azurewebsites.net/tla/book.html)：状态机、原子动作、启用条件与死锁建模的基础教材。
- [2] [Leslie Lamport：Proving the Correctness of Multiprocess Programs](https://lamport.azurewebsites.net/pubs/proving.pdf)：多进程并发程序交错语义与正确性证明的早期经典论文（IEEE TSE, 1977）。
- [3] [Leslie Lamport：The Temporal Logic of Actions](https://lamport.azurewebsites.net/tla/tla.html)：将状态迁移、次态关系与停顿步统一进逻辑公式的原始论文（ACM TOPLAS, 1994）。
