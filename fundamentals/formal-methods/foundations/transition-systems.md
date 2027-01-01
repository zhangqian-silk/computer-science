---
pageClass: cs-article
---

# 状态迁移系统

**状态迁移系统（Transition System）**是形式化方法中描述离散动态系统行为的通用数学模型。无论是硬件时序电路、多进程并发程序还是网络通信协议，进入逻辑推理或模型检测之前，都会先抽象为由状态与状态跃迁构成的有向图结构。[1][2]

一个标准的状态迁移系统定义为六元组：

$$
TS = (S, \mathrm{Act}, \to, I, \mathrm{AP}, L)
$$

各个数学成分的含义严格界定如下：

- $S$：系统全部状态的集合（可为有限集或可数无限集）。
- $\mathrm{Act}$：动作标号集合，用于区分不同类型的跃迁事件或同步信号。
- $\to \subseteq S \times \mathrm{Act} \times S$：状态迁移关系，记 $(s, \alpha, s') \in \to$ 为 $s \xrightarrow{\alpha} s'$。
- $I \subseteq S$：初始状态集合。
- $\mathrm{AP}$：原子命题（Atomic Propositions）集合，表示可在单个状态上判定的基本布尔事实。
- $L: S \to 2^{\mathrm{AP}}$：状态标记函数，赋予每个状态 $s$ 在该时刻为真的原子命题子集。

在形式化方法的不同分支中，这一定义常特化为两种常见变体：**带标号迁移系统（LTS，Labeled Transition System）**略去 $\mathrm{AP}$ 与 $L$，专注于动作标号驱动的外部交互，是进程代数与互模拟理论的标准模型；**Kripke 结构**则略去动作标号 $\mathrm{Act}$，专注于状态命题标记，并通常要求迁移关系满足左全性（每个状态至少存在一个后继），是时序逻辑模型检测的标准语义结构。

---

## 执行片段、路径与迹

对于给定状态迁移系统 $TS$，记状态 $s$ 在动作 $\alpha$ 下的直接后继集为 $\mathrm{Post}(s, \alpha) = \{s' \in S \mid s \xrightarrow{\alpha} s'\}$，全部直接后继集为 $\mathrm{Post}(s) = \bigcup_{\alpha \in \mathrm{Act}} \mathrm{Post}(s, \alpha)$。系统从初始态出发动态演化，产生三个抽象程度递增的语义对象：

- **执行片段（Execution Fragment）**：状态与动作交替的有限或无限序列 $\varrho = s_0 \alpha_1 s_1 \alpha_2 s_2 \cdots$，满足每一步皆有 $s_i \xrightarrow{\alpha_{i+1}} s_{i+1}$；若 $s_0 \in I$，则称为初始执行片段。
- **极大路径（Maximal Path）**：省去动作标号后的状态序列 $\pi = s_0 s_1 s_2 \cdots$，且要么是无限序列，要么停在无后继的终止状态（$\mathrm{Post}(s_n) = \varnothing$）。
- **迹（Trace）**：将内部状态隐藏，仅保留每个时刻可观测原子命题集合构成的字序列：

$$
\mathrm{trace}(\pi) = L(s_0)\, L(s_1)\, L(s_2) \cdots \in (2^{\mathrm{AP}})^\omega
$$

系统的全部线性可观测行为记作 $\mathrm{Traces}(TS) = \{ \mathrm{trace}(\pi) \mid \pi \text{ 为 } TS \text{ 的初始极大路径} \}$。线性时间理论只根据 $\mathrm{Traces}(TS)$ 判断系统是否等价或满足性质，而分支时间理论则保留每一步的分叉结构，将系统展开为一棵计算树。

---

## 并发组合与交错语义

并发系统由多个独立子系统并行运行而成。在状态迁移系统框架下，两个子系统 $TS_1 = (S_1, \mathrm{Act}_1, \to_1, I_1, \mathrm{AP}_1, L_1)$ 与 $TS_2 = (S_2, \mathrm{Act}_2, \to_2, I_2, \mathrm{AP}_2, L_2)$ 的组合通过笛卡尔积状态空间 $S_1 \times S_2$ 定义，记作 $TS_1 \parallel_H TS_2$，其中 $H \subseteq \mathrm{Act}_1 \cap \mathrm{Act}_2$ 为需要双方共同参与的同步握手动作集合。

组合系统的迁移关系由两条结构操作语义规则给出：

$$
\frac{s_1 \xrightarrow{\alpha}_1 s_1'}{\langle s_1, s_2 \rangle \xrightarrow{\alpha} \langle s_1', s_2 \rangle}\; (\alpha \notin H) \qquad
\frac{s_2 \xrightarrow{\alpha}_2 s_2'}{\langle s_1, s_2 \rangle \xrightarrow{\alpha} \langle s_1, s_2' \rangle}\; (\alpha \notin H)
$$

$$
\frac{s_1 \xrightarrow{\alpha}_1 s_1' \quad s_2 \xrightarrow{\alpha}_2 s_2'}{\langle s_1, s_2 \rangle \xrightarrow{\alpha} \langle s_1', s_2' \rangle}\; (\alpha \in H)
$$

当 $H = \varnothing$ 时，系统退化为纯粹的**异步交错（Asynchronous Interleaving）**——同一时刻由非确定性调度择一推进一个子系统；当 $H \neq \varnothing$ 时，属于 $H$ 的动作必须等待双方同时就绪后同步跃迁，用于刻画通道通信、屏障或锁握手。

若 $n$ 个互不阻塞的并发进程各自顺序执行 $k$ 个原子步，纯粹异步交错产生的不同执行路径总数为多项式系数：

$$
N_{\text{interleave}}(n, k) = \frac{(nk)!}{(k!)^n}
$$

当 $n = 2, k = 4$ 时共有 $70$ 条交错路径；当进程数仅增至 $n = 3, k = 4$ 时，路径数便飙升至 $34{,}650$ 条。

以经典的双进程互斥临界区问题为例，设进程 $P_1, P_2$ 各自拥有三个控制位置：非临界区（$\text{noncrit}$）、等待区（$\text{wait}$）与临界区（$\text{crit}$），通过共享二元信号量 $y \in \{0, 1\}$ 同步进入临界区。无信号量约束时，两进程异步交错可达右下角互斥违背态 $\langle \text{crit}_1, \text{crit}_2 \rangle$；加入同步动作 $\text{req}$ 与 $\text{rel}$ 后，通向违背态的迁移边被彻底裁除。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 304" role="img" aria-labelledby="fm-ts-t-prod fm-ts-d-prod">
			<title id="fm-ts-t-prod">双进程互斥临界区的并发积状态图</title>
			<desc id="fm-ts-d-prod">左侧以 3x3 笛卡尔积网格展示进程 P1（横轴）与进程 P2（纵轴）的联合状态空间，坐标为 noncrit、wait、crit。绿色实线标出受共享信号量门控后的合法可达状态与进入临界区路径；通往右下角红色禁区 (crit1, crit2) 的两条边画为红色虚线并标记截断，右侧对比无约束交错与信号量约束后的可达性差异。</desc>
			<defs>
				<marker id="fm-ts-p-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-ts-p-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-ts-p-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="32" y="26">PRODUCT TRANSITION SYSTEM · P₁ ∥ P₂</text>
			<text class="t-xs t-mono t-m" x="152" y="44" text-anchor="middle">noncrit₁</text>
			<text class="t-xs t-mono t-m" x="272" y="44" text-anchor="middle">wait₁</text>
			<text class="t-xs t-mono t-m" x="392" y="44" text-anchor="middle">crit₁</text>
			<text class="t-xs t-mono t-m" x="112" y="76" text-anchor="end">noncrit₂</text>
			<text class="t-xs t-mono t-m" x="112" y="160" text-anchor="end">wait₂</text>
			<text class="t-xs t-mono t-m" x="112" y="244" text-anchor="end">crit₂</text>
			<rect class="r-bd-soft" x="348" y="206" width="88" height="66" rx="8"/>
			<text class="t-xs t-b t-bd" x="392" y="264" text-anchor="middle">互斥违背区</text>
			<path class="ln" d="M160 72L260 72" marker-end="url(#fm-ts-p-m)"/>
			<path class="ln-ok" d="M280 72L380 72" marker-end="url(#fm-ts-p-ok)"/>
			<path class="ln" d="M152 80L152 146" marker-end="url(#fm-ts-p-m)"/>
			<path class="ln" d="M272 80L272 146" marker-end="url(#fm-ts-p-m)"/>
			<path class="ln" d="M392 80L392 146" marker-end="url(#fm-ts-p-m)"/>
			<path class="ln" d="M160 156L260 156" marker-end="url(#fm-ts-p-m)"/>
			<path class="ln-ok" d="M280 156L380 156" marker-end="url(#fm-ts-p-ok)"/>
			<path class="ln-ok" d="M152 164L152 230" marker-end="url(#fm-ts-p-ok)"/>
			<path class="ln-ok" d="M272 164L272 230" marker-end="url(#fm-ts-p-ok)"/>
			<path class="ln" d="M160 240L260 240" marker-end="url(#fm-ts-p-m)"/>
			<path class="ln-bd dash" d="M280 240L376 240" marker-end="url(#fm-ts-p-bd)"/>
			<path class="ln-bd dash" d="M392 164L392 224" marker-end="url(#fm-ts-p-bd)"/>
			<circle class="r-ctx-hi" cx="152" cy="72" r="7"/>
			<text class="t-xs t-b t-ctx" x="138" y="92" text-anchor="end">s₀</text>
			<circle class="hollow" cx="272" cy="72" r="5.5"/>
			<circle class="r-ok" cx="392" cy="72" r="6.5"/>
			<circle class="hollow" cx="152" cy="156" r="5.5"/>
			<circle class="r-wn" cx="272" cy="156" r="6.5"/>
			<circle class="r-ok" cx="392" cy="156" r="6.5"/>
			<circle class="r-ok" cx="152" cy="240" r="6.5"/>
			<circle class="r-ok" cx="272" cy="240" r="6.5"/>
			<circle class="r-bd" cx="392" cy="240" r="7"/>
			<rect class="r-ok" x="496" y="48" width="336" height="96" rx="8"/>
			<text class="t-s t-b t-ok" x="514" y="72">带信号量同步约束（y ∈ {0, 1}）</text>
			<text class="t-xs t-ink" x="514" y="96">在竞争态 (wait₁, wait₂) 中仅有一方能通过 y=1</text>
			<text class="t-xs t-ink" x="514" y="116">将 y 置 0 并进入临界区，另一方阻塞等待释放，</text>
			<text class="t-xs t-m" x="514" y="134">红色虚线边不再启用，禁区 (crit₁, crit₂) 不可达</text>
			<rect class="r-bd" x="496" y="164" width="336" height="96" rx="8"/>
			<text class="t-s t-b t-bd" x="514" y="188">无约束异步交错（H = ∅）</text>
			<text class="t-xs t-ink" x="514" y="212">当 P₁ 进入 crit₁ 后，P₂ 仍可独立执行 wait₂→crit₂，</text>
			<text class="t-xs t-ink" x="514" y="232">状态图存在多条路径抵达右下角 (crit₁, crit₂)，</text>
			<text class="t-xs t-m" x="514" y="250">直接破坏互斥安全不变量 ¬(crit₁ ∧ crit₂)</text>
		</svg>
	</div>
	<figcaption>并发积图视图：并发系统的全部交错行为构成高维状态网格，同步机制的数学本质是剪除通向非法联合状态的迁移边。</figcaption>
</figure>

---

## 动作原子性与非确定性

状态迁移系统用一条单步迁移 $s \xrightarrow{\alpha} s'$ 刻画一个**原子动作**：在动作执行期间不存在可观察的中间状态，其他并发进程也不能中途插入。因此，同一段并发算法在不同的原子粒度抽象下会形成截然不同的迁移系统。[1][3]

以两个并发进程同时对共享变量 $x$（初值为 $0$）执行自增 `x := x + 1` 为例：

- **粗粒度原子模型**：将整个 `x := x + 1` 视为不可分割的一步，无论谁先执行，最终结果恒为 $x = 2$。
- **细粒度寄存器模型**：将自增拆为读取 $r_i \leftarrow x$、局部加一 $r_i \leftarrow r_i + 1$ 与回写 $x \leftarrow r_i$ 三个原子动作，交错调度便允许两方同时读到 $0$ 并先后回写 $1$，最终丢失一次更新。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 214" role="img" aria-labelledby="fm-ts-t-gran fm-ts-d-gran">
			<title id="fm-ts-t-gran">粗粒度与细粒度原子抽象对并发可达结果的影响</title>
			<desc id="fm-ts-d-gran">上方为粗粒度单步原子模型，两个自增操作顺序不可打断，终态唯一为 x=2；下方拆解为 Load、Add、Store 三个原子步，中间暴露交错点，允许进程 B 在进程 A 回写前读入旧值 x=0，导致终态出现 x=1 的丢失更新。</desc>
			<defs>
				<marker id="fm-ts-gr-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-ts-gr-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ok" x="28" y="26">COARSE ATOMICITY · 粗粒度单步原子抽象（终态恒为 x = 2）</text>
			<rect class="r-ctx" x="28" y="40" width="112" height="44" rx="8"/><text class="t-s t-mono t-b t-ink" x="84" y="67" text-anchor="middle">x = 0</text>
			<path class="ln" d="M140 62L272 62" marker-end="url(#fm-ts-gr-ah)"/>
			<text class="t-xs t-mono t-m" x="206" y="54" text-anchor="middle">P₁: x := x + 1</text>
			<rect class="r-ctx" x="280" y="40" width="112" height="44" rx="8"/><text class="t-s t-mono t-b t-ink" x="336" y="67" text-anchor="middle">x = 1</text>
			<path class="ln" d="M392 62L524 62" marker-end="url(#fm-ts-gr-ah)"/>
			<text class="t-xs t-mono t-m" x="458" y="54" text-anchor="middle">P₂: x := x + 1</text>
			<rect class="r-ok" x="532" y="40" width="128" height="44" rx="8"/><text class="t-s t-mono t-b t-ok" x="596" y="67" text-anchor="middle">x = 2（唯一）</text>
			<line class="ln-soft dash" x1="28" y1="108" x2="832" y2="108"/>
			<text class="t-kicker t-bd" x="28" y="132">FINE ATOMICITY · 拆分为 Load / Add / Store（暴露交错丢失更新）</text>
			<rect class="r-ctx" x="28" y="148" width="136" height="46" rx="8"/>
			<text class="t-xs t-mono t-b t-ink" x="96" y="168" text-anchor="middle">P₁: Load r₁←x</text>
			<text class="t-xs t-m" x="96" y="185" text-anchor="middle">r₁ = 0</text>
			<path class="ln-bd" d="M164 171L208 171" marker-end="url(#fm-ts-gr-bd)"/>
			<rect class="r-wn" x="214" y="148" width="144" height="46" rx="8"/>
			<text class="t-xs t-mono t-b t-wn" x="286" y="168" text-anchor="middle">P₂: Load r₂←x</text>
			<text class="t-xs t-m" x="286" y="185" text-anchor="middle">交错插入 · r₂ = 0</text>
			<path class="ln-bd" d="M358 171L402 171" marker-end="url(#fm-ts-gr-bd)"/>
			<rect class="r-ctx" x="408" y="148" width="140" height="46" rx="8"/>
			<text class="t-xs t-mono t-b t-ink" x="478" y="168" text-anchor="middle">P₁: Store x←1</text>
			<text class="t-xs t-m" x="478" y="185" text-anchor="middle">x = 1</text>
			<path class="ln-bd" d="M548 171L592 171" marker-end="url(#fm-ts-gr-bd)"/>
			<rect class="r-bd" x="598" y="148" width="234" height="46" rx="8"/>
			<text class="t-xs t-mono t-b t-bd" x="715" y="168" text-anchor="middle">P₂: Store x←1（覆盖）</text>
			<text class="t-xs t-bd" x="715" y="185" text-anchor="middle">终态 x = 1 ≠ 2</text>
		</svg>
	</div>
	<figcaption>原子粒度对可达状态的影响：粗粒度抽象会隐藏真实交错缺陷，而按共享状态访问边界切分的细粒度模型能暴露出丢失更新。</figcaption>
</figure>

当状态 $s$ 同时满足多条迁移的启用条件时，即 $|\mathrm{Post}(s)| > 1$，系统呈现**非确定性（Nondeterminism）**。在形式化模型中，非确定性承担三重角色：刻画未知的并发调度顺序、抽象掉尚未指定的内部算法分支（留给后续精化决定），以及表达不可控的外部环境输入与故障事件。[1][2]

---

## 终止状态与死锁

状态迁移系统用无后继状态精确定义**终止（Termination）**与**死锁（Deadlock）**。若存在从初始态集合 $I$ 可达的状态 $s$ 满足：

$$
\mathrm{Post}(s) = \varnothing
$$

则系统到达 $s$ 后无法继续执行任何迁移。在反应式系统（预期持续运行的并发协议、硬件控制器或操作系统内核）中，任何可达的 $\mathrm{Post}(s) = \varnothing$ 状态都直接对应**死锁**；而在预期在完成计算后正常结束的终止型系统中，则需要将**预期终态**与**意外卡死**区分开来——在 Kripke 结构或 TLA 等要求无限轨迹的语义框架里，标准做法是为合法终态显式补充自环停顿步 $s \to s$，从而让死锁检测器精准锁定真正非法的阻塞状态。[2][3]

---

## 参考文献

- [1] [Leslie Lamport：Proving the Correctness of Multiprocess Programs](https://lamport.azurewebsites.net/pubs/proving.pdf)：多进程并发程序交错模型、互斥验证与原子动作粒度的早期奠基论文（IEEE TSE, 1977）。
- [2] [Leslie Lamport：Specifying Systems](https://lamport.azurewebsites.net/tla/book.html)：状态迁移系统、非确定性动作、并发组合与终止建模的系统教材。
- [3] [Leslie Lamport：The Temporal Logic of Actions](https://lamport.azurewebsites.net/tla/tla.html)：将状态迁移、次态谓词与停顿自环统一进形式逻辑框架的原始论文（ACM TOPLAS, 1994）。
