---
pageClass: cs-article
---

# 模型检测

有了状态迁移系统 $M$ 和时序逻辑规约 $\varphi$ 之后，**模型检测（Model Checking）**负责用算法自动回答 $M \models \varphi$ 是否成立。与需要人工推导步骤的定理证明不同，模型检测在有限状态空间内全自动穷尽可达行为；一旦发现违规，它能立刻吐出一条精确的**反例轨迹（Counterexample Trace）**，把隐藏在几十步并发交错后的缺陷还原成可逐行复盘的步骤清单。[1][4]

---

## 显式状态搜索与反例生成

以 TLA+ 的核心检测引擎 TLC 为代表的**显式状态模型检测器（Explicit-State Model Checker）**，本质上是一台在状态图上运行广度优先搜索（BFS）的系统化遍历引擎。[1][3]

从初始状态集 $S_0$ 入队开始，检测器维护两份核心数据结构：待扩展队列 `Queue` 与已访问状态指纹集 `Visited`。每次出队一个状态 $s$，检测器会依次执行三件事：

1. 校验当前状态是否满足全部安全不变量；一旦不满足，立刻停机并沿父指针回溯出从 $S_0$ 到 $s$ 的反例路径。
2. 计算全部启用动作生成的后继集合 $\mathrm{post}(s)$；若 $\mathrm{post}(s) = \varnothing$ 且开启死锁检查，立即报告死锁反例。
3. 对每个新后继计算哈希指纹，未出现在 `Visited` 中的状态入队继续展开，已访问过的状态直接剪枝去重。

**采用广度优先按层展开带来一个关键工程优势：它首次撞到的安全违规或死锁，天然就是步数最短的最小反例。**

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 284" role="img" aria-labelledby="fm-mc-t-bfs fm-mc-d-bfs">
			<title id="fm-mc-t-bfs">显式模型检测广度优先波前搜索与最短反例回溯</title>
			<desc id="fm-mc-d-bfs">从左向右按深度 d=0 到 d=3 呈现广度优先搜索波前。正常状态节点逐层扩展，虚线回边表示命中 Visited 指纹集后剪枝去重；在第 3 层首次遇到红色违规状态 s_bad 后立即终止搜索，并以加粗红线标出最短反例路径。</desc>
			<defs>
				<marker id="fm-mc-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-mc-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-mc-ah-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<line class="ln-soft dash" x1="196" y1="36" x2="196" y2="256"/>
			<line class="ln-soft dash" x1="396" y1="36" x2="396" y2="256"/>
			<line class="ln-soft dash" x1="596" y1="36" x2="596" y2="256"/>
			<text class="t-kicker" x="96" y="26" text-anchor="middle">DEPTH d = 0</text>
			<text class="t-kicker" x="296" y="26" text-anchor="middle">DEPTH d = 1</text>
			<text class="t-kicker" x="496" y="26" text-anchor="middle">DEPTH d = 2</text>
			<text class="t-kicker t-bd" x="720" y="26" text-anchor="middle">DEPTH d = 3 · 命中停止</text>
			<path class="ln" d="M114 148L274 84" marker-end="url(#fm-mc-ah)"/>
			<path class="ln-bd" d="M114 148L274 208" marker-end="url(#fm-mc-ah-bd)"/>
			<path class="ln" d="M314 84L474 64" marker-end="url(#fm-mc-ah)"/>
			<path class="ln" d="M314 84L474 132" marker-end="url(#fm-mc-ah)"/>
			<path class="ln-bd" d="M314 208L474 208" marker-end="url(#fm-mc-ah-bd)"/>
			<path class="ln-obs dash" d="M496 150C464 176 340 120 314 96" marker-end="url(#fm-mc-ah-obs)"/>
			<text class="t-xs t-obs" x="404" y="176" text-anchor="middle">指纹去重</text>
			<path class="ln" d="M514 64L670 84" marker-end="url(#fm-mc-ah)"/>
			<path class="ln-bd" d="M514 208L668 208" marker-end="url(#fm-mc-ah-bd)"/>
			<circle class="r-ctx-hi" cx="96" cy="148" r="20"/>
			<text class="t-xs t-math t-b t-ctx" x="96" y="152" text-anchor="middle">s₀</text>
			<circle class="r-ctx" cx="296" cy="84" r="18"/>
			<text class="t-xs t-math t-b t-ink" x="296" y="88" text-anchor="middle">s₁</text>
			<circle class="r-bd-soft" cx="296" cy="208" r="18"/>
			<text class="t-xs t-math t-b t-bd" x="296" y="212" text-anchor="middle">s₂</text>
			<circle class="r-ctx" cx="496" cy="64" r="18"/>
			<text class="t-xs t-math t-b t-ink" x="496" y="68" text-anchor="middle">s₃</text>
			<circle class="r-ctx" cx="496" cy="132" r="18"/>
			<text class="t-xs t-math t-b t-ink" x="496" y="136" text-anchor="middle">s₄</text>
			<circle class="r-bd-soft" cx="496" cy="208" r="18"/>
			<text class="t-xs t-math t-b t-bd" x="496" y="212" text-anchor="middle">s₅</text>
			<circle class="r-ctx" cx="692" cy="84" r="18"/>
			<text class="t-xs t-math t-b t-ink" x="692" y="88" text-anchor="middle">s₆</text>
			<rect class="r-bd" x="676" y="182" width="156" height="52" rx="8"/>
			<text class="t-s t-b t-bd" x="754" y="204" text-anchor="middle">s_bad 违反 Inv</text>
			<text class="t-xs t-m" x="754" y="222" text-anchor="middle">最短反例：s₀→s₂→s₅→s_bad</text>
		</svg>
	</div>
	<figcaption>显式模型检测按层广度优先展开状态图，借助指纹集合合并重复状态，并在首次撞上违规节点时立刻回溯出最短反例轨迹。</figcaption>
</figure>

对于活性性质（如 $\Box(P \to \Diamond Q)$），单看节点状态无法判定违规；检测器需要在完整状态图构建完成后，搜索是否存在满足公平性假设却永远不触达目标态的强连通分量（即套索环），因此活性检查的计算开销通常显著高于纯安全性检查。[1]

---

## 状态空间爆炸与归约机制

模型检测最核心的物理瓶颈是**状态空间爆炸（State Space Explosion）**：系统每增加一个独立状态变量或一个并发参与者，可达状态总数往往以乘积甚至指数级增长：

$$
|S| \le \prod_{i=1}^{m} |D_i|
$$

一旦状态数冲到数亿乃至无限（例如模型里放进了无界递增的请求序号或无限重试计数），显式 BFS 就会在几分钟内耗尽内存与时间。工程与学术界围绕这一瓶颈演化出四类正交的治理机制：

| 归约机制 | 核心思路 | 收益与局限 |
| --- | --- | --- |
| 有界化与等价类压缩 | 给代际跳数、重试与崩溃次数设小上界；将等价的多种实例形态归约为代表拓扑 | 最直接有效，但只对所选有界规模内给出完备保证 |
| 对称规约（Symmetry Reduction） | 当 $n$ 个节点角色完全对称时，将节点编号置换后等价的状态归并为一个代表态 | 理想情况下可将状态空间压缩至原规模的 $1 / n!$；需确保不变量本身也对称 |
| 偏序规约（Partial Order Reduction） | 对访问互不相交状态变量的独立并发动作，仅探索一种代表执行顺序 | 显著消除无关交错带来的冗余分支，不影响死锁与局部不变量判定 |
| 符号检测、BMC 与 CEGAR | 不逐个枚举节点，改用逻辑公式或 SAT/SMT 求解器批量表示与搜索状态集 | 可处理极大规模状态空间，但深层长路径反例仍可能令求解器超时 |

其中**有界模型检测（BMC，Bounded Model Checking）**[2]是连接模型检测与 SAT/SMT 求解器的代表思想。它把“系统在前 $k$ 步内是否存在违反安全性质 $P$ 的路径”直接展开成一条命题逻辑公式，交给 SAT 求解器寻找满足赋值：

$$
\Phi_k \triangleq \mathrm{Init}(s_0) \land \left(\bigwedge_{i=0}^{k-1} T(s_i, s_{i+1})\right) \land \left(\bigvee_{i=0}^{k} \neg P(s_i)\right)
$$

若求解器找到使 $\Phi_k$ 为真的赋值，这条赋值本身就是长度不超过 $k$ 的反例轨迹；若不可满足，则证明前 $k$ 步内绝无违规。另一经典方向**反例引导抽象精化（CEGAR）**则先用极粗的抽象状态空间做检测，如果撞出的是真实系统不可能走出的“伪反例”，就自动把导致失真的那一条条件补回抽象模型，迭代收敛直至给出真反例或完备证明。

---

## 防空洞自证与反例裁决

模型检测工程落地中最隐蔽的风险不是“报出太多错”，而是**虚假的 0 报错绿灯**：如果初始条件或某个动作前置写错了一行，整个状态机可能卡死在初始态，或者关键提交/回滚分支根本从未被探索到，检测器照样在半秒内报告“0 违规”。[1][4]

要确认一份“全绿报告”真正具备防线效力，需要跑齐四道互为印证的自证校验：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 288" role="img" aria-labelledby="fm-mc-t-self fm-mc-d-self">
			<title id="fm-mc-t-self">模型检测四道防空洞自证矩阵</title>
			<desc id="fm-mc-d-self">以 2x2 同构四格展示四道自证校验：左上 Base 校验正常与崩溃配置下全部不变量为绿且无死锁；右上 Probe 将目标终态取反作不变量，强迫检测器吐出见证路径以证明非死代码；左下 Ablate 临时撤除一道核心门控，确认坏状态立即可达；右下 Mutant 对单条防线做 1 行定向破坏，验证精准击杀对应目标不变量。</desc>
			<defs>
				<marker id="fm-mc-s-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-mc-s-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-mc-s-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="card" x="24" y="20" width="396" height="116" rx="8"/>
			<text class="t-kicker t-ok" x="42" y="42">1. BASE · 基准全检</text>
			<text class="t-s t-b t-ink" x="42" y="64">正常 + 崩溃 + 死锁检测 0 报错</text>
			<circle class="r-ctx" cx="62" cy="100" r="12"/><text class="t-xs t-m" x="62" y="104" text-anchor="middle">s₀</text>
			<path class="ln-ok" d="M74 100L148 100" marker-end="url(#fm-mc-s-ok)"/>
			<circle class="r-ok" cx="164" cy="100" r="12"/><text class="t-xs t-ok" x="164" y="104" text-anchor="middle">✓</text>
			<rect class="r-bd-soft" x="268" y="84" width="132" height="32" rx="6" opacity="0.5"/>
			<text class="t-xs t-bd" x="334" y="104" text-anchor="middle">违规区不可达</text>
			<rect class="card" x="440" y="20" width="396" height="116" rx="8"/>
			<text class="t-kicker t-model" x="458" y="42">2. PROBE · 反演可达探针</text>
			<text class="t-s t-b t-ink" x="458" y="64">断言 ¬Target 故意报红，证非死代码</text>
			<circle class="r-ctx" cx="478" cy="100" r="12"/><text class="t-xs t-m" x="478" y="104" text-anchor="middle">s₀</text>
			<path class="ln-wn" d="M490 100L578 100" marker-end="url(#fm-mc-s-wn)"/>
			<rect class="r-wn" x="586" y="84" width="228" height="32" rx="6"/>
			<text class="t-xs t-b t-wn" x="700" y="104" text-anchor="middle">吐出最短见证路径到达 Committed</text>
			<rect class="card" x="24" y="154" width="396" height="116" rx="8"/>
			<text class="t-kicker t-wn" x="42" y="176">3. ABLATE · 门控消融</text>
			<text class="t-s t-b t-ink" x="42" y="198">撤除一道关键守卫，坏状态立即可达</text>
			<circle class="r-ctx" cx="62" cy="234" r="12"/><text class="t-xs t-m" x="62" y="238" text-anchor="middle">s₀</text>
			<path class="ln-bd" d="M74 234L226 234" marker-end="url(#fm-mc-s-bd)"/>
			<line class="ln-bd dash" x1="144" y1="216" x2="160" y2="252"/>
			<rect class="r-bd" x="234" y="218" width="166" height="32" rx="6"/>
			<text class="t-xs t-b t-bd" x="317" y="238" text-anchor="middle">门控撤除 → 击穿安全底线</text>
			<rect class="card" x="440" y="154" width="396" height="116" rx="8"/>
			<text class="t-kicker t-bd" x="458" y="176">4. MUTANT · 单行定向变异</text>
			<text class="t-s t-b t-ink" x="458" y="198">注入 1 行缺陷，精准击杀目标不变量</text>
			<rect class="tok-bd" x="458" y="218" width="114" height="32" rx="6"/>
			<text class="t-xs t-b t-bd" x="515" y="238" text-anchor="middle">变异防线 A</text>
			<path class="ln-bd" d="M572 234L626 234" marker-end="url(#fm-mc-s-bd)"/>
			<rect class="r-bd" x="632" y="218" width="84" height="32" rx="6"/>
			<text class="t-xs t-b t-bd" x="674" y="238" text-anchor="middle">Inv A ✕</text>
			<rect class="r-ok" x="728" y="218" width="86" height="32" rx="6"/>
			<text class="t-xs t-b t-ok" x="771" y="238" text-anchor="middle">Inv B ✓</text>
		</svg>
	</div>
	<figcaption>四道防空洞自证：基准通过证明当前无错，可达探针排除死分支，消融与单行变异证明每条不变量都具备真实拦截力。</figcaption>
</figure>

当模型检测器真正吐出一条反例时，不能直接断定生产代码一定有缺陷，而应逐行回查真实源码做三类甄别：

- **模型失真**：规约漏建了真实代码里实际存在的锁、数据库事务隔离或重启恢复分支。此时需补齐源码锚点并修正模型后重跑。
- **作用域越界**：反例触发的是刻意不纳入本次建模的外部场景（例如在单跳模型里重开第二轮升级）。此时应收紧前置假设并把该边界写进声明。
- **真实生产缺陷**：真实源码中确实缺少阻断守卫、能够按最短反例走出坏状态。此时**必须把这条反例落成一条真实单元测试或故障注入测试并成功复现**，才算最终实锤定案。

---

## 参考文献

- [1] [Leslie Lamport：Specifying Systems](https://lamport.azurewebsites.net/tla/book.html)：TLC 显式模型检测器工作机制、对称集配置与状态空间优化。
- [2] [Armin Biere 等：Symbolic Model Checking without BDDs](https://fmv.jku.at/papers/BiereCimattiClarkeZhu-TACAS99.pdf)：提出有界模型检测（BMC）并将 $k$ 步状态展开编码为 SAT 可满足性问题的奠基论文（TACAS, 1999）。
- [3] [TLA+ Tools 官方源码仓库](https://github.com/tlaplus/tlaplus)：TLC 模型检测器与相关工具链一手源码与版本发布说明。
- [4] [Chris Newcombe 等：How Amazon Web Services Uses Formal Methods](https://lamport.azurewebsites.net/tla/formal-methods-amazon.pdf)：工业级分布式系统使用 TLC 发现超长并发反例的经验与收敛策略（CACM, 2015）。
