---
pageClass: cs-article
---

# 形式化规约

**形式化规约（Formal Specification）**是用具备严格语法与语义的数学语言陈述系统的预期结构、行为规则与约束条件。[1] 它的核心作用是将**系统应当满足什么性质（What）**与**系统内部按何种算法实现（How）**彻底解耦，为后续的精化推导、模型检测或定理证明确立唯一无歧义的基准。[1][2]

---

## 规约的四大流派

依据所采用的底层数学工具与关注的系统侧面不同，形式化规约在学科演进中形成了四类主要范式：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 328" role="img" aria-labelledby="fm-fs-t-tax fm-fs-d-tax">
			<title id="fm-fs-t-tax">形式化规约四大流派的二维数学特征分布</title>
			<desc id="fm-fs-d-tax">二维平面以横轴区分静态结构或单步操作（左）与跨时间步并发演化（右），以纵轴区分隐式公理约束（下）与显式状态模型（上）。四个象限分别落位模型基规约（Z、VDM、B）、行为时序规约（TLA+、进程代数）、代数规约（OBJ、CASL）与关系逻辑规约（Alloy）。</desc>
			<defs>
				<marker id="fm-fs-tx-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<line class="ln-soft dash" x1="430" y1="36" x2="430" y2="292"/>
			<line class="ln-soft dash" x1="88" y1="164" x2="776" y2="164"/>
			<path class="ln" d="M430 164L430 28" marker-end="url(#fm-fs-tx-ah)"/>
			<path class="ln" d="M430 164L430 300" marker-end="url(#fm-fs-tx-ah)"/>
			<path class="ln" d="M430 164L82 164" marker-end="url(#fm-fs-tx-ah)"/>
			<path class="ln" d="M430 164L782 164" marker-end="url(#fm-fs-tx-ah)"/>
			<text class="t-xs t-sb t-m" x="430" y="18" text-anchor="middle">显式状态模型（State-Based）</text>
			<text class="t-xs t-sb t-m" x="430" y="318" text-anchor="middle">隐式公理与结构约束（Axiomatic / Relational）</text>
			<text class="t-xs t-sb t-m" x="38" y="154" text-anchor="middle">单步操作</text>
			<text class="t-xs t-m" x="38" y="172" text-anchor="middle">与静态结构</text>
			<text class="t-xs t-sb t-m" x="826" y="154" text-anchor="middle">跨步并发</text>
			<text class="t-xs t-m" x="826" y="172" text-anchor="middle">与时间演化</text>
			<rect class="r-ctx" x="108" y="48" width="286" height="92" rx="8"/>
			<text class="t-kicker t-ctx" x="126" y="70">MODEL-ORIENTED</text>
			<text class="t-b t-ink" x="126" y="92">模型基规约（Z / VDM / B）</text>
			<text class="t-xs t-m" x="126" y="114">集合、偏函数、状态不变量与操作前后置条件</text>
			<rect class="r-model" x="466" y="48" width="296" height="92" rx="8"/>
			<text class="t-kicker t-model" x="484" y="70">BEHAVIORAL &amp; TEMPORAL</text>
			<text class="t-b t-ink" x="484" y="92">行为与时序规约（TLA+）</text>
			<text class="t-xs t-m" x="484" y="114">状态动作关系、非确定性交错与公平性公式</text>
			<rect class="r-obs" x="108" y="188" width="286" height="92" rx="8"/>
			<text class="t-kicker t-obs" x="126" y="210">ALGEBRAIC &amp; RELATIONAL</text>
			<text class="t-b t-ink" x="126" y="232">代数与关系规约（CASL / Alloy）</text>
			<text class="t-xs t-m" x="126" y="254">等式公理、一阶关系逻辑与有界结构约束</text>
			<rect class="r-exec" x="466" y="188" width="296" height="92" rx="8"/>
			<text class="t-kicker t-exec" x="484" y="210">PROCESS ALGEBRA</text>
			<text class="t-b t-ink" x="484" y="232">进程代数（CSP / CCS / π-演算）</text>
			<text class="t-xs t-m" x="484" y="254">动作同步、通道通信与代数等价推理</text>
		</svg>
	</div>
	<figcaption>形式化规约的四大流派：沿「显式状态 vs 公理约束」与「单步结构 vs 跨步并发」两个正交轴自然区分各自擅长的建模对象。</figcaption>
</figure>

下表对照四类流派的数学载体与核心特征：

| 规约流派 | 核心数学对象 | 代表语言 | 刻画重心 |
| --- | --- | --- | --- |
| 模型基规约 | 集合论、偏函数、前后置状态谓词 | Z、VDM、B / Event-B | 状态数据结构与单次操作引发的状态变换 |
| 代数规约 | 多类代数（Many-Sorted Algebra）与等式公理 | OBJ、CASL | 抽象数据类型的操作代数律（如 $\mathrm{pop}(\mathrm{push}(s,x)) = s$） |
| 关系逻辑规约 | 一阶关系逻辑、传递闭包与基数约束 | Alloy [3] | 复杂对象图、拓扑结构与静态/有界关系约束 |
| 行为与进程规约 | 状态动作时序逻辑、带标号迁移系统与进程算子 | TLA+ [2][4]、CSP、$\pi$-演算 | 多主体并发交互、同步协议、安全性与活性约束 |

---

## 规约的构成要素与帧条件

尽管各流派语法迥异，凡是基于状态演化建立的形式化规约，都围绕四个基本逻辑构件展开：

1. **状态签名与类型不变量**：声明刻画系统的状态变量集合 $V = \{v_1, \dots, v_m\}$ 及其合法取值域，构成状态空间 $S$。
2. **初始状态谓词 $\mathrm{Init}(V)$**：限定系统启动时允许处于的初始集合 $I \subseteq S$。
3. **动作与状态变换关系 $\mathrm{Next}(V, V')$**：用带撇号的次态变量 $V'$ 描述每条原子操作的前置启用条件与后继状态约束。
4. **目标性质规约 $\varphi$**：独立陈述系统在任意合法执行中必须保持的不变量或时序性质。

在状态基规约中，一个极易忽略却至关重要的基础问题是**帧条件（Frame Condition）**：逻辑公式只约束它明确提及的变量。如果一条动作只写明了“变量 $x$ 增加 1”，却未声明其余状态变量 $y, z$ 的次态关系，那么在严格的数学语义下，$y', z'$ 在这一步可以任意跳变为定义域中的任何值。

以经典的有界先入先出队列为例，下面是一段紧凑的 TLA+ 规约（自拟教学示例），完整展示了四要素与显式帧条件：

```text
CONSTANT Data, MaxLen
VARIABLES q

TypeOK == q \in Seq(Data) /\ Len(q) <= MaxLen

Init == q = << >>

Enqueue(d) ==
    /\ d \in Data
    /\ Len(q) < MaxLen
    /\ q' = Append(q, d)

Dequeue ==
    /\ Len(q) > 0
    /\ q' = Tail(q)

Next == (\E d \in Data : Enqueue(d)) \/ Dequeue
Spec == Init /\ [][Next]_q
```

在这段规约中，`Constant` 声明参数化常量，`TypeOK` 补齐无静态类型集合论下的值域约束，`\/` 表示每一步动作的非确定性选择；一旦系统包含多个状态变量（例如额外引入 `closed` 标记），每个不修改 `closed` 的动作都必须显式附加 `UNCHANGED closed` 以封闭帧条件。[2][4]

---

## 一致性、欠规约与规约检验

撰写形式化规约本身并不能自动消除设计错误；评价一份规约质量的核心标准落在三个数学属性上：[1]

- **一致性（Consistency）**：规约不能自相矛盾，即必须存在至少一个满足规约的数学模型（$\exists M,\; M \models \varphi$）。在逻辑中，矛盾前提可以推出任何结论（爆炸原理），因此一份不一致的规约会使所有基于它完成的验证失去意义。
- **刻意的欠规约（Underspecification）**：高层规约应当只约束外部可观测语义，而对内部数据表示、调度顺序或局部策略保持**非确定性**。过度写死实现细节的规约会丧失抽象价值，也无法容纳多种等价的底层实现。[1][2]
- **规约自身的校验（Validation of Specifications）**：形式化验证检验的是“实现是否满足规约”，但“规约本身是否忠实反映了意图”无法再靠更高一层的数学公式绝对证明。学科上通常通过三类手段校验规约本身：证明规约存在非平凡模型（排除空模型或立即死锁）、从规约逻辑推导出预期应当成立的定理推论，以及借助 Alloy 等关系查找器在有限小作用域内枚举满足规约的实例与反例。[1][3]

---

## 参考文献

- [1] [Jeannette M. Wing：A Specifier's Introduction to Formal Methods](https://www.cs.cmu.edu/~wing/publications/Wing90a.pdf)：形式化规约的数学基础、流派划分、一致性与欠规约原则（IEEE Computer, 1990）。
- [2] [Leslie Lamport：Specifying Systems](https://lamport.azurewebsites.net/tla/book.html)：基于集合论与行为时序逻辑的 TLA+ 规约结构与显式帧条件。
- [3] [Daniel Jackson：Alloy: A Lightweight Object Modelling Notation](https://people.csail.mit.edu/dnj/publications/alloy-journal.pdf)：关系逻辑规约语言与小作用域自动化实例/反例检验思想（ACM TOSEM, 2002）。
- [4] [Leslie Lamport：A High-Level View of TLA+](https://lamport.azurewebsites.net/tla/high-level-view.html)：为何用简单数学集合与动作公式表达系统规约而非程序设计语言。
