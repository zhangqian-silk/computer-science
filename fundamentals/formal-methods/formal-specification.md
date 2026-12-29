---
pageClass: cs-article
---

# 形式化规约

软件缺陷有相当一部分不是编码笔误，而是设计阶段对边界条件、并发顺序与恢复语义的理解本身存在歧义。**形式化规约（Formal Specification）**把系统的设计意图写成精确、无二义性的数学模型，只回答“系统允许产生哪些行为、绝不能违反哪些约束”，而不陷入具体编程语言的语法和性能细节。[1][2]

---

## 规约的三大范式

依据待描述系统的主导矛盾不同，软件工程中形成了三类互相补充的形式化规约范式：

| 规约范式 | 刻画焦点 | 代表语言与工具 | 最适合解决的问题 |
| --- | --- | --- | --- |
| 契约式规约 | 单个函数或接口的前置条件、后置条件与类不变量 | Eiffel、JML、Dafny 规约子句 | 算法边界、数据结构局部不变性、接口调用约束 |
| 结构关系规约 | 实体集合与二元/多元关系之间的静态与有限步约束 | Alloy [4] | 权限拓扑、配置依赖图、数据模型约束冲突 |
| 行为状态机规约 | 多进程跨时间步的状态演化、故障交错与时序性质 | TLA+ [2][3] | 分布式协议、持久化升级割接、锁租约与崩溃恢复 |

对于并发与状态机问题，行为状态机规约最为直接：它把整个系统看作由一组有限核心变量构成的数学状态机，通过动作谓词定义每一步合法演化。[2]

---

## 行为规约的最小解剖

编写行为规约不是把生产代码翻译成另一种语法，而是通过**降维抽象**把无关的日志、界面状态与序列化字节剥离掉，只保留决定安全性的极少数核心变量。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 304" role="img" aria-labelledby="fm-fs-t-anat fm-fs-d-anat">
			<title id="fm-fs-t-anat">真实系统到行为形式化规约的降维映射解剖</title>
			<desc id="fm-fs-d-anat">左侧展示真实工程系统的四个层面：持久化与内存状态、启动初始化、接口与故障入口、业务安全承诺；中间经过抽象降维滤网剥离 UI、日志与序列化细节；右侧一一映射为 TLA+ 规约的四个核心构件：状态变量与类型不变量、Init 初始谓词、Next 动作析取与显式帧条件、安全与活性不变量。</desc>
			<defs>
				<marker id="fm-fs-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-fs-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-exec" x="28" y="28">REAL SYSTEM · 真实工程系统</text>
			<rect class="r-exec" x="28" y="44" width="236" height="48" rx="8"/>
			<text class="t-s t-b t-ink" x="44" y="65">持久化表、状态文件与锁</text>
			<text class="t-xs t-m" x="44" y="83">夹杂日志、缓存、展示字段</text>
			<rect class="r-exec" x="28" y="108" width="236" height="48" rx="8"/>
			<text class="t-s t-b t-ink" x="44" y="129">服务冷启动与初始配置</text>
			<text class="t-xs t-m" x="44" y="147">加载默认代际与门控开关</text>
			<rect class="r-exec" x="28" y="172" width="236" height="48" rx="8"/>
			<text class="t-s t-b t-ink" x="44" y="193">接口调用、超时与进程崩溃</text>
			<text class="t-xs t-m" x="44" y="211">按原子落盘边界切分动作</text>
			<rect class="r-exec" x="28" y="236" width="236" height="48" rx="8"/>
			<text class="t-s t-b t-ink" x="44" y="257">对外安全与恢复承诺</text>
			<text class="t-xs t-m" x="44" y="275">无双写、终态单调、可收敛</text>
			<rect class="r-obs" x="342" y="44" width="128" height="240" rx="10"/>
			<text class="t-kicker t-obs" x="406" y="72" text-anchor="middle">ABSTRACTION</text>
			<text class="t-b t-ink" x="406" y="114" text-anchor="middle">降维抽象</text>
			<text class="t-xs t-m" x="406" y="144" text-anchor="middle">剥离日志与界面</text>
			<text class="t-xs t-m" x="406" y="166" text-anchor="middle">有界化无限域</text>
			<text class="t-xs t-m" x="406" y="188" text-anchor="middle">保留落盘语义</text>
			<text class="t-xs t-obs t-sb" x="406" y="234" text-anchor="middle">仅留安全核心</text>
			<path class="ln" d="M264 68L336 68" marker-end="url(#fm-fs-ah)"/>
			<path class="ln" d="M264 132L336 132" marker-end="url(#fm-fs-ah)"/>
			<path class="ln" d="M264 196L336 196" marker-end="url(#fm-fs-ah)"/>
			<path class="ln" d="M264 260L336 260" marker-end="url(#fm-fs-ah)"/>
			<path class="ln-ctx" d="M470 68L540 68" marker-end="url(#fm-fs-ah-ctx)"/>
			<path class="ln-ctx" d="M470 132L540 132" marker-end="url(#fm-fs-ah-ctx)"/>
			<path class="ln-ctx" d="M470 196L540 196" marker-end="url(#fm-fs-ah-ctx)"/>
			<path class="ln-ctx" d="M470 260L540 260" marker-end="url(#fm-fs-ah-ctx)"/>
			<text class="t-kicker t-ctx" x="548" y="28">FORMAL SPEC · TLA+ 规约构件</text>
			<rect class="r-ctx" x="548" y="44" width="284" height="48" rx="8"/>
			<text class="t-s t-mono t-b t-ink" x="564" y="65">VARIABLES + TypeOK</text>
			<text class="t-xs t-m" x="564" y="83">声明有限核心状态变量与取值域</text>
			<rect class="r-ctx" x="548" y="108" width="284" height="48" rx="8"/>
			<text class="t-s t-mono t-b t-ink" x="564" y="129">Init</text>
			<text class="t-xs t-m" x="564" y="147">约束全部变量的合法起点</text>
			<rect class="r-model" x="548" y="172" width="284" height="48" rx="8"/>
			<text class="t-s t-mono t-b t-ink" x="564" y="193">Next ≜ A₁ ∨ A₂ ∨ … ∨ Crash</text>
			<text class="t-xs t-m" x="564" y="211">动作析取、次态赋值与 UNCHANGED 帧条件</text>
			<rect class="r-ok" x="548" y="236" width="284" height="48" rx="8"/>
			<text class="t-s t-mono t-b t-ink" x="564" y="257">Inv ∧ Spec</text>
			<text class="t-xs t-m" x="564" y="275">冻结待检验的安全性与活性公式</text>
		</svg>
	</div>
	<figcaption>从工程系统到行为规约的四层映射：抽象滤网剔除实现噪音，将状态、起点、动作与承诺转化为四块紧凑的逻辑定义。</figcaption>
</figure>

以一个**带代际 fencing 的独占写入状态机**为例，下面是一段精简但完整的 TLA+ 规约片段（自拟教学示例）：

```text
VARIABLES gen, activeWriters

TypeOK ==
    /\ gen \in {1, 2}
    /\ activeWriters \subseteq {1, 2}

Init ==
    /\ gen = 1
    /\ activeWriters = {1}

PrepareUpgrade ==
    /\ gen = 1
    /\ activeWriters' = {}
    /\ UNCHANGED gen

CommitUpgrade ==
    /\ gen = 1
    /\ activeWriters = {}
    /\ gen' = 2
    /\ activeWriters' = {2}

Next == PrepareUpgrade \/ CommitUpgrade

SingleGenWriter == Cardinality(activeWriters) <= 1
NoStaleWriter   == (gen = 2) => (1 \notin activeWriters)
```

读懂这段规约，只需抓住五个核心记号：

- **`TypeOK`（类型不变量）**：TLA+ 本身无静态类型，因此惯例先写一条显式取值域约束，防止动作写错变量类型。[2]
- **撇号 `'`（次态变量）**：不带撇号的 `gen` 表示当前步的值，`gen'` 表示执行完本动作后下一步的值，合取 `/\` 表示前置条件与次态结果必须同时满足。
- **`UNCHANGED`（显式帧条件）**：任何动作都必须对**全部**状态变量给出次态约束；如果省略了 `UNCHANGED gen`，在数学逻辑中意味着 `gen'` 可以任意跳变成任何值，这往往会制造大量虚假反例。[2][3]
- **析取 `\/`（非确定性选择）**：`Next` 把所有可能发生的业务动作与故障动作并列析取，表示每一步系统可以从任意已启用的动作中择一推进。
- **独立安全不变量**：`SingleGenWriter` 与 `NoStaleWriter` 声明系统在所有可达状态中都必须守住的底线，与动作逻辑解耦。

---

## 抽象粒度与建模纪律

规约写得好不好，不取决于语法多华丽，而取决于抽象是否抓住了真实风险。实践中有三条最容易决定成败的纪律：

- **独立提炼不变量，防止同源盲区**：应该优先依据外部接口承诺、故障模型与通用安全原则冻结 3 至 5 条核心不变量，再回过头为真实代码建模。如果直接照着已有代码抄写规约，代码里遗漏的锁检查或状态守卫会原封不动地被合法化进模型里。
- **有界化与等价类压缩**：规约层面可以谈论任意多节点或无限递增的版本号，但交给自动化工具检验前，必须把无限域压成能覆盖全部拓扑类别的小有界集——例如验证升代单调性时，把无限代际链压成 `1 -> 2` 一跳或 `1 -> 2 -> 3` 两跳，把无限次崩溃限制为有界上界 `MaxCrashes`。
- **显式声明未建模边界**：一份诚实的规约必须写清楚自己**刻意没有建模的内容**（例如单机文件系统的物理掉电刷盘语义、第三方数据库的内部锁实现、具体网络延迟分布），以便交由集成测试或故障演练兜底。

---

## 规约的边界与盲区

形式化规约擅长捕捉并发交错、多步崩溃恢复、状态流转漏防与协议死锁，但有两类问题处于规约本身视野之外：

- **底层环境假设违背**：如果规约假设单条数据库事务具备原子性或文件重命名在断电后持久生效，而真实部署环境的存储挂载参数破坏了这一假设，规约全绿也无法拦截故障。
- **实现与规约偏离**：规约验证的是抽象模型，而非最终编译运行的二进制文件；随着代码持续迭代，如果缺乏精化映射或轨迹对账机制，原本正确的规约很快会沦为过时文档。

---

## 参考文献

- [1] [Jeannette M. Wing：A Specifier's Introduction to Formal Methods](https://www.cs.cmu.edu/~wing/publications/Wing90a.pdf)：形式化规约的抽象原则、表达范式与非功能边界（IEEE Computer, 1990）。
- [2] [Leslie Lamport：Specifying Systems](https://lamport.azurewebsites.net/tla/book.html)：TLA+ 规约结构、显式帧条件 `UNCHANGED` 与状态机建模实践。
- [3] [Leslie Lamport：A High-Level View of TLA+](https://lamport.azurewebsites.net/tla/high-level-view.html)：TLA+ 为何以简单数学集合与一阶逻辑而非编程语言来描述系统。
- [4] [Daniel Jackson：Alloy: A Lightweight Object Modelling Notation](https://people.csail.mit.edu/dnj/publications/alloy-journal.pdf)：基于关系逻辑的轻量级结构规约语言与小作用域分析思想（ACM TOSEM, 2002）。
