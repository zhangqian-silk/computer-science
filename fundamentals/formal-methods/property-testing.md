---
pageClass: cs-article
---

# 属性测试

传统单元测试由开发者手工挑选少量样例并写死预期结果，本质上是在检查少数几个孤立点 $f(x_0) = y_0$。这类测试擅长锁定已知回归，却很难撞出开发者自己没想到的边界组合。**属性测试（Property-Based Testing）**把关注点从“具体样本的值”提升到“所有合法输入都必须守住的通用性质”：[1]

$$
\forall x \in \mathcal{D},\quad P\big(x,\; f(x)\big)
$$

开发者只需定义输入生成分布 $\mathcal{D}$ 与性质断言 $P$，测试引擎自动生成数百至数万组随机数据或操作序列反复轰炸真实代码；一旦发现反例，引擎不直接丢出一团难以阅读的脏数据，而是自动将其收缩成最短、最简单的最小复现案例。[1][2]

---

## 生成、判定与集成收缩

一套现代属性测试引擎由三个紧密咬合的环节组成：生成器（Generator）、性质判定（Property Check）以及反例收缩器（Shrinker）。

早期以 Haskell QuickCheck 为代表的框架要求开发者为每种自定义类型单独编写收缩函数，不仅繁琐，还容易在收缩过程中意外破坏生成器的合法性前提。[1] 以 Python Hypothesis 与 Go `rapid` 为代表的现代引擎采用了**基于底层随机选择流（Choice-Sequence）的集成收缩架构**：[2][3]

- 所有复杂数据结构或状态机操作序列，都由一串线性的底层字节或整数选择流确定性地解码出来。
- 一旦某次解码产生的输入触发失败，收缩器直接在底层选择流上做通用约简（删除片段、将数值趋零、二分减小长度），再经同一套生成器重新解码并复测。
- 因为每一步约简后的候选反例都重新走了一遍生成器解码，**收缩结果天然保持输入合法性，无需手写任何专用收缩逻辑**。[2][3]

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 244" role="img" aria-labelledby="fm-pt-t-shrink fm-pt-d-shrink">
			<title id="fm-pt-t-shrink">属性测试的集成选择流收缩阶梯</title>
			<desc id="fm-pt-d-shrink">四行逐层变短的水平阶梯展示自动收缩过程：首行是随机生成的 8 步冗长失败操作序列；第二行整段删去与失败无关的读操作与空重试；第三行继续缩小参数并移除冗余步骤；底行收敛为 3 步最小复现反例 Create(k) 到 Close(k) 到 Retry(k)，并保持同一条性质报红。</desc>
			<defs>
				<marker id="fm-pt-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fm-pt-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-m" x="28" y="28">INITIAL FAILURE · 随机命中（冗长难读）</text>
			<rect class="tok" x="28" y="40" width="76" height="30" rx="5"/><text class="t-xs t-mono t-ink" x="66" y="59" text-anchor="middle">New(914)</text>
			<rect class="tok-muted" x="110" y="40" width="68" height="30" rx="5"/><text class="t-xs t-mono t-m" x="144" y="59" text-anchor="middle">Read(7)</text>
			<rect class="tok-muted" x="184" y="40" width="78" height="30" rx="5"/><text class="t-xs t-mono t-m" x="223" y="59" text-anchor="middle">Ping(42)</text>
			<rect class="tok" x="268" y="40" width="84" height="30" rx="5"/><text class="t-xs t-mono t-ink" x="310" y="59" text-anchor="middle">Close(914)</text>
			<rect class="tok-muted" x="358" y="40" width="76" height="30" rx="5"/><text class="t-xs t-mono t-m" x="396" y="59" text-anchor="middle">List(88)</text>
			<rect class="tok-muted" x="440" y="40" width="76" height="30" rx="5"/><text class="t-xs t-mono t-m" x="478" y="59" text-anchor="middle">Read(13)</text>
			<rect class="tok-bd" x="522" y="40" width="88" height="30" rx="5"/><text class="t-xs t-mono t-b t-bd" x="566" y="59" text-anchor="middle">Retry(914)</text>
			<rect class="r-bd" x="720" y="40" width="112" height="30" rx="5"/><text class="t-xs t-b t-bd" x="776" y="59" text-anchor="middle">Inv 违背 ✕</text>
			<path class="ln-soft" d="M610 55L714 55" marker-end="url(#fm-pt-ah)"/>
			<path class="ln" d="M66 74L66 106" marker-end="url(#fm-pt-ah)"/>
			<text class="t-xs t-m" x="80" y="96">第 1 轮收缩：整段删除无关步骤（选择流删段）</text>
			<rect class="tok" x="28" y="112" width="76" height="30" rx="5"/><text class="t-xs t-mono t-ink" x="66" y="131" text-anchor="middle">New(914)</text>
			<rect class="tok" x="110" y="112" width="84" height="30" rx="5"/><text class="t-xs t-mono t-ink" x="152" y="131" text-anchor="middle">Close(914)</text>
			<rect class="tok-muted" x="200" y="112" width="76" height="30" rx="5"/><text class="t-xs t-mono t-m" x="238" y="131" text-anchor="middle">Read(13)</text>
			<rect class="tok-bd" x="282" y="112" width="88" height="30" rx="5"/><text class="t-xs t-mono t-b t-bd" x="326" y="131" text-anchor="middle">Retry(914)</text>
			<rect class="r-bd" x="720" y="112" width="112" height="30" rx="5"/><text class="t-xs t-b t-bd" x="776" y="131" text-anchor="middle">仍违背 ✕</text>
			<path class="ln-soft" d="M370 127L714 127" marker-end="url(#fm-pt-ah)"/>
			<path class="ln" d="M66 146L66 178" marker-end="url(#fm-pt-ah)"/>
			<text class="t-xs t-m" x="80" y="168">第 2 轮收缩：删去剩余只读噪声，数值参数趋零</text>
			<rect class="r-ok" x="28" y="186" width="76" height="34" rx="6"/><text class="t-xs t-mono t-b t-ink" x="66" y="207" text-anchor="middle">New(0)</text>
			<path class="ln" d="M104 203L126 203" marker-end="url(#fm-pt-ah)"/>
			<rect class="r-ctx" x="132" y="186" width="84" height="34" rx="6"/><text class="t-xs t-mono t-b t-ink" x="174" y="207" text-anchor="middle">Close(0)</text>
			<path class="ln-bd" d="M216 203L238 203" marker-end="url(#fm-pt-ah-bd)"/>
			<rect class="r-bd" x="244" y="186" width="88" height="34" rx="6"/><text class="t-xs t-mono t-b t-bd" x="288" y="207" text-anchor="middle">Retry(0)</text>
			<rect class="r-bd" x="424" y="184" width="408" height="40" rx="6"/>
			<text class="t-s t-b t-bd" x="442" y="208">最小反例收敛：已关闭任务被重试重新激活</text>
			<path class="ln-bd" d="M332 203L418 203" marker-end="url(#fm-pt-ah-bd)"/>
		</svg>
	</div>
	<figcaption>基于选择流的集成收缩过程：引擎自动剃除噪声操作并把参数压向零值，将随机撞出的冗长失败轨迹收敛为 3 步最小复现序列。</figcaption>
</figure>

---

## 有状态模型测试

纯函数的属性测试容易上手，但真实后端和客户端模块大多带有内部状态。将其升级到状态机验证的核心手法，是**有状态模型测试（Stateful / Model-Based Testing）**（例如 Go `rapid.StateMachine` 与 TypeScript `fast-check` 的命令序列模型）。[3][4]

它的运行结构直接对应状态迁移系统：

- **动作集合与前置条件**：把被测状态机的对外方法封装为一组命令，每条命令声明自己的前置条件（例如只有已创建且未关闭的任务才允许提交）。
- **轻量参考模型**：在测试内维护一个极简的内存字典或状态变量，用十几行最直白的逻辑追踪“系统按规约理应处于什么状态”。
- **随机步进与步后不变量**：测试引擎随机生成长度为 $m$ 的合法命令序列 $(c_1, c_2, \dots, c_m)$，每执行一步，同步驱动真实实现与参考模型，并在每步结束后调用 `Check` 校验全局不变量与返回值一致性。

下面是一段极简的 Go `rapid` 状态机验证骨架（自拟教学示例）：

```go
type taskMachine struct {
	sut   *TaskStore           // 被测真实状态机
	model map[int]TaskState    // 极简参考模型
}

func (m *taskMachine) Close(t *rapid.T) {
	id := rapid.IntRange(0, 3).Draw(t, "id")
	if m.model[id] != StateOpen {
		t.Skip("not open")
	}
	if err := m.sut.Close(id); err != nil {
		t.Fatalf("close failed: %v", err)
	}
	m.model[id] = StateClosed
}

func (m *taskMachine) Check(t *rapid.T) {
	for id, want := range m.model {
		if got := m.sut.State(id); got != want {
			t.Fatalf("id=%d: got %v, want %v", id, got, want)
		}
	}
}
```

属性测试不局限于参考模型比对；根据被测模块特征，常见性质分为四类：

| 性质类型 | 数学表达 | 适用场景 |
| --- | --- | --- |
| 往返可逆性 | $\mathrm{decode}(\mathrm{encode}(x)) = x$ | 序列化、压缩、协议编解码、状态快照读写 |
| 幂等与吸收律 | $f(f(x)) = f(x)$ | 重试接口、去重队列、状态机终态操作 |
| 不变量保持 | $\forall s, c,\; I(s) \implies I(\mathrm{step}(s, c))$ | 额度守恒、单调版本号、终态不可回退 |
| 参考模型等价 | $\mathrm{obs}(\mathrm{SUT}(c_{1..m})) = \mathrm{obs}(\mathrm{Model}(c_{1..m}))$ | 复杂并发缓存、任务调度器、持久化索引 |

当目标主要是解析器、路径归一化或安全白名单边界时，还可以把属性测试与覆盖率引导的原生模糊测试（如 Go `testing.F`）[5]配合使用，由代码分支覆盖率反馈引导语料变异，专门挖穿深层解析分支。

---

## 常见陷阱与防空洞检查

属性测试直接压在真实代码上，没有独立模型漂移的风险，但同样容易写出“跑一千轮全绿、其实什么也没测到”的空洞测试：

- **前置过度过滤与遮蔽矩阵**：如果生成器生成的随机输入大多在外层参数校验阶段就被 `t.Skip` 或直接拒绝，深层的状态转移分支几乎从未被触发。高危边界（空值、极值、重复键、特殊空白字符）应单独设高权重分布，并把不同校验维度的非法输入拆开测试，避免外层拦截遮蔽内层逻辑。
- **把复杂业务重抄一遍当参考模型**：参考模型必须显著比真实实现更简单、更慢、更直白（例如用线性扫描验证索引，用单线程全局锁模型验证并发结构）；如果参考模型和真实代码一样复杂，两者极可能犯相同的错误。
- **强制单行变异自证**：写完一套属性测试后，应临时对生产代码里 1 至 2 处关键守卫做单行破坏（例如去掉终态检查或放宽版本号比较），确认属性测试能在几秒内报红并缩出清晰的最小反例，再逐字节还原生产代码。

---

## 参考文献

- [1] [Koen Claessen, John Hughes：QuickCheck: A Lightweight Tool for Random Testing of Haskell Programs](https://www.cs.tufts.edu/~nr/cs257/archive/john-hughes/quick.pdf)：属性测试、随机生成器与反例收缩的奠基论文（ICFP, 2000）。
- [2] [David R. MacIver 等：Hypothesis: A New Approach to Property-Based Testing](https://joss.theoj.org/papers/10.21105/joss.01891)：提出基于底层选择流的集成生成与收缩架构，消除手写收缩器负担（JOSS, 2019）。
- [3] [Go `pgregory.net/rapid` 官方文档](https://pkg.go.dev/pgregory.net/rapid)：Go 语言属性测试与 `StateMachine` 有状态模型测试接口说明。
- [4] [TypeScript `fast-check` 官方文档](https://fast-check.dev/)：JavaScript 与 TypeScript 生态的属性生成、收缩与状态机命令模型框架。
- [5] [Go 官方 Fuzzing 文档](https://go.dev/doc/security/fuzz/)：Go 原生覆盖率引导模糊测试 `testing.F` 的语料库与边界验证机制。
