---
pageClass: cs-article
---

# 记忆系统

大语言模型（LLM）每次调用本身无状态，记忆系统（Memory）保存的不是修改模型权重的新参数，而是**独立于单次调用、绑定特定主体、并会随交互持续沉淀、更正或失效的持久状态**。衡量一条记忆对不对，不看它曾经有没有说过，而看它**在当前条件与时间下是否仍然成立**。

先划清记忆与相邻三类信息的边界，避免把记忆库做成杂物间：

- **上下文（Context）**：当次推理送进模型窗口的临时输入，按需从底层存储组装，用完即换。
- **记忆（Memory）**：窗口之外按主体隔离保存的偏好、事实、经历与规则，随用户交互持续演化。
- **领域知识库（Knowledge）**：跨用户共享的制度、手册与代码仓，随源文档版本由离线流水线同步。
- **工具观察（Observation）**：本轮向业务系统现场查到的实时状态（如订单状态、库存、账户余额），默认不写进长期记忆。

从存储系统视角看，任何一条长期记忆都是带作用域和有效期的元组，并对应**写链路（尽量异步）、读链路（卡延迟预算）与定期整理链路**三条独立通道：

$$m = \left(\text{type},\; \text{scope},\; \text{subject},\; \text{mutability},\; [t_{\text{from}},\, t_{\text{to}})\right)$$

---

## 记忆分层

### 三层生命周期

按生命周期与使用范围，记忆体系分为工作记忆、会话记忆与长期记忆三层：[1]

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 356" role="img" aria-labelledby="mem-t-tiers mem-d-tiers">
			<title id="mem-t-tiers">工作记忆、会话记忆与长期记忆的三层物理形态与读写流</title>
			<desc id="mem-d-tiers">顶层工作记忆表现为单轮紧凑上下文磁带，拼入系统输入、会话近况、常驻画像与按需召回片段；中层会话记忆以只追加日志带与任务进度笔记延续单次任务；底层长期记忆以结构化 3D 主库、Markdown 笔记文档与实体关系图谱并列持久化，并受主体作用域锁隔离；左侧下行箭头表示沉淀固化，右侧上行箭头表示经作用域盾牌过滤后召回注入。</desc>
			<defs>
				<marker id="mem-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="150" y="28">WORKING MEMORY · 单轮工作记忆（当次上下文，用完即弃）</text>
			<text class="t-kicker" x="150" y="138">SESSION MEMORY · 会话记忆（单次任务内延续）</text>
			<text class="t-kicker t-ctx" x="150" y="246">LONG-TERM MEMORY · 长期记忆（按主体作用域隔离持久化）</text>
			<line class="ln-soft dash" x1="150" y1="112" x2="770" y2="112"/>
			<line class="ln-soft dash" x1="150" y1="220" x2="770" y2="220"/>
			<path class="ln" d="M84 74V162" marker-end="url(#mem-ah-m)"/>
			<path class="ln" d="M84 196V282" marker-end="url(#mem-ah-m)"/>
			<path class="ln-ok" d="M836 286V208" marker-end="url(#mem-ah-ok)"/>
			<path class="ln-ok" d="M836 160V76" marker-end="url(#mem-ah-ok)"/>
			<text class="t-xs t-sb" x="72" y="114" text-anchor="end">回合写入</text>
			<text class="t-xs t-m" x="72" y="130" text-anchor="end">完整轨迹</text>
			<text class="t-xs t-sb" x="72" y="236" text-anchor="end">异步门控</text>
			<text class="t-xs t-m" x="72" y="252" text-anchor="end">抽取固化</text>
			<path class="r-ok" d="M836 164L854 171V183C854 194 846 201 836 205C826 201 818 194 818 183V171Z"/>
			<path class="ico ico-ok" d="M830.5 184L834.5 188L842 180"/>
			<text class="t-xs t-ok t-sb" x="864" y="180">作用域</text>
			<text class="t-xs t-ok" x="864" y="195">ACL 过滤</text>
			<text class="t-xs t-ok t-sb" x="848" y="118">双层注入</text>
			<text class="t-xs t-m" x="848" y="134">常驻+按需</text>
			<rect class="r-ctx" x="150" y="44" width="152" height="44" rx="6"/>
			<text class="t-xs t-b t-ink" x="226" y="64" text-anchor="middle">系统指令 · 工具</text>
			<text class="t-xs t-m" x="226" y="80" text-anchor="middle">当轮新输入</text>
			<rect class="r-ctx" x="310" y="44" width="152" height="44" rx="6"/>
			<text class="t-xs t-b t-ink" x="386" y="64" text-anchor="middle">会话近况载入</text>
			<text class="t-xs t-m" x="386" y="80" text-anchor="middle">近期轨迹 / 摘要</text>
			<rect class="r-user" x="470" y="44" width="144" height="44" rx="6"/>
			<text class="t-xs t-user t-b" x="542" y="64" text-anchor="middle">核心画像常驻</text>
			<text class="t-xs t-m" x="542" y="80" text-anchor="middle">高频偏好与约束</text>
			<rect class="r-obs" x="622" y="44" width="148" height="44" rx="6"/>
			<text class="t-xs t-obs t-b" x="696" y="64" text-anchor="middle">按需召回片段</text>
			<text class="t-xs t-m" x="696" y="80" text-anchor="middle">混合检索注入</text>
			<rect class="r-ctx" x="150" y="156" width="24" height="36" rx="4"/>
			<rect class="r-ctx" x="178" y="156" width="24" height="36" rx="4"/>
			<rect class="r-ctx" x="206" y="156" width="24" height="36" rx="4"/>
			<rect class="r-ctx-hi" x="234" y="156" width="24" height="36" rx="4"/>
			<text class="t-s t-b" x="272" y="172">只追加消息日志</text>
			<text class="t-xs t-m" x="272" y="189">完整轨迹与滑窗检查点</text>
			<path class="r-obs" d="M492 152H516L524 160V196H492Z"/>
			<path class="ln-soft" d="M516 152V160H524"/>
			<line class="ln-soft" x1="499" y1="170" x2="517" y2="170"/>
			<line class="ln-soft" x1="499" y1="180" x2="514" y2="180"/>
			<text class="t-s t-b" x="538" y="172">任务笔记与待办进度</text>
			<text class="t-xs t-m" x="538" y="189">单次任务内中间状态</text>
			<path class="r-ctx" d="M158 274V298C158 302 167 305 178 305C189 305 198 302 198 298V274Z"/>
			<ellipse class="r-ctx-hi" cx="178" cy="274" rx="20" ry="6"/>
			<path class="ln-soft" d="M158 286C158 290 167 293 178 293C189 293 198 290 198 286"/>
			<text class="t-s t-b t-ctx" x="212" y="282">结构化主记录</text>
			<text class="t-xs t-m" x="212" y="300">事实 · 偏好 · 双时间轴</text>
			<path class="r-obs" d="M396 264H420L428 272V308H396Z"/>
			<path class="ln-soft" d="M420 264V272H428"/>
			<line class="ln-soft" x1="403" y1="282" x2="421" y2="282"/>
			<line class="ln-soft" x1="403" y1="292" x2="418" y2="292"/>
			<text class="t-s t-b" x="442" y="282">文本笔记 / 规则</text>
			<text class="t-xs t-m" x="442" y="300">情景反思 · 程序经验</text>
			<line class="ln-soft" x1="600" y1="276" x2="626" y2="294"/>
			<line class="ln-soft" x1="626" y1="272" x2="626" y2="294"/>
			<line class="ln-soft" x1="600" y1="276" x2="626" y2="272"/>
			<circle class="card" cx="600" cy="276" r="7"/>
			<circle class="r-model" cx="626" cy="272" r="7"/>
			<circle class="card" cx="626" cy="296" r="7"/>
			<text class="t-s t-b" x="646" y="282">实体关系图谱</text>
			<text class="t-xs t-m" x="646" y="300">带有效期 · 1–2 跳遍历</text>
			<g transform="translate(362 326)">
				<rect class="ico ico-ok" x="2" y="7" width="11" height="8" rx="1.5"/>
				<path class="ico ico-ok" d="M4.5 7V4.8A3 3 0 0 1 10.5 4.8V7"/>
			</g>
			<text class="t-xs t-m" x="384" y="339">严格按 scope + subject_id 隔离（thread / user / agent / team）</text>
		</svg>
	</div>
	<figcaption>示意：三层记忆各自承担不同的物理形态与生命周期——左侧沉淀固化，右侧经主体作用域过滤后分层注入工作窗口。</figcaption>
</figure>

### 作用域与读分层

每条长期记忆入库前必须绑定作用域（`thread` 单会话、`user` 个人、`agent` 单个 Agent、`team` 团队、`org` 组织）与主体标识。**跨主体记忆泄漏是安全事故，不是排序误差**：主体与 ACL 权限过滤必须下推到数据库与向量引擎的候选生成阶段，漏传主体键时查询必须严格返回空集，绝不能靠提示词叮嘱模型「忽略别人那条」。

在读链路上，记忆调用按是否由当前输入显式触发，分为两类核心需求：

- **被动查证与跨线索推理**：涵盖单步事实回忆、跨会话多跳关联、时间推理与对象消歧（如 LoCoMo 等长会话基准重点考查的能力 [2]——例如用户有两辆车，却只说「预约保养」时识别出两辆车并主动澄清对象）。
- **隐式关联的主动提醒**：用户未点明相关主题时主动把关联约束串起来（例如订国际机票时想到核对数月前存过的护照有效期）。

这一区别直接决定读链路的架构选型：**需要兼顾被动查证与主动提醒时，应采用「核心画像常驻块 + 详细历史按需检索」双层架构** [1][3]。单靠按需检索存在天然盲区——模型必须先想到要查什么词，才发得出查询，尚未进入视野的护照到期日或饮食禁忌极易漏召；因此生产系统把跨轮次高频生效、体积受硬上限约束的核心画像与硬约束常驻进上下文，把长尾经历和细粒度事实交给按需检索。同时必须严格防范常驻块投毒——一旦错误或恶意条目写入常驻块，无需任何查询触发就会在每次会话生效。

---

## 存储设计

### 四类内容模型

把不同性质的记忆全塞进一张向量表用同一套覆盖逻辑，是记忆库迅速退化的主因。按内容性质与演化规律，长期记忆分为四类 [1][4]：

| 记忆类型 | 表达内容 | 可变性 | 推荐存储与召回方式 | 典型易错点 |
| --- | --- | --- | --- | --- |
| 事实（Semantic） | 原子客观断言（「服务用 PostgreSQL」） | 状态可更新（关闭旧有效期） | 结构化主表 + 混合检索 | 粒度过粗无法单条失效；把实时余额存成静态事实 |
| 偏好（Preference） | 风格与交互习惯（「先给结论」） | 可覆盖同键并留变更日志 | 结构化键值，高频项**常驻注入** | 把单次临时要求（「这次简短点」）误写为永久偏好 |
| 情景经历（Episodic） | 带时间与结果的具体事件 | 只追加、永不覆盖 | 时序日志 + 向量检索，结合时间区间 | 逐轮全存淹没信号；覆写抹平历史因果 |
| 程序规则（Procedural） | 「这类场景下该怎么做」的流程经验 | 版本化迭代，按效果淘汰 | 规则文件或技能条目，按场景触发 | 只加不删导致规则互相冲突 |

实践中常有两类对象被混进记忆分类，实际分属不同系统层：

- **实体关系图谱（Entity Graph）属于存储与索引载体，不是独立的记忆内容类型**：它用来把上述事实与经历中的多实体关联建成带有效期的图边，支持入口实体 1–2 跳关系遍历与同名实体消歧（避免两个「张医生」混成一人）[5]，与结构化主表、向量索引同属底层载体。
- **前瞻待办（Prospective，「到某时间或条件触发时提醒或执行」）本质是异步调度项，而非被动召回的记忆**：它遵循 `pending → fired → done` 严格状态机，必须交给外部定时调度表或任务队列按事件反向触发，绝不能塞进记忆库指望语义检索「碰巧想起」。

### 载体与双时间轴

落地形态上常按重要性混用两类载体：

- **文本笔记（如 `MEMORY.md`）**：人机共读、适合沉淀高频零散经验，但容易新旧条目并存。
- **结构化主记录与图谱（如 Mem0、Zep）**：支持字段级精准更新与级联删除，应作为唯一事实源（向量、全文与图索引仅作衍生索引）。

涉及日期计算、证件到期或禁忌校验等确定性逻辑，应直接交可测试代码函数核算，而不让模型心算。

核心字段除 `scope`、`subject_id`、`slot`（同槽位冲突键）、`confidence` 与 `source_ref` 外，必须严格拆开**事件有效期**与**系统写入时间**两条轴 [5]：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 304" role="img" aria-labelledby="mem-t-bitemp mem-d-bitemp">
			<title id="mem-t-bitemp">双时间轴建模：事件有效期软失效与写入补录审计</title>
			<desc id="mem-d-bitemp">上下双时间轴直观演示同一主体同一槽位（居住地）的记忆演化：上轴为现实世界事件时间与有效期区间，旧事实「住上海」在 2026-06 搬家时被置 valid_to 软失效截断，新事实「住北京」以 valid_to 为空持续生效；两条竖向查询切片分别展示查去年命中旧事实、查当前仅过滤生效区间；下轴为系统写入时间，标出 2026-08 才通过对话补录了 6 月搬家的事实，分离「事实何时生效」与「系统何时得知」。</desc>
			<defs>
				<marker id="mem-ah-bt-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-bt-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ok" x="24" y="28">EVENT TIME · 现实世界有效期 [valid_from, valid_to)（slot = residence）</text>
			<line class="ln-soft" x1="88" y1="158" x2="884" y2="158" marker-end="url(#mem-ah-bt-m)"/>
			<text class="t-xs t-mono t-m" x="120" y="176" text-anchor="middle">2024-01</text>
			<text class="t-xs t-mono t-m" x="310" y="176" text-anchor="middle">2025-06</text>
			<text class="t-xs t-mono t-exec t-sb" x="492" y="176" text-anchor="middle">2026-06</text>
			<text class="t-xs t-mono t-m" x="676" y="176" text-anchor="middle">2026-08</text>
			<text class="t-xs t-mono t-ok t-sb" x="814" y="176" text-anchor="middle">现在</text>
			<rect class="r-bd-soft dash" x="120" y="88" width="372" height="36" rx="6"/>
			<text class="t-xs t-sb t-ink" x="306" y="110" text-anchor="middle">事实 A：住上海（冲突置 valid_to = 2026-06 软失效）</text>
			<rect class="r-ok" x="492" y="88" width="356" height="36" rx="6"/>
			<text class="t-xs t-b t-ok" x="670" y="110" text-anchor="middle">事实 B：住北京（valid_to IS NULL · 当前生效 ✓）</text>
			<line class="ln dash" x1="310" y1="54" x2="310" y2="86"/>
			<line class="ln dash" x1="310" y1="126" x2="310" y2="158"/>
			<circle class="step-ring" cx="310" cy="88" r="4.5"/>
			<text class="t-xs t-sb" x="310" y="48" text-anchor="middle">查「去年住哪」→ 命中 A</text>
			<line class="ln-ok dash" x1="814" y1="54" x2="814" y2="86"/>
			<line class="ln-ok dash" x1="814" y1="126" x2="814" y2="158"/>
			<circle class="f-ok" cx="814" cy="88" r="5"/>
			<text class="t-xs t-b t-ok" x="814" y="48" text-anchor="middle">查「现在住哪」→ 命中 B</text>
			<line class="ln-soft dash" x1="24" y1="196" x2="896" y2="196"/>
			<text class="t-kicker t-exec" x="24" y="220">INGEST TIME · 系统写入时间（审计追溯与补录纠偏）</text>
			<line class="ln-soft" x1="88" y1="256" x2="884" y2="256" marker-end="url(#mem-ah-bt-m)"/>
			<circle class="r-ctx" cx="120" cy="256" r="7"/>
			<text class="t-xs t-m" x="120" y="282" text-anchor="middle">记下 A</text>
			<circle class="r-exec" cx="676" cy="256" r="8"/>
			<text class="t-xs t-exec t-sb" x="676" y="282" text-anchor="middle">2026-08 对话补录 B</text>
			<path class="ln-exec dash" d="M676 246C676 228 492 232 492 130" marker-end="url(#mem-ah-bt-exec)"/>
			<text class="t-xs t-exec" x="784" y="218" text-anchor="middle">补录回溯生效起点（valid_from = 2026-06）</text>
		</svg>
	</div>
	<figcaption>示意：事件时间管事实何时有效，写入时间管系统何时得知；拆分双轴后，既可按当下切片查现态，也可按历史回放或安全补录。</figcaption>
</figure>

---

## 读写召回

成熟的记忆系统把写链路放到回合后异步执行，通过「准入门控 → 检索同主体旧记忆 → 冲突决策 → 不可变审计日志」挡住绝大多数低价值噪音：[6][3]

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 338" role="img" aria-labelledby="mem-t-write mem-d-write">
			<title id="mem-t-write">记忆写入门控、冲突消解与不可变审计链路</title>
			<desc id="mem-d-write">左侧对话轨迹先经准入门控漏斗过滤，大多数低价值回合直接向下丢弃为空列表；通过门控的候选与下方 3D 记忆主库按槽位召回的既有旧记忆汇入中央冲突消解决策节点，按双时间轴产出新增、合并、置旧软失效或跳过四类动作，所有变更统一追加进右侧与底部的不可变审计日志。</desc>
			<defs>
				<marker id="mem-ah-w-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-w-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-w-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-w-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-w-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="28">ASYNC WRITE PIPELINE · 回合后异步门控与冲突消解</text>
			<path class="ln" d="M132 114H188" marker-end="url(#mem-ah-w-m)"/>
			<path class="ln dash" d="M226 154V216" marker-end="url(#mem-ah-w-m)"/>
			<path class="ln-obs" d="M266 114H396" marker-end="url(#mem-ah-w-obs)"/>
			<path class="ln" d="M446 218V162" marker-end="url(#mem-ah-w-m)"/>
			<path class="ln-ok" d="M494 100C544 100 544 64 594 64" marker-end="url(#mem-ah-w-ok)"/>
			<path class="ln-ctx" d="M494 110C544 110 544 114 594 114" marker-end="url(#mem-ah-w-ctx)"/>
			<path class="ln-bd" d="M494 120C544 120 544 164 594 164" marker-end="url(#mem-ah-w-bd)"/>
			<path class="ln dash" d="M494 130C544 130 544 214 594 214" marker-end="url(#mem-ah-w-m)"/>
			<path class="ln dash" d="M844 64H876V294H742" marker-end="url(#mem-ah-w-m)"/>
			<path class="ln dash" d="M844 114H876"/>
			<path class="ln dash" d="M844 164H876"/>
			<rect class="r-ctx" x="24" y="88" width="24" height="52" rx="4"/>
			<rect class="r-ctx" x="52" y="88" width="24" height="52" rx="4"/>
			<rect class="r-ctx-hi" x="80" y="88" width="24" height="52" rx="4"/>
			<rect class="r-ctx" x="108" y="88" width="24" height="52" rx="4"/>
			<text class="t-xs t-sb" x="78" y="160" text-anchor="middle">本轮轨迹</text>
			<path class="r-obs" d="M192 74L262 94V134L192 154Z"/>
			<text class="t-xs t-b t-ink" x="224" y="110" text-anchor="middle">① 门控</text>
			<text class="t-xs t-m" x="224" y="126" text-anchor="middle">抽取</text>
			<circle class="f-mut" cx="218" cy="230" r="3"/>
			<circle class="f-mut" cx="226" cy="238" r="3"/>
			<circle class="f-mut" cx="234" cy="230" r="3"/>
			<text class="t-xs t-m" x="226" y="260" text-anchor="middle">多数回合输出 []</text>
			<text class="t-xs t-m" x="226" y="276" text-anchor="middle">低价值直接跳过</text>
			<text class="t-xs t-obs t-sb" x="330" y="102" text-anchor="middle">跨会话有效候选</text>
			<path class="r-model" d="M446 70L496 114L446 158L396 114Z"/>
			<text class="t-xs t-b t-model" x="446" y="111" text-anchor="middle">② 冲突</text>
			<text class="t-xs t-b t-model" x="446" y="127" text-anchor="middle">消解</text>
			<path class="r-ctx" d="M424 226V250C424 254 434 257 446 257C458 257 468 254 468 250V226Z"/>
			<ellipse class="r-ctx-hi" cx="446" cy="226" rx="22" ry="6"/>
			<text class="t-xs t-sb" x="446" y="274" text-anchor="middle">同主体旧记忆</text>
			<text class="t-xs t-mono t-m" x="446" y="290" text-anchor="middle">scope + slot</text>
			<rect class="r-ok" x="598" y="46" width="246" height="36" rx="6"/>
			<text class="t-xs t-mono t-ok t-b" x="612" y="68">ADD</text>
			<text class="t-xs t-m" x="832" y="68" text-anchor="end">新增，valid_from = now</text>
			<rect class="r-ctx-hi" x="598" y="96" width="246" height="36" rx="6"/>
			<text class="t-xs t-mono t-ctx t-b" x="612" y="118">UPDATE</text>
			<text class="t-xs t-m" x="832" y="118" text-anchor="end">合并增强，留变更链</text>
			<rect class="r-bd" x="598" y="146" width="246" height="36" rx="6"/>
			<text class="t-xs t-mono t-bd t-b" x="612" y="168">DELETE</text>
			<text class="t-xs t-m" x="832" y="168" text-anchor="end">矛盾旧条置 valid_to = now</text>
			<rect class="card-soft dash" x="598" y="196" width="246" height="36" rx="6"/>
			<text class="t-xs t-mono t-m t-sb" x="612" y="218">NOOP</text>
			<text class="t-xs t-m" x="832" y="218" text-anchor="end">重复或无新信息（最高频）</text>
			<rect class="r-obs" x="306" y="278" width="430" height="34" rx="6"/>
			<g transform="translate(318 287)">
				<rect class="ico ico-obs" x="2" y="6" width="10" height="7.5" rx="1.5"/>
				<path class="ico ico-obs" d="M4.2 6V4.2A2.8 2.8 0 0 1 9.8 4.2V6"/>
			</g>
			<text class="t-xs t-sb t-ink" x="338" y="299">不可变审计日志：记录主体、来源出处与变更前后证据快照</text>
		</svg>
	</div>
	<figcaption>示意：大多数回合在门控漏斗直接跳过；冲突旧记忆通过关闭 valid_to 实现软失效，物理删除仅由用户请求或合规流程触发。</figcaption>
</figure>

### 冲突消解

处理「上周说爱靠窗、今天说腿伤改过道」这类冲突，行业呈现出两种互补思路：[6]

- **写入时消解（Write-time Resolution）**：入库时比对同槽位旧记忆，直接执行 `ADD / UPDATE / DELETE / NOOP`。优点是查询直接拿到干净的「当前状态」；风险是一旦写入阶段误把两个人的经历合并，或把一次临时例外当成永久更正，错误就会长期固化。
- **读取时消解（Read-time Resolution）**：写入阶段以追加为主，把新旧事实连同时间、来源和适用条件一起留下来（Mem0 新版算法即沿此演进）；查询召回相关候选后，结合当下任务背景判定哪条「本次适用」、哪条「仅属旧例外」。

**实用取舍**：槽位清晰、长期稳定的基础画像（如邮箱、默认语言）适合写时更新；情境强相关、变化频繁或难以当场定性的事实，优先追加保存原话与条件，留到查询时结合当前情境判定。

### 排序脱敏

召回排序必须先过**硬过滤**再做**软打分**：先按主体作用域、ACL 权限与有效时间窗口把无权或已失效记录直接筛掉，再对剩余情景与语义候选，采用相关性、时间衰减与重要性加权作为启发式排序打分 [4]：

$$\text{score}(q, m) = w_r \cdot \text{rel}(q, m) + w_t \cdot e^{-\lambda \cdot \Delta t(m)} + w_i \cdot \text{imp}(m)$$

其中衰减率 $\lambda$ 必须按类型分层——近期活动衰减快，长期偏好衰减慢，明确生效的硬约束与有效合同在有效期内不衰减；且**高相关性不等于今天适用**，像「上次膝伤选过道」与选座高度相关，却只对当时有效，注入前需校验适用条件。

长期运行中，还须补齐**定期整理、隐私合规、大对象留源**三项运维机制：

- **定期整理防权重失真与膨胀**：用户反复提起同一笔订单的「靠窗座位」，直接按提及次数算偏好强度会放大单次事件。后台定期整理应先按事件溯源归并重复记录，再把低频陈旧情景聚合成摘要归档（保留原文链接供回查），避免越存越乱 [4]。
- **写入脱敏与用户控制权**：写入记忆或运维日志前，敏感字段（身份证、银行卡、密钥）可采用「正则处理固定格式 + 本地小模型补查语境敏感词」的混合脱敏，兼顾低延迟与高召回；同时用户必须始终保有查看、纠正、关闭自动记录以及彻底删除（级联清除主表、向量索引、图边与缓存）的控制权。
- **多模态原件留源**：图片、语音等多模态记忆应将原文件留在对象存储并保留 URI 与过期时间（TTL），用文本摘要做检索入口、按需读回原文件。

---

## 参考文献

- [1] [LangGraph / LangMem：Memory Conceptual Guide](https://langchain-ai.github.io/langgraph/concepts/memory/)：工作记忆、短期会话与长期记忆（语义 / 情景 / 程序）分层及同步主链路与后台异步写入模式。
- [2] [Maharana 等：Evaluating Very Long-Term Conversational Memory of LLM Agents (LoCoMo)](https://arxiv.org/abs/2402.17753)：跨会话单步回忆、多跳推理、时间推理与对抗拒答长会话记忆评测基准。
- [3] [Packer 等：MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560)：将有限上下文视作虚拟内存页、由 Agent 主动读写外部持久记忆的分层思想。
- [4] [Park 等：Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442)：相关性、指数时间衰减与重要性联合召回排序及周期反思沉淀机制。
- [5] [Rasmussen 等：Zep: A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/abs/2501.13956)：双时间轴（事件有效期与写入时间）及冲突边软失效建模。
- [6] [Chhikara 等：Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory](https://arxiv.org/abs/2504.19413)：候选抽取、同主体查重、ADD/UPDATE/DELETE/NOOP 决策与记忆冲突消解演进。
