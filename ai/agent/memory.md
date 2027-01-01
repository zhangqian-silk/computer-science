---
pageClass: cs-article
---

# 记忆系统

大语言模型（LLM）单次调用本身无状态，开启新会话后无法自动延续此前建立的上下文。**记忆系统**（Memory）在模型外部维护跨会话的持久存储，用来记录特定用户或团队在长期协作中积累的偏好、事实与历史经验，使 Agent 在后续会话中不必反复重新对齐背景，并能直接复用过往决策与教训。

与其他外部信息源相比，记忆系统具有两项本质特征：

- **主体绑定**：归属于特定用户、Agent 或协作空间，不同主体可同时持有各自独立的偏好与上下文，天然伴随作用域隔离、隐私控制与彻底遗忘要求，区别于对所有有权者一致的共享领域知识库。
- **交互中动态演化**：缺乏单一外部权威文档，需从含噪音的多轮对话与任务结果中持续沉淀，并随现实变化修正、推翻或淘汰旧事实；它既不同于单轮查询即过时的实时工具观察（如订单进度、库存或账户余额），也要求系统同时处理来源置信差异、新旧冲突消解与时间切面有效性。

---

## 记忆建模

### 三层生命周期

按生命周期与使用范围，记忆体系分为工作记忆、会话记忆与长期记忆三层 [1]：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 940 398" role="img" aria-labelledby="mem-t-tiers mem-d-tiers">
			<title id="mem-t-tiers">工作记忆、会话记忆与长期记忆的三层边界与读写流</title>
			<desc id="mem-d-tiers">三层纵向划分清晰区隔易失上下文与持久记忆存储：顶层为模型当次上下文窗口，以虚线分隔左侧灰底非记忆输入（系统提示与当轮新输入）和右侧记忆投影区（会话记忆载入与长期记忆双层注入）；中层为单次任务内的会话记忆（只追加消息日志与任务笔记，会话结束归档）；底层以高亮独立容器标出跨会话长期记忆核心（结构化主记录、文本笔记与实体关系图谱），受主体与空间作用域隔离；左侧下行箭头表示回合落盘与异步沉淀，右侧绿色上行回路经作用域与隐私门控盾牌将长期记忆精准注入上下文窗口。</desc>
			<defs>
				<marker id="mem-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="132" y="244" width="636" height="138" rx="10"/>
			<line class="ln-soft dash" x1="132" y1="132" x2="768" y2="132"/>
			<line class="ln-soft dash" x1="284" y1="52" x2="284" y2="118"/>
			<path class="ln-soft" d="M292 58V54H432V58"/>
			<path class="ln-ok" d="M446 58V54H762V58"/>
			<path class="ln" d="M96 88V182" marker-end="url(#mem-ah-m)"/>
			<path class="ln" d="M96 206V308" marker-end="url(#mem-ah-m)"/>
			<path class="ln-ok" d="M768 314H814Q822 314 822 306V238" marker-end="url(#mem-ah-ok)"/>
			<path class="ln-ok" d="M822 184V96Q822 88 814 88H768" marker-end="url(#mem-ah-ok)"/>
			<text class="t-kicker" x="132" y="24">WORKING MEMORY · 模型上下文窗口（易失消费面，非持久存储）</text>
			<text class="t-xs t-m" x="204" y="47" text-anchor="middle">非记忆输入</text>
			<text class="t-xs t-ctx t-sb" x="362" y="47" text-anchor="middle">会话记忆投影</text>
			<text class="t-xs t-ok t-sb" x="604" y="47" text-anchor="middle">长期记忆投影（常驻 + 按需）</text>
			<rect class="card-soft dash" x="132" y="64" width="144" height="48" rx="6"/>
			<text class="t-xs t-sb t-m" x="204" y="84" text-anchor="middle">系统提示 · 工具</text>
			<text class="t-xs t-m" x="204" y="100" text-anchor="middle">当轮新输入</text>
			<rect class="r-ctx" x="292" y="64" width="140" height="48" rx="6"/>
			<text class="t-xs t-ctx t-b" x="362" y="84" text-anchor="middle">会话近况载入</text>
			<text class="t-xs t-m" x="362" y="100" text-anchor="middle">近期轨迹 / 摘要</text>
			<rect class="r-user" x="446" y="64" width="152" height="48" rx="6"/>
			<text class="t-xs t-user t-b" x="522" y="84" text-anchor="middle">核心画像常驻</text>
			<text class="t-xs t-m" x="522" y="100" text-anchor="middle">高频偏好与约束</text>
			<rect class="r-ok" x="610" y="64" width="152" height="48" rx="6"/>
			<text class="t-xs t-ok t-b" x="686" y="84" text-anchor="middle">按需召回片段</text>
			<text class="t-xs t-m" x="686" y="100" text-anchor="middle">混合检索注入</text>
			<text class="t-kicker" x="132" y="156">SESSION MEMORY · 会话记忆（单次任务内状态 · scope = thread）</text>
			<text class="t-xs t-m" x="762" y="156" text-anchor="end">会话结束即归档</text>
			<rect class="r-ctx" x="132" y="176" width="22" height="36" rx="4"/>
			<rect class="r-ctx" x="158" y="176" width="22" height="36" rx="4"/>
			<rect class="r-ctx" x="184" y="176" width="22" height="36" rx="4"/>
			<rect class="r-ctx-hi" x="210" y="176" width="22" height="36" rx="4"/>
			<text class="t-s t-b" x="246" y="191">只追加消息日志</text>
			<text class="t-xs t-m" x="246" y="208">完整轨迹与滑窗检查点</text>
			<path class="r-obs" d="M468 172H492L500 180V216H468Z"/>
			<path class="ln-soft" d="M492 172V180H500"/>
			<line class="ln-soft" x1="475" y1="190" x2="493" y2="190"/>
			<line class="ln-soft" x1="475" y1="200" x2="490" y2="200"/>
			<text class="t-s t-b" x="514" y="191">任务笔记与待办进度</text>
			<text class="t-xs t-m" x="514" y="208">单次任务内中间状态</text>
			<text class="t-kicker t-ctx" x="148" y="268">LONG-TERM MEMORY · 长期记忆（跨会话持久存储）</text>
			<rect class="tok-ok" x="608" y="254" width="144" height="22" rx="11"/>
			<text class="t-xs t-ok t-b" x="680" y="269" text-anchor="middle">记忆系统核心 · 本文主体</text>
			<path class="r-ctx" d="M152 300V324C152 328 161 331 172 331C183 331 192 328 192 324V300Z"/>
			<ellipse class="r-ctx-hi" cx="172" cy="300" rx="20" ry="6"/>
			<path class="ln-soft" d="M152 312C152 316 161 319 172 319C183 319 192 316 192 312"/>
			<text class="t-s t-b t-ctx" x="206" y="308">结构化主记录</text>
			<text class="t-xs t-m" x="206" y="325">事实 · 偏好 · 双时间轴</text>
			<path class="r-obs" d="M366 290H390L398 298V334H366Z"/>
			<path class="ln-soft" d="M390 290V298H398"/>
			<line class="ln-soft" x1="373" y1="308" x2="391" y2="308"/>
			<line class="ln-soft" x1="373" y1="318" x2="388" y2="318"/>
			<text class="t-s t-b" x="412" y="308">文本笔记 / 规则</text>
			<text class="t-xs t-m" x="412" y="325">情景反思 · 程序经验</text>
			<line class="ln-soft" x1="562" y1="302" x2="588" y2="320"/>
			<line class="ln-soft" x1="588" y1="298" x2="588" y2="320"/>
			<line class="ln-soft" x1="562" y1="302" x2="588" y2="298"/>
			<circle class="card" cx="562" cy="302" r="7"/>
			<circle class="r-model" cx="588" cy="298" r="7"/>
			<circle class="card" cx="588" cy="322" r="7"/>
			<text class="t-s t-b" x="606" y="308">实体关系图谱</text>
			<text class="t-xs t-m" x="606" y="325">带有效期 · 1–2 跳遍历</text>
			<g transform="translate(274 352)">
				<rect class="ico ico-ok" x="2" y="7" width="11" height="8" rx="1.5"/>
				<path class="ico ico-ok" d="M4.5 7V4.8A3 3 0 0 1 10.5 4.8V7"/>
			</g>
			<text class="t-xs t-m" x="296" y="365">按主体与空间严格隔离（user / agent / project / space）</text>
			<text class="t-xs t-sb" x="84" y="132" text-anchor="end">回合落盘</text>
			<text class="t-xs t-m" x="84" y="148" text-anchor="end">完整轨迹</text>
			<text class="t-xs t-sb" x="84" y="256" text-anchor="end">异步沉淀</text>
			<text class="t-xs t-m" x="84" y="272" text-anchor="end">门控抽取</text>
			<path class="r-ok" d="M822 188L840 195V207C840 218 832 225 822 229C812 225 804 218 804 207V195Z"/>
			<path class="ico ico-ok" d="M816.5 208L820.5 212L828 204"/>
			<text class="t-xs t-ok t-sb" x="850" y="206">作用域与隐私</text>
			<text class="t-xs t-ok" x="850" y="221">门控过滤</text>
			<text class="t-xs t-ok t-sb" x="836" y="132">双层装配</text>
			<text class="t-xs t-m" x="836" y="148">常驻 + 按需</text>
		</svg>
	</div>
	<figcaption>示意：顶层上下文窗口是易失消费面，左侧为非记忆输入，右侧承接会话记忆与长期记忆投影；底层长期记忆容器为跨会话记忆系统核心。</figcaption>
</figure>

### 内容模型

长期记忆内部包含多种更新与失效规律各异的状态；若混用同一套写入与覆盖策略，要么误抹历史记录，要么让过时条目与现行规则长期冲突。按内容性质与可变性，长期记忆分为四类 [1][2]：

| 记忆类型 | 表达内容 | 可变性 | 推荐存储与召回 | 实践注意事项 |
| --- | --- | --- | --- | --- |
| 事实（Semantic） | 原子客观断言（如「2026 年 6 月起常驻北京」） | 状态可更新（关闭旧有效期） | 结构化主表或条目加混合检索 | 粒度细到可单条失效；实时余额不入库 |
| 偏好（Preference） | 风格与交互习惯（如「评审结论先给结论，附文件链接」） | 可覆盖同键并留变更记录 | 结构化键值或常驻画像 | 区分单次临时要求与长期稳定偏好 |
| 情景经历（Episodic） | 带时间与结果的具体事件（如「11 月切换发件箱模式时遭遇锁等待」） | 只追加、永不覆盖 | 时序日志加区间检索 | 只留关键转折与结论，防逐轮全存淹没信号 |
| 程序规则（Procedural） | 「这类场景下该怎么做」的经验教训（如「改对账表前先跑幂等回归」） | 版本化迭代，按验证效果淘汰 | 规则文件、项目经验账本或技能条目 | 写清适用前提与失效条件，防新旧规则冲突 |

### 存储载体

工程落地时，长期记忆的底层架构通常按职责拆成**主存储真相层**与**可重建派生检索层**：前者负责可靠落盘、权限隔离与冲突更新，后者按召回需求叠加全文倒排、语义相似度或关系遍历能力 [3][4]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 940 398" role="img" aria-labelledby="mem-t-storage mem-d-storage">
			<title id="mem-t-storage">长期记忆的主存储真相层与派生检索层架构</title>
			<desc id="mem-d-storage">左右对称二分结构展示长期记忆的底层存储与检索分工：左侧为主存储真相层，自上而下依次为文本文件（Markdown/JSON/JSONL 配目录导航与 grep/rg 字面直扫）、关系数据库（PostgreSQL/MySQL/SQLite 配 B+ 树与 SQL 精确过滤）以及文档与 KV 数据库（MongoDB/DynamoDB/Redis 配主键直查与嵌套 JSON 字段过滤）；中央经同步与重建总线指向右侧可按需叠加的三类派生检索层，依次为全文倒排索引（词项到记录 ID 倒排链表与 BM25 排序）、向量索引（Qdrant/pgvector/HNSW 嵌入空间点云与近似最近邻相似度召回）以及图数据库（Neo4j/FalkorDB 带有效期边的 1–2 跳实体邻域遍历），三者均可从左侧主存储全量重建。</desc>
			<defs>
				<marker id="mem-ah-st-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="20" y="26">PRIMARY STORE · 主存储（唯一事实源）</text>
			<text class="t-kicker t-model" x="506" y="26">DERIVED INDEX · 派生检索层（按需叠加 · 可重建）</text>
			<path class="ln-soft" d="M398 68Q406 68 406 76V348Q406 356 398 356"/>
			<path class="ln-soft" d="M500 68Q492 68 492 76V348Q492 356 500 356"/>
			<path class="ln" d="M406 212H486" marker-end="url(#mem-ah-st-m)"/>
			<text class="t-xs t-m t-sb" x="446" y="198" text-anchor="middle">同步 / 重建</text>
			<rect class="zone" x="20" y="44" width="372" height="104" rx="10"/>
			<path class="r-ok" d="M38 62H68L77 71V122H38Z"/>
			<path class="ln-soft" d="M68 62V71H77"/>
			<line class="ln-soft" x1="45" y1="84" x2="68" y2="84"/>
			<rect class="tok-ok" x="44" y="93" width="26" height="7" rx="2"/>
			<line class="ln-soft" x1="45" y1="109" x2="65" y2="109"/>
			<rect class="card" x="84" y="72" width="42" height="48" rx="4"/>
			<line class="ln-soft" x1="91" y1="84" x2="119" y2="84"/>
			<line class="ln-soft" x1="91" y1="95" x2="114" y2="95"/>
			<line class="ln-soft" x1="91" y1="106" x2="117" y2="106"/>
			<circle class="r-user" cx="116" cy="115" r="10"/>
			<line class="ln-exec" x1="124" y1="123" x2="131" y2="130"/>
			<text class="t-s t-b t-ok" x="150" y="68">文本文件</text>
			<text class="t-xs t-mono t-m" x="218" y="68">MD · JSON · JSONL</text>
			<rect class="tok-ok" x="150" y="79" width="224" height="24" rx="12"/>
			<text class="t-xs t-ok t-sb" x="262" y="95" text-anchor="middle">目录导航 · grep / rg</text>
			<text class="t-xs t-m" x="150" y="128">字面正则直扫 · 人机共读 · 零服务依赖</text>
			<rect class="zone" x="20" y="160" width="372" height="104" rx="10"/>
			<path class="r-ctx" d="M38 194V232C38 235.5 46 238 56 238C66 238 74 235.5 74 232V194Z"/>
			<ellipse class="r-ctx-hi" cx="56" cy="194" rx="18" ry="5"/>
			<path class="ln-soft" d="M38 207C38 210.5 46 213 56 213C66 213 74 210.5 74 207"/>
			<path class="ln-soft" d="M38 220C38 223.5 46 226 56 226C66 226 74 223.5 74 220"/>
			<rect class="card" x="81" y="184" width="56" height="54" rx="5"/>
			<line class="ln-soft" x1="81" y1="198" x2="137" y2="198"/>
			<rect class="r-ctx-hi" x="85" y="203" width="48" height="15" rx="2"/>
			<text class="t-xs t-mono t-ctx" x="109" y="214" text-anchor="middle">WHERE</text>
			<text class="t-xs t-mono t-m" x="109" y="232" text-anchor="middle">slot, t</text>
			<text class="t-s t-b t-ctx" x="150" y="184">关系数据库</text>
			<text class="t-xs t-mono t-m" x="230" y="184">PG · MySQL · SQLite</text>
			<rect class="r-ctx-hi" x="150" y="195" width="224" height="24" rx="12"/>
			<text class="t-xs t-ctx t-sb" x="262" y="211" text-anchor="middle">B+ 树 · SQL 精确过滤</text>
			<text class="t-xs t-m" x="150" y="244">ACID 事务 · 权限与双时间轴切片</text>
			<rect class="zone" x="20" y="276" width="372" height="104" rx="10"/>
			<rect class="card" x="38" y="294" width="98" height="68" rx="6"/>
			<rect class="r-user" x="43" y="299" width="88" height="18" rx="3"/>
			<text class="t-xs t-mono t-user t-sb" x="87" y="312" text-anchor="middle">{ _id: u1 }</text>
			<text class="t-xs t-mono t-ink" x="48" y="334">pref: [...]</text>
			<text class="t-xs t-mono t-m" x="48" y="351">meta: {...}</text>
			<text class="t-s t-b t-user" x="150" y="300">文档 / KV 库</text>
			<text class="t-xs t-mono t-m" x="234" y="300">MongoDB · Redis</text>
			<rect class="r-user" x="150" y="311" width="224" height="24" rx="12"/>
			<text class="t-xs t-user t-sb" x="262" y="327" text-anchor="middle">主键直查 · 嵌套文档过滤</text>
			<text class="t-xs t-m" x="150" y="360">灵活 Schema · 高吞吐低延迟读写</text>
			<rect class="zone" x="506" y="44" width="414" height="104" rx="10"/>
			<rect class="card" x="518" y="58" width="48" height="76" rx="5"/>
			<line class="ln-soft" x1="518" y1="84" x2="566" y2="84"/>
			<line class="ln-soft" x1="518" y1="109" x2="566" y2="109"/>
			<text class="t-xs t-sb t-ink" x="542" y="75" text-anchor="middle">北京</text>
			<text class="t-xs t-sb t-ink" x="542" y="100" text-anchor="middle">幂等</text>
			<text class="t-xs t-mono t-m" x="542" y="125" text-anchor="middle">E429</text>
			<line class="ln-obs" x1="566" y1="71" x2="578" y2="71"/>
			<line class="ln-obs" x1="600" y1="71" x2="610" y2="71"/>
			<line class="ln-obs" x1="566" y1="96" x2="578" y2="96"/>
			<line class="ln-obs" x1="600" y1="96" x2="610" y2="96"/>
			<line class="ln-obs" x1="632" y1="96" x2="642" y2="96"/>
			<line class="ln-obs" x1="566" y1="121" x2="578" y2="121"/>
			<rect class="r-obs" x="578" y="61" width="22" height="20" rx="4"/>
			<text class="t-xs t-mono t-obs t-sb" x="589" y="75" text-anchor="middle">2</text>
			<rect class="r-obs" x="610" y="61" width="22" height="20" rx="4"/>
			<text class="t-xs t-mono t-obs t-sb" x="621" y="75" text-anchor="middle">5</text>
			<rect class="r-obs" x="578" y="86" width="22" height="20" rx="4"/>
			<text class="t-xs t-mono t-obs t-sb" x="589" y="100" text-anchor="middle">1</text>
			<rect class="r-obs" x="610" y="86" width="22" height="20" rx="4"/>
			<text class="t-xs t-mono t-obs t-sb" x="621" y="100" text-anchor="middle">4</text>
			<rect class="r-obs" x="642" y="86" width="22" height="20" rx="4"/>
			<text class="t-xs t-mono t-obs t-sb" x="653" y="100" text-anchor="middle">7</text>
			<rect class="r-obs" x="578" y="111" width="22" height="20" rx="4"/>
			<text class="t-xs t-mono t-obs t-sb" x="589" y="125" text-anchor="middle">4</text>
			<text class="t-s t-b t-obs" x="682" y="68">全文倒排索引</text>
			<text class="t-xs t-mono t-m" x="774" y="68">FTS5 · GIN · ES</text>
			<rect class="r-obs" x="682" y="79" width="220" height="24" rx="12"/>
			<text class="t-xs t-obs t-sb" x="792" y="95" text-anchor="middle">词项倒排 · BM25 相关性排序</text>
			<text class="t-xs t-m" x="682" y="128">精确关键词 · 专有名词 · 报错码匹配</text>
			<rect class="zone" x="506" y="160" width="414" height="104" rx="10"/>
			<rect class="card-soft" x="518" y="172" width="146" height="80" rx="6"/>
			<circle class="r-model-ring dash" cx="590" cy="212" r="27"/>
			<circle class="f-exec" cx="590" cy="212" r="4"/>
			<circle class="f-model" cx="576" cy="200" r="3.5"/>
			<circle class="f-model" cx="606" cy="204" r="3.5"/>
			<circle class="f-model" cx="596" cy="226" r="3.5"/>
			<circle class="f-mut" cx="536" cy="190" r="3"/>
			<circle class="f-mut" cx="542" cy="236" r="3"/>
			<circle class="f-mut" cx="642" cy="192" r="3"/>
			<circle class="f-mut" cx="646" cy="234" r="3"/>
			<text class="t-s t-b t-model" x="682" y="184">向量索引</text>
			<text class="t-xs t-mono t-m" x="746" y="184">Qdrant · pgvector</text>
			<rect class="tok-model" x="682" y="195" width="220" height="24" rx="12"/>
			<text class="t-xs t-model t-sb" x="792" y="211" text-anchor="middle">向量相似度 · ANN 近似最近邻</text>
			<text class="t-xs t-m" x="682" y="244">跨词语义回忆 · 须先做作用域预过滤</text>
			<rect class="zone" x="506" y="276" width="414" height="104" rx="10"/>
			<line class="ln-exec" x1="542" y1="326" x2="592" y2="310"/>
			<line class="ln-exec" x1="592" y1="310" x2="642" y2="336"/>
			<line class="ln-soft dash" x1="542" y1="326" x2="570" y2="354"/>
			<line class="ln-soft dash" x1="592" y1="310" x2="570" y2="354"/>
			<circle class="r-exec" cx="542" cy="326" r="13"/>
			<text class="t-xs t-exec t-b" x="542" y="330" text-anchor="middle">人</text>
			<circle class="r-exec" cx="592" cy="310" r="13"/>
			<text class="t-xs t-exec t-b" x="592" y="314" text-anchor="middle">项</text>
			<circle class="r-exec" cx="642" cy="336" r="13"/>
			<text class="t-xs t-exec t-b" x="642" y="340" text-anchor="middle">服</text>
			<circle class="card" cx="570" cy="354" r="9"/>
			<text class="t-xs t-mono t-exec" x="634" y="304" text-anchor="middle">t₁..t₂</text>
			<text class="t-s t-b t-exec" x="682" y="300">图数据库</text>
			<text class="t-xs t-mono t-m" x="746" y="300">Neo4j · FalkorDB</text>
			<rect class="r-exec" x="682" y="311" width="220" height="24" rx="12"/>
			<text class="t-xs t-exec t-sb" x="792" y="327" text-anchor="middle">图遍历 · 1–2 跳实体邻域展开</text>
			<text class="t-xs t-m" x="682" y="360">跨会话多跳关联 · 同名实体消歧</text>
		</svg>
	</div>
	<figcaption>示意：左侧文本文件、关系数据库与文档 / KV 库按协作规模与结构灵活度承载唯一事实源，右侧全文倒排、向量索引与图数据库作为可重建派生检索层按需叠加。</figcaption>
</figure>

工程选型与组合落地时，各类主存储与派生检索索引的典型实现、查询能力与核心短板对照如下：

| 层次与载体 | 典型实现 | 检索与过滤能力 | 工程短板与落地注意 |
| --- | --- | --- | --- |
| **主存储 · 文本文件** | Markdown、JSON、只追加 JSONL | 人工直读审校；目录导航配 `grep` / `rg` 字面与正则直扫 | 缺少并发写锁，须隔离用户手写区与系统托管区；多端编辑冲突需保留备份并生成报告交人工裁决 |
| **主存储 · 关系数据库** | PostgreSQL、MySQL、SQLite | B+ 树索引与 SQL 精确过滤（主体、权限、槽位与双时间轴切片） | 单靠等值与范围查询难以覆盖模糊回忆，需按需叠加派生索引；中小规模生产系统常通过单库扩展合库部署 |
| **主存储 · 文档 / KV 库** | MongoDB、DynamoDB、Redis（JSON / Hash） | 按主体与槽位主键直查，或基于二级索引过滤半结构化嵌套 JSON 字段 | 跨文档强一致事务与复杂双时间轴范围联查弱于关系库；适合异构画像、热缓存与高吞吐低延迟读写场景 |
| **派生 · 全文倒排索引** | SQLite FTS5、PostgreSQL GIN / `tsvector`、Elasticsearch / OpenSearch、Tantivy（及文档库内建搜索） | 词项到记录 ID 的倒排链表与 BM25 词频打分，擅长精确关键词、专有名词与报错码匹配 | 对口语同义改写召回偏弱；中文场景须统一分词口径，无论内建于主库还是独立部署，逻辑上均应视作可从主存重建的派生索引 |
| **派生 · 向量索引** | Qdrant、Milvus、FAISS、pgvector（HNSW / IVF） | 高维嵌入余弦或内积近似最近邻（ANN）召回，弥合口语表述与存储文本的词汇差异 | 不适合充当强事务主存与精确槽位覆盖；查询前须先做主体与作用域预过滤，嵌入模型换代时须支持从主存离线重建 |
| **派生 · 图数据库** | Neo4j、FalkorDB、Kùzu，或在关系库上维护带有效期的实体边表（如 Zep [3]） | Cypher / 1–2 跳实体邻域遍历、跨会话多跳关联推理与同名实体消歧 | 实体抽取与消歧维护代价最高，仅在关系密集型记忆场景按需叠加；即便由图原生引擎直接维护时态边，仍须保留主存原文以支持离线重抽 |

实际演进不必一步到位：个人与轻量研发助手从本地 Markdown / JSONL 配 `rg` 起步即可零延迟运行；进入多端同步与高并发协作后，按强事务约束或半结构化灵活度选用关系数据库或文档 / KV 库承载主存储，再按实际召回缺口依次叠加全文倒排（可先借助 SQLite FTS5、PostgreSQL GIN 或文档库内建搜索合库启用）、向量相似度索引（如 Mem0 [4]）或时态图数据库（如 Zep [3]）。

在具体存取实现上，底层存储链路通常还需守住以下工程约束：

- **主存先落盘与派生异步同步**：所有写操作以主存储提交为唯一成功基准，通过变更日志或事件队列异步更新全文倒排、向量索引与图数据库；遇到同步延迟、分词口径调整或嵌入模型换代时，须支持从主存储全量重建派生索引。
- **并发控制与写入幂等**：同一主体的记忆常同时面临在线会话、后台批量整理与多端同步的并发改写，主存储更新须配合版本号乐观锁与幂等键，防止异步重试或后台任务静默覆盖用户刚修订的记录。
- **多模态原件与检索摘要分离**：图片、语音等原始文件留在对象存储并标注保留期，主记录与索引层仅保存元数据、路径指针与文本摘要，需要核验细节时再按路径回读原件。
- **确定性计算下沉至代码与查询层**：日期推算、证件到期倒计时、数值聚合与硬性禁忌核对等确定性逻辑，应直接交由存储查询条件或代码函数执行，不依赖模型在上下文中现场心算。

### 双时间轴

单靠一个 `updated_at` 字段无法区分「事实在现实中何时生效」与「系统何时得知此事」：若用户在 8 月的对话里才补录 6 月的搬家记录，单时间戳要么扭曲生效时间，要么丢掉审计轨迹。因此，主记录须拆开**事件有效期**与**系统写入时间**两条时间轴 [3]：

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
	<figcaption>示意：事件时间管事实何时有效，写入时间管系统何时得知；拆分双轴后，既可按当下切片查现态，也可按历史回放或补录。</figcaption>
</figure>

落到数据约束上，每条主记录将**所属主体、作用域与槽位冲突键**（`slot`）联合索引，并用替代引用串联同槽位的新旧版本：查当前状态默认过滤 `valid_to IS NULL`，历史回放与事后补录则沿双时间轴精准切片，绝不原地覆写历史记录。

---

## 写入链路

记忆写入面临召回完整度与信噪比的直接权衡：准入过宽会使存储迅速被低价值信息淹没，准入过严又会遗漏跨会话的关键约束。生产系统将写入链路从主对话热路径中剥离，通过写入时机分级、信号净化与冲突消解维持长期信噪比。

### 异步沉淀

比起每轮对话结束都调模型抽记忆，更稳妥的做法是按触发时机分层沉淀，并在送入抽取模型前加一道信号净化漏斗：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 336" role="img" aria-labelledby="mem-t-ingest mem-d-ingest">
			<title id="mem-t-ingest">异步沉淀通道、信号净化漏斗与来源置信阶梯</title>
			<desc id="mem-d-ingest">左侧以人像、验收勾号与时钟图标展示三条沉淀入口：显式指令直写绕过抽取直达最高置信层，任务验收沉淀与空闲批量整理（Dreaming）先进入中央漏斗滤网；滤网向下筛掉系统注入、跨会话转发与工具冗余块，阻断自我回声污染，放行纯粹用户原话与验收证据；右侧以带盾牌、勾号与虚线草稿的三阶置信栈落入持久存储。</desc>
			<defs>
				<marker id="mem-ah-in-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-in-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-in-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-user" x="24" y="26">TRIGGERS · 沉淀入口</text>
			<text class="t-kicker t-obs" x="448" y="26" text-anchor="middle">SIGNAL PURIFIER · 信号净化漏斗</text>
			<text class="t-kicker t-ok" x="646" y="26">TRUST TIERS · 来源置信分层</text>
			<path class="ln-ok" d="M270 84H372"/>
			<path class="ln-ok" d="M524 84H640" marker-end="url(#mem-ah-in-ok)"/>
			<text class="t-xs t-ok t-sb" x="448" y="88" text-anchor="middle">人工直达 · 免模型抽取</text>
			<path class="ln" d="M270 166H362" marker-end="url(#mem-ah-in-m)"/>
			<path class="ln" d="M270 242C314 242 316 198 362 198" marker-end="url(#mem-ah-in-m)"/>
			<path class="ln-ok" d="M534 166H640" marker-end="url(#mem-ah-in-ok)"/>
			<path class="ln" d="M534 198C586 198 588 242 640 242" marker-end="url(#mem-ah-in-m)"/>
			<path class="ln-bd dash" d="M448 228V264" marker-end="url(#mem-ah-in-bd)"/>
			<circle class="r-user" cx="46" cy="84" r="20"/>
			<g transform="translate(38 76)">
				<circle class="ico ico-user" cx="8" cy="5" r="3"/>
				<path class="ico ico-user" d="M2.5 14C3.2 11.2 5.3 9.7 8 9.7C10.7 9.7 12.8 11.2 13.5 14"/>
			</g>
			<text class="t-s t-user t-b" x="78" y="79">显式指令直写</text>
			<text class="t-xs t-m" x="78" y="97">「记住这条规则」当场确认</text>
			<circle class="r-ctx" cx="46" cy="166" r="20"/>
			<path class="ico ico-ctx" d="M38 166L43.5 171.5L54.5 160.5"/>
			<text class="t-s t-ctx t-b" x="78" y="161">任务验收沉淀</text>
			<text class="t-xs t-m" x="78" y="179">验收后提炼决策与故障经验</text>
			<circle class="r-model" cx="46" cy="242" r="20"/>
			<circle class="ico ico-model" cx="46" cy="242" r="8"/>
			<path class="ico ico-model" d="M46 237V242L50 244.5"/>
			<text class="t-s t-model t-b" x="78" y="237">空闲批量整理（Dreaming）</text>
			<text class="t-xs t-m" x="78" y="255">会话静默后按游标周期提炼</text>
			<path class="r-obs" d="M368 128L528 148V216L368 236Z"/>
			<text class="t-s t-b t-obs" x="442" y="172" text-anchor="middle">净化输入流</text>
			<text class="t-xs t-ink" x="442" y="192" text-anchor="middle">只留用户原话与验收证据</text>
			<text class="t-xs t-m" x="442" y="210" text-anchor="middle">推进游标前核对会话版本</text>
			<rect class="tok" x="352" y="270" width="54" height="22" rx="4"/>
			<text class="t-xs t-m" x="379" y="285" text-anchor="middle">系统注入</text>
			<rect class="tok" x="414" y="270" width="66" height="22" rx="4"/>
			<text class="t-xs t-m" x="447" y="285" text-anchor="middle">跨会话转发</text>
			<rect class="tok" x="488" y="270" width="56" height="22" rx="4"/>
			<text class="t-xs t-m" x="516" y="285" text-anchor="middle">工具日志</text>
			<text class="t-xs t-bd t-sb" x="448" y="314" text-anchor="middle">丢弃非原始输入 · 切断自我回声污染</text>
			<rect class="r-ok" x="646" y="58" width="250" height="52" rx="8"/>
			<path class="ico ico-ok" d="M666 74L675 77.5V84C675 89.5 671 93.5 666 95.5C661 93.5 657 89.5 657 84V77.5Z"/>
			<text class="t-xs t-ok t-b" x="686" y="80">T1 · 用户显式确认（最高权）</text>
			<text class="t-xs t-m" x="686" y="98">可覆盖旧偏好 · 受保护防误删</text>
			<rect class="r-ctx-hi" x="646" y="140" width="250" height="52" rx="8"/>
			<path class="ico ico-ctx" d="M660 166L664.5 170.5L673 161.5"/>
			<text class="t-xs t-ctx t-b" x="686" y="162">T2 · 工具与验收实测</text>
			<text class="t-xs t-m" x="686" y="180">带任务溯源与替代链 · 派发复用</text>
			<rect class="card dash" x="646" y="216" width="250" height="52" rx="8"/>
			<circle class="step-ring" cx="666" cy="242" r="6"/>
			<text class="t-xs t-ink t-b" x="686" y="238">T3 · 模型单方推断（低置信）</text>
			<text class="t-xs t-m" x="686" y="256">需多次印证升格 · 禁覆写 T1/T2</text>
		</svg>
	</div>
	<figcaption>示意：用显式直写、任务验收与空闲批量整理替代每轮盲抽，并在抽取前滤除系统注入与转发文本防止自我回声放大。</figcaption>
</figure>

落地异步沉淀时，重点防范以下失真与重复写入问题：

- **自我回声污染**：运行时每轮都会将实时快照、常驻记忆与工具返回拼入上下文；后台抽取器若直接扫描完整日志，昨天注入的旧规则会被重新抽成「新记忆」并不断自我放大，抽取前须先剥离非原始用户输入。
- **低置信静默覆写**：模型单方推断（T3）、带验收证据的实测结论（T2）与用户显式确认（T1）须严格隔离置信阶梯，禁止低置信推测覆盖高置信事实。
- **游标漂移与重复抽取**：空闲批量整理按游标推进前须校验会话版本与消息边界，防止会话重放、分支回滚或任务重试导致同一段历史被重复沉淀。

### 冲突消解

净化后的对话轨迹进入主存储前，须依次经过**准入抽取**与**冲突消解**两道关口——前者筛除闲聊噪音并提炼结构化候选，后者将候选与既有旧记忆比对后裁决增、改、软删或跳过，全程由确定性规则与轻量专用模型协作完成 [4][5]：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 392" role="img" aria-labelledby="mem-t-write mem-d-write">
			<title id="mem-t-write">记忆准入抽取、冲突消解与不可变审计链路</title>
			<desc id="mem-d-write">左侧净化后的对话轨迹先进入由规则初筛与抽取模型组成的准入抽取漏斗，绝大多数低价值回合输出空列表直接丢弃；筛出的带槽位候选条目，与下方主存储按主体作用域、槽位或近邻查出的既有旧记忆汇入中央冲突消解节点（规则拦截加裁决模型），输出新增、合并、软失效或跳过四类结构化动作，所有实际变更经右侧虚线统一追加至底部的不可变审计日志。</desc>
			<defs>
				<marker id="mem-ah-w-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-w-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-w-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-w-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-w-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="26">ASYNC WRITE PIPELINE · 准入抽取与冲突消解</text>
			<path class="ln" d="M132 120H174" marker-end="url(#mem-ah-w-m)"/>
			<path class="ln dash" d="M222 162V216" marker-end="url(#mem-ah-w-m)"/>
			<path class="ln-obs" d="M268 120H386" marker-end="url(#mem-ah-w-obs)"/>
			<path class="ln" d="M448 220V174" marker-end="url(#mem-ah-w-m)"/>
			<path class="ln-ok" d="M493 106C542 106 548 66 594 66" marker-end="url(#mem-ah-w-ok)"/>
			<path class="ln-ctx" d="M504 116C544 116 550 116 594 116" marker-end="url(#mem-ah-w-ctx)"/>
			<path class="ln-bd" d="M504 124C544 124 550 166 594 166" marker-end="url(#mem-ah-w-bd)"/>
			<path class="ln dash" d="M493 134C542 134 548 216 594 216" marker-end="url(#mem-ah-w-m)"/>
			<path class="ln dash" d="M844 66H870Q878 66 878 74V346Q878 354 870 354H762" marker-end="url(#mem-ah-w-m)"/>
			<path class="ln dash" d="M844 116H878"/>
			<path class="ln dash" d="M844 166H878"/>
			<rect class="r-ctx" x="24" y="94" width="24" height="52" rx="4"/>
			<rect class="r-ctx" x="52" y="94" width="24" height="52" rx="4"/>
			<rect class="r-ctx-hi" x="80" y="94" width="24" height="52" rx="4"/>
			<rect class="r-ctx" x="108" y="94" width="24" height="52" rx="4"/>
			<text class="t-xs t-sb" x="78" y="166" text-anchor="middle">净化轨迹</text>
			<text class="t-xs t-obs t-sb" x="222" y="64" text-anchor="middle">规则初筛 + 抽取 LLM</text>
			<path class="r-obs" d="M178 78L266 98V142L178 162Z"/>
			<text class="t-xs t-b t-ink" x="220" y="116" text-anchor="middle">① 准入抽取</text>
			<text class="t-xs t-m" x="220" y="132" text-anchor="middle">提炼候选</text>
			<circle class="f-mut" cx="214" cy="230" r="3"/>
			<circle class="f-mut" cx="222" cy="238" r="3"/>
			<circle class="f-mut" cx="230" cy="230" r="3"/>
			<text class="t-xs t-m" x="222" y="260" text-anchor="middle">多数回合输出 []</text>
			<text class="t-xs t-m" x="222" y="276" text-anchor="middle">低价值直接丢弃</text>
			<text class="t-xs t-obs t-sb" x="326" y="108" text-anchor="middle">带 slot 候选</text>
			<text class="t-xs t-model t-sb" x="448" y="58" text-anchor="middle">规则拦截 + 裁决 LLM</text>
			<path class="r-model" d="M448 70L508 120L448 170L388 120Z"/>
			<text class="t-xs t-b t-model" x="448" y="116" text-anchor="middle">② 冲突消解</text>
			<text class="t-xs t-m" x="448" y="132" text-anchor="middle">新旧比对裁决</text>
			<path class="r-ctx" d="M426 228V252C426 256 436 259 448 259C460 259 470 256 470 252V228Z"/>
			<ellipse class="r-ctx-hi" cx="448" cy="228" rx="22" ry="6"/>
			<text class="t-xs t-sb" x="448" y="278" text-anchor="middle">召回同主体旧记忆</text>
			<text class="t-xs t-mono t-m" x="448" y="294" text-anchor="middle">scope + slot / Top-K</text>
			<rect class="r-ok" x="598" y="48" width="246" height="36" rx="6"/>
			<text class="t-xs t-mono t-ok t-b" x="612" y="70">ADD</text>
			<text class="t-xs t-m" x="832" y="70" text-anchor="end">新增，valid_from = now</text>
			<rect class="r-ctx-hi" x="598" y="98" width="246" height="36" rx="6"/>
			<text class="t-xs t-mono t-ctx t-b" x="612" y="120">UPDATE</text>
			<text class="t-xs t-m" x="832" y="120" text-anchor="end">合并增强，留变更链</text>
			<rect class="r-bd" x="598" y="148" width="246" height="36" rx="6"/>
			<text class="t-xs t-mono t-bd t-b" x="612" y="170">DELETE</text>
			<text class="t-xs t-m" x="832" y="170" text-anchor="end">矛盾旧条置 valid_to = now</text>
			<rect class="card-soft dash" x="598" y="198" width="246" height="36" rx="6"/>
			<text class="t-xs t-mono t-m t-sb" x="612" y="220">NOOP</text>
			<text class="t-xs t-m" x="832" y="220" text-anchor="end">重复或无新信息（最高频）</text>
			<rect class="r-obs" x="312" y="336" width="444" height="36" rx="6"/>
			<g transform="translate(324 346)">
				<rect class="ico ico-obs" x="2" y="6" width="10" height="7.5" rx="1.5"/>
				<path class="ico ico-obs" d="M4.2 6V4.2A2.8 2.8 0 0 1 9.8 4.2V6"/>
			</g>
			<text class="t-xs t-sb t-ink" x="344" y="358">不可变审计日志：记录主体、来源出处与变更前后证据快照</text>
		</svg>
	</div>
	<figcaption>示意：准入抽取与冲突消解均采用「确定性规则前置 + 轻量专用 LLM 语义判断」的分工；冲突旧记忆通过关闭 valid_to 软失效，物理删除仅由用户请求或合规流程触发。</figcaption>
</figure>

这两步各自承担的职责与判断主体分工如下：

- **准入抽取（规则初筛 + 抽取 LLM）**：解决「这段对话里有没有值得跨会话记住的信息」。先由确定性代码拦掉纯寒暄、超短应答与无实质信息的回合，再由轻量或专用抽取模型按固定结构审视净化轨迹——绝大多数日常回合直接输出 `[]` 跳过，仅将高价值信息提炼为带槽位键（`slot`）、类型与原文出处的结构化候选。
- **冲突消解（代码硬约束 + 裁决 LLM）**：解决「新候选与既有旧记忆是什么关系」。先由检索代码按主体作用域、槽位键或向量近邻从主存储召回 Top-K 旧记忆；命中硬规则的情形（如完全重复的幂等写入、或低置信推断试图覆盖用户显式确认）由代码直接跳过或拦截；涉及语义关系判断时（新事实是全新信息、细节补充、同义重复还是与旧事实互斥，如「搬去北京」推翻「常驻上海」），再交由裁决模型对照新旧条目输出 `ADD / UPDATE / DELETE / NOOP` 动作，最后由代码事务落盘并追加审计日志。

处理新旧矛盾时，还需按事实稳定性选择消解时机 [4]：

- **写入时消解**：入库时直接比对同槽位旧记录执行增、改、软删或跳过，查询侧立刻拿到干净现态，适合常驻地、默认语言、常用邮箱等槽位明确的稳定条目。
- **读取时消解**：写入侧以追加为主，把原话、时间与前提条件完整留存，召回后再结合当前任务判定本次适用哪条，适合情境强相关或临时例外（如「这次出差期间改收每日晚报」）。

后台同时配合**定期归并整理**：先按来源事件合并重复提及，避免把围绕同一次故障的多次讨论放大成长期偏好；再把陈旧情景聚合成摘要归档并保留原记录指针 [2]。

---

## 召回装配

读链路的编排质量直接决定记忆系统的实际可用性。同一份长期记忆流向主会话、专题子空间、下游子 Agent 交接或对外起草时，准入边界与上下文预算截然不同，须由确定性代码统一装配，避免把全量记忆交给模型自行筛选。

### 确定性装配

读链路若完全交给模型自主调用检索工具（Pull），模型在未想到查询词时会漏掉隐式硬约束；若将全量记忆直接塞进提示词（Push），又会迅速稀释注意力并推高成本。因此，生产系统将多源记忆汇入统一的**确定性装配器**，由宿主代码集中完成权限门控、分池控预算、跨通道去重与分级输出 [1][5]：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 356" role="img" aria-labelledby="mem-t-assemble mem-d-assemble">
			<title id="mem-t-assemble">按消费场景的确定性记忆装配与独立预算编排</title>
			<desc id="mem-d-assemble">左侧以圆柱账本、插件扩展、日志磁带与空间文档四种物象表达多源记忆供给，汇入中央统一装配器；装配器内部用盾牌表示作用域与信息分类硬门控，用横向三色等高分段预算条表示空间、通用与扩展池互不挤占且整条装入，用汇流去重标记确保单轮跨通道不重复注入；右侧按信任边界由内向外收紧展示三类消费场景出口：主会话（内部包含常驻块与按需召回两条互补路径）、下游 Agent 任务交接以及对外起草与第三方。</desc>
			<defs>
				<marker id="mem-ah-as-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-as-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-as-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-as-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="26">SOURCES · 多源供给</text>
			<text class="t-kicker t-ctx" x="266" y="26">DETERMINISTIC ASSEMBLER · 确定性装配器</text>
			<text class="t-kicker t-ok" x="650" y="26">SCENES · 消费场景（边界渐紧）</text>
			<path class="ln" d="M196 86C228 86 228 118 260 118" marker-end="url(#mem-ah-as-m)"/>
			<path class="ln" d="M196 152C228 152 228 158 260 158" marker-end="url(#mem-ah-as-m)"/>
			<path class="ln" d="M196 218C228 218 228 198 260 198" marker-end="url(#mem-ah-as-m)"/>
			<path class="ln" d="M196 284C228 284 228 238 260 238" marker-end="url(#mem-ah-as-m)"/>
			<path class="ln-ok" d="M582 110H644" marker-end="url(#mem-ah-as-ok)"/>
			<path class="ln-exec" d="M582 208H644" marker-end="url(#mem-ah-as-exec)"/>
			<path class="ln-bd" d="M582 286H644" marker-end="url(#mem-ah-as-bd)"/>
			<path class="r-ctx" d="M26 72V98C26 101.5 34 104 44 104C54 104 62 101.5 62 98V72Z"/>
			<ellipse class="r-ctx-hi" cx="44" cy="72" rx="18" ry="5"/>
			<text class="t-xs t-b t-ink" x="74" y="82">主账本 / 笔记</text>
			<text class="t-xs t-m" x="74" y="99">按主体空间归属</text>
			<circle class="r-model" cx="44" cy="152" r="16"/>
			<circle class="f-model" cx="44" cy="152" r="5"/>
			<text class="t-xs t-b t-ink" x="74" y="148">外部记忆扩展</text>
			<text class="t-xs t-m" x="74" y="165">结构化 + 缓存</text>
			<rect class="r-ok" x="26" y="202" width="11" height="30" rx="2"/>
			<rect class="r-ok" x="40" y="202" width="11" height="30" rx="2"/>
			<rect class="tok-ok" x="54" y="202" width="11" height="30" rx="2"/>
			<text class="t-xs t-b t-ink" x="74" y="214">项目任务经验</text>
			<text class="t-xs t-m" x="74" y="231">决策 · 教训</text>
			<path class="card" d="M28 264H52L60 272V304H28Z"/>
			<path class="ln-soft" d="M52 264V272H60"/>
			<line class="ln-soft" x1="35" y1="282" x2="53" y2="282"/>
			<line class="ln-soft" x1="35" y1="292" x2="50" y2="292"/>
			<text class="t-xs t-b t-ink" x="74" y="280">独立空间状态</text>
			<text class="t-xs t-m" x="74" y="297">手写与受管分离</text>
			<rect class="zone" x="266" y="54" width="316" height="264" rx="12"/>
			<path class="r-ok" d="M294 74L308 79.5V89C308 97 302 102.5 294 105.5C286 102.5 280 97 280 89V79.5Z"/>
			<path class="ico ico-ok" d="M289.5 90L292.5 93L299 86.5"/>
			<text class="t-xs t-ok t-b" x="320" y="86">作用域与信息分类硬门控</text>
			<text class="t-xs t-m" x="320" y="103">来源空间 × 敏感分类 × 目标场景</text>
			<line class="ln-soft dash" x1="284" y1="124" x2="564" y2="124"/>
			<text class="t-xs t-ctx t-b" x="284" y="146">分来源独立预算池（整条装入、互不挤占）</text>
			<rect class="r-ctx-hi" x="284" y="158" width="96" height="24" rx="4"/>
			<text class="t-xs t-ctx t-sb" x="332" y="174" text-anchor="middle">任务 / 空间池</text>
			<rect class="tok-ok" x="386" y="158" width="84" height="24" rx="4"/>
			<text class="t-xs t-ok t-sb" x="428" y="174" text-anchor="middle">通用池</text>
			<rect class="tok-model" x="476" y="158" width="88" height="24" rx="4"/>
			<text class="t-xs t-model t-sb" x="520" y="174" text-anchor="middle">扩展池</text>
			<text class="t-xs t-m" x="284" y="202">按最新与重要度填充，超限跳过不拦腰截断</text>
			<line class="ln-soft dash" x1="284" y1="220" x2="564" y2="220"/>
			<circle class="r-model" cx="298" cy="266" r="14"/>
			<text class="t-xs t-model t-b" x="298" y="270" text-anchor="middle">1×</text>
			<text class="t-xs t-model t-b" x="322" y="260">单轮跨通道去重</text>
			<text class="t-xs t-m" x="322" y="278">常驻、实体触发与主动召回不重复注入</text>
			<rect class="r-ok" x="650" y="54" width="246" height="110" rx="8"/>
			<rect class="ico ico-ok" x="664" y="68" width="15" height="11" rx="2"/>
			<line class="ico ico-ok" x1="668" y1="73" x2="675" y2="73"/>
			<text class="t-xs t-ok t-b" x="687" y="77">主会话</text>
			<text class="t-xs t-m" x="733" y="77">双通道互补</text>
			<rect class="card" x="662" y="88" width="222" height="28" rx="5"/>
			<text class="t-xs t-ok t-sb" x="773" y="106" text-anchor="middle">常驻块 · 高频偏好与硬约束</text>
			<rect class="r-ctx" x="662" y="124" width="222" height="28" rx="5"/>
			<text class="t-xs t-ctx t-sb" x="773" y="142" text-anchor="middle">按需召回 · 长尾经历与实体触发</text>
			<rect class="r-exec" x="650" y="176" width="246" height="64" rx="8"/>
			<circle class="ico ico-exec" cx="667" cy="204" r="2.5"/>
			<circle class="ico ico-exec" cx="678" cy="200" r="2.5"/>
			<circle class="ico ico-exec" cx="678" cy="210" r="2.5"/>
			<line class="ico ico-exec" x1="669.5" y1="203" x2="675.5" y2="201"/>
			<line class="ico ico-exec" x1="669.5" y1="205" x2="675.5" y2="209"/>
			<text class="t-xs t-exec t-b" x="690" y="202">下游 Agent 任务交接</text>
			<text class="t-xs t-m" x="690" y="222">仅传任务相关最小背景</text>
			<rect class="r-bd-soft" x="650" y="254" width="246" height="64" rx="8"/>
			<rect class="ico ico-bd" x="664" y="280" width="16" height="11" rx="1.5"/>
			<path class="ico ico-bd" d="M665 281L672 286.5L679 281"/>
			<text class="t-xs t-bd t-b" x="690" y="280">对外起草与第三方</text>
			<text class="t-xs t-m" x="690" y="300">仅带通用背景 · 剥离敏感项</text>
		</svg>
	</div>
	<figcaption>示意：多源记忆经统一确定性装配器过门控、分池控预算并去重，按信任边界由内向外输出差异化结果。</figcaption>
</figure>

围绕这一装配架构，工程落地中真正决定读链路稳定性的关键机制如下：

- **常驻推送与按需召回互补**：高频偏好、个人禁忌与临近到期提醒等硬约束走常驻块（仅在内容变化时重发），避免模型在未命中触发词时遗忘；长尾经历与历史决策走按需召回与实体触发，并在单轮末尾按记录 ID 跨通道去重。
- **分来源独立配额与整条装入**：若所有来源共享单一 Token 预算，高频产出的日志或外部扩展会挤掉核心偏好。装配器须按来源切分独立预算池，按新近度与重要度整条装入、超限即跳过，绝不按字节拦腰截断（防止断句反转原意，如把「禁止周五发布」截断失真）。
- **信任边界逐级收紧与扩展统一裁决**：面向下游子 Agent 交接时仅透传与当前任务相关的最小背景（敏感项须经显式授权），面向对外起草或第三方交互时剥离全部敏感分类；接入外部记忆扩展时同样只收结构化条目，由主装配器统一过门控与计预算，禁止扩展各自拼接自由文本绕过隔离。
- **上下文压缩后重新挂载**：长程会话触发历史摘要压缩后，有损摘要很容易丢掉早期的关键约束，恢复阶段应重新调用确定性装配器，将当前空间的核心记忆重新挂回窗口。

### 前缀缓存落位

记忆放进窗口的位置直接决定前缀缓存（KV Cache）命中率。把每轮变化的动态召回插在系统提示与历史消息之间，会击穿其后整段历史的缓存；按变化频率拆开前后两区落位，则可大幅压低重算成本：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 264" role="img" aria-labelledby="mem-t-cache mem-d-cache">
			<title id="mem-t-cache">记忆注入位置对前缀缓存命中的影响对照</title>
			<desc id="mem-d-cache">上下两条严格水平对齐的上下文窗口磁带对照两种记忆注入策略：上轨将每轮变化的动态召回插在系统提示之后、历史消息之前，导致从插入点起其后全部前缀缓存失效重算；下轨将低频变更的核心常驻画像固定在静态前缀尾部且仅变更时更新，将每轮变化的动态召回片段追加在最新用户消息附近，使系统提示、工具定义、常驻画像与历史消息大面积命中缓存。</desc>
			<text class="t-kicker t-bd" x="24" y="28">ANTI-PATTERN · 反模式：动态召回插在静态前缀与历史之间</text>
			<rect class="r-ctx" x="24" y="42" width="164" height="44" rx="5"/>
			<text class="t-xs t-b t-ink" x="106" y="62" text-anchor="middle">系统提示 · 工具</text>
			<text class="t-xs t-ok" x="106" y="78" text-anchor="middle">命中缓存 ✓</text>
			<rect class="r-bd" x="194" y="42" width="144" height="44" rx="5"/>
			<text class="t-xs t-b t-bd" x="266" y="62" text-anchor="middle">本轮动态召回</text>
			<text class="t-xs t-bd" x="266" y="78" text-anchor="middle">每轮变化 → 击穿</text>
			<rect class="r-bd-soft dash" x="344" y="42" width="382" height="44" rx="5"/>
			<text class="t-xs t-sb t-bd" x="535" y="62" text-anchor="middle">既有对话历史（整段缓存失效 · 全量重算 Prefill ✕）</text>
			<text class="t-xs t-m" x="535" y="78" text-anchor="middle">即使历史一字未变也无法复用 KV Cache</text>
			<rect class="r-user" x="732" y="42" width="164" height="44" rx="5"/>
			<text class="t-xs t-b t-ink" x="814" y="62" text-anchor="middle">最新用户消息</text>
			<text class="t-xs t-m" x="814" y="78" text-anchor="middle">新计算</text>
			<line class="ln-soft dash" x1="191" y1="36" x2="191" y2="212"/>
			<line class="ln-soft dash" x1="24" y1="118" x2="896" y2="118"/>
			<text class="t-kicker t-ok" x="24" y="146">RECOMMENDED · 推荐：常驻放静态前缀尾，动态召回贴近最新消息</text>
			<rect class="r-ctx" x="24" y="160" width="164" height="44" rx="5"/>
			<text class="t-xs t-b t-ink" x="106" y="180" text-anchor="middle">系统提示 · 工具</text>
			<text class="t-xs t-ok" x="106" y="196" text-anchor="middle">命中缓存 ✓</text>
			<rect class="r-ok" x="194" y="160" width="144" height="44" rx="5"/>
			<text class="t-xs t-b t-ok" x="266" y="180" text-anchor="middle">核心常驻画像</text>
			<text class="t-xs t-ok" x="266" y="196" text-anchor="middle">变更才重发 · 命中 ✓</text>
			<rect class="r-ok" x="344" y="160" width="254" height="44" rx="5"/>
			<text class="t-xs t-b t-ok" x="471" y="180" text-anchor="middle">既有对话历史（大面积命中 ✓）</text>
			<text class="t-xs t-m" x="471" y="196" text-anchor="middle">前段稳定，仅需计算尾部增量</text>
			<rect class="r-obs" x="604" y="160" width="136" height="44" rx="5"/>
			<text class="t-xs t-b t-obs" x="672" y="180" text-anchor="middle">本轮动态召回</text>
			<text class="t-xs t-m" x="672" y="196" text-anchor="middle">紧贴当轮输入</text>
			<rect class="r-user" x="746" y="160" width="150" height="44" rx="5"/>
			<text class="t-xs t-b t-ink" x="821" y="180" text-anchor="middle">最新用户消息</text>
			<text class="t-xs t-m" x="821" y="196" text-anchor="middle">仅算尾部增量</text>
			<line class="ln-ok" x1="24" y1="224" x2="598" y2="224"/>
			<text class="t-xs t-ok t-sb" x="311" y="242" text-anchor="middle">稳定缓存命中区（低延迟 · 低单价）</text>
			<line class="ln-obs" x1="604" y1="224" x2="896" y2="224"/>
			<text class="t-xs t-obs t-sb" x="750" y="242" text-anchor="middle">尾部增量计算区</text>
		</svg>
	</div>
	<figcaption>示意：按变化频率拆分常驻画像与动态召回的注入位置，既保持长对话前缀缓存命中，又让当轮召回紧邻最新问题获得高注意力。</figcaption>
</figure>

### 召回排序

与领域知识库侧重静态主题相关度不同，记忆召回面对的是带主体权限且随时间演进的动态状态——排序不能只看语义相似度，而须依次完成**前置硬过滤**、**多路融合与多因子打分**、以及**截断与适用性校验**：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 338" role="img" aria-labelledby="mem-t-rank mem-d-rank">
			<title id="mem-t-rank">记忆召回排序的分层时间衰减曲线与多因子联合打分漏斗</title>
			<desc id="mem-d-rank">左右分栏呈现记忆召回排序的核心机理：左侧坐标系对照三类记忆随时间间隔增长的指数衰减曲线，硬约束保持水平不衰减，长期偏好平缓衰减，情景经历快速衰减；右侧展示同一查询下候选条目的筛选与联合打分过程，上段三条合法候选按相关性、时效与重要性三色堆叠条对照最低阈值线决定入选或淘汰，下段区隔高度重合片段经 MMR 去重折叠、以及已失效记录在打分前即被前置硬过滤直接剔除。</desc>
			<defs>
				<marker id="mem-ah-rk-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="20" y="26">DECAY CURVES · 分层时间衰减曲线</text>
			<text class="t-kicker t-model" x="428" y="26">SCORING &amp; CUTOFF · 过滤、打分与截断</text>
			<line class="ln-soft dash" x1="408" y1="42" x2="408" y2="314"/>
			<line class="ln-soft dash" x1="62" y1="78" x2="362" y2="78"/>
			<line class="ln-soft dash" x1="62" y1="170" x2="362" y2="170"/>
			<line class="ln" x1="62" y1="262" x2="372" y2="262" marker-end="url(#mem-ah-rk-m)"/>
			<line class="ln" x1="62" y1="262" x2="62" y2="54" marker-end="url(#mem-ah-rk-m)"/>
			<text class="t-xs t-mono t-m" x="52" y="82" text-anchor="end">1.0</text>
			<text class="t-xs t-mono t-m" x="52" y="174" text-anchor="end">0.5</text>
			<text class="t-xs t-mono t-m" x="52" y="266" text-anchor="end">0</text>
			<text class="t-xs t-mono t-m" x="62" y="280" text-anchor="middle">0</text>
			<text class="t-xs t-mono t-m" x="142" y="280" text-anchor="middle">7d</text>
			<text class="t-xs t-mono t-m" x="236" y="280" text-anchor="middle">30d</text>
			<text class="t-xs t-mono t-m" x="342" y="280" text-anchor="middle">90d+</text>
			<text class="t-xs t-mono t-ink" x="380" y="266">Δt</text>
			<line class="ln-ok" x1="62" y1="78" x2="356" y2="78"/>
			<path class="ln-ctx" d="M62 78C144 84 236 112 356 148"/>
			<path class="ln-exec" d="M62 78C98 164 152 232 356 254"/>
			<text class="t-xs t-ok t-sb" x="354" y="68" text-anchor="end">硬约束 · λ = 0（有效期内不衰减）</text>
			<text class="t-xs t-ctx t-sb" x="354" y="110" text-anchor="end">长期偏好（慢衰减）</text>
			<text class="t-xs t-exec t-sb" x="214" y="210">情景经历（快衰减）</text>
			<text class="t-xs t-m" x="212" y="308" text-anchor="middle">Δt 可结合「距上次命中时间」保持高频记忆活性</text>
			<rect class="tok-model" x="576" y="42" width="12" height="12" rx="2"/>
			<text class="t-xs t-m" x="593" y="52">相关性 rel</text>
			<rect class="r-ctx-hi" x="664" y="42" width="12" height="12" rx="2"/>
			<text class="t-xs t-m" x="681" y="52">时效 decay</text>
			<rect class="tok-ok" x="756" y="42" width="12" height="12" rx="2"/>
			<text class="t-xs t-m" x="773" y="52">重要 / 置信</text>
			<line class="ln-bd dash" x1="708" y1="68" x2="708" y2="202"/>
			<text class="t-xs t-bd t-sb" x="708" y="216" text-anchor="middle">最低入选阈值</text>
			<text class="t-xs t-sb t-ink" x="564" y="88" text-anchor="end">发布硬约束 · T1</text>
			<text class="t-xs t-m" x="564" y="102" text-anchor="end">有效期内</text>
			<rect class="tok-model" x="576" y="79" width="90" height="22" rx="3"/>
			<rect class="r-ctx-hi" x="668" y="79" width="68" height="22" rx="3"/>
			<rect class="tok-ok" x="738" y="79" width="60" height="22" rx="3"/>
			<text class="t-xs t-ok t-b" x="814" y="94">入选 ✓</text>
			<text class="t-xs t-sb t-ink" x="564" y="132" text-anchor="end">本周排障经历 · T2</text>
			<text class="t-xs t-m" x="564" y="146" text-anchor="end">2 天前</text>
			<rect class="tok-model" x="576" y="123" width="80" height="22" rx="3"/>
			<rect class="r-ctx-hi" x="658" y="123" width="58" height="22" rx="3"/>
			<rect class="tok-ok" x="718" y="123" width="46" height="22" rx="3"/>
			<text class="t-xs t-ok t-b" x="814" y="138">入选 ✓</text>
			<text class="t-xs t-sb t-m" x="564" y="176" text-anchor="end">远期弱相关碎片</text>
			<text class="t-xs t-m" x="564" y="190" text-anchor="end">60 天前</text>
			<rect class="tok-model" x="576" y="167" width="44" height="22" rx="3"/>
			<rect class="r-ctx-hi" x="622" y="167" width="24" height="22" rx="3"/>
			<rect class="tok-ok" x="648" y="167" width="28" height="22" rx="3"/>
			<text class="t-xs t-m t-sb" x="814" y="182">低于阈值</text>
			<line class="ln-soft dash" x1="428" y1="228" x2="896" y2="228"/>
			<text class="t-xs t-sb t-m" x="564" y="256" text-anchor="end">同事件重复片段</text>
			<rect class="card-soft dash" x="576" y="240" width="222" height="24" rx="4"/>
			<text class="t-xs t-m" x="687" y="256" text-anchor="middle">与第 2 条高度重合 · MMR 折叠</text>
			<text class="t-xs t-m t-sb" x="814" y="256">去重跳过</text>
			<text class="t-xs t-sb t-bd" x="564" y="294" text-anchor="end">去年临时限流</text>
			<rect class="r-bd-soft dash" x="576" y="278" width="222" height="24" rx="4"/>
			<text class="t-xs t-bd" x="687" y="294" text-anchor="middle">valid_to 已关闭 · 打分前剔除</text>
			<text class="t-xs t-bd t-b" x="814" y="294">硬过滤 ✕</text>
		</svg>
	</div>
	<figcaption>示意：左侧按记忆类型设定不同衰减率，右侧在打分前先经硬过滤剔除失效条目，再结合三因子综合得分、最低阈值与去重折叠确定最终入窗集合。</figcaption>
</figure>

1. **前置硬过滤（先于打分）**：在相似度检索与排序之前，先按主体、作用域、敏感分类、时间切面（默认 `valid_to IS NULL`，历史查询按 `[valid_from, valid_to)` 切片）以及已结构化的环境标签（如操作系统、硬件、所属仓库）滤除越权、失效或环境不符的记录。绝不能用「给失效条目扣分」替代硬过滤，否则在候选池稀疏时，过期或越权条目仍会被 Top-K 捞出。
2. **多路融合与多因子打分**：通过硬过滤的候选先经倒排 BM25、向量相似度与图邻域等多路召回融合（采用倒数排名融合 RRF 或分值区间归一化，防止无界 BM25 分直接淹没 `[0, 1]` 余弦相似度），叠加当前项目/空间的亲和加权后，按相关性、时间衰减与重要性联合打分 [2]：

   $$\text{score}(q, m) = w_r \cdot \text{rel}(q, m) + w_t \cdot e^{-\lambda \cdot \Delta t(m)} + w_i \cdot \text{imp}(m)$$

   - **相关性** $\text{rel}(q, m)$：来自归一化后的多路融合得分；须设相关性底线，防止纯靠「刚发生」或「高重要」把与当前话题无关的记忆顶入上下文。
   - **分层时间衰减** $e^{-\lambda \cdot \Delta t(m)}$：衰减率 $\lambda$ 按记忆类型分层——近期情景经历衰减快（天级半衰期），稳定偏好衰减慢（月级），有效期内明确生效的硬约束取 $\lambda = 0$；$\Delta t$ 在工程上常结合「距上次被命中引用时间」计算，使高频复用的旧记忆保持活性。
   - **重要性与置信锚定** $\text{imp}(m)$：不应只依赖抽取模型的一次性主观打分，而应结合来源置信阶梯（用户显式确认 T1 > 实测验收结论 T2 > 模型单方推断 T3）与历史实际引用反馈共同锚定。

3. **截断、去重与情境前提校验**：
   - **最低阈值截断**：Top-K 是预算上限而非必须凑满的目标；当最高分仍低于相关性阈值时直接返回空集，宁缺毋滥。
   - **冗余折叠（MMR / 同槽合并）**：围绕同一故障或讨论沉淀的片段得分常扎堆排在前列，需按槽位或最大边际相关性（MMR）压制近重复项，把有限预算留给互补记忆。
   - **开放情境前提核验**：对无法结构化入库的条件规则（如「仅出差期间改收每日晚报」），须在候选收窄至 Top-K 后处理——可追加轻量判别模型二筛，或在写入时保留完整「前提 + 结论」交由主模型结合当轮上下文自判。

---

## 隐私控制

长期记忆直接绑定个人隐私与团队机密，不能仅在界面挂一个总开关，而须在入库、隔离、读取与删除全生命周期落实基础设施级控制：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 340" role="img" aria-labelledby="mem-t-privacy mem-d-privacy">
			<title id="mem-t-privacy">记忆系统的隐私全生命周期防线与全链级联遗忘机制</title>
			<desc id="mem-d-privacy">上下双轨架构图展示记忆隐私控制的两个核心闭环：上轨从左至右展示入库脱敏与敏感分级（高敏密钥与证件直接脱敏拦截，其余分为通用与受限级别）、主体与空间强隔离（中间设红虚线与禁串读标记阻断跨区访问）以及最小权限出口（本人会话按分级放行，对外起草剥离高敏）；下轨展示用户发起彻底遗忘或保留期到期后，物理擦除指令同步清除主存储、全文倒排、向量索引、图数据库与缓存原件五处副本并留存擦除回执，杜绝删后幽灵复现。</desc>
			<defs>
				<marker id="mem-ah-pr-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-pr-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-pr-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ok" x="20" y="26">LIFECYCLE GUARD · 入库脱敏、空间隔离与最小权限出口</text>
			<path class="ln" d="M256 111H304" marker-end="url(#mem-ah-pr-m)"/>
			<path class="ln-ok" d="M602 82H650" marker-end="url(#mem-ah-pr-ok)"/>
			<path class="ln-bd" d="M602 148H650" marker-end="url(#mem-ah-pr-bd)"/>
			<rect class="zone" x="20" y="46" width="236" height="130" rx="10"/>
			<text class="t-xs t-b t-ink" x="34" y="68">入库脱敏与敏感分级</text>
			<rect class="r-bd-soft" x="34" y="80" width="208" height="26" rx="5"/>
			<text class="t-xs t-bd t-sb" x="138" y="97" text-anchor="middle">密钥 / 证件 → **** 脱敏拦截</text>
			<rect class="r-user" x="34" y="112" width="208" height="24" rx="5"/>
			<text class="t-xs t-user t-sb" x="138" y="128" text-anchor="middle">L2 受限 · 仅授权空间可读</text>
			<rect class="r-ok" x="34" y="142" width="208" height="24" rx="5"/>
			<text class="t-xs t-ok t-sb" x="138" y="158" text-anchor="middle">L1 通用 · 常规偏好与事实</text>
			<rect class="zone" x="310" y="46" width="292" height="130" rx="10"/>
			<text class="t-xs t-b t-ctx" x="456" y="68" text-anchor="middle">主体与空间强隔离（租户 / 空间硬过滤）</text>
			<rect class="r-ctx" x="324" y="82" width="120" height="80" rx="6"/>
			<g transform="translate(377 92)">
				<rect class="ico ico-ctx" x="2" y="6" width="10" height="7.5" rx="1.5"/>
				<path class="ico ico-ctx" d="M4.2 6V4.2A2.8 2.8 0 0 1 9.8 4.2V6"/>
			</g>
			<text class="t-xs t-ctx t-b" x="384" y="128" text-anchor="middle">主体 A · 工作区</text>
			<text class="t-xs t-m" x="384" y="146" text-anchor="middle">L1 通用存储</text>
			<line class="ln-bd dash" x1="456" y1="84" x2="456" y2="160"/>
			<circle class="r-bd" cx="456" cy="122" r="9"/>
			<text class="t-xs t-bd t-b" x="456" y="126" text-anchor="middle">✕</text>
			<rect class="r-user" x="468" y="82" width="120" height="80" rx="6"/>
			<g transform="translate(521 92)">
				<rect class="ico ico-user" x="2" y="6" width="10" height="7.5" rx="1.5"/>
				<path class="ico ico-user" d="M4.2 6V4.2A2.8 2.8 0 0 1 9.8 4.2V6"/>
			</g>
			<text class="t-xs t-user t-b" x="528" y="128" text-anchor="middle">隐私空间</text>
			<text class="t-xs t-m" x="528" y="146" text-anchor="middle">L2 独立隔离键</text>
			<rect class="r-ok" x="656" y="54" width="244" height="56" rx="8"/>
			<text class="t-xs t-ok t-b" x="672" y="76">本人主会话 / 授权任务</text>
			<text class="t-xs t-m" x="672" y="96">校验主体与分级后放行 ✓</text>
			<rect class="r-bd-soft" x="656" y="120" width="244" height="56" rx="8"/>
			<text class="t-xs t-bd t-b" x="672" y="142">对外起草 / 第三方工具</text>
			<text class="t-xs t-m" x="672" y="162">强制剥离 L2 及全部高敏项 ✕</text>
			<line class="ln-soft dash" x1="20" y1="198" x2="900" y2="198"/>
			<text class="t-kicker t-bd" x="20" y="224">CASCADE FORGET · 物理彻底遗忘（全链级联擦除 · 防幽灵复现）</text>
			<path class="ln-bd" d="M204 282H252" marker-end="url(#mem-ah-pr-bd)"/>
			<rect class="r-bd" x="20" y="246" width="184" height="72" rx="8"/>
			<text class="t-xs t-bd t-b" x="112" y="276" text-anchor="middle">用户遗忘 / TTL 到期</text>
			<text class="t-xs t-m" x="112" y="296" text-anchor="middle">发起物理擦除 + 留回执</text>
			<rect class="card-soft dash" x="258" y="246" width="118" height="72" rx="8"/>
			<circle class="r-bd" cx="360" cy="260" r="8"/>
			<text class="t-xs t-bd t-b" x="360" y="264" text-anchor="middle">✕</text>
			<text class="t-xs t-b t-ink" x="312" y="280" text-anchor="middle">主存储记录</text>
			<text class="t-xs t-m" x="312" y="300" text-anchor="middle">行记录 / 文本</text>
			<rect class="card-soft dash" x="389" y="246" width="118" height="72" rx="8"/>
			<circle class="r-bd" cx="491" cy="260" r="8"/>
			<text class="t-xs t-bd t-b" x="491" y="264" text-anchor="middle">✕</text>
			<text class="t-xs t-b t-ink" x="443" y="280" text-anchor="middle">全文倒排</text>
			<text class="t-xs t-m" x="443" y="300" text-anchor="middle">FTS / 词项表</text>
			<rect class="card-soft dash" x="520" y="246" width="118" height="72" rx="8"/>
			<circle class="r-bd" cx="622" cy="260" r="8"/>
			<text class="t-xs t-bd t-b" x="622" y="264" text-anchor="middle">✕</text>
			<text class="t-xs t-b t-ink" x="574" y="280" text-anchor="middle">向量索引</text>
			<text class="t-xs t-m" x="574" y="300" text-anchor="middle">嵌入向量删除</text>
			<rect class="card-soft dash" x="651" y="246" width="118" height="72" rx="8"/>
			<circle class="r-bd" cx="753" cy="260" r="8"/>
			<text class="t-xs t-bd t-b" x="753" y="264" text-anchor="middle">✕</text>
			<text class="t-xs t-b t-ink" x="705" y="280" text-anchor="middle">图数据库</text>
			<text class="t-xs t-m" x="705" y="300" text-anchor="middle">节点与时态边</text>
			<rect class="card-soft dash" x="782" y="246" width="118" height="72" rx="8"/>
			<circle class="r-bd" cx="884" cy="260" r="8"/>
			<text class="t-xs t-bd t-b" x="884" y="264" text-anchor="middle">✕</text>
			<text class="t-xs t-b t-ink" x="836" y="280" text-anchor="middle">缓存与原件</text>
			<text class="t-xs t-m" x="836" y="300" text-anchor="middle">常驻池 / 附件</text>
		</svg>
	</div>
	<figcaption>示意：上轨通过入库脱敏、空间硬隔离与最小权限出口管住数据进出，下轨在彻底遗忘时沿全部存储、索引与缓存副本级联清除，杜绝删后幽灵召回。</figcaption>
</figure>

落地时还需补齐图中容易被忽略的工程边界：

- **脱敏须同步覆盖运维日志**：高敏明文的脱敏与截断应前置在入库与日志采集之前，避免密钥、证件或银行卡号虽未进索引却长期滞留在排障日志与链路追踪中。
- **用户主权与透明可控**：始终开放可查（含原文出处）、可改（人工更正置最高置信 T1）、可停（按空间关闭自动沉淀）与可删入口，避免后台黑盒暗记。
- **区分软失效与物理遗忘，防旧快照回流**：冲突消解仅关闭 `valid_to` 保留历史审计，用户要求遗忘或保留期（TTL）到期则触发物理级联擦除；在派生索引离线或异步重建期间，须配合墓碑记录（Tombstone）拦住已删条目，防止旧快照将其重新写回。

---

## 效果评估

单靠端到端问答得分既定位不到故障环节，也测不出乱写噪声与删后残留；评估需结合全生命周期回归与线上观测（借鉴 LoCoMo [6] 与 LongMemEval [7]）：

| 评测维度 | 核验重点 | 核心指标 |
| --- | --- | --- |
| **准入信噪比（写）** | 关键事实是否沉淀，闲聊与系统注入是否拦截 | 事实召回率、误写率、回声膨胀率 |
| **时态与冲突（改）** | 更新后查当下命中新值、查历史可回溯 | 现态与历史切片准确率、旧值串扰率 |
| **召回与推理（读）** | 单步回忆、跨会话多跳、同名消歧与主动提醒 | Recall@K / MRR、多跳准确率、约束触发率 |
| **拒答与越界防线** | 未提过的细节诚实拒答，跨空间与对外严格隔离 | 对抗拒答率（Abstention）、越界泄漏率 = 0 |
| **修正与级联遗忘（删）** | 人工更正或删除后跨场景立即生效且无残留 | 全链擦除一致性、删后幽灵召回率 = 0 |

评测工程落地要点：

- **分环节归因**：将离线评测拆为「抽取 → 存储消解 → 召回装配 → 生成遵循」四段分别记分，端到端下滑时直接定位责任环节。
- **防评测失真**：基准轨迹须含长跨度间隔、高噪闲聊与反复推翻；时间切片、删除残留与越界隔离走代码断言，仅语义等价与推理交裁判模型。
- **线上代理观测**：持续跟踪用户重复纠偏率、注入记忆利用率（进窗条目在回复中实际生效的比例）、记忆库膨胀速率与前缀缓存命中率。

---

## 参考文献

- [1] [LangGraph / LangMem：Memory Conceptual Guide](https://langchain-ai.github.io/langgraph/concepts/memory/)：工作记忆、短期会话与长期记忆（语义 / 情景 / 程序）分层及同步主链路与后台异步写入模式。
- [2] [Park 等：Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442)：相关性、指数时间衰减与重要性联合召回排序及周期反思沉淀机制。
- [3] [Rasmussen 等：Zep: A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/abs/2501.13956)：双时间轴（事件有效期与写入时间）及冲突边软失效建模。
- [4] [Chhikara 等：Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory](https://arxiv.org/abs/2504.19413)：候选抽取、同主体查重、ADD/UPDATE/DELETE/NOOP 决策与记忆冲突消解演进。
- [5] [Packer 等：MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560)：将有限上下文视作虚拟内存页、由 Agent 主动读写外部持久记忆的分层思想。
- [6] [Maharana 等：Evaluating Very Long-Term Conversational Memory of LLM Agents (LoCoMo)](https://arxiv.org/abs/2402.17753)：跨会话单步回忆、多跳推理、时间推理与对抗拒答长会话记忆评测基准。
- [7] [Wu 等：LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory](https://arxiv.org/abs/2410.10813)：面向信息抽取、多会话推理、知识更新、时间推理与拒答的长程交互记忆评测基准。
