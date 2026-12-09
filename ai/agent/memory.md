---
pageClass: cs-article
---

# 记忆系统

大语言模型（LLM）每次调用本身无状态，记忆系统（Memory）保存的不是修改模型权重的新参数，而是**独立于单次调用、绑定特定主体、并会随交互持续沉淀、更正或失效的持久状态**。衡量一条记忆对不对，不看它曾经有没有说过，而看它**在当前条件与时间下是否仍然成立**。

先划清记忆与相邻三类信息的边界，避免把记忆库做成杂物间：

- **上下文（Context）**：当次推理送进模型窗口的临时输入，按需从底层存储组装，用完即换。
- **记忆（Memory）**：窗口之外按主体隔离保存的偏好、事实、经历、规则与待办，随用户交互持续演化。
- **领域知识库（Knowledge）**：跨用户共享的制度、手册与代码仓，随源文档版本由离线流水线同步。
- **工具观察（Observation）**：本轮向业务系统现场查到的实时状态（如订单状态、库存、账户余额），默认不写进长期记忆。

从存储系统视角看，任何一条长期记忆都是带作用域和有效期的元组，并对应**写链路（尽量异步）、读链路（卡延迟预算）与定期整理链路**三条独立通道：

$$m = \left(\text{type},\; \text{scope},\; \text{subject},\; \text{mutability},\; [t_{\text{from}},\, t_{\text{to}})\right)$$

---

## 记忆分层与作用域

按生命周期与使用范围，记忆体系分为工作记忆、会话记忆与长期记忆三层：[1]

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 318" role="img" aria-labelledby="mem-t-tiers mem-d-tiers">
			<title id="mem-t-tiers">工作记忆、会话记忆与长期记忆的三层协同</title>
			<desc id="mem-d-tiers">顶部为单轮工作记忆即当次请求上下文，由本轮输入与下两层按需载入的内容拼装而成；中间为单次会话记忆，保存完整消息历史、摘要与进度笔记；底部为跨会话长期记忆，保存经门控固化的事实、偏好、经历与规则；左侧箭头表示逐层沉淀固化，右侧箭头表示按作用域过滤后检索注入当轮上下文。</desc>
			<defs>
				<marker id="mem-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="788" height="84" rx="10"/>
			<text class="t-kicker" x="32" y="38">WORKING MEMORY · 单轮工作记忆（当次上下文，用完即弃）</text>
			<rect class="zone" x="16" y="122" width="788" height="84" rx="10"/>
			<text class="t-kicker" x="32" y="144">SESSION MEMORY · 会话记忆（单次任务内延续）</text>
			<rect class="zone" x="16" y="228" width="788" height="76" rx="10"/>
			<text class="t-kicker t-br" x="32" y="250">LONG-TERM MEMORY · 跨会话长期记忆（按主体隔离持久化）</text>
			<path class="ln" d="M220 100L220 118" marker-end="url(#mem-ah-m)"/>
			<path class="ln" d="M220 206L220 224" marker-end="url(#mem-ah-m)"/>
			<path class="ln-br" d="M680 228L680 210" marker-end="url(#mem-ah-br)"/>
			<path class="ln-br" d="M680 122L680 104" marker-end="url(#mem-ah-br)"/>
			<rect class="card" x="32" y="48" width="176" height="40" rx="6"/>
			<text class="t-xs t-b" x="120" y="72" text-anchor="middle">系统指令 · 工具 · 当轮输入</text>
			<rect class="card-soft" x="220" y="48" width="160" height="40" rx="6"/>
			<text class="t-xs t-b" x="300" y="72" text-anchor="middle">本轮推理与工具观察</text>
			<rect class="card" x="392" y="48" width="184" height="40" rx="6"/>
			<text class="t-xs t-b" x="484" y="72" text-anchor="middle">会话记忆载入（近期/摘要）</text>
			<rect class="card-accent" x="588" y="48" width="200" height="40" rx="6"/>
			<text class="t-xs t-b t-br" x="688" y="72" text-anchor="middle">长期记忆召回（按需注入）</text>
			<rect class="card" x="32" y="154" width="236" height="40" rx="6"/>
			<text class="t-xs t-b" x="150" y="178" text-anchor="middle">完整只追加消息日志</text>
			<rect class="card" x="284" y="154" width="236" height="40" rx="6"/>
			<text class="t-xs t-b" x="402" y="178" text-anchor="middle">滑窗摘要与检查点状态</text>
			<rect class="card" x="536" y="154" width="252" height="40" rx="6"/>
			<text class="t-xs t-b" x="662" y="178" text-anchor="middle">任务内笔记与待办进度</text>
			<rect class="card-accent" x="32" y="258" width="176" height="34" rx="6"/>
			<text class="t-xs t-b t-br" x="120" y="279" text-anchor="middle">事实 · 偏好 · 实体关系</text>
			<rect class="card" x="224" y="258" width="176" height="34" rx="6"/>
			<text class="t-xs t-b" x="312" y="279" text-anchor="middle">情景经历 · 反思总结</text>
			<rect class="card" x="416" y="258" width="176" height="34" rx="6"/>
			<text class="t-xs t-b" x="504" y="279" text-anchor="middle">程序性规则与约定</text>
			<rect class="card-soft dash" x="608" y="258" width="180" height="34" rx="6"/>
			<text class="t-xs t-b" x="698" y="279" text-anchor="middle">前瞻待办 · 多模态 · 集体</text>
			<rect class="lbl-chip" x="230" y="102" width="128" height="18" rx="9"/>
			<text class="t-xs t-m" x="294" y="115" text-anchor="middle">回合结束写入历史</text>
			<rect class="lbl-chip" x="230" y="208" width="128" height="18" rx="9"/>
			<text class="t-xs t-m" x="294" y="221" text-anchor="middle">门控抽取与固化</text>
			<rect class="lbl-chip" x="530" y="102" width="140" height="18" rx="9"/>
			<text class="t-xs t-b t-br" x="600" y="115" text-anchor="middle">作用域过滤 + 召回注入</text>
		</svg>
	</div>
	<figcaption>示意：会话层与长期层保存记忆本体，工作层只持有本轮载入的临时视图；写入向下沉淀固化，召回向上过滤注入。</figcaption>
</figure>

### 作用域隔离与双层召回

每条长期记忆入库前必须绑定作用域（`thread` 单会话、`user` 个人、`agent` 单个 Agent、`team` 团队、`org` 组织）与主体标识。**跨主体记忆泄漏是安全事故，不是排序误差**：主体与 ACL 权限过滤必须下推到数据库与向量引擎的候选生成阶段，漏传主体键时查询必须严格返回空集，绝不能靠提示词叮嘱模型「忽略别人那条」。

在读链路上，衡量记忆能力可按实际难度拆成三层次（对应 LoCoMo 等长会话评测中的单步回忆、跨线索多跳推理、时间推理与拒答考查）[2]：

- **第一层 · 基础回忆**：准确取回用户直给的事实（会员号、饮食禁忌），不丢不改写。
- **第二层 · 多会话检索与对象消歧**：跨越数周和多个对象找齐线索（比如用户有两辆车，只说「预约保养」时能认出两辆车并澄清对象）。
- **第三层 · 主动服务**：用户没点明时主动把关联事实串起来（订国际机票时想到核对数月前存过的护照有效期）。

这一层次划分直接引出一条关键架构结论：**需要主动服务时，应采用「核心画像常驻块 + 详细历史按需检索」的双层架构** [1][6]。单靠检索，模型得先知道该问什么词才能去搜，未进入视野的护照到期日或家庭成员极易漏掉；把高频、高关联的核心画像（命中率高于六七成、体积受硬上限约束）常驻进上下文，把长尾经历交给按需检索，才能既稳又省。同时必须严格防范常驻块投毒——一旦错误或恶意条目写进常驻块，无需任何查询触发就会在每次会话生效。

---

## 记忆分类与存储设计

把不同性质的记忆全塞进一张向量表用同一套覆盖逻辑，是记忆库迅速退化的主因。按语义与工程形态，长期记忆可分为六类：[1][3]

| 记忆类型 | 表达内容 | 可变性 | 推荐存储与召回方式 | 典型易错点 |
| --- | --- | --- | --- | --- |
| 事实（Semantic） | 原子客观断言（「服务用 PostgreSQL」） | 状态可更新（关闭旧有效期） | 结构化主表 + 混合检索 | 粒度过粗无法单条失效；把实时余额存成静态事实 |
| 偏好（Preference） | 风格与交互习惯（「先给结论」） | 可覆盖同键并留变更日志 | 结构化键值，高频项**常驻注入** | 把单次临时要求（「这次简短点」）误写为永久偏好 |
| 情景经历（Episodic） | 带时间与结果的具体事件 | 只追加、永不覆盖 | 时序日志 + 向量检索，结合时间区间 | 逐轮全存淹没信号；覆写抹平历史因果 |
| 程序规则（Procedural） | 「这类场景下该怎么做」的流程经验 | 版本化迭代，按效果淘汰 | 规则文件或技能条目，按场景触发 | 只加不删导致规则互相冲突 |
| 实体关系（Entity Graph） | 实体间的多层结构关联 | 边带有效期，冲突时置旧边失效 [4] | 图索引 + 入口实体 1–2 层关系遍历 | 同名实体未消歧（如两个「张医生」混成一人） |
| 前瞻待办（Prospective） | 「到某时间或条件触发时提醒/执行」 | 严格状态机 `pending → fired → done` | 调度表或任务队列，**反向事件触发** | 靠语义检索「碰巧想起」漏触发率极高 |

### 文本笔记与结构化存储

在落地形态上，一线 Agent 的持久记忆主要沿两条路线演化：

| 存储形态 | 典型形式与代表 | 优势 | 主要短板 |
| --- | --- | --- | --- |
| 文本笔记（Markdown） | 按主题组织的笔记文件（如本地编码 Agent 常用的 `MEMORY.md`） | 人机共读、易直接核对与手工修订，适合保留完整语境 | 同一事实易跨段重复，变更漏改会新旧并存，难做精确字段冲突检测 |
| 结构化记录与图谱 | 带主体、来源出处与有效期的键值/JSON 记录或时序图（如 Mem0、Zep） | 字段级精准更新，擅长多人多对象消歧与合规级联删除 | 抽取链路与模式维护成本更高，表达开放式背景略显僵硬 |

实战中常按重要性混用：关键实体、长期约束与多对象关系走带溯源的结构化记录，高频零散背景与经验走可读文本笔记。更进一步，对于日期计算、金额汇总、证件有效期检查或药物禁忌冲突这类确定性逻辑，应将结构化记录交给可测试的**确定性代码函数**直接校验与统计，避免让模型在长对话里反复心算出错。

### 主记录与双时间轴

**结构化主记录是唯一事实源，向量索引、全文索引和图索引只是它的衍生检索索引。** 核心字段除 `scope`、`subject_id`、`slot`（同槽位冲突键）、`confidence`、`source_ref` 与状态外，必须严格拆开两条时间轴：[4]

- **事件时间（`event_time`）与有效期（`valid_from` / `valid_to`）**：表达事实在现实世界何时成立、何时终止；回答「现在住哪」过滤 `valid_to IS NULL`，回答「去年住哪」按历史区间查。
- **写入时间（`ingest_time`）**：表达系统何时得知并记下这条信息，用于审计追溯与补录纠偏。

---

## 写入、冲突与召回

成熟的记忆系统把写链路放到回合后异步执行，通过「准入门控 → 检索同主体旧记忆 → 冲突决策 → 不可变审计日志」挡住绝大多数低价值噪音：[5][6]

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 318" role="img" aria-labelledby="mem-t-write mem-d-write">
			<title id="mem-t-write">记忆写入门控与冲突消解决策链</title>
			<desc id="mem-d-write">对话与工具轨迹先经门控抽取产出结构化候选，大多数回合应输出空列表；通过门控的候选与同主体既有相近记忆比对，决策为新增、合并更新、软删除旧条或无操作，所有变更最终写入不可变审计日志。</desc>
			<defs>
				<marker id="mem-ah-w-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mem-ah-w-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="788" height="286" rx="10"/>
			<text class="t-kicker" x="32" y="38">WRITE PIPELINE · 异步准入门控、冲突消解与审计</text>
			<path class="ln-br" d="M220 90L264 90" marker-end="url(#mem-ah-w-br)"/>
			<path class="ln-br" d="M484 90L528 90" marker-end="url(#mem-ah-w-br)"/>
			<path class="ln" d="M660 124L660 152L116 152L116 168" marker-end="url(#mem-ah-w-m)"/>
			<path class="ln" d="M312 152L312 168" marker-end="url(#mem-ah-w-m)"/>
			<path class="ln" d="M508 152L508 168" marker-end="url(#mem-ah-w-m)"/>
			<path class="ln" d="M660 152L704 152L704 168" marker-end="url(#mem-ah-w-m)"/>
			<path class="ln dash" d="M116 226L116 244L410 244" />
			<path class="ln dash" d="M312 226L312 244" />
			<path class="ln dash" d="M508 226L508 244" />
			<path class="ln dash" d="M704 226L704 244L410 244" />
			<path class="ln-br" d="M410 244L410 256" marker-end="url(#mem-ah-w-br)"/>
			<rect class="card" x="36" y="56" width="184" height="68" rx="8"/>
			<text class="t-s t-b" x="128" y="80" text-anchor="middle">① 门控抽取</text>
			<text class="t-xs t-m" x="128" y="98" text-anchor="middle">仅提炼跨会话有效候选</text>
			<text class="t-xs t-m" x="128" y="114" text-anchor="middle">多数回合输出空列表</text>
			<rect class="card" x="268" y="56" width="216" height="68" rx="8"/>
			<text class="t-s t-b" x="376" y="80" text-anchor="middle">② 查同主体相近旧记忆</text>
			<text class="t-xs t-m" x="376" y="98" text-anchor="middle">按 scope + type + slot 过滤</text>
			<text class="t-xs t-m" x="376" y="114" text-anchor="middle">召回 Top-K 既有条目</text>
			<rect class="card-accent" x="532" y="56" width="256" height="68" rx="8"/>
			<text class="t-s t-b t-br" x="660" y="80" text-anchor="middle">③ 冲突消解与四态决策</text>
			<text class="t-xs t-m" x="660" y="98" text-anchor="middle">比对新旧证据与置信度</text>
			<text class="t-xs t-m" x="660" y="114" text-anchor="middle">决定写入、合并或置旧失效</text>
			<rect class="card" x="36" y="172" width="160" height="54" rx="6"/>
			<text class="t-s t-b" x="116" y="195" text-anchor="middle">ADD · 新增</text>
			<text class="t-xs t-m" x="116" y="213" text-anchor="middle">无等价项，valid_from=now</text>
			<rect class="card" x="232" y="172" width="160" height="54" rx="6"/>
			<text class="t-s t-b" x="312" y="195" text-anchor="middle">UPDATE · 合并</text>
			<text class="t-xs t-m" x="312" y="213" text-anchor="middle">互补增强，保留变更链</text>
			<rect class="card" x="428" y="172" width="160" height="54" rx="6"/>
			<text class="t-s t-b" x="508" y="195" text-anchor="middle">DELETE · 软失效</text>
			<text class="t-xs t-m" x="508" y="213" text-anchor="middle">矛盾旧条置 valid_to=now</text>
			<rect class="card-soft dash" x="624" y="172" width="160" height="54" rx="6"/>
			<text class="t-s t-b" x="704" y="195" text-anchor="middle">NOOP · 跳过</text>
			<text class="t-xs t-m" x="704" y="213" text-anchor="middle">重复或无价值（最高频）</text>
			<rect class="card-accent" x="222" y="260" width="376" height="32" rx="6"/>
			<text class="t-xs t-b t-br" x="410" y="280" text-anchor="middle">④ 不可变审计日志：记录主体、来源、变更前后的证据快照</text>
		</svg>
	</div>
	<figcaption>示意：大多数回合在门控层直接跳过；冲突旧记忆走软失效（关闭 valid_to），物理删除只由用户请求或合规流程触发。</figcaption>
</figure>

### 写时合并与读时判定

处理「上周说爱靠窗、今天说腿伤改过道」这类冲突，行业呈现出两种互补思路：[5]

- **写入时消解（Write-time Resolution）**：入库时比对同槽位旧记忆，直接执行 `ADD / UPDATE / DELETE / NOOP`。优点是查询直接拿到干净的「当前状态」；风险是一旦写入阶段误把两个人的经历合并，或把一次临时例外当成永久更正，错误就会长期固化。
- **读取时消解（Read-time Resolution）**：写入阶段以追加为主，把新旧事实连同时间、来源和适用条件一起留下来（Mem0 新版算法即沿此演进）；查询召回相关候选后，结合当下任务背景判定哪条「本次适用」、哪条「仅属旧例外」。

**实用取舍**：槽位清晰、长期稳定的基础画像（如邮箱、默认语言）适合写时更新；情境强相关、变化频繁或难以当场定性的事实，优先追加保存原话与条件，留到查询时结合当前情境判定。

### 排序、整理与隐私脱敏

面向情景与语义记忆的混合召回，可把相关性、时间衰减与重要性做综合打分：[3]

$$\text{score}(q, m) = w_r \cdot \text{rel}(q, m) + w_t \cdot e^{-\lambda \cdot \Delta t(m)} + w_i \cdot \text{imp}(m)$$

其中衰减率 $\lambda$ 必须按类型分层——近期活动衰减快，长期偏好衰减慢，明确生效的硬约束与有效合同在有效期内不衰减；且**高相关性不等于今天适用**，像「上次膝伤选过道」与选座高度相关，却只对当时有效，注入前需校验适用条件。

长期运行还必须配套两项基础能力：

- **定期整理防权重失真与膨胀**：用户反复提起同一笔订单的「靠窗座位」，直接按提及次数算偏好强度会放大单次事件。后台定期整理应先按事件溯源归并重复记录，再把低频陈旧情景聚合成摘要归档（保留原文链接供回查），避免越存越乱 [3]。
- **日志脱敏与多模态留源**：写入记忆或运维日志前，敏感字段（身份证、银行卡、密钥）可采用「正则处理固定格式 + 本地小模型补查语境敏感词」的混合脱敏，兼顾低延迟与高召回；图片、语音等多模态记忆应将原文件留在对象存储并保留 URI 与过期时间（TTL），用文本摘要做检索入口、按需读回原文件。

用户必须始终保有「查看、纠正、关闭自动记录、彻底删除（级联清除主表、向量索引、图边与缓存）」四项权利。

---

## 参考文献

- [1] [LangGraph / LangMem：Memory Conceptual Guide](https://langchain-ai.github.io/langgraph/concepts/memory/)：工作记忆、短期会话与长期记忆（语义 / 情景 / 程序）分层及同步主链路与后台异步写入模式。
- [2] [Maharana 等：Evaluating Very Long-Term Conversational Memory of LLM Agents (LoCoMo)](https://arxiv.org/abs/2402.17753)：跨会话单步回忆、多跳推理、时间推理与对抗拒答长会话记忆评测基准。
- [3] [Park 等：Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442)：相关性、指数时间衰减与重要性联合召回排序及周期反思沉淀机制。
- [4] [Rasmussen 等：Zep: A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/abs/2501.13956)：双时间轴（事件有效期与写入时间）及冲突边软失效建模。
- [5] [Chhikara 等：Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory](https://arxiv.org/abs/2504.19413)：候选抽取、同主体查重、ADD/UPDATE/DELETE/NOOP 决策与记忆冲突消解演进。
- [6] [Packer 等：MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560)：将有限上下文视作虚拟内存页、由 Agent 主动读写外部持久记忆的分层思想。
