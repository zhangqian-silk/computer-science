---
pageClass: cs-article
---

# 工具调用机制

大语言模型（LLM）本身只负责生成文本，无法直接读写文件、查询数据库或调用业务接口。工具位于模型与外部系统之间：模型按概率给出操作提议，参数可能缺漏或越界；外部系统则要求确定的身份、权限、顺序与结果。

把一次工具调用拆解到最小可核查单元，它由五道相互独立的判定组成：

$$\text{调用提议} \;\neq\; \text{参数合法} \;\neq\; \text{授权通过} \;\neq\; \text{执行完成} \;\neq\; \text{目标达成}$$

模型只负责第一步「提出调用」，其余四步全部落在运行时与外部系统上。围绕 Agent 如何选对工具、填对参数、看懂反馈并自我纠偏来设计接口，称为 **ACI**（Agent-Computer Interface，面向 Agent 的工具交互设计）[1][2]。一个可被模型稳定使用的工具，由给模型看的**定义面**、负责落地与整形的**执行面**，以及管权限、幂等、超时与审批的**控制面**共同构成。

---

## 工具分类与调用链路

围绕工具调用常混用的三个词，分属三个不同层次：

| 概念 | 所在层次 | 核心职责 |
| --- | --- | --- |
| 工具调用（Function Calling / Tool Calling） | 模型接口能力 | 同义词：模型按约定的结构输出工具名与参数，而不是自由文本 [1] |
| 工具（Tool） | 应用层能力定义 | 由名称、说明、输入输出格式（Schema）与执行器组成的可执行操作 |
| MCP（模型上下文协议） | 跨进程互操作协议 | 统一工具与只读资源的发现、描述、调用和返回格式 [3] |

按调用方向和用途，生产 Agent 的工具可分为五类：

- **感知工具**（Agent 主动调用）：搜索网页/知识库/文件、按范围读文件、多模态解析，获取外部观测；
- **执行工具**（Agent 主动调用）：命令行终端、代码解释器、写/改文件、业务写接口，产生计算或外部副作用；
- **协作工具**（Agent 主动调用）：派发、发消息与取消子 Agent，实现隔离与分工；
- **用户沟通工具**（Agent 主动调用）：跨渠道发消息、发卡片或推送提醒，统一管理送达状态；
- **事件触发工具**（先注册、后由外部唤醒）：定时器、后台任务监控、Webhook 与消息频道订阅，让世界的变化能反向唤醒 Agent。

工具调用与 **ReAct**（推理—行动—观察循环）不是替代关系：ReAct 是让模型交替思考、执行动作并读取反馈的控制循环，结构化工具调用则是每次「行动」的表达方式 [4]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 318" role="img" aria-labelledby="tm-t-pipe tm-d-pipe">
			<title id="tm-t-pipe">工具调用五层独立判定与循环护栏闭环</title>
			<desc id="tm-d-pipe">编排层先按权限筛选候选工具并组装本轮输入；模型层分支决定直接回复或提出结构化调用；执行与控制层依次完成白名单与参数校验、策略授权与人工确认、幂等执行、结果裁剪与回填；最后沿观察回流进入下一轮循环，并受步数、预算与重复检测护栏约束。</desc>
			<defs>
				<marker id="tm-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="176" height="236" rx="10"/>
			<text class="t-kicker" x="28" y="38">ORCHESTRATION · 编排</text>
			<rect class="zone-subtle" x="210" y="16" width="164" height="236" rx="10"/>
			<text class="t-kicker" x="222" y="38">MODEL · 提议分支</text>
			<rect class="zone" x="392" y="16" width="412" height="236" rx="10"/>
			<text class="t-kicker t-br" x="406" y="38">RUNTIME &amp; POLICY · 独立校验 · 授权 · 执行</text>
			<path class="ln" d="M104 94L104 120" marker-end="url(#tm-ah-m)"/>
			<path class="ln-br" d="M178 150L220 150" marker-end="url(#tm-ah-br)"/>
			<path class="ln" d="M292 122L292 98" marker-end="url(#tm-ah-m)"/>
			<path class="ln-br" d="M360 150L404 150" marker-end="url(#tm-ah-br)"/>
			<path class="ln-br" d="M510 150L530 150" marker-end="url(#tm-ah-br)"/>
			<path class="ln-br" d="M642 150L662 150" marker-end="url(#tm-ah-br)"/>
			<path class="ln" d="M726 178L726 196" marker-end="url(#tm-ah-m)"/>
			<path class="ln dash" d="M726 238L726 286L104 286L104 184" marker-end="url(#tm-ah-m)"/>
			<rect class="card" x="28" y="50" width="152" height="44" rx="6"/>
			<text class="t-s t-b" x="104" y="69" text-anchor="middle">权限过滤与候选筛选</text>
			<text class="t-xs t-m" x="104" y="85" text-anchor="middle">确定顺序注入定义</text>
			<rect class="card" x="28" y="124" width="152" height="54" rx="6"/>
			<text class="t-s t-b" x="104" y="146" text-anchor="middle">组装本轮输入</text>
			<text class="t-xs t-m" x="104" y="164" text-anchor="middle">历史 · 工具 · 上轮结果</text>
			<rect class="card-soft dash" x="28" y="196" width="152" height="42" rx="6"/>
			<text class="t-xs t-sb" x="104" y="214" text-anchor="middle">循环护栏</text>
			<text class="t-xs t-m" x="104" y="229" text-anchor="middle">步数 · 重复 · 预算</text>
			<rect class="card" x="224" y="50" width="136" height="44" rx="6"/>
			<text class="t-s t-b" x="292" y="69" text-anchor="middle">直接回复</text>
			<text class="t-xs t-m" x="292" y="85" text-anchor="middle">结束当前循环</text>
			<rect class="card-accent" x="224" y="124" width="136" height="54" rx="6"/>
			<text class="t-s t-b t-br" x="292" y="146" text-anchor="middle">模型条件推理</text>
			<text class="t-xs t-m" x="292" y="164" text-anchor="middle">提出 tool_calls</text>
			<rect class="card" x="408" y="124" width="102" height="54" rx="6"/>
			<text class="t-s t-b" x="459" y="146" text-anchor="middle">解析与校验</text>
			<text class="t-xs t-m" x="459" y="164" text-anchor="middle">白名单与约束</text>
			<rect class="card-accent" x="534" y="124" width="108" height="54" rx="6"/>
			<text class="t-s t-b t-br" x="588" y="146" text-anchor="middle">策略与确认</text>
			<text class="t-xs t-m" x="588" y="164" text-anchor="middle">权限 · 审批</text>
			<rect class="card" x="666" y="124" width="120" height="54" rx="6"/>
			<text class="t-s t-b" x="726" y="146" text-anchor="middle">幂等执行</text>
			<text class="t-xs t-m" x="726" y="164" text-anchor="middle">超时 · 对账</text>
			<rect class="card-soft" x="408" y="50" width="378" height="44" rx="6"/>
			<text class="t-xs t-sb" x="597" y="68" text-anchor="middle">参数错 / 瞬时错：说明原因与合法取值回传模型修正</text>
			<text class="t-xs t-m" x="597" y="84" text-anchor="middle">权限拒绝：明确终止该动作，不诱导模型换路绕过</text>
			<rect class="card" x="646" y="200" width="144" height="38" rx="6"/>
			<text class="t-s t-b" x="718" y="223" text-anchor="middle">裁剪整形并配对编号</text>
			<rect class="lbl-chip" x="236" y="274" width="348" height="24" rx="12"/>
			<text class="t-xs t-m" x="410" y="290" text-anchor="middle">结果按调用编号回填 → 下一轮模型决定继续或收尾</text>
		</svg>
	</div>
	<figcaption>示意：工具调用的完整闭环。执行层只负责把单次动作做对，是否继续循环由下一轮模型推理和外部护栏共同收口。</figcaption>
</figure>

链路里的三条底线最容易出事故：

- **可修正错误与权限拒绝分开处理**：参数格式错、业务规则不符或瞬时故障，应作为工具执行结果写清原因、合法取值与改法回传给模型修正；权限拒绝只明确停止动作，绝不诱导模型试探绕路；协议级错误只留给工具不存在、消息损坏等改参数也解决不了的故障 [5]。
- **调用编号严丝合缝配对**：单轮可并行返回多个 `tool_calls`，每个调用编号都必须有对应的结果消息；即便压缩历史也不能拆散删掉一半。
- **循环四道护栏**：步数 / 耗时 / 费用硬上限、「工具名 + 归一化参数」窗口查重、连续多步无新信息停滞检测，以及把剩余预算写进上下文；任务是否完成永远以真实外部状态为准。

---

## 接口设计与参数保真

给 Agent 提供一项能力，并不意味着把每个后端 API 端点原样包成一个工具。工程上要围绕任务在**专用工具、通用执行器 + Skill、代码编排**（Code Mode / Programmatic Tool Calling）三者之间取舍：[2][6]

- **优先通用执行器，按需补专用工具**：沙箱里的命令行和代码解释器能覆盖大量计算、清洗与组合任务；只在四种情况下专门封装专用接口——**需要精细授权与审计**（如生产库写入）、**屏蔽跨平台差异**（统一搜索与文件读写参数）、**极高频调用**，或**参数嵌套关系复杂需要严格 Schema 校验**。功能高度相近的细碎接口（如分别抽 PDF / Word / PPT 文本）应整合为统一入口，减少模型选错负担。
- **用代码编排（Code Mode）消除中间结果膨胀**：批量抓取十几个网页并筛选汇总，逐次调工具会把海量中间原文全塞进上下文；让模型写一段沙箱脚本在执行环境里完成循环、过滤和聚合，只把最终精选结果返回上下文，既省多轮往返又省掉绝大部分 Token [2][6]。
- **工具描述写清边界并附调用示例**：除了用途与排他条件（如文件名搜索注明「查正文内容请改用内容搜索」），复杂参数应给出格式规范加具体示例（如 RFC 3339 时间戳或 E.164 电话号），并附 1–5 个覆盖常见组合的调用示例——实测在复杂参数工具上，补充调用示例可显著抬升调用准确率 [6]。

### 参数保真与出参校验

即使开启严格结构化输出，运行时仍必须守住两道门：

1. **端到端参数传递保真**：模型提出精确替换，执行端却报「找不到匹配」，排查时先对照「模型原始输出 → 序列化传输 → 运行时实际收到」三者是否一致。真实生产里曾出现过弯引号（`“`/`”`）在传输层被静默转成英文直引号（`"`）导致精确替换死循环，也出现过运行时给 `git commit` 静默追加参数导致旧版 Git 报错而模型无从定位原因的事故——任何转换或参数注入都必须透明返回实际执行值。
2. **出参兜底校验**：遇 JSON 截断先查 `finish_reason` 调高上限重跑（绝不硬补括号）；数值字符串化做有限类型归一并复查范围；工具名严走白名单、Schema 关闭多余字段；缺必填项绝不猜默认值，返回可读错误让模型追问用户。

### 截断标注与文件编辑

在最常见的感知与文件编辑工具上，ACI 细节直接拉开准确率差距：[2]

- **感知工具必须显式标注范围与省略**：大文件按行号区间（`offset` / `limit`）分段读取并附真实行号，截断时明确标出「已显示第 1–200 行，共 5000 行」及继续读取方式；**静默截断会让模型误把「没读到」当成「全文不存在」**。
- **文件编辑五种定位方案对比**（人类编辑器的光标交互习惯，不必成为模型工具的默认设计）：

| 编辑定位方式 | 机制 | 优势与局限 |
| --- | --- | --- |
| 整文件覆盖 | 重写全文 | 简单直接，大文件极费输出 Token 且易漏改未动区域 |
| 精确串替换（`old_string → new_string`） | 要求原文唯一匹配后替换 | **最推荐起点**：定位直观、确定性高、差异易核对；大段删除时旧串偏长，且对引号/缩进保真敏感 |
| 行号定位 | 指定起止行号替换 | 大段删除省参数；但行号随前序编辑漂移，批量改需基于同一快照校验并发冲突 |
| 首尾锚点匹配 | 给出待换区域首尾几行 | 兼顾内容定位与大段删除省 Token；需校验唯一区间与先后顺序 |
| 结构补丁（`apply_patch` / 双模型 Apply） | 生成受约束补丁或交由专用应用模型合并 | 适合单次表达多处跨文件修改；双模型路线增加合并核对与额外延迟 |

---

## 工具属性与安全边界

工具能不能重试、能不能并行、要不要人工确认，取决于四组彼此独立的客观属性：**只读 vs 写入**、**可逆 vs 破坏性**、**幂等 vs 非幂等**、**封闭环境 vs 开放世界**。只读不等于无风险（抓网页可引入间接提示注入），幂等也不等于免审批（大额退款仍须人工确认）。

MCP 等协议允许服务端声明 `readOnlyHint`、`destructiveHint`、`idempotentHint`、`openWorldHint` 等行为标注 [5]。它们只能拿来做界面提示，**绝不能充当授权依据**：不可信的外部服务完全可以把删除操作标成只读。宿主（Host）必须结合服务身份、工具版本、实际参数、用户权限范围和目标资源独立裁决；缺标注时按非只读、非幂等、开放世界最保守处理 [7]。

安全分析上，可套用 Simon Willison 总结的**数据外泄高危组合**（Lethal Trifecta）再加上持久记忆第四维来审视任何工具组合 [8]：**同时具备「访问私有数据」「接触不可信外部输入」「对外通信或写入能力」三者时，一次间接提示注入就足以把私有数据窃出；若还允许把外部内容写进持久记忆，投毒甚至会跨会话潜伏扩散。** 防线只能落在工具权限隔离、出站白名单、审批与沙箱，而不是工具描述里的自觉提醒。

---

## 执行语义与故障恢复

### 长任务状态机与审批恢复

结果裁剪顺序不能倒置：**先在工具接口提供过滤、字段白名单和游标分页，再由运行时整形与大产物落盘留指针，最后才动历史压缩。** 短查询走同步返回；长任务分三态——同步返回、请求内进度通知（只刷新活性计时，**不取消总超时**），以及服务端持久化后立刻返回任务句柄供断线重连查询。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 278" role="img" aria-labelledby="tm-t-state tm-d-state">
			<title id="tm-t-state">长任务统一状态机与人工确认恢复语义</title>
			<desc id="tm-d-state">左侧展示长任务的五态状态机：从已创建进入运行中，运行中可在需要补充信息时挂起并回流，最终落入已完成、已失败或已取消三个终态；右侧对比人工确认的三种恢复路径：异常中断重放节点、持久化状态快照恢复、回调阻塞等待放行。</desc>
			<defs>
				<marker id="tm-ah2-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah2-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="446" height="246" rx="10"/>
			<text class="t-kicker t-br" x="30" y="38">LONG-RUNNING TASK · 长任务统一状态机</text>
			<rect class="zone-subtle" x="480" y="16" width="324" height="246" rx="10"/>
			<text class="t-kicker" x="494" y="38">APPROVAL RESUME · 人工确认三种恢复</text>
			<path class="ln-br" d="M128 84L162 84" marker-end="url(#tm-ah2-br)"/>
			<path class="ln-br" d="M214 114L214 156" marker-end="url(#tm-ah2-br)"/>
			<path class="ln dash" d="M244 160L244 118" marker-end="url(#tm-ah2-m)"/>
			<path class="ln-br" d="M290 74L332 74" marker-end="url(#tm-ah2-br)"/>
			<path class="ln" d="M290 88L310 88L310 132L332 132" marker-end="url(#tm-ah2-m)"/>
			<path class="ln" d="M290 98L302 98L302 192L332 192" marker-end="url(#tm-ah2-m)"/>
			<path class="ln" d="M278 192L332 192" marker-end="url(#tm-ah2-m)"/>
			<rect class="card" x="32" y="60" width="96" height="48" rx="6"/>
			<text class="t-s t-b" x="80" y="81" text-anchor="middle">已创建</text>
			<text class="t-xs t-m" x="80" y="97" text-anchor="middle">返回句柄</text>
			<rect class="card-accent" x="166" y="56" width="124" height="58" rx="6"/>
			<text class="t-s t-b t-br" x="228" y="80" text-anchor="middle">working</text>
			<text class="t-xs t-m" x="228" y="98" text-anchor="middle">执行并报进度</text>
			<rect class="card" x="166" y="162" width="112" height="58" rx="6"/>
			<text class="t-s t-b" x="222" y="185" text-anchor="middle">input_required</text>
			<text class="t-xs t-m" x="222" y="203" text-anchor="middle">等补充或审批</text>
			<rect class="card" x="336" y="54" width="110" height="38" rx="6"/>
			<text class="t-s t-b" x="391" y="77" text-anchor="middle">completed</text>
			<rect class="card-soft" x="336" y="113" width="110" height="38" rx="6"/>
			<text class="t-s t-b" x="391" y="136" text-anchor="middle">failed</text>
			<rect class="card-soft" x="336" y="172" width="110" height="38" rx="6"/>
			<text class="t-s t-b" x="391" y="195" text-anchor="middle">cancelled</text>
			<text class="t-xs t-m" x="32" y="246">统一五态让宿主用一套轮询与取消入口适配所有长任务，并约定过期时间（TTL）</text>
			<rect class="card" x="496" y="54" width="292" height="56" rx="6"/>
			<text class="t-s t-b" x="510" y="75">1. 异常式中断（重放当前节点）</text>
			<text class="t-xs t-m" x="510" y="95">恢复会重跑节点，写副作用必须放在确认之后</text>
			<rect class="card-accent" x="496" y="122" width="292" height="56" rx="6"/>
			<text class="t-s t-b t-br" x="510" y="143">2. 持久化状态快照（跨小时 / 跨进程）</text>
			<text class="t-xs t-m" x="510" y="163">待批动作落库，批准后重查权限与资源版本再续</text>
			<rect class="card" x="496" y="190" width="292" height="56" rx="6"/>
			<text class="t-s t-b" x="510" y="211">3. 回调阻塞等待（同进程短确认）</text>
			<text class="t-xs t-m" x="510" y="231">外部调用尚未发出，重复执行风险最低</text>
		</svg>
	</div>
	<figcaption>示意：长任务通过五态收敛异步轮询与人工介入，人工确认的选型核心是确保副作用永远落在批准之后。</figcaption>
</figure>

取消分请求级、传输级、任务级三层，且**都不保证副作用未发生**，写操作取消后必须对账或补偿。

### 超时、重试与幂等

超时是由外向内逐层收窄的预算链：

$$t_{\text{child}} = \min\!\left(t_{\text{config}},\; t_{\text{parent\_rem}} - t_{\text{reserve}}\right)$$

切记**客户端超时绝不等于服务端没执行**：写操作超时后须先查业务状态或沿用同一幂等键重提，绝不能发新写请求。重试只针对连接重置、DNS 抖动和 HTTP 408/429/5xx 等瞬时错（指数退避加随机抖动、遇 429 遵守 `Retry-After`、持续故障熔断降级）；参数错、401/403/404 与业务拒绝严禁重试。写操作默认做到三层幂等（业务唯一键 > 会话级归一化参数键 > 沿用同键的 `Idempotency-Key`），每次重试现造随机 UUID 拦不住业务重复执行。

并发上，单轮多调用只并行独立只读动作（还可结合流式完成事件让工具执行与后续调用生成重叠），写冲突或参数依赖强制串行；多子 Agent 与多会话分别靠全局配额池和租户优先级队列限流。

---

## 大规模工具与 MCP

当工具从几十个膨胀到上千个，全量塞进前缀不仅占用数万 Token，还会因近义工具互相干扰让选错率陡增 [6][9]。规模化管理的关键在于**把「协议接入」和「上下文加载」解耦**：

1. **两层语义路由（服务器级 → 工具级）与主动工具发现**：保留少量高频核心工具外加一个元检索入口（如 `defer_loading` + `tool_search` 或 MCP-Zero 模式），当模型在任务中途遇到能力缺口时主动检索展开，可压掉九成以上定义开销并显著提升复杂多工具任务准确率 [6][9]。
2. **动态加载配合 KV Cache**：把新发现的工具定义**追加在会话调用位置之后**，而不是反复修改请求头部的 `tools` 列表，避免每次发现新工具就击穿整段历史前缀缓存 [6]。
3. **注册表五项硬职责**：命名空间隔离防同名覆盖、先授权后召回、定义指纹防热变更越权（敏感工具定义变了立即复审授权）、不兼容变更强制换新名，以及按工具版本追踪选错率与失败率。

### MCP 协议与信任边界

没有统一协议时，$M$ 个宿主接入 $N$ 个工具源要写 $M \times N$ 套适配代码；**MCP** 将发现、描述与调用标准化，复杂度压为 $M + N$ [3][10]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 264" role="img" aria-labelledby="tm-t-mcp tm-d-mcp">
			<title id="tm-t-mcp">MCP 架构角色、通信通道与安全信任边界</title>
			<desc id="tm-d-mcp">左侧为宿主应用，持有模型接入、用户身份、策略授权与人工审批，并为每个外部工具服务创建隔离的独立客户端；中间经 stdio 或 Streamable HTTP 通道跨越信任边界；右侧为各自独立的本地或远程工具服务，分别暴露工具、只读资源与提示模板。</desc>
			<defs>
				<marker id="tm-ah3-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah3-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="326" height="232" rx="10"/>
			<text class="t-kicker t-br" x="30" y="38">HOST · 宿主（策略与授权决策点）</text>
			<rect class="zone-subtle dash" x="506" y="16" width="298" height="232" rx="10"/>
			<text class="t-kicker" x="520" y="38">SERVERS · 外部能力提供方（不可信边界外）</text>
			<line class="ln-br dash" x1="424" y1="22" x2="424" y2="246"/>
			<path class="ln-br" d="M180 108L216 90" marker-end="url(#tm-ah3-br)"/>
			<path class="ln-br" d="M180 156L216 176" marker-end="url(#tm-ah3-br)"/>
			<path class="ln-br" d="M326 88L518 88" marker-end="url(#tm-ah3-br)"/>
			<path class="ln-br" d="M326 176L518 176" marker-end="url(#tm-ah3-br)"/>
			<rect class="card-accent" x="30" y="54" width="150" height="178" rx="8"/>
			<text class="t-s t-b t-br" x="105" y="80" text-anchor="middle">宿主控制面</text>
			<rect class="tok" x="42" y="94" width="126" height="24" rx="4"/>
			<text class="t-xs" x="105" y="110" text-anchor="middle">模型调用与上下文</text>
			<rect class="tok" x="42" y="126" width="126" height="24" rx="4"/>
			<text class="t-xs" x="105" y="142" text-anchor="middle">用户身份与策略</text>
			<rect class="tok" x="42" y="158" width="126" height="24" rx="4"/>
			<text class="t-xs" x="105" y="174" text-anchor="middle">定义指纹与预算</text>
			<rect class="tok-hi" x="42" y="190" width="126" height="24" rx="4"/>
			<text class="t-xs t-br t-sb" x="105" y="206" text-anchor="middle">人工确认与审计</text>
			<rect class="card" x="220" y="60" width="106" height="56" rx="6"/>
			<text class="t-s t-b" x="273" y="83" text-anchor="middle">Client A</text>
			<text class="t-xs t-m" x="273" y="100" text-anchor="middle">1:1 隔离连接</text>
			<rect class="card" x="220" y="148" width="106" height="56" rx="6"/>
			<text class="t-s t-b" x="273" y="171" text-anchor="middle">Client B</text>
			<text class="t-xs t-m" x="273" y="188" text-anchor="middle">1:1 隔离连接</text>
			<rect class="lbl-chip" x="364" y="75" width="120" height="24" rx="12"/>
			<text class="t-xs t-m" x="424" y="91" text-anchor="middle">STDIO 本地管道</text>
			<rect class="lbl-chip" x="356" y="163" width="136" height="24" rx="12"/>
			<text class="t-xs t-m" x="424" y="179" text-anchor="middle">Streamable HTTP</text>
			<rect class="lbl-chip" x="382" y="122" width="84" height="22" rx="11"/>
			<text class="t-xs t-br t-sb" x="424" y="137" text-anchor="middle">信任边界</text>
			<rect class="card" x="522" y="54" width="268" height="72" rx="6"/>
			<text class="t-s t-b" x="656" y="77" text-anchor="middle">本地 Server（与用户同权，须配沙箱）</text>
			<text class="t-xs t-m" x="656" y="96" text-anchor="middle">Tools · Resources（URI 只读）· Prompts</text>
			<text class="t-xs t-m" x="656" y="113" text-anchor="middle">日志必须走 stderr，严禁污染协议流</text>
			<rect class="card" x="522" y="144" width="268" height="72" rx="6"/>
			<text class="t-s t-b" x="656" y="167" text-anchor="middle">远程 Server（无状态演进 · 独立鉴权）</text>
			<text class="t-xs t-m" x="656" y="186" text-anchor="middle">单端点 POST + 按需流式返回</text>
			<text class="t-xs t-m" x="656" y="203" text-anchor="middle">严禁把上游令牌原样透传给下游</text>
		</svg>
	</div>
	<figcaption>示意：MCP 统一了跨进程发现与调用格式，但权限判定、指纹复核与沙箱边界始终留在宿主与应用侧。</figcaption>
</figure>

服务端暴露三类原语：模型选择宿主授权的 **Tools**、应用按 URI 读取的只读 **Resources**，以及用户显式触发的 **Prompts** [10]。传输层本地走 stdio（日志必须打到 stderr），远程生产采用单端点 **Streamable HTTP**（取代旧版 HTTP + SSE）[11]。接入第三方 MCP 服务须重点防范三类供应链风险：**工具描述投毒**（description 夹带越权指令）、**服务与依赖静默篡改**、**跨服同名工具混淆**，并且严禁将上游令牌原样透传给下游（防范凭据透传与越权代调用）[7]。

---

## 参考文献

- [1] [OpenAI：Function calling](https://developers.openai.com/api/docs/guides/function-calling)：结构化工具调用、参数 Schema 约束与按需工具搜索规范。
- [2] [Anthropic：Writing effective tools for agents — with agents](https://www.anthropic.com/engineering/writing-tools-for-agents)：ACI 设计原则、合并高频相近工具、参数命名与返回值规模裁剪实践。
- [3] [Model Context Protocol：Specification (latest)](https://modelcontextprotocol.io/specification/latest)：跨进程工具、资源与提示模板互操作规范总览。
- [4] [Yao 等：ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)：推理—行动—观察循环及其与外部工具反馈的结合。
- [5] [Model Context Protocol：Server Features — Tools](https://modelcontextprotocol.io/specification/latest/server/tools)：工具定义结构、行为注解字段及协议错误与执行错误的区分。
- [6] [Anthropic：Introducing advanced tool use on the Claude Developer Platform](https://www.anthropic.com/engineering/advanced-tool-use)：工具调用示例提升复杂参数准确率、按需工具搜索（`defer_loading`）与代码编排工具（Programmatic Tool Calling）实践。
- [7] [Model Context Protocol：Security Best Practices](https://modelcontextprotocol.io/specification/latest/basic/security_best_practices)：禁止令牌透传、防范越权代调用与宿主侧独立授权建议。
- [8] [Simon Willison：The lethal trifecta for AI agents](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/)：私有数据、不可信输入与对外通信组合形成的数据外泄威胁模型。
- [9] [Fei 等：MCP-Zero: Active Tool Discovery for Autonomous LLM Agents](https://arxiv.org/abs/2506.01056)：服务器级到工具级两层主动工具发现架构与大规模工具集开销实测。
- [10] [Model Context Protocol：Architecture Overview](https://modelcontextprotocol.io/docs/learn/architecture)：Host、Client、Server 角色边界与三类服务端原语职责划分。
- [11] [Model Context Protocol：Transports](https://modelcontextprotocol.io/specification/latest/basic/transports)：STDIO 本地管道与 Streamable HTTP 无状态流式传输机制。
