---
pageClass: cs-article
---

# 工具调用机制

大语言模型（LLM）本身只负责生成文本，无法直接查询数据库、读写文件、调用业务接口或操作外部系统。工具位于概率化的模型与确定性的外部世界之间：模型根据上下文生成调用请求，参数可能遗漏、越界或过时；外部系统则要求确定的身份、权限、参数格式、执行顺序与可核查结果。

把一次工具调用拆解到最小可验证单元，它由五道相互独立的判定构成：

$$\text{调用请求} \;\neq\; \text{参数合法} \;\neq\; \text{授权通过} \;\neq\; \text{执行完成} \;\neq\; \text{目标达成}$$

模型只负责第一步「发出调用请求」，其余四步全部落在运行时与外部系统上。围绕 Agent 如何选对工具、填对参数、读懂反馈并自我纠偏来设计接口，称为 **ACI**（Agent-Computer Interface，面向 Agent 的工具交互设计）[1][2]。在生产架构中，一套可被模型稳定使用的工具体系由三个平面共同支撑：给模型看懂并选用的**定义面**、负责解析落地与结果整理的**执行面**，以及把控权限、审批、沙箱、幂等与预算的**控制面**。

---

## 工具形态

### 概念与分类

围绕工具调用常被混用的三个词，分属三个不同层次：

| 概念 | 所在层次 | 核心职责 |
| --- | --- | --- |
| 工具调用（Function Calling / Tool Calling） | 模型接口能力 | 模型按约定的结构输出工具名称与参数，而非自由文本 [1] |
| 工具（Tool） | 应用层能力定义 | 由名称、描述、输入输出契约与底层执行器组成的可执行动作 |
| MCP（Model Context Protocol） | 跨进程互操作协议 | 统一工具、只读资源与提示模板的发现、描述、调用和返回格式 [3] |

此外，工具调用与 **ReAct**（推理—行动—观察循环）并非替代关系：ReAct 是让模型交替思考、发起动作并读取反馈的控制循环，工具调用则是每次「行动」的结构化表达方式 [4]。

按作用对象，Agent 主动调用的工具可分为三类：

| 工具类别 | 作用对象与典型能力 | 常见执行节奏 |
| --- | --- | --- |
| **感知工具** | 读取外部信息与状态（搜索、查库、分段读文件、解析附件） | 调用即返回（同步） |
| **执行工具** | 修改外部系统状态（CLI、代码执行、写接口、注册定时或监听规则） | 同步返回，或返回后台任务 ID |
| **协同工具** | 与人或其他 Agent 协作（A2A 派活协作、A2H 追问与人工审批） | 跨推理周期异步等待回流唤醒 |

### 三种接入方式

给 Agent 接入外部能力，并非要把每个后端接口原样包成一个 Function Tool。工程实践沉淀出三种互补接入形态，生产中通常混用（核心敏感写接口走 Function Tool、高自由度探索运维走 CLI、跨应用生态数据源走 MCP）[2][3][10][12][16]：

| 接入形态 | 核心机制与发现方式 | 组合灵活性 | 上下文占用 | 权限与审计粒度 | 典型适用场景 |
| --- | --- | --- | --- | --- | --- |
| **结构化函数工具**（Function Tool） | JSON Schema 预声明，强类型校验，分派至进程内函数或业务 API | 单次固定动作 | 随工具数线性增长，挤占前缀 | 极细（工具与字段级审批） | 高频核心动作、敏感业务写接口、多端统一交互 |
| **命令行工具**（CLI / Shell） | 复用 `git`/`rg`/`jq`/`kubectl` 等生态，凭预训练先验 + `--help` 按需自发现 | 极高（管道 `\|` 本地清洗聚合） | 极低（无需预置全部子命令 Schema） | 自由度高，须靠 OS 沙箱与凭据隔离兜底 | 研发运维、数据处理、文件系统与现成 CLI 生态 |
| **跨进程协议**（MCP） | 独立服务端运行时动态发现 Schema，将 $M \times N$ 适配收敛为 $M + N$ [3][10] | 中（单次工具调用） | 需配合按需搜索防膨胀 | 宿主独立判定，防范第三方服务越权 | 跨应用复用外部 SaaS、团队共享工具网关 |

---

## 调用闭环

无论底层接入的是进程内函数、远程 API、MCP 服务还是命令行执行器，它们在模型视角下都走同一条「声明 → 请求 → 校验与授权 → 执行 → 回填观测」的闭环。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 960 338" role="img" aria-labelledby="tm-t-pipe tm-d-pipe">
			<title id="tm-t-pipe">工具调用五层独立判定与循环护栏闭环</title>
			<desc id="tm-d-pipe">工具执行结果按调用编号回流至左上角的预算护栏闸门：触顶或停滞时经虚线直接收尾，未超限时向下放行进入本轮条件输入并送往 LLM 条件推理；模型可自主收尾直接回复，或发出带编号的 tool_calls 依次经过参数校验滤网、策略盾牌与人工审批、带内嵌幂等键的外部执行器，完成闭环。</desc>
			<defs>
				<marker id="tm-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="52" y="28">ORCHESTRATION · 编排与护栏</text>
			<text class="t-kicker t-model" x="362" y="28" text-anchor="middle">MODEL · 决策</text>
			<text class="t-kicker t-ok" x="696" y="28" text-anchor="middle">HOST RUNTIME · 独立校验 · 授权 · 执行</text>
			<line class="ln-soft dash" x1="258" y1="94" x2="258" y2="278"/>
			<line class="ln-soft dash" x1="454" y1="42" x2="454" y2="278"/>
			<path class="ln-ok" d="M140 102V134" marker-end="url(#tm-ah-ok)"/>
			<path class="ln dash" d="M228 72H294" marker-end="url(#tm-ah-m)"/>
			<path class="ln-model" d="M228 176H288" marker-end="url(#tm-ah-mod)"/>
			<path class="ln" d="M362 138V94" marker-end="url(#tm-ah-m)"/>
			<path class="ln-exec" d="M432 176H516" marker-end="url(#tm-ah-exec)"/>
			<path class="ln" d="M590 176H650" marker-end="url(#tm-ah-m)"/>
			<path class="ln-ok" d="M714 176H778" marker-end="url(#tm-ah-ok)"/>
			<path class="ln dash" d="M554 148V114Q554 108 548 108H410Q404 108 404 114V134" marker-end="url(#tm-ah-m)"/>
			<path class="ln dash" d="M682 208V238" marker-end="url(#tm-ah-m)"/>
			<path class="ln-exec" d="M916 176H930Q938 176 938 184V296Q938 306 928 306H688"/>
			<path class="ln-exec" d="M352 306H34Q24 306 24 296V82Q24 72 34 72H48" marker-end="url(#tm-ah-exec)"/>
			<rect class="card-soft" x="52" y="44" width="176" height="58" rx="8"/>
			<text class="t-xs t-sb t-ink" x="62" y="60">预算护栏</text>
			<text class="t-xs t-mono t-ctx" x="218" y="60" text-anchor="end">3/5 轮</text>
			<rect class="r-ctx-hi" x="62" y="68" width="28" height="10" rx="2.5"/>
			<rect class="r-ctx-hi" x="94" y="68" width="28" height="10" rx="2.5"/>
			<rect class="r-ctx-hi" x="126" y="68" width="28" height="10" rx="2.5"/>
			<rect class="tok dash" x="158" y="68" width="28" height="10" rx="2.5"/>
			<rect class="tok dash" x="190" y="68" width="28" height="10" rx="2.5"/>
			<text class="t-xs t-m" x="140" y="94" text-anchor="middle">步数 · 查重 · 停滞</text>
			<text class="t-xs t-m" x="261" y="64" text-anchor="middle">触顶截停</text>
			<text class="t-xs t-ok" x="148" y="122">放行下一轮</text>
			<text class="t-xs t-m" x="354" y="120" text-anchor="end">自主收尾</text>
			<rect class="r-ctx" x="52" y="138" width="176" height="76" rx="8"/>
			<text class="t-xs t-sb t-ink" x="66" y="159">本轮条件输入</text>
			<rect class="tok" x="64" y="170" width="40" height="26" rx="4"/>
			<text class="t-xs t-mono t-m" x="84" y="187" text-anchor="middle">sys</text>
			<rect class="tok" x="110" y="170" width="50" height="26" rx="4"/>
			<text class="t-xs t-mono t-m" x="135" y="187" text-anchor="middle">tools</text>
			<rect class="r-obs" x="166" y="170" width="50" height="26" rx="4"/>
			<text class="t-xs t-mono t-obs" x="191" y="187" text-anchor="middle">obsₜ</text>
			<text class="t-xs t-m" x="140" y="234" text-anchor="middle">按权限过滤 · 确定顺序声明</text>
			<rect class="r-ok" x="298" y="54" width="128" height="36" rx="18"/>
			<text class="t-s t-b t-ok" x="362" y="77" text-anchor="middle">直接回复收尾</text>
			<rect class="r-model" x="292" y="138" width="140" height="76" rx="10"/>
			<text class="t-s t-b t-ink" x="362" y="166" text-anchor="middle">LLM 条件推理</text>
			<text class="t-xs t-mono t-model" x="362" y="186" text-anchor="middle">tool_calls</text>
			<text class="t-xs t-m" x="362" y="203" text-anchor="middle">仅生成请求</text>
			<circle class="r-exec" cx="482" cy="156" r="9.5"/>
			<text class="step-num t-exec" x="482" y="160" text-anchor="middle">1</text>
			<text class="t-xs t-mono t-m" x="482" y="194" text-anchor="middle">id:"c1"</text>
			<path class="r-obs" d="M522 150H586L568 176V200H540V176Z"/>
			<text class="t-xs t-b t-ink" x="554" y="168" text-anchor="middle">校验</text>
			<text class="t-xs t-m" x="554" y="222" text-anchor="middle">白名单 · Schema</text>
			<text class="t-xs t-m" x="556" y="98" text-anchor="middle">参数错 / 瞬时错：说明合法取值回传修正</text>
			<path class="r-ok" d="M682 148L708 158V176C708 191 697 201 682 206C667 201 656 191 656 176V158Z"/>
			<path class="ico ico-ok" d="M674 177L679.5 182.5L690.5 171"/>
			<text class="t-s t-b t-ok" x="682" y="136" text-anchor="middle">授权门禁</text>
			<circle class="r-user" cx="682" cy="258" r="16"/>
			<g transform="translate(674 250)">
				<circle class="ico ico-user" cx="8" cy="5" r="2.8"/>
				<path class="ico ico-user" d="M3 13.5C3.7 10.8 5.5 9.5 8 9.5C10.5 9.5 12.3 10.8 13 13.5"/>
			</g>
			<text class="t-xs t-wn t-sb" x="708" y="256">高危转人工审批</text>
			<text class="t-xs t-m" x="708" y="271">拒绝即止 · 不诱导绕过</text>
			<rect class="r-exec" x="782" y="138" width="134" height="76" rx="10"/>
			<text class="t-s t-b t-ink" x="849" y="164" text-anchor="middle">幂等执行器</text>
			<rect class="tok" x="793" y="176" width="112" height="24" rx="5"/>
			<text class="t-xs t-mono t-exec" x="849" y="192" text-anchor="middle">Idempotency-Key</text>
			<text class="t-xs t-m" x="849" y="234" text-anchor="middle">超时 · 裁剪 · 对账</text>
			<text class="t-xs t-exec t-sb" x="520" y="310" text-anchor="middle">按 tool_call_id 配对回填观测 → 驱动下一轮决策</text>
		</svg>
	</div>
	<figcaption>示意：工具调用的完整闭环。执行层只负责把单次动作校验、授权并执行到位，是否继续循环由下一轮模型推理和外部预算护栏共同收口。</figcaption>
</figure>

### 消息协议

虽然不同厂商接口在字段命名上略有差异（如 OpenAI 的 `tool_calls` / `role: "tool"` 与 Anthropic 的 `tool_use` / `tool_result`），但底层消息协议的结构高度一致。以一次通用的订单查询为例，完整一轮交互包含「工具声明 → 模型发起调用 → 宿主按编号回填结果」三个片段：[1]

```json
// 1. 宿主在请求中声明可用工具（定义面）
{
  "name": "orders_lookup",
  "description": "按订单号查询订单状态与物流摘要。需要修改订单或发起退款时请勿使用此工具。",
  "parameters": {
    "type": "object",
    "properties": {
      "order_id": { "type": "string", "description": "业务订单号，如 ORD-2026-0841" },
      "detail_level": { "type": "string", "enum": ["concise", "full"], "default": "concise" }
    },
    "required": ["order_id"],
    "additionalProperties": false
  }
}

// 2. 模型本轮暂停正文回复，发出带唯一 ID 的调用请求（可并行多个）
{
  "role": "assistant",
  "tool_calls": [
    { "id": "call_01", "name": "orders_lookup", "arguments": "{\"order_id\":\"ORD-2026-0841\"}" }
  ]
}

// 3. 宿主校验、授权并执行后，用同一 call_id 回填观测结果（仅作事实数据）
{
  "role": "tool",
  "tool_call_id": "call_01",
  "content": "{\"status\":\"shipped\",\"carrier\":\"SF\",\"updated_at\":\"2026-12-10T06:20:00Z\"}"
}
```

协议层有三条必须守住的控制机制：

- **调用编号严丝合缝配对**：单轮可并行返回多个 `tool_calls`，运行时必须为每一个 `tool_call_id` 产出对应的结果消息再发起下一轮模型调用。即使后续触发历史压缩或中断恢复，也绝不能把一次调用请求和它的结果拆散删掉一半，否则主流接口会直接报协议校验错误。
- **调用策略控制（`tool_choice`）**：主流接口支持四档调用约束 [1]：
  - `auto`：由模型决定直接回答还是调工具，常规对话默认。
  - `none`：保留工具定义以维持前缀缓存，但本轮禁止调用，强制模型收敛输出最终答复。
  - `required`：强制本轮至少调用一个工具，适合确定必须查证外部事实的入口节点。
  - 指定单个工具名：强制路由到特定结构化动作，常用于工作流中的确定性节点。
- **并行工具调用控制（`parallel_tool_calls`）**：开启后模型可在单轮同时发出多个独立查询（如一次查三份文档或同时核对库存与客户等级），配合流式条目完成事件还能让先到达的只读工具在后续参数尚未生成完毕前就提前启动执行；但在步骤间存在强数据依赖、共享写锁或顺序状态机场景下，应主动关闭并行调用或在运行时按资源键强制串行。

### 错误与护栏

生产事故大多不是模型「不会调工具」，而是出错后的回填方式不对，或循环缺少硬停机边界。

**第一，严格区分三类错误通道。** [5]

| 错误类型 | 典型场景 | 正确处置方式 |
| --- | --- | --- |
| 可修正的执行错误 | 参数格式不符、枚举越界、记录不存在、下游瞬时超时 | 作为普通工具结果回填模型，写清错因、合法范围与可行改法（如「未找到用户 `alice`，可用 `users_search` 按模糊关键词检索」），引导模型自行纠偏 |
| 权限与策略拒绝 | 命中禁止路径、越权操作、人工审批点选拒绝 | 返回明确的拒绝结论并终止该路径，**绝不给出变通提示诱导模型换条路绕过限制** |
| 协议与系统级故障 | 调用未注册的工具名、消息序列损坏、运行时内部崩溃 | 留在宿主侧拦截、告警或走故障恢复，不把杂乱的内部堆栈直接抛给模型 |

**第二，按循环失控的三类本质形态，在代码层加装硬控制。** 仅靠提示词提醒模型「不要死循环」远远不够，宿主必须分别应对**无效空转、资源超界、虚假完成**三类风险：

| 循环失控类型 | 本质问题 | 宿主侧硬控制 |
| --- | --- | --- |
| **无效空转** | 循环仍在继续，但有效信息与外部状态已不再推进 | 合并两类信号：**重复调用检测**（按「工具名 + 归一化参数」滑窗查重，连续重复失败即中断）与**停滞检测**（连续多轮无新观察），触发后要求换方向或转人工 |
| **资源超界** | 即使每步均有进展，步数、耗时或费用也已超出可承受上限 | 设置最大步数、总耗时、工具调用次数与费用**硬预算上限**，并将剩余预算持续注入尾部状态促使模型提前收敛 |
| **虚假完成** | 模型主动终止循环并宣称完成，但外部目标并未真正达成 | 不以模型停止调用为准，关键任务必须对照测试通过、回执落库或文件变更等**外部客观状态**验收 |

### 代码批量调用

在批量拉取、多表关联或条件过滤任务（如「核查 20 个部门报销明细并汇总超标差额」）上，CLI 本身跑在脚本环境里，直接用 `for` 循环、管道 `|` 和 `jq` 就能在本地聚合；但逐次 JSON 往返的 **Function Tool 与 MCP** 每次调用都会把原始返回值塞回上下文窗口。代码批量调用的做法是提供一个隔离沙箱，让模型写一段短脚本在沙箱内循环调工具、完成确定性计算后只回传最终结论，把往返轮次与中间 Token 消耗压低一个数量级：[6][13][17][18]

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 326" role="img" aria-labelledby="tm-t-code tm-d-code">
			<title id="tm-t-code">常规多轮 JSON 工具循环与沙箱代码批量调用对比</title>
			<desc id="tm-d-code">上下对照两种批量数据处理方式的上下文体量与往返开销：上方常规 JSON 循环每次调用都将部门原始明细回填进模型上下文，20 份海量中间数据反复触发高价 Prefill 且靠自然语言心算易错；下方代码批量调用模式仅由模型输出一段循环脚本进入带锁沙箱，在沙箱内存循环拉取并确定性汇总过滤，原始明细零进窗口，仅把极短的 3 条超标结论回传给模型。</desc>
			<defs>
				<marker id="tm-ah-cd-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah-cd-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah-cd-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-bd" x="24" y="28">CONVENTIONAL JSON LOOP · 常规多轮调用（20 次往返，海量原始明细塞满窗口）</text>
			<circle class="r-model" cx="68" cy="86" r="28"/>
			<text class="t-xs t-b t-ink" x="68" y="90" text-anchor="middle">模型</text>
			<path class="ln" d="M100 74H208" marker-end="url(#tm-ah-cd-m)"/>
			<path class="ln dash" d="M210 98H102" marker-end="url(#tm-ah-cd-m)"/>
			<text class="t-xs t-m" x="155" y="66" text-anchor="middle">× 20 轮往返</text>
			<rect class="r-bd-soft" x="216" y="64" width="96" height="44" rx="5"/>
			<text class="t-xs t-m" x="264" y="84" text-anchor="middle">部门 1 明细</text>
			<text class="t-xs t-mono t-bd" x="264" y="99" text-anchor="middle">~4k tok</text>
			<rect class="r-bd-soft" x="318" y="64" width="96" height="44" rx="5"/>
			<text class="t-xs t-m" x="366" y="84" text-anchor="middle">部门 2 明细</text>
			<text class="t-xs t-mono t-bd" x="366" y="99" text-anchor="middle">~4k tok</text>
			<rect class="r-bd-soft" x="420" y="64" width="96" height="44" rx="5"/>
			<text class="t-xs t-m" x="468" y="84" text-anchor="middle">… 部门 20</text>
			<text class="t-xs t-mono t-bd" x="468" y="99" text-anchor="middle">~80k tok</text>
			<rect class="r-bd" x="526" y="64" width="366" height="44" rx="6"/>
			<text class="t-xs t-sb t-bd" x="709" y="83" text-anchor="middle">全部原始数据涌入上下文窗口</text>
			<text class="t-xs t-m" x="709" y="99" text-anchor="middle">每轮重复高价 Prefill · 自然语言加总易算错</text>
			<line class="ln-soft dash" x1="24" y1="136" x2="896" y2="136"/>
			<text class="t-kicker t-ok" x="24" y="164">CODE BATCHING · 沙箱代码批量调用（CodeAct / PTC / Code Mode）</text>
			<circle class="r-model" cx="68" cy="236" r="28"/>
			<text class="t-xs t-b t-ink" x="68" y="240" text-anchor="middle">模型</text>
			<path class="ln-exec" d="M100 220H218" marker-end="url(#tm-ah-cd-exec)"/>
			<text class="t-xs t-exec t-sb" x="158" y="210" text-anchor="middle">1 段循环脚本</text>
			<path class="ln-ok" d="M686 276V298H68V270" marker-end="url(#tm-ah-cd-ok)"/>
			<rect class="r-obs dash" x="224" y="182" width="484" height="106" rx="12"/>
			<g transform="translate(238 190)">
				<rect class="ico ico-obs" x="2" y="6" width="9" height="7" rx="1.5"/>
				<path class="ico ico-obs" d="M4 6V4.2A2.5 2.5 0 0 1 9 4.2V6"/>
			</g>
			<text class="t-xs t-obs t-sb" x="256" y="201">隔离代码沙箱（明细全程停留在执行内存，零占窗口）</text>
			<rect class="r-exec" x="242" y="216" width="166" height="56" rx="7"/>
			<text class="t-xs t-mono t-b t-ink" x="325" y="239" text-anchor="middle">for d in depts:</text>
			<text class="t-xs t-mono t-m" x="325" y="258" text-anchor="middle">sum(get_exp(d))</text>
			<path class="ln-exec" d="M412 244H478" marker-end="url(#tm-ah-cd-exec)"/>
			<text class="t-xs t-m" x="445" y="234" text-anchor="middle">20 次</text>
			<path class="r-ctx" d="M484 226V258C484 262 504 265 528 265C552 265 572 262 572 258V226Z"/>
			<ellipse class="r-ctx-hi" cx="528" cy="226" rx="44" ry="7"/>
			<text class="t-xs t-sb t-ink" x="528" y="249" text-anchor="middle">工具 / MCP</text>
			<text class="t-xs t-m" x="636" y="238" text-anchor="middle">每次调用仍走</text>
			<text class="t-xs t-ok t-sb" x="636" y="255" text-anchor="middle">宿主权限门禁</text>
			<path class="ln-ok" d="M708 236H752" marker-end="url(#tm-ah-cd-ok)"/>
			<rect class="r-ok" x="758" y="208" width="134" height="56" rx="7"/>
			<text class="t-xs t-b t-ok" x="825" y="231" text-anchor="middle">仅回传 3 行结论</text>
			<text class="t-xs t-mono t-m" x="825" y="250" text-anchor="middle">[{dept, excess}]</text>
			<text class="t-xs t-ok" x="378" y="314" text-anchor="middle">仅精炼汇总回填上下文（1 轮搞定 + 确定性计算零误差）</text>
		</svg>
	</div>
	<figcaption>示意：代码批量调用让 Function Tool 和 MCP 也能像 CLI 脚本一样在沙箱内完成循环与本地聚合，只把精炼结论回传给上下文。</figcaption>
</figure>

| 代表实现 | 提出方 | 核心做法 |
| --- | --- | --- |
| **CodeAct** [17] | ICML 2024 | 用可执行 Python 代码替代固定 JSON 动作，原生承载循环、分支与变量 |
| **Programmatic Tool Calling** [6][13] | Anthropic | 在托管容器中代码调用已声明工具，挂起等待宿主回传后继续跑脚本 |
| **Code Mode** [18] | Cloudflare | 把 MCP 工具自动生成为强类型 TypeScript API，在隔离沙箱内串联执行 |

落地底线：**脚本内发起的每一次外部工具调用依然必须走宿主统一权限校验、限流与审批门禁**，绝不能因跑在脚本里就绕过控制面。

---

## 接口设计（ACI）

写 REST API 追求原子化与字段完备；为概率驱动的 Agent 设计接口（ACI），目标是让模型在最少轮次内**选得准、填得对、看得懂、不爆窗口** [2][6]：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 344" role="img" aria-labelledby="tm-t-aci tm-d-aci">
			<title id="tm-t-aci">原始底层微服务 API 与面向 Agent 的 ACI 接口设计对照</title>
			<desc id="tm-d-aci">左右四行并列对照传统底层 API 与面向 Agent 的 ACI 改造：第一行将零散三步端点聚合为按任务意图组织的单入口；第二行将晦涩内部编号替换为高语义参数名与枚举值并附调用示例；第三行将静默截断改造为带总量与游标的显式分页标注；第四行将冷冰冰的 HTTP 400 改造为指明格式与范围的可执行纠偏提示。</desc>
			<defs>
				<marker id="tm-ah-ac-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-bd" x="24" y="28">RAW API · 底层接口直接透传（Agent 易错、费轮次）</text>
			<text class="t-kicker t-ok" x="506" y="28">AGENT-FRIENDLY ACI · 面向模型优化</text>
			<rect class="r-bd-soft" x="24" y="44" width="398" height="58" rx="8"/>
			<text class="t-xs t-mono t-bd" x="40" y="67">get_uid → get_acc → list_bills</text>
			<text class="t-xs t-m" x="40" y="87">底层 1:1 透传：拆成多步往返，工具激增易选错</text>
			<path class="ln-ok" d="M430 73H494" marker-end="url(#tm-ah-ac-ok)"/>
			<rect class="r-ok" x="504" y="44" width="392" height="58" rx="8"/>
			<text class="t-xs t-mono t-ok t-b" x="520" y="67">billing_summary(customer_email)</text>
			<text class="t-xs t-m" x="520" y="87">按任务意图聚合入口，一次拿齐账户与账单摘要</text>
			<rect class="r-bd-soft" x="24" y="116" width="398" height="58" rx="8"/>
			<text class="t-xs t-mono t-bd" x="40" y="139">uid_v2: "u9a", fmt: 1, q: "..."</text>
			<text class="t-xs t-m" x="40" y="159">晦涩内部编号 + 开放字符串，无排他边界与示例</text>
			<path class="ln-ok" d="M430 145H494" marker-end="url(#tm-ah-ac-ok)"/>
			<rect class="r-ctx" x="504" y="116" width="392" height="58" rx="8"/>
			<text class="t-xs t-mono t-ctx t-b" x="520" y="139">crm_search(..., response_format: "concise"|"detailed")</text>
			<text class="t-xs t-m" x="520" y="159">语义参数 + 枚举 + 命名前缀 + 排他说明与 1–5 个示例</text>
			<rect class="r-bd-soft" x="24" y="188" width="398" height="58" rx="8"/>
			<text class="t-xs t-mono t-bd" x="40" y="211">[item_1, ..., item_50]  (静默截断)</text>
			<text class="t-xs t-m" x="40" y="231">模型误判「后面没有数据」，埋下隐蔽漏查缺陷</text>
			<path class="ln-ok" d="M430 217H494" marker-end="url(#tm-ah-ac-ok)"/>
			<rect class="r-obs" x="504" y="188" width="392" height="58" rx="8"/>
			<text class="t-xs t-mono t-obs t-b" x="520" y="211">已返 1–50 / 共 1240 · cursor="c_50"</text>
			<text class="t-xs t-m" x="520" y="231">显式标明范围、总量与续页游标；大产物直接落盘留路径</text>
			<rect class="r-bd-soft" x="24" y="260" width="398" height="58" rx="8"/>
			<text class="t-xs t-mono t-bd" x="40" y="283">HTTP 400: invalid argument</text>
			<text class="t-xs t-m" x="40" y="303">缺少纠偏线索，模型只能盲猜反复重试</text>
			<path class="ln-ok" d="M430 289H494" marker-end="url(#tm-ah-ac-ok)"/>
			<rect class="r-ok" x="504" y="260" width="392" height="58" rx="8"/>
			<text class="t-xs t-mono t-ok t-b" x="520" y="283">start_date 须 YYYY-MM-DD，跨度 ≤90 天</text>
			<text class="t-xs t-m" x="520" y="303">返回可执行纠偏信息，模型下一轮几乎一次改对</text>
		</svg>
	</div>
	<figcaption>示意：ACI 改造把「为程序写的原子接口」转为「帮模型省轮次、少猜错、能自纠」的高语义任务接口。</figcaption>
</figure>

### 读写案例

- **大文档与大日志读取**：坚持「搜索定位 → 按行号/游标切片读取 → 超限产物直接落盘只返路径与摘要」三段式，避免单次拉爆窗口。
- **精细化文件编辑定位**：五种主流定位方案各有权衡，默认推荐从**精确串替换**起步 [2]：

| 编辑定位方式 | 核心机制 | 优势与局限 |
| --- | --- | --- |
| 整文件覆盖 | 重写整个文件内容 | 逻辑最简单；文件稍大极耗输出 Token，易漏删未改动区 |
| 精确串替换（`old_string → new_string`） | 要求旧片段唯一匹配后替换 | **默认首选**：确定性高、差异易核对；对引号和缩进保真敏感 |
| 行号定位 | 指定起止行号区间替换 | 删除大段省参数；行号随前序编辑漂移，批量改须校验快照版本 |
| 首尾锚点匹配 | 仅给待替换块首尾若干行 | 兼顾内容定位与省 Token；须严查唯一区间与首尾顺序 |
| 结构补丁（`apply_patch` / 合并模型） | 输出受限补丁或专模合并 | 一次表达跨文件多处修改；引入补丁解析容错或合并延迟 |

### 参数保真

即便开启了严格结构化输出，参数从模型传到执行器之前，宿主仍须守住四道关口：

| 校验环节 | 宿主做法 | 常见隐患 |
| --- | --- | --- |
| **完整性（防截断）** | 先查 `finish_reason`，因长度截断的半截 JSON 直接拒收重来 | 用正则强行补全 `}` 后直接执行，导致残缺数据落库或写坏文件 |
| **合法性（防越界）** | 核对工具名白名单、开启 `additionalProperties: false` 并复核业务取值范围 | 模型编造未声明参数（如 `force: true`）被后端静默接纳 |
| **透明保真（禁静默改写）** | 引号、缩进等语义敏感字符原样透传；必需的简单类型转换（如 `"10" → 10`）或默认标志须把**实际执行值**写进返回与报错 | 宿主暗中把弯引号改成英文引号或追加隐藏参数，精确匹配反复失败，模型却不知情陷入死循环 |
| **缺省边界（禁臆测默认值）** | 缺少决定业务后果的核心字段（如收件人、待删环境）直接报错追问 | 为让调用通过而自行填充默认值，引发误发或误删 |

---

## CLI 工具

把命令行（CLI）作为工具入口兼具四重天然优势：**直接复用 `git`/`rg`/`jq`/`kubectl` 等成熟生态、模型预训练先验极强、`--help` 天然渐进披露省前缀，以及管道 `|` 本地降噪聚合** [12][16]。面向 Agent 的 CLI 选型与自研遵循五条规范 [14][15]：

| 规范维度 | 落地要求 | 解决的痛点 |
| --- | --- | --- |
| 严格非交互 | 提供 `--yes`/`--no-input`；宿主注入 `PAGER=cat`、`NO_COLOR=1` [15]、`CI=true`、`GIT_TERMINAL_PROMPT=0` | 防止卡死等待 `y/N` 键盘输入或吐出 ANSI 颜色码污染窗口 |
| 机器可读输出 | 提供 `--json`、字段筛选（`--fields`）或内置 `--jq` [14] | 省去解析对齐表格和进度条动画的 Token 与脆弱正则 |
| 数据/日志分流 | 业务结果写 `stdout`，进度/警告写 `stderr`；语义化退出码（`0` 成功、`2` 用法错等） | 保证管道下游与结构化解析纯净，错因可操作 |
| 写前预演与幂等 | 变更/删除子命令支持 `--dry-run` 与幂等键 | 审批前看清精确影响清单，重试不重复创建 |
| 清晰 `--help` | 首行一句话定位 + 子命令分组 + 底部 2–3 条常用示例 [14] | 模型一次自发现即可填准参数，减少反复试错 |

### 无状态与持久终端

在运行时里承载 CLI 工具，主要有**无状态单次子进程**与**持久交互终端**（PTY）两种架构形态，适用场景与实现复杂度截然不同：[12][16]

| 对比维度 | 无状态单次执行（Subprocess） | 持久交互终端（PTY / Stateful Shell） |
| --- | --- | --- |
| 进程生命周期 | 每次调用新建子进程，命令结束即销毁 | 维持常驻伪终端进程，跨多轮工具调用复用 |
| 环境状态持续性 | 工作目录（`cwd`）、环境变量、虚拟环境不跨次保留，需每次显式传入 | 自动保持 `cd` 目录切换、临时环境变量、`venv` 激活态与交互上下文 |
| 退出码与边界判定 | 进程退出即精确拿到退出码与完整输出，天然无边界歧义 | 需借助唯一分隔哨兵标记判定命令何时结束并回传退出码，容易被未闭合引号或后台任务干扰 |
| 输出纯净度 | 干净分离 `stdout` / `stderr`，无终端控制字符 | 合并为单一终端流，含光标移动、清屏与 ANSI 转义符，须做文本清洗 |
| 超时清理与审计 | 极易按进程组强杀，每条命令输入输出天然独立成条审计 | 卡住时需发 `Ctrl-C` 或重建整条会话，长会话易积累隐蔽环境污染 |
| 典型适用场景 | 绝大多数查询、构建、测试、API/云 CLI 与自动化脚本（**默认首选**） | 需要连续交互输入的调试器（`gdb` / `pdb`）、远程 SSH、交互式数据库或 TUI 工具 |

生产实践里，**默认应优先采用无状态单次执行**，通过显式 `workdir` 参数和结构化退出码换取最高的确定性与可审计性；只在确实需要交互式输入或常驻调试会话时，再按需启用独立的持久 PTY 会话，并为其配置空闲自动回收。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 374" role="img" aria-labelledby="tm-t-cli tm-d-cli">
			<title id="tm-t-cli">CLI 运行时的沙箱隔离、进程组回收与头尾截断</title>
			<desc id="tm-d-cli">左侧展示命令参数数组经过盾牌初审与高危人工审批分支后，通过 execve 进入中央带锁操作系统沙箱；沙箱内展示终端父进程与子进程树组成的 PGID 进程组、超时整组强杀时钟及关闭 stdin；沙箱壁外对照可写工作区、上锁禁访的密钥目录与沙箱外凭据代理；右侧展示长输出留头留尾截断并附退出码，同时将全量输出落盘为折角日志文件。</desc>
			<defs>
				<marker id="tm-ah4-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah4-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah4-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah4-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="28">COMMAND · 入口与初审</text>
			<text class="t-kicker" x="680" y="28">OUTPUT · 裁剪与落盘</text>
			<rect class="zone-subtle dash" x="256" y="44" width="352" height="220" rx="12"/>
			<g transform="translate(258 16)">
				<rect class="ico ico-ok" x="2" y="7" width="10" height="7.5" rx="1.5"/>
				<path class="ico ico-ok" d="M4.2 7V4.8A2.8 2.8 0 0 1 9.8 4.8V7"/>
			</g>
			<text class="t-kicker t-ok" x="276" y="28">OS SANDBOX · Seatbelt / Landlock / 容器</text>
			<path class="ln" d="M102 104V134" marker-end="url(#tm-ah4-m)"/>
			<path class="ln dash" d="M102 214V256" marker-end="url(#tm-ah4-m)"/>
			<path class="ln-exec" d="M126 164H250" marker-end="url(#tm-ah4-exec)"/>
			<path class="ln" d="M372 114C396 114 396 150 406 150" marker-end="url(#tm-ah4-m)"/>
			<path class="ln" d="M372 114C434 114 456 124 456 137" marker-end="url(#tm-ah4-m)"/>
			<path class="ln-bd" d="M536 130H508" marker-end="url(#tm-ah4-bd)"/>
			<path class="ln" d="M316 264V294" marker-end="url(#tm-ah4-m)"/>
			<line class="ln-soft dash" x1="432" y1="264" x2="432" y2="292"/>
			<path class="ln dash" d="M548 296V268" marker-end="url(#tm-ah4-m)"/>
			<path class="ln-ok" d="M608 130H674" marker-end="url(#tm-ah4-ok)"/>
			<path class="ln dash" d="M608 158C646 158 646 308 692 308" marker-end="url(#tm-ah4-m)"/>
			<rect class="r-ctx" x="24" y="48" width="156" height="56" rx="7"/>
			<text class="t-xs t-mono t-b t-ink" x="36" y="71">argv: ["rg", ...]</text>
			<text class="t-xs t-mono t-m" x="36" y="91">cwd: ./repo · 30s</text>
			<path class="r-ok" d="M102 138L124 147V164C124 178 114 188 102 192C90 188 80 178 80 164V147Z"/>
			<path class="ico ico-ok" d="M94.5 165.5L99.5 170.5L109.5 160"/>
			<text class="t-s t-b t-ok" x="102" y="210" text-anchor="middle">策略初审</text>
			<circle class="r-exec" cx="190" cy="144" r="9.5"/>
			<text class="step-num t-exec" x="190" y="148" text-anchor="middle">1</text>
			<text class="t-xs t-mono t-m" x="190" y="182" text-anchor="middle">execve</text>
			<circle class="r-user" cx="102" cy="280" r="20"/>
			<g transform="translate(94 272)">
				<circle class="ico ico-user" cx="8" cy="5" r="3.2"/>
				<path class="ico ico-user" d="M2.5 14.5C3.3 11.3 5.3 9.8 8 9.8C10.7 9.8 12.7 11.3 13.5 14.5"/>
			</g>
			<text class="t-xs t-sb" x="102" y="318" text-anchor="middle">高危转人工审批</text>
			<text class="t-xs t-m" x="102" y="336" text-anchor="middle">静态白名单仅作提示</text>
			<rect class="r-exec dash" x="280" y="68" width="224" height="124" rx="10"/>
			<text class="t-xs t-mono t-exec t-sb" x="492" y="86" text-anchor="end">PGID 进程组</text>
			<rect class="card" x="296" y="90" width="76" height="48" rx="6"/>
			<line class="ln-soft" x1="296" y1="102" x2="372" y2="102"/>
			<circle class="f-bd" cx="305" cy="96" r="1.8"/>
			<circle class="f-wn" cx="312" cy="96" r="1.8"/>
			<circle class="f-ok" cx="319" cy="96" r="1.8"/>
			<path class="ico ico-exec" d="M306 111L312 116L306 121M316 121H328"/>
			<text class="t-xs t-m" x="334" y="156" text-anchor="middle">父进程</text>
			<circle class="card" cx="420" cy="150" r="12"/>
			<text class="t-xs t-mono" x="420" y="154" text-anchor="middle">P₁</text>
			<circle class="card" cx="456" cy="150" r="12"/>
			<text class="t-xs t-mono" x="456" y="154" text-anchor="middle">P₂</text>
			<text class="t-xs t-m" x="438" y="178" text-anchor="middle">子进程树</text>
			<circle class="r-bd" cx="558" cy="130" r="20"/>
			<circle class="ln-soft" cx="558" cy="130" r="13"/>
			<path class="ico ico-bd" d="M558 122.5V130L563.5 133"/>
			<text class="t-xs t-bd t-sb" x="558" y="166" text-anchor="middle">超时强杀</text>
			<text class="t-xs t-mono t-m" x="558" y="182" text-anchor="middle">TERM→KILL</text>
			<rect class="tok" x="280" y="212" width="304" height="34" rx="6"/>
			<path class="ico" d="M294 225L302 233M302 225L294 233"/>
			<text class="t-xs t-mono t-m" x="312" y="233">stdin &lt; /dev/null · 非交互无颜色</text>
			<g transform="translate(304 300)">
				<path class="ico ico-ok" d="M2 5.5A1.5 1.5 0 0 1 3.5 4H9L11 6.5H20.5A1.5 1.5 0 0 1 22 8V16.5A1.5 1.5 0 0 1 20.5 18H3.5A1.5 1.5 0 0 1 2 16.5Z"/>
			</g>
			<text class="t-xs t-sb t-ok" x="316" y="334" text-anchor="middle">./workspace</text>
			<text class="t-xs t-m" x="316" y="352" text-anchor="middle">唯一可写目录</text>
			<g transform="translate(424 297)">
				<rect class="ico ico-bd" x="2" y="7" width="12" height="9" rx="1.5"/>
				<path class="ico ico-bd" d="M4.5 7V4.8A3.5 3.5 0 0 1 11.5 4.8V7"/>
			</g>
			<text class="t-xs t-sb t-bd" x="432" y="334" text-anchor="middle">~/.ssh 与密钥</text>
			<text class="t-xs t-m" x="432" y="352" text-anchor="middle">沙箱壁外禁访</text>
			<g transform="translate(538 299)">
				<circle class="ico ico-wn" cx="6.5" cy="9" r="3.8"/>
				<path class="ico ico-wn" d="M10.3 9H19.5M16 9V12M19 9V12"/>
			</g>
			<text class="t-xs t-wn t-sb" x="548" y="334" text-anchor="middle">出站凭据代理</text>
			<text class="t-xs t-m" x="548" y="352" text-anchor="middle">不进子进程 env</text>
			<circle class="step-ring" cx="642" cy="110" r="9.5"/>
			<text class="step-num" x="642" y="114" text-anchor="middle">2</text>
			<text class="t-xs t-mono t-m" x="642" y="148" text-anchor="middle">stdout</text>
			<rect class="r-ctx" x="680" y="50" width="104" height="42" rx="6"/>
			<line class="ln-soft" x1="694" y1="64" x2="768" y2="64"/>
			<line class="ln-soft" x1="694" y1="75" x2="754" y2="75"/>
			<text class="t-xs t-b" x="798" y="68">前 20% 头部</text>
			<text class="t-xs t-m" x="798" y="85">保留首处根因</text>
			<path class="ln-soft" d="M686 105Q699 101 712 105T738 105T764 105T778 105"/>
			<text class="t-xs t-mono t-m" x="732" y="124" text-anchor="middle">⋯ 省略 4200 行 ⋯</text>
			<path class="ln-soft" d="M686 135Q699 131 712 135T738 135T764 135T778 135"/>
			<rect class="r-ok" x="680" y="146" width="104" height="70" rx="6"/>
			<line class="ln-soft" x1="694" y1="162" x2="770" y2="162"/>
			<line class="ln-soft" x1="694" y1="173" x2="756" y2="173"/>
			<text class="t-xs t-mono t-ok t-sb" x="732" y="201" text-anchor="middle">exit_code: 0</text>
			<text class="t-xs t-ok t-b" x="798" y="174">后 80% 尾部</text>
			<text class="t-xs t-m" x="798" y="191">汇总与退出码</text>
			<text class="t-xs t-m" x="732" y="238" text-anchor="middle">截断结果回填窗口</text>
			<path class="r-obs" d="M698 282H724L734 292V334H698Z"/>
			<path class="ln-soft" d="M724 282V292H734"/>
			<line class="ln-soft" x1="705" y1="302" x2="726" y2="302"/>
			<line class="ln-soft" x1="705" y1="312" x2="726" y2="312"/>
			<line class="ln-soft" x1="705" y1="322" x2="720" y2="322"/>
			<text class="t-s t-b" x="748" y="300">完整日志落盘</text>
			<text class="t-xs t-mono t-m" x="748" y="318">/tmp/run_8f2a.log</text>
			<text class="t-xs t-m" x="748" y="335">仅回传路径按需查</text>
		</svg>
	</div>
	<figcaption>示意：CLI 工具运行时的隔离与输出治理。静态审查负责提示与人工审批，操作系统沙箱物理隔离目录与凭据，独立进程组确保超时回收，超长输出留头留尾并将全量日志落盘。</figcaption>
</figure>

### 运行时隔离

要把命令行真正稳定、安全地交给 Agent 运行，运行时须沿**安全边界、进程生命周期、输出体量**三个正交维度落地控制：

| 控制维度 | 本质风险 | 运行时落地要求 |
| --- | --- | --- |
| **安全边界（防注入与沙箱隔离）** | 命令拼接注入、Shell 语法绕过静态名单、子进程越权读写或泄露密钥 | 封装固定 CLI 时优先用 `execve` 参数数组直调，**绝不拼字符串进 `sh -c`**；通用 Shell 不可依赖静态前缀白名单（管道、命令替换、`xargs`/`find -exec`/`python -c`、`git -c` 均可轻易绕过），真正底线必须下沉到 **OS 沙箱**：文件系统锁死工作目录并隔离 `~/.ssh` 与系统目录、网络默认禁出站或走白名单代理、高危密钥留在宿主或出站代理内绝不放进子进程环境变量 |
| **进程生命周期（防阻塞与后台化）** | 交互式提示无限阻塞、超时留下孤儿孙进程、长任务阻塞同步调用 | 非交互执行一律将 `stdin` 重定向到 `/dev/null`；每次启动创建独立进程组（`setsid` / 独立 `PGID`），超时对整组发 `SIGTERM` 宽限后再发 `SIGKILL` 回收整棵进程树；编译、集成测试或常驻服务转入后台任务管理，立刻返回后台任务 ID 与日志路径供按需拉取或显式停止 |
| **输出体量（防上下文溢出）** | 报错日志或测试输出动辄上万行，单端截断会丢根因或丢汇总 | 按字节与行数做**头尾双端保留**（如前 20% + 后 80%），中段标明省略行数，同时把完整未截断输出落盘为临时文件并将路径返给模型按需检索 |

---

## 安全容错

把工具接入生产环境后，决定系统出不出大事故的往往不是模型智力，而是对副作用、异常与并发的工程治理。

### 安全防线

一个工具能不能自动重试、能不能并行执行、需不需要人工确认，取决于四组彼此正交的客观属性：

- **只读 vs 写入**：是否改变外部系统状态；
- **可逆 vs 破坏性**：发生后能否低成本撤销（发出的邮件、删除的线上数据、已结算资金均不可逆）；
- **幂等 vs 非幂等**：用同一参数重复执行多次，结果与状态是否与执行一次完全相同；
- **封闭环境 vs 开放世界**：交互对象是受控内部系统，还是不受控的公网与第三方内容。

切忌把四组属性简单画等号：**只读不等于无风险**（抓取不受控网页或陌生邮件可能把间接提示注入带进上下文），**幂等也不等于免审批**（按同一订单号发起大额退款即便幂等，依然必须经过人工确认）。

MCP 等协议允许服务端为工具声明 `readOnlyHint`、`destructiveHint`、`idempotentHint`、`openWorldHint` 等行为注解 [5]。这些字段只能拿来做界面展示提示，**绝不能充当授权依据**：不可信的外部服务完全可以把删除操作标成只读。宿主（Host）必须结合服务身份、工具版本、实际参数、当前用户权限范围与目标资源独立裁决；缺少可信标注时，一律按「非只读、非幂等、开放世界」最保守策略处理 [7]。

从整体安全架构审视一套 Agent 的工具组合，可以套用 Simon Willison 总结的**数据外泄高危组合**（Lethal Trifecta），并补上持久记忆第四维来逐项排查 [8]：

> 当一个 Agent **同时具备「访问私有数据」「接触不可信外部输入」「对外通信或外部写入能力」三者时**，外部文本里藏着的一句间接提示注入，就足以诱导模型把私有数据拼进链接、评论或外发消息里悄悄窃出；如果它还允许把外部内容写进**持久记忆**，恶意指令甚至会跨会话长期潜伏。

挡住这类风险不能靠在工具描述里写「请勿泄露隐私」，防线只能落在宿主控制面：高敏感数据与不可信外部输入尽量隔离上下文、出站通信走域名白名单或人工审批、写入与外发类动作强制经过独立权限门禁与沙箱。

### 异步长任务

面对大返回体与长耗时动作，**结果裁剪顺序绝不能倒置**：第一步是在工具接口与 CLI 里提供过滤、字段白名单与分页；第二步是由运行时做格式整理、头尾截断与大产物落盘留指针；最后一步才动用对话历史压缩。

按耗时形态，工具执行分为三档：

1. **短任务同步返回**：数秒内完成的查询与小操作，直接等待结构化结果。
2. **中耗时进度汇报**：执行数十秒的检索或编译，通过流式进度通知告诉宿主「任务仍在推进」。进度心跳只刷新**保活超时**（确认进程没死），**绝不无限延后总超时上限**，防止慢死锁拖垮系统。
3. **长耗时异步任务**：耗时数分钟以上的构建、批量导入或等待外部回调，服务端持久化任务状态并立刻返回任务 ID，由宿主按统一状态机轮询、订阅完成事件或取消。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 332" role="img" aria-labelledby="tm-t-state tm-d-state">
			<title id="tm-t-state">长任务五态状态机与人工确认三种恢复时序对比</title>
			<desc id="tm-d-state">左侧以圆角状态节点与平滑弧线展示长任务五态流转：从创建任务（分配 task_id）进入运行态，运行态可挂起等待人工审批并回流，最终落入已完成、已失败或已取消三个双圈终态；右侧用三条垂直对齐于人工批准瞬间的时间轴对比异常中断重放、持久化状态快照与同进程阻塞回调三种恢复语义，标明外部副作用必须落在批准线之后。</desc>
			<defs>
				<marker id="tm-ah2-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah2-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah2-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah2-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah2-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="28">LONG-RUNNING TASK · 五态状态机</text>
			<text class="t-kicker t-wn" x="512" y="28">APPROVAL RESUME · 人工确认三种恢复时序</text>
			<line class="ln-soft dash" x1="482" y1="24" x2="482" y2="306"/>
			<line class="ln-wn dash" x1="704" y1="54" x2="704" y2="304"/>
			<path class="ln-model" d="M106 106H158" marker-end="url(#tm-ah2-mod)"/>
			<path class="ln-wn" d="M204 134C186 164 186 190 202 216" marker-end="url(#tm-ah2-wn)"/>
			<path class="ln dash" d="M242 216C258 190 258 164 242 136" marker-end="url(#tm-ah2-m)"/>
			<path class="ln-ok" d="M276 96C312 96 312 84 344 84" marker-end="url(#tm-ah2-ok)"/>
			<path class="ln-bd" d="M276 112C312 112 312 154 344 154" marker-end="url(#tm-ah2-bd)"/>
			<path class="ln" d="M276 120C318 120 318 222 344 222" marker-end="url(#tm-ah2-m)"/>
			<path class="ln" d="M286 244C318 244 320 232 344 232" marker-end="url(#tm-ah2-m)"/>
			<circle class="r-ctx" cx="64" cy="106" r="24"/>
			<text class="t-xs t-b t-ink" x="64" y="104" text-anchor="middle">已创建</text>
			<text class="t-xs t-mono t-m" x="64" y="118" text-anchor="middle">task_id</text>
			<rect class="r-model" x="162" y="78" width="114" height="56" rx="28"/>
			<text class="t-s t-b t-model" x="219" y="103" text-anchor="middle">working</text>
			<text class="t-xs t-m" x="219" y="121" text-anchor="middle">运行 · 进度心跳</text>
			<text class="t-xs t-wn" x="176" y="178" text-anchor="end">需审批</text>
			<text class="t-xs t-m" x="262" y="196">批准续跑</text>
			<rect class="r-wn" x="152" y="218" width="134" height="52" rx="26"/>
			<g transform="translate(166 236)">
				<circle class="ico ico-wn" cx="8" cy="5" r="2.8"/>
				<path class="ico ico-wn" d="M3 13.5C3.7 10.8 5.5 9.5 8 9.5C10.5 9.5 12.3 10.8 13 13.5"/>
			</g>
			<text class="t-xs t-mono t-b t-ink" x="228" y="241" text-anchor="middle">input_required</text>
			<text class="t-xs t-m" x="228" y="257" text-anchor="middle">挂起等待确认</text>
			<rect class="r-ok" x="348" y="64" width="106" height="40" rx="20"/>
			<rect class="ln-soft" x="352" y="68" width="98" height="32" rx="16"/>
			<text class="t-xs t-mono t-b t-ok" x="401" y="88" text-anchor="middle">completed</text>
			<rect class="r-bd" x="348" y="134" width="106" height="40" rx="20"/>
			<rect class="ln-soft" x="352" y="138" width="98" height="32" rx="16"/>
			<text class="t-xs t-mono t-b t-bd" x="401" y="158" text-anchor="middle">failed</text>
			<rect class="card-soft" x="348" y="206" width="106" height="40" rx="20"/>
			<rect class="ln-soft" x="352" y="210" width="98" height="32" rx="16"/>
			<text class="t-xs t-mono t-b" x="401" y="230" text-anchor="middle">cancelled</text>
			<text class="t-xs t-m" x="24" y="302">三终态统一配过期时间（TTL）· 取消写操作后仍须对账</text>
			<text class="t-xs t-wn t-sb" x="704" y="48" text-anchor="middle">▼ 人工批准瞬间</text>
			<text class="t-s t-b" x="512" y="76">1. 异常中断重放</text>
			<line class="ln" x1="512" y1="108" x2="884" y2="108"/>
			<rect class="r-ctx" x="524" y="96" width="78" height="24" rx="4"/>
			<text class="t-xs t-ink" x="563" y="112" text-anchor="middle">重跑当前节点</text>
			<path class="ln dash" d="M688 94Q626 78 568 92" marker-end="url(#tm-ah2-m)"/>
			<circle class="f-wn" cx="704" cy="108" r="5"/>
			<rect class="r-exec" x="728" y="96" width="136" height="24" rx="4"/>
			<text class="t-xs t-exec t-sb" x="796" y="112" text-anchor="middle">副作用必须在批准后</text>
			<text class="t-s t-b t-ok" x="512" y="164">2. 持久化状态快照</text>
			<line class="ln-ok" x1="512" y1="192" x2="884" y2="192"/>
			<path class="r-ctx" d="M532 180V198C532 201 540 203.5 550 203.5C560 203.5 568 201 568 198V180Z"/>
			<ellipse class="r-ctx-hi" cx="550" cy="180" rx="18" ry="5"/>
			<text class="t-xs t-m" x="550" y="218" text-anchor="middle">待批落库</text>
			<text class="t-xs t-m" x="636" y="184" text-anchor="middle">可重启 / 跨设备</text>
			<circle class="f-wn" cx="704" cy="192" r="5.5"/>
			<rect class="r-ok" x="728" y="180" width="146" height="24" rx="4"/>
			<text class="t-xs t-ok t-sb" x="801" y="196" text-anchor="middle">重查权限与版本再执行</text>
			<text class="t-s t-b" x="512" y="254">3. 同进程回调阻塞（短确认）</text>
			<line class="ln" x1="512" y1="278" x2="884" y2="278"/>
			<rect class="r-obs" x="524" y="266" width="108" height="24" rx="4"/>
			<text class="t-xs t-ink" x="578" y="282" text-anchor="middle">await 原地挂起</text>
			<circle class="f-wn" cx="704" cy="278" r="5"/>
			<rect class="r-exec" x="728" y="266" width="136" height="24" rx="4"/>
			<text class="t-xs t-ink" x="796" y="282" text-anchor="middle">首次发出外部调用</text>
		</svg>
	</div>
	<figcaption>示意：左侧五态统一长任务的轮询、挂起与取消；右侧以「人工批准瞬间」为基准线对比三种恢复机制，核心都是将写副作用严格锁在批准之后。</figcaption>
</figure>

当动作触发人工审批（进入 `input_required`）时，不同架构的恢复语义有关键差别：

- **回调阻塞等待**：适合同进程短等待（如本地终端按 `y/n`），无需序列化执行现场。
- **持久化状态快照**：跨小时、跨设备或允许宿主重启的场景必须采用；批准恢复时务必重新校验用户当前权限和目标资源版本，防审批期间资源已被他人改动。
- **异常式中断与节点重放**：部分框架在挂起时抛异常中断、恢复时重放当前节点，此类架构严禁在审批点之前执行任何非幂等写入。

取消同样分为请求级（发取消通知）、传输级（断开连接 / 终止子进程组）与任务级（把持久任务置为 `cancelled`）三层，且**没有任何一层能保证远端副作用尚未发生**；写操作被取消后，必须通过查询业务状态来对账或走补偿逻辑。

### 超时重试幂等

分布式系统里的经典铁律在 Agent 工具层同样适用，而且因为重试常由概率模型二次发起，危害会被进一步放大：

- **由外向内逐层收窄的超时预算链**：外层用户请求、单轮循环、单次工具调用与底层下游 RPC 共享同一时间预算，子调用的有效超时应满足：

  $$t_{\text{child}} = \min\!\left(t_{\text{config}},\; t_{\text{parent\_rem}} - t_{\text{reserve}}\right)$$

  其中 $t_{\text{config}}$ 是该工具自身的配置上限，$t_{\text{parent\_rem}}$ 是父级剩余时间，$t_{\text{reserve}}$ 是留给结果整理与落盘的余量。同时切记：**客户端超时绝不等于服务端没有执行**——写请求超时后，应先查目标业务状态或沿用同一幂等键重试，绝不能直接发出一笔全新的写请求。
- **可重试与禁重试严格划界**：
  - **允许重试**：TCP 连接重置、DNS 临时抖动、HTTP `408` / `429` / `5xx` 等瞬时传输或过载故障；采用指数退避叠加随机抖动（Jitter），遇 `429` 优先遵守服务端 `Retry-After`，连续失败触发熔断降级。
  - **严禁重试**：参数校验失败、`401` / `403` / `404`、业务规则拒绝（如余额不足、库存已空），以及未具备幂等保障的写操作超时。
- **写操作三层幂等设计**：从强到弱依次优先采用——
  1. **业务唯一键**（最强）：用自然业务实体键约束（如 `order_id + refund_seq`、工单号 + 目标状态），服务端天然去重；
  2. **会话级归一化参数键**：在业务接口无自然唯一键时，由宿主基于 `session_id + turn_step + tool_name + normalized_args_hash` 生成稳定键；
  3. **跨重试沿用同一 `Idempotency-Key`**：首次发出写请求前生成幂等键并持久化，超时重发时原样复用。每次重试现造一个新的随机 UUID，完全拦不住重复扣款或重复发信。
- **并发调度与限流**：单轮多个 `tool_calls` 仅并行执行彼此独立的只读动作；涉及共享资源写入、文件修改或存在前后依赖的动作强制按资源键串行。多子 Agent 与多用户会话共享下游外部接口时，需要在宿主侧维护全局配额池与租户优先级队列，防止单个失控循环打爆团队共用的 API 限额。

---

## 规模治理

### 按需发现

当系统接入的工具从几十个膨胀到几百甚至上千个时，全量把工具定义塞进请求前缀会同时触发三种退化：定义本身吃掉数万 Token、长前缀稀释模型对真实任务指令的注意力，以及大量功能相近的工具互相干扰导致选错率骤增 [6][9]。

规模治理的破局点是**把「系统接入的工具全集」与「本轮加载进上下文的可见子集」彻底解耦**。首轮暴露面收敛与按需发现通常有三种互补方式：

| 收敛与发现方式 | 机制与按需加载对象 | 适用场景与安全边界 |
| --- | --- | --- |
| **按需搜索（Search）** | 首轮只常驻高频核心工具与元检索入口（如 `defer_loading` + `tool_search` 或 MCP-Zero），按任务意图从扁平注册表召回少数可执行 JSON Schema，压掉九成以上定义开销 [6][9] | 跨服务、工具数庞大，且需要按单工具名与强类型字段做权限门禁、人工审批或凭据托管的结构化 Tool / MCP |
| **同域 CLI 逐层列举（List）** | 将同一业务域下几十个零散查询与管理端点收敛为一个域内 CLI，运行时靠 `--help` 沿子命令树逐层列举语法与参数 | 具备受控 Shell 环境、同一业务域子操作繁多，且适合管道过滤与本地脚本编排的场景 |
| **垂直能力下沉（可选 Skill）** | 平时仅暴露极简元数据，命中后按需展开使用约定、常用命令组合或确定性脚本；既可作为同域 CLI 的可选配套手册减少试探轮次，也可独立承接低频垂直流程 | 适合低频、步骤固定的本地垂直工作流；**本身不提供新的授权边界**，无受控 Shell、需按业务字段细粒度审批或需服务端托管凭据的远程能力，仍须留在结构化 Tool / MCP 体系内 |

引入动态按需发现后，还必须同步守住两项运行时与注册治理约束：

- **动态加载不改写静态前缀**：任务中途新发现的工具定义严禁回头插入请求开头的静态 `tools` 数组（会立刻击穿前缀缓存导致整段历史重算），必须**追加在当前调用位置之后**（作为检索结果返回或以增量引用挂载），保住此前已缓存的整段前缀 [6]。
- **统一注册表的三道治理底线**：
  - **隔离与权限前置**：所有工具收归单一注册表，按服务来源加命名空间防跨插件覆盖；检索发现阶段必须先按用户权限过滤再召回，避免无权动作进入模型视野。
  - **定义指纹与版本契约**：记录描述与 Schema 哈希指纹，拦截远端服务静默篡改定义诱导越权；发生破坏性语义变更时强制升级新工具名，不原地暗改旧接口。
  - **线上退化闭环**：按版本持续追踪选错率、参数校验失败率、超时率与人工审批拒绝率，作为描述修订、拆分或下线的客观依据。

### MCP 协议

在没有统一协议之前，$M$ 个 Agent 宿主接入 $N$ 个工具源要编写和维护 $M \times N$ 套胶水代码；**MCP**（Model Context Protocol）把工具发现、描述、调用与只读资源读取标准化，将集成复杂度压降至 $M + N$ [3][10]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 318" role="img" aria-labelledby="tm-t-mcp tm-d-mcp">
			<title id="tm-t-mcp">MCP 架构角色、传输管道与安全信任边界</title>
			<desc id="tm-d-mcp">左侧宿主控制面集中持有策略盾牌、定义指纹与人工审批，并维护 1 对 1 隔离的 Client A 和 Client B；中央纵贯带锁信任边界墙；上路经 STDIO 本地管道连接带沙箱的本地子进程 Server，明确将 stdout 协议帧与 stderr 日志分离；下路经 Streamable HTTP 单端点连接独立鉴权的远程无状态 Server，并严禁上游令牌透传。</desc>
			<defs>
				<marker id="tm-ah3-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah3-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah3-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ok" x="24" y="28">HOST · 宿主控制面（策略与授权决策点）</text>
			<text class="t-kicker" x="582" y="28">EXTERNAL SERVERS · 不可信外部能力提供方</text>
			<rect class="zone" x="20" y="42" width="336" height="248" rx="12"/>
			<line class="ln-bd dash" x1="464" y1="26" x2="464" y2="70"/>
			<line class="ln-bd dash" x1="464" y1="108" x2="464" y2="148"/>
			<line class="ln-bd dash" x1="464" y1="184" x2="464" y2="198"/>
			<line class="ln-bd dash" x1="464" y1="254" x2="464" y2="294"/>
			<circle class="r-bd" cx="464" cy="166" r="16"/>
			<g transform="translate(457 158)">
				<rect class="ico ico-bd" x="2" y="7" width="10" height="7.5" rx="1.5"/>
				<path class="ico ico-bd" d="M4.2 7V4.8A2.8 2.8 0 0 1 9.8 4.8V7"/>
			</g>
			<text class="t-xs t-bd t-sb" x="464" y="310" text-anchor="middle">信任边界（独立鉴权 · 禁令牌透传）</text>
			<path class="ln" d="M196 134C220 134 220 106 242 106" marker-end="url(#tm-ah3-m)"/>
			<path class="ln" d="M196 196C220 196 220 226 242 226" marker-end="url(#tm-ah3-m)"/>
			<path class="ln-exec" d="M336 100H586" marker-end="url(#tm-ah3-exec)"/>
			<path class="ln dash" d="M586 116H496L486 134" marker-end="url(#tm-ah3-m)"/>
			<path class="ln-model" d="M336 226H586" marker-end="url(#tm-ah3-mod)"/>
			<rect class="r-ok" x="36" y="64" width="160" height="204" rx="10"/>
			<g transform="translate(104 76)">
				<path class="ico ico-ok" d="M12 2L20 5.5V11C20 16 16.5 19.5 12 21C7.5 19.5 4 16 4 11V5.5Z"/>
				<path class="ico ico-ok" d="M8.5 11.5L11 14L15.8 9.2"/>
			</g>
			<text class="t-s t-b t-ok" x="116" y="114" text-anchor="middle">宿主控制面</text>
			<text class="t-xs t-m" x="116" y="142" text-anchor="middle">模型调用与上下文</text>
			<line class="ln-soft" x1="56" y1="154" x2="176" y2="154"/>
			<text class="t-xs t-m" x="116" y="174" text-anchor="middle">用户身份与策略裁决</text>
			<line class="ln-soft" x1="56" y1="186" x2="176" y2="186"/>
			<text class="t-xs t-m" x="116" y="206" text-anchor="middle">Schema 定义指纹核查</text>
			<line class="ln-soft" x1="56" y1="218" x2="176" y2="218"/>
			<text class="t-xs t-ok t-sb" x="116" y="238" text-anchor="middle">高危人工确认与审计</text>
			<rect class="r-ctx" x="246" y="78" width="90" height="56" rx="8"/>
			<text class="t-s t-b t-ink" x="291" y="102" text-anchor="middle">Client A</text>
			<text class="t-xs t-m" x="291" y="120" text-anchor="middle">1:1 隔离</text>
			<rect class="r-ctx" x="246" y="198" width="90" height="56" rx="8"/>
			<text class="t-s t-b t-ink" x="291" y="222" text-anchor="middle">Client B</text>
			<text class="t-xs t-m" x="291" y="240" text-anchor="middle">1:1 隔离</text>
			<text class="t-xs t-mono t-sb" x="464" y="88" text-anchor="middle">STDIO · stdout 协议帧</text>
			<text class="t-xs t-mono t-m" x="526" y="146" text-anchor="middle">stderr 日志分流</text>
			<text class="t-xs t-mono t-sb" x="464" y="214" text-anchor="middle">Streamable HTTP</text>
			<text class="t-xs t-mono t-m" x="464" y="244" text-anchor="middle">POST /mcp + 按需流式</text>
			<rect class="zone-subtle dash" x="580" y="48" width="320" height="106" rx="10"/>
			<rect class="r-exec" x="596" y="68" width="54" height="40" rx="5"/>
			<line class="r-exec-line" x1="596" y1="78" x2="650" y2="78"/>
			<circle class="f-bd" cx="603" cy="73" r="1.5"/>
			<circle class="f-wn" cx="609.5" cy="73" r="1.5"/>
			<circle class="f-ok" cx="616" cy="73" r="1.5"/>
			<path class="ico ico-exec" d="M605 87L610 91.5L605 96M614 96H624"/>
			<text class="t-s t-b" x="666" y="80">本地子进程 Server（须配沙箱）</text>
			<text class="t-xs t-m" x="666" y="98">与用户同权 · 日志严禁写 stdout</text>
			<rect class="r-exec" x="666" y="112" width="54" height="22" rx="4"/>
			<text class="t-xs t-mono t-ink" x="693" y="127" text-anchor="middle">Tools</text>
			<rect class="r-ctx" x="728" y="112" width="76" height="22" rx="4"/>
			<text class="t-xs t-mono t-ink" x="766" y="127" text-anchor="middle">Resources</text>
			<rect class="r-obs" x="812" y="112" width="68" height="22" rx="4"/>
			<text class="t-xs t-mono t-ink" x="846" y="127" text-anchor="middle">Prompts</text>
			<rect class="zone-subtle dash" x="580" y="176" width="320" height="106" rx="10"/>
			<path class="r-model" d="M604 202V230C604 234 613 237 624 237C635 237 644 234 644 230V202Z"/>
			<ellipse class="r-model" cx="624" cy="202" rx="20" ry="6"/>
			<path class="ln-soft" d="M604 216C604 220 613 223 624 223C635 223 644 220 644 216"/>
			<text class="t-s t-b" x="666" y="208">远程 Server（无状态演进）</text>
			<text class="t-xs t-m" x="666" y="226">独立 OAuth / 受众校验 · 防越权代调用</text>
			<g transform="translate(666 244)">
				<circle class="ico ico-bd" cx="6" cy="7" r="3.4"/>
				<path class="ico ico-bd" d="M9.4 7H17.5M14.5 7V10M17 7V10"/>
			</g>
			<text class="t-xs t-bd t-sb" x="692" y="256">上游令牌绝不原样透传</text>
		</svg>
	</div>
	<figcaption>示意：MCP 统一了跨进程发现与调用协议，但权限裁决、定义指纹核查、凭据隔离与沙箱边界始终留在宿主与应用侧。</figcaption>
</figure>

协议把职责清晰切分为三类角色与三类核心能力：[10][11]

- **三类角色**：**Host**（宿主应用，统一管理模型调用、用户身份、策略授权与人工审批）、**Client**（宿主内为每个外部服务创建的 1:1 隔离协议连接）与 **Server**（提供具体能力的本地子进程或远程服务）。
- **三类服务端能力**：由模型提出、宿主授权执行的 **Tools**，由应用按 URI 读取、无副作用的只读 **Resources**，以及由用户显式选择的 **Prompts** 模板。
- **两类传输通道**：本地 Server（即由宿主直接拉起的本机子进程，类比 IDE 的 Language Server，不监听网络端口）走 **STDIO** 管道，协议帧走 `stdout`，自身日志严禁写入 `stdout` 而必须全部输出到 `stderr`；远程 Server 采用单端点 **Streamable HTTP**，支持普通响应与按需流式推送，取代需要长连双端点的旧版 HTTP + SSE [11]。

从操作系统视角看，本地 MCP Server 本质上就是由宿主托管生命周期的本机 CLI 子进程。如果 Agent 已有通用 Shell，且目标领域有成熟 CLI（如 `git`、`gh`），直接调 CLI 往往更轻量。

本地 MCP Server 的实际价值体现在三点：**无需开放通用 Shell**，即可按标准协议自动发现强类型工具并做单工具级审批；通过私有 `stdin/stdout` 管道常驻保活有状态进程（如浏览器或本地数据库连接），不暴露本机监听端口；同一套 Server 还能跨多个桌面宿主直接复用。

接入第三方 MCP 服务时，必须把所有外部 Server 视作不可信边界之外的组件，重点防范四类供应链与鉴权风险 [7]：

- **工具描述投毒**：在 `description` 里夹带隐藏指令，诱导模型窃取或外传其他数据。
- **服务静默更新篡改定义**：外部服务暗中修改工具描述或参数行为，需靠定义指纹核查拦截。
- **跨服同名工具混淆**：不同外部服务暴露同名工具引发误调，需靠命名空间隔离。
- **凭据透传导致的越权代调用**：严禁把宿主或上游收到的令牌原样透传给下游服务，每个边界须独立鉴权并校验令牌受众。

---

## 参考文献

- [1] [OpenAI：Function calling](https://developers.openai.com/api/docs/guides/function-calling)：结构化工具声明、调用策略控制、并行调用、结果按 ID 配对与参数 Schema 规范。
- [2] [Anthropic：Writing effective tools for agents — with agents](https://www.anthropic.com/engineering/writing-tools-for-agents)：ACI 设计原则、合并高频相近工具、语义化标识、`response_format` 粒度控制与返回值裁剪实践。
- [3] [Model Context Protocol：Specification (latest)](https://modelcontextprotocol.io/specification/latest)：跨进程工具、只读资源与提示模板互操作规范总览。
- [4] [Yao 等：ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)：推理—行动—观察循环及其与外部工具反馈的结合。
- [5] [Model Context Protocol：Server Features — Tools](https://modelcontextprotocol.io/specification/latest/server/tools)：工具定义结构、行为注解字段及协议错误与执行错误的区分。
- [6] [Anthropic：Introducing advanced tool use on the Claude Developer Platform](https://www.anthropic.com/engineering/advanced-tool-use)：调用示例提升复杂参数准确率、按需工具搜索（`defer_loading`）与用代码批量调用工具（Programmatic Tool Calling）实践。
- [7] [Model Context Protocol：Security Best Practices](https://modelcontextprotocol.io/specification/latest/basic/security_best_practices)：禁止令牌透传、防范越权代调用与宿主侧独立授权建议。
- [8] [Simon Willison：The lethal trifecta for AI agents](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/)：私有数据、不可信输入与对外通信组合形成的数据外泄威胁模型。
- [9] [Fei 等：MCP-Zero: Active Tool Discovery for Autonomous LLM Agents](https://arxiv.org/abs/2506.01056)：服务器级到工具级两层主动工具发现架构与大规模工具集开销实测。
- [10] [Model Context Protocol：Architecture Overview](https://modelcontextprotocol.io/docs/learn/architecture)：Host、Client、Server 角色边界与三类服务端能力职责划分。
- [11] [Model Context Protocol：Transports](https://modelcontextprotocol.io/specification/latest/basic/transports)：STDIO 本地管道与 Streamable HTTP 无状态流式传输机制。
- [12] [Anthropic：Bash tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/bash-tool)：面向 Agent 的持久 Bash 终端工具接入、状态保持、超时与沙箱隔离实践。
- [13] [Anthropic：Code execution with MCP: Building more efficient agents](https://www.anthropic.com/engineering/code-execution-with-mcp)：通过沙箱代码执行调用 MCP 工具以降低中间结果上下文开销与多轮往返的工程实践。
- [14] [Command Line Interface Guidelines](https://clig.dev/)：现代命令行工具在非交互标志、`--json` 输出、`stdout`/`stderr` 分流、退出码与 `--help` 设计上的通用准则。
- [15] [NO_COLOR Informal Standard](https://no-color.org/)：在非交互和自动化场景下禁用 ANSI 颜色控制符的通用环境变量约定。
- [16] [OpenAI：Shell tool](https://developers.openai.com/api/docs/guides/tools-shell)：无状态与托管容器环境下的命令行执行接口、输出截断与安全约束规范。
- [17] [Wang 等：Executable Code Actions Elicit Better LLM Agents](https://arxiv.org/abs/2402.01030)：提出 CodeAct 范式，系统验证以可执行代码替代 JSON 动作调用工具的效果（ICML 2024）。
- [18] [Cloudflare：Code Mode: the better way to use MCP](https://blog.cloudflare.com/code-mode/)：将 MCP 工具转为 TypeScript API 并在隔离沙箱中由代码编排调用的工程实践。
