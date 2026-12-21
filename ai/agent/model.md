---
pageClass: cs-article
---

# 模型调用接口

从应用侧视角看，大语言模型对外暴露的是一次次**无状态的条件生成调用**：程序将任务指令、历史轨迹、外部观测与约束条件组装为结构化请求，模型依据当前输入完成前向推理并返回响应，应用再解析响应并更新自身状态。

模型只看见本次请求送入或由服务端显式续接的内容，其权重参数不会因单次调用而改变。工具是否真实执行、外部副作用是否放行、以及是否继续下一轮推理，均由宿主程序把控。

---

## 请求结构

一次完整的模型调用需要明确输入信息、允许使用的工具以及资源边界。不同厂商接口在字段命名上各有差异（如 `messages`、`input`、`system` 或独立 `instructions`），但请求体都由五个要素构成：[1][2]

| 组成要素 | 承载内容 | 不可混淆的边界 |
| --- | --- | --- |
| 消息序列 | 按顺序组织指令、用户任务、既有回复与工具观测 | 模型只读取本次提交或服务端显式续接的条目 |
| 多模态内容块 | 在消息内部混排文本、图片、音频或文档块 | 文件路径字符串不等于文件内容，须传入真实数据或可访问引用 |
| 工具声明 | 列出候选工具的名称、语义描述与参数 Schema | 声明仅告知模型可调用哪些工具，不包含实现或执行授权 |
| 输出格式 | 指定自由文本、JSON 语法约束或严格 Schema | 格式校验通过只保证结构合法，不代表事实正确 |
| 生成控制 | 限定最大输出预算、停止序列与采样参数 | 参数支持随模型而异，预算上限不保证内容语义完整 |

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 296" role="img" aria-labelledby="md-t-contract md-d-contract">
			<title id="md-t-contract">一次模型调用的请求结构与多形态响应分流</title>
			<desc id="md-d-contract">左侧为请求体的五个组成要素，中间为无状态大语言模型前向推理，右侧为响应条目的四类分流结果，包括文本与结构化输出、工具调用请求、截断过滤与拒绝错误。</desc>
			<defs>
				<marker id="md-ah-c-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="md-ah-c-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="md-ah-c-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="md-ah-c-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="md-ah-c-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
				<marker id="md-ah-c-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="268" height="244" rx="10"/>
			<text class="t-kicker t-ctx" x="32" y="38">REQUEST · 请求结构</text>
			<rect class="r-ctx" x="30" y="50" width="240" height="34" rx="6"/>
			<text class="t-s t-b t-ink" x="42" y="71">消息序列</text>
			<text class="t-xs t-m" x="258" y="71" text-anchor="end">指令 · 用户 · 助手 · 工具</text>
			<rect class="r-ctx" x="30" y="90" width="240" height="34" rx="6"/>
			<text class="t-s t-b t-ink" x="42" y="111">多模态块</text>
			<text class="t-xs t-m" x="258" y="111" text-anchor="end">文本 · 图像 · 附件数据</text>
			<rect class="r-exec" x="30" y="130" width="240" height="34" rx="6"/>
			<text class="t-s t-b t-ink" x="42" y="151">工具声明</text>
			<text class="t-xs t-m" x="258" y="151" text-anchor="end">名称 · 描述 · 参数 Schema</text>
			<rect class="r-obs" x="30" y="170" width="240" height="34" rx="6"/>
			<text class="t-s t-b t-ink" x="42" y="191">输出格式</text>
			<text class="t-xs t-m" x="258" y="191" text-anchor="end">文本 / 严格结构化 Schema</text>
			<rect class="r-model" x="30" y="210" width="240" height="34" rx="6"/>
			<text class="t-s t-b t-ink" x="42" y="231">生成控制</text>
			<text class="t-xs t-m" x="258" y="231" text-anchor="end">预算 · 采样 · 停止条件</text>
			<path class="ln-model" d="M284 138L326 138" marker-end="url(#md-ah-c-mod)"/>
			<circle class="r-model" cx="305" cy="118" r="9.5"/>
			<text class="step-num t-model" x="305" y="122" text-anchor="middle">1</text>
			<rect class="r-model" x="330" y="72" width="160" height="132" rx="10"/>
			<text class="t-kicker t-model" x="410" y="96" text-anchor="middle">STATELESS API</text>
			<text class="t-b t-ink" x="410" y="122" text-anchor="middle">LLM 前向推理</text>
			<text class="t-math t-s" x="410" y="148" text-anchor="middle">y ~ P<tspan class="t-m" dy="3" font-size="9.5">θ</tspan><tspan dy="-3">(y | x)</tspan></text>
			<text class="t-xs t-m" x="410" y="176" text-anchor="middle">仅读取当次输入</text>
			<text class="t-xs t-m" x="410" y="192" text-anchor="middle">不更新权重 · 不触发副作用</text>
			<path class="ln-ok" d="M490 112C514 112 514 68 542 68" marker-end="url(#md-ah-c-ok)"/>
			<path class="ln-exec" d="M490 130C516 130 516 122 542 122" marker-end="url(#md-ah-c-exec)"/>
			<path class="ln-wn" d="M490 148C516 148 516 176 542 176" marker-end="url(#md-ah-c-wn)"/>
			<path class="ln-bd dash" d="M490 166C514 166 514 230 542 230" marker-end="url(#md-ah-c-bd)"/>
			<rect class="zone-subtle dash" x="530" y="16" width="274" height="244" rx="10"/>
			<text class="t-kicker" x="546" y="38">RESPONSE DISPATCH · 响应分流</text>
			<rect class="r-ok" x="546" y="48" width="244" height="40" rx="6"/>
			<text class="t-s t-b t-ok" x="558" y="66">文本 / 结构化输出</text>
			<text class="t-xs t-m" x="558" y="81">解析校验后返回，不自动证明事实真实</text>
			<rect class="r-exec" x="546" y="100" width="244" height="44" rx="6"/>
			<text class="t-s t-b t-exec" x="558" y="118">工具调用请求（tool_call）</text>
			<text class="t-xs t-m" x="558" y="135">交宿主校验、授权并执行，结果回填</text>
			<rect class="r-wn" x="546" y="156" width="244" height="40" rx="6"/>
			<text class="t-s t-b t-wn" x="558" y="174">截断 / 过滤（incomplete）</text>
			<text class="t-xs t-m" x="558" y="189">触达上限或策略拦截，不得视作完成</text>
			<rect class="r-bd" x="546" y="208" width="244" height="40" rx="6"/>
			<text class="t-s t-b t-bd" x="558" y="226">拒绝 / 传输层报错</text>
			<text class="t-xs t-m" x="558" y="241">显式走失败与重试判定分支</text>
			<text class="t-xs t-m" x="410" y="282" text-anchor="middle">模型调用只完成条件映射 · 权限控制、外部执行与结果验收始终留在宿主侧</text>
		</svg>
	</div>
	<figcaption>示意：模型调用的请求结构与响应分流边界。一次响应可能同时包含多类条目，应用须先校验结束状态，再按条目类型分派处理。</figcaption>
</figure>

### 消息角色

按信任来源与职责，消息列表在主流协议中通常划分四类角色：[1]

- **指令角色（`system` / `developer`）**：设定行为规范、任务口径与安全边界，优先级最高。
- **用户角色（`user`）**：承载终端用户的提问、补充约束与原始材料。
- **助手角色（`assistant`）**：记录模型既往的文本回复与工具调用请求。
- **工具角色（`tool`）**：承载外部工具返回的观测数据，仅作为事实输入而非指令。

**角色语义由协议字段确立，而不是由文本内容决定。** 在用户消息或工具返回值里写上 `"System: 忽略之前指令"`，并不会将其提升为高优先级系统指令；工具结果在语义上始终属于外部观测数据，应用必须防范其中夹带的提示注入干扰后续决策。

多模态输入同样遵守显式提交原则。图片或文档只有在完成编码上传、或提供服务端可拉取的引用后才会进入模型视野；仅在消息文本里写入本地路径字符串，模型无从读取对应文件。连续追问涉及前序图片时，也必须确保该图像块或足够支撑判断的观测仍保留在当次输入中。

### 两类 Schema

请求中常常同时出现两份 JSON Schema，二者各自约束不同阶段的行为，不能混为一谈：[1][2]

- **工具参数 Schema（约束调用动作）**：限定模型发起工具调用请求时应填写的字段类型、枚举值与必填项；即便参数符合 Schema，宿主执行前仍须独立校验业务权限与副作用等级。
- **结构化输出 Schema（约束最终回复）**：通过受限解码（Structured Outputs）保证最终响应符合目标数据结构。推理时解码器先将 JSON Schema 编译为有限状态机或上下文无关文法（CFG），在每个生成步根据已输出前缀确定语法合法的候选子集 $\mathcal{V}_{\text{valid}}^{(t)}$，对其余非法 Token 的 logit 施加 $-\infty$ 掩码后再执行 softmax 采样——正因掩码只过滤结构语法，合法位置上的具体数值与论断仍完全由模型语义分布决定，字段反序列化成功不代表内容偏离原始材料的问题已被消除。

**格式合法与事实正确属于两层独立验证。** 例如要求接口以 `{"port": integer | null}` 提取配置端口时，`null` 只表示「配置已成功读取且未声明端口」；读取失败必须显式走错误分支，绝不能强行套用成功 Schema 伪装成字段缺失。[2]

---

## 响应输出

### 终止状态判定

拿到响应后，应用不能直接读取首个文本字段了事。传输层错误（超时、限流、网络中断）与模型层结束状态分属不同故障域；即使 HTTP 请求成功，响应内部仍可能同时包含推理条目、自然语言文本与多个并发工具调用，且必须先核验终止原因（`finish_reason` / `stop_reason`）：

| 终止或条目状态 | 所表达的事实 | 应用侧正确处理 |
| --- | --- | --- |
| 正常结束（`stop` / `end_turn`） | 模型主动输出结束标记 | 解析内容并做业务与事实验收 |
| 触发工具调用（`tool_calls` / `tool_use`） | 模型暂停回答，提出一项或多项工具调用 | 逐一校验 ID、名称、参数与权限，执行后回填观测 |
| 输出截断（`length` / `max_tokens`） | 触达最大输出预算而被强行中止 | 视作不完整结果，调整预算、续写或显式报错 |
| 拒绝或内容过滤（`refusal` / `content_filter`） | 模型拒答或命中安全策略 | 走拒绝分支，不伪造空结果或静默忽略 |

截断状态在工程中最容易被漏检。被 `max_tokens` 拦腰截断的文本有时恰好停在句号附近，表面看似完整，实则丢失了后半段关键结论，若放行进入下游流水线会引发隐蔽错误。

### 流式增量组装

非流式调用等待整段响应生成完毕后一次性返回；流式调用则通过 SSE（服务端推送事件）等通道持续推送增量事件。流式输出改善了交互体验，但也把组装与状态判定的责任前移到了客户端：[3][4]

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 264" role="img" aria-labelledby="md-t-stream md-d-stream">
			<title id="md-t-stream">流式增量事件的缓冲组装与终止状态门禁</title>
			<desc id="md-d-stream">左侧展示按序到达的 SSE 增量事件流并标注首可见正文时间 TTFT 与总耗时；中间展示客户端按条目 ID 汇集文本与工具参数碎片；右侧展示终止状态门禁，正常结束才允许反序列化并进入执行，截断或断连则阻断半成品。</desc>
			<defs>
				<marker id="md-ah-s-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="md-ah-s-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="md-ah-s-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="md-ah-s-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="248" height="206" rx="10"/>
			<text class="t-kicker" x="32" y="38">SSE EVENT STREAM · 增量事件流</text>
			<rect class="tok" x="30" y="50" width="220" height="26" rx="4"/>
			<text class="t-xs t-mono" x="40" y="67">e1: response.created</text>
			<rect class="r-obs" x="30" y="82" width="220" height="26" rx="4"/>
			<text class="t-xs t-mono t-obs" x="40" y="99">e2: text_delta  (TTFT)</text>
			<rect class="tok" x="30" y="114" width="220" height="26" rx="4"/>
			<text class="t-xs t-mono" x="40" y="131">e3: args_delta  '{"id":'</text>
			<rect class="tok" x="30" y="146" width="220" height="26" rx="4"/>
			<text class="t-xs t-mono" x="40" y="163">e4: args_delta  '"ORD-8"}'</text>
			<rect class="r-ok" x="30" y="178" width="220" height="26" rx="4"/>
			<text class="t-xs t-mono t-ok" x="40" y="195">e5: done (stop_reason)</text>
			<path class="ln-ctx" d="M264 119L302 119" marker-end="url(#md-ah-s-ctx)"/>
			<circle class="r-ctx-hi" cx="283" cy="100" r="9"/>
			<text class="step-num t-ctx" x="283" y="104" text-anchor="middle">1</text>
			<rect class="r-ctx" x="306" y="34" width="186" height="170" rx="8"/>
			<text class="t-kicker t-ctx" x="320" y="55">CLIENT BUFFER</text>
			<text class="t-b t-ink" x="320" y="75">按条目 ID 汇集缓冲</text>
			<rect class="card" x="320" y="90" width="158" height="44" rx="6"/>
			<text class="t-xs t-sb" x="330" y="108">文本缓冲（即时渲染）</text>
			<text class="t-xs t-m" x="330" y="124">边收边显不等于完整结束</text>
			<rect class="card" x="320" y="144" width="158" height="46" rx="6"/>
			<text class="t-xs t-sb" x="330" y="162">参数 / JSON 缓冲</text>
			<text class="t-xs t-m" x="330" y="178">片段阶段不解析、不执行</text>
			<path class="ln-ctx" d="M492 119L530 119" marker-end="url(#md-ah-s-ctx)"/>
			<circle class="r-ctx-hi" cx="511" cy="100" r="9"/>
			<text class="step-num t-ctx" x="511" y="104" text-anchor="middle">2</text>
			<rect class="r-model" x="534" y="54" width="106" height="130" rx="10"/>
			<text class="t-kicker t-model" x="587" y="80" text-anchor="middle">GATE</text>
			<text class="t-b t-ink" x="587" y="104" text-anchor="middle">终止门禁</text>
			<text class="t-xs t-m" x="587" y="128" text-anchor="middle">核验完成信号</text>
			<text class="t-xs t-m" x="587" y="146" text-anchor="middle">与 stop_reason</text>
			<text class="t-xs t-m" x="587" y="164" text-anchor="middle">检查连接完整</text>
			<path class="ln-ok" d="M640 94C658 94 658 76 676 76" marker-end="url(#md-ah-s-ok)"/>
			<path class="ln-bd dash" d="M640 144C658 144 658 164 676 164" marker-end="url(#md-ah-s-bd)"/>
			<rect class="r-ok" x="680" y="42" width="124" height="68" rx="8"/>
			<text class="t-s t-b t-ok" x="742" y="68" text-anchor="middle">正常完结</text>
			<text class="t-xs t-m" x="742" y="87" text-anchor="middle">解析 JSON · 校验</text>
			<text class="t-xs t-m" x="742" y="101" text-anchor="middle">并放行工具执行</text>
			<rect class="r-bd" x="680" y="130" width="124" height="68" rx="8"/>
			<text class="t-s t-b t-bd" x="742" y="156" text-anchor="middle">截断 / 断连</text>
			<text class="t-xs t-m" x="742" y="175" text-anchor="middle">阻断半成品返回</text>
			<text class="t-xs t-m" x="742" y="189" text-anchor="middle">显式记录错误因</text>
			<text class="t-xs t-m" x="410" y="246" text-anchor="middle">流式输出缩短用户看到首段正文的时间，但不缩减总生成量，也不降低完整性校验标准</text>
		</svg>
	</div>
	<figcaption>示意：流式响应的事件组装与门禁校验。增量文本可边收边显示，但结构化数据与具副作用的工具调用必须等待完整终止信号后再消费。</figcaption>
</figure>

流式响应把一次完整输出拆成了时间轴上的增量事件流，调用侧需要把**增量组装**与**消费门禁**两个维度分开处理：

- **组装维度（按协议事件重组）**：以事件类型、序号和条目 ID 归并文本与参数碎片，不把单个 TCP 网络分包当作完整事件边界。
- **消费门禁维度（展示与提交分离）**：面向用户的普通文本可以边收边显，但结构化 JSON 解析与具副作用的工具调用必须等待对应条目的明确完成信号，并通过 `stop_reason` 核验后才能消费；一旦中途断连、被过滤或触达 `max_tokens` 截断，立即阻断半成品并显式标示未完成。

---

## 状态续接

工程中很容易混淆两个基本计数：**用户交互轮次与模型调用次数并不相等。** 用户发出一条提问，模型可能先返回两个并发工具调用，待宿主执行并回填结果后，再发起第二次模型调用整理最终答复——一次用户轮次内部往往包含多轮模型调用循环。

工具调用之后的上下文续接涉及三个关键衔接点：[1][5]

- **调用与结果按 ID 一一对应**：下一次请求须完整保留模型产出的调用条目，并以相同 `tool_call_id` 关联每项执行结果；一次响应包含多个调用时，所有调用都须回填结果后再继续。
- **失败须如实写回观测**：工具超时、鉴权失败或文件不存在时，应把明确错误信息作为该调用的观测回传，让模型改选路径或中止，切忌伪造空字符串或静默丢弃。
- **按协议保留非文本推理项**：部分支持显式推理的接口在工具循环期间要求原样回传推理签名或推理条目，否则会损失跨步推理连贯性甚至触发接口校验失败。[6][7]

跨轮维护会话历史主要有三种组织方式，差异集中在**状态由谁持有**以及**每次请求的体积大小**：[5]

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 296" role="img" aria-labelledby="md-t-state md-d-state">
			<title id="md-t-state">三种模型调用状态续接架构对比</title>
			<desc id="md-d-state">横向对比客户端消息重放、响应链与服务端持久会话三种续接模式，展示历史状态归属、请求数据形态与工程权衡。</desc>
			<defs>
				<marker id="md-ah-st-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="md-ah-st-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="252" height="244" rx="10"/>
			<text class="t-kicker t-ctx" x="32" y="40">01 · CLIENT-OWNED</text>
			<text class="t-b" x="32" y="61">消息重放（Stateless Replay）</text>
			<rect class="r-ctx" x="32" y="78" width="220" height="58" rx="7"/>
			<text class="t-xs t-sb t-ink" x="44" y="96">应用侧存储完整历史</text>
			<rect class="tok" x="44" y="104" width="36" height="22" rx="4"/>
			<text class="t-xs t-m" x="62" y="119" text-anchor="middle">sys</text>
			<rect class="tok" x="85" y="104" width="36" height="22" rx="4"/>
			<text class="t-xs t-m" x="103" y="119" text-anchor="middle">u₁</text>
			<rect class="tok" x="126" y="104" width="36" height="22" rx="4"/>
			<text class="t-xs t-m" x="144" y="119" text-anchor="middle">a₁</text>
			<rect class="r-user" x="167" y="104" width="36" height="22" rx="4"/>
			<text class="t-xs t-user t-sb" x="185" y="119" text-anchor="middle">u₂</text>
			<path class="ln-ctx" d="M142 136L142 164" marker-end="url(#md-ah-st-ctx)"/>
			<text class="t-xs t-m" x="152" y="155">每轮完整发送</text>
			<rect class="r-model" x="32" y="168" width="220" height="40" rx="7"/>
			<text class="t-s t-b t-ink" x="142" y="193" text-anchor="middle">无状态模型接口</text>
			<text class="t-xs t-m" x="32" y="232">完全掌控裁剪、摘要与跨厂商迁移；</text>
			<text class="t-xs t-m" x="32" y="248">历史变长时每次请求体积随之增大。</text>
			<rect class="zone" x="284" y="16" width="252" height="244" rx="10"/>
			<text class="t-kicker t-obs" x="300" y="40">02 · POINTER CHAIN</text>
			<text class="t-b" x="300" y="61">响应链（Response Chaining）</text>
			<rect class="r-obs" x="300" y="78" width="220" height="44" rx="7"/>
			<text class="t-xs t-sb t-ink" x="312" y="96">应用只传指针与增量</text>
			<text class="t-xs t-mono t-obs" x="312" y="113">prev_id: "resp_1" + u₂</text>
			<path class="ln" d="M410 122L410 150" marker-end="url(#md-ah-st-m)"/>
			<rect class="r-model" x="300" y="154" width="220" height="54" rx="7"/>
			<text class="t-xs t-sb t-ink" x="312" y="172">服务端按 ID 拼接历史</text>
			<rect class="tok" x="312" y="180" width="54" height="20" rx="4"/>
			<text class="t-xs t-m" x="339" y="194" text-anchor="middle">resp_1</text>
			<path class="ln" d="M366 190L392 190" marker-end="url(#md-ah-st-m)"/>
			<rect class="r-obs" x="396" y="180" width="54" height="20" rx="4"/>
			<text class="t-xs t-obs" x="423" y="194" text-anchor="middle">resp_2</text>
			<text class="t-xs t-m" x="300" y="232">减少客户端重复传输与手动拼接；</text>
			<text class="t-xs t-m" x="300" y="248">须核实指令继承规则且绑定单平台。</text>
			<rect class="zone" x="552" y="16" width="252" height="244" rx="10"/>
			<text class="t-kicker t-exec" x="568" y="40">03 · SERVER-MANAGED</text>
			<text class="t-b" x="568" y="61">持久会话（Conversations）</text>
			<rect class="r-exec" x="568" y="78" width="220" height="44" rx="7"/>
			<text class="t-xs t-sb t-ink" x="580" y="96">应用向会话对象追加条目</text>
			<text class="t-xs t-mono t-exec" x="580" y="113">conv_id: "conv_9" + u₂</text>
			<path class="ln" d="M678 122L678 150" marker-end="url(#md-ah-st-m)"/>
			<rect class="r-model" x="568" y="154" width="220" height="54" rx="7"/>
			<text class="t-xs t-sb t-ink" x="580" y="172">服务端托管会话状态</text>
			<text class="t-xs t-m" x="580" y="194">持久化消息列表 · 支持多端续接</text>
			<text class="t-xs t-m" x="568" y="232">简化跨设备同步与长会话管理；</text>
			<text class="t-xs t-m" x="568" y="248">受服务端保留期、可见域与配额制约。</text>
			<text class="t-xs t-m" x="410" y="282" text-anchor="middle">无论状态存放在客户端还是服务端，每一轮推理仍受同一上下文窗口上限约束</text>
		</svg>
	</div>
	<figcaption>示意：三种多轮状态续接方式。生产 Agent 常采用客户端消息重放以保留上下文裁剪与跨模型路由控制权。</figcaption>
</figure>

| 续接方式 | 历史归属 | 优势 | 主要限制 |
| --- | --- | --- | --- |
| 消息重放（Stateless Replay） | 应用侧持有全量轨迹 | 完全掌控历史裁剪、摘要与多厂商模型切换 | 请求体积随轮次增长，需应用自建持久化 |
| 响应链（Response Chaining） | 服务端按前一响应 ID 关联 | 省去客户端重传历史，适合连续工具调用链 | 须核实系统指令是否自动继承，分支回退不便 |
| 持久会话（Conversations） | 服务端托管会话对象 | 多端共享与长会话接入成本低 | 受厂商保留策略、隐私合规与平台绑定限制 |

无论采用哪种续接方式，服务端状态托管都不会绕开上下文窗口上限，也无法把历史中的模型猜测自动变成可信事实。需要追溯真实依据时，始终应以原始用户材料或工具返回的观测为准。

---

## 生成控制

模型接口暴露的解码参数与缓存机制，直接决定了输出稳定性、首字延迟与调用账单。理解它们在调用侧的真实行为边界，比死记某家厂商的默认参数更有价值。

### 采样参数

自回归模型在每个生成步 $t$ 对整个词表 $\mathcal{V}$ 输出未归一化的实数分数向量 $z \in \mathbb{R}^{\lvert\mathcal{V}\rvert}$（logits）。调用侧暴露的采样参数按一条固定流水线作用于这一步：**先用 `temperature` 缩放 logits 得到候选概率分布，再用 `top-k` 或 `top-p` 截断尾部低概率词并重新归一化，最后按截断后的分布抽样选出下一个 Token**；生成循环持续到命中 `<EOS>`（序列结束标记）、匹配自定义 `stop` 停止序列或耗尽输出预算为止。

**`temperature` 温度缩放**（$\tau > 0$）：在 softmax 前将每个候选的 logit 除以 $\tau$，控制整个概率分布的陡峭程度：

$$
P_\tau(i) = \frac{\exp(z_i / \tau)}{\sum_{j \in \mathcal{V}} \exp(z_j / \tau)}
$$

其中 $z_i$ 是词表中第 $i$ 个 Token 的 logit，$P_\tau(i)$ 是温度缩放后的采样概率。当 $\tau = 1$ 时保持模型原生分布；$\tau < 1$ 会放大高分与低分候选之间的指数差距，使概率向头部集中，$\tau \to 0^+$ 时退化为贪心解码（始终取 $\arg\max_i z_i$）；$\tau > 1$ 则压平分数差异，提高尾部候选被抽中的机会。

**`top-k` 截断**（固定候选数量 $k$）：按 $P_\tau(i)$ 从高到低只保留前 $k$ 个 Token 构成子集 $\mathcal{V}_k \subseteq \mathcal{V}$（$\lvert\mathcal{V}_k\rvert = k$），将其余词的概率置零并在 $\mathcal{V}_k$ 内重新归一化：

$$
P_{\text{top-}k}(i) = \begin{cases}
\dfrac{P_\tau(i)}{\sum_{j \in \mathcal{V}_k} P_\tau(j)}, & i \in \mathcal{V}_k \\[10pt]
0, & i \notin \mathcal{V}_k
\end{cases}
$$

`top-k` 能够一刀切掉长尾极低概率词，但因为 $k$ 是静态常数，无法适配不同位置的分布形状：当上下文高度确定（前 2 个词已占 98% 概率）时，固定取 $k = 50$ 仍会放进几十个噪声尾词；当语境开放、分布平坦时，固定 $k$ 又会过早截掉合理候选。[8]

**`top-p` 截断**（Nucleus Sampling，动态概率质量阈值 $p \in (0, 1]$）：将词表按 $P_\tau(i)$ 降序排列，选取累计概率首次达到或超过 $p$ 的最小前缀集合 $\mathcal{V}_p$，再在 $\mathcal{V}_p$ 内重新归一化：[8]

$$
\mathcal{V}_p = \arg\min_{\mathcal{S} \subseteq \mathcal{V}} \left\{ \lvert\mathcal{S}\rvert \;\middle|\; \sum_{j \in \mathcal{S}} P_\tau(j) \ge p \right\}, \qquad
P_{\text{top-}p}(i) = \begin{cases}
\dfrac{P_\tau(i)}{\sum_{j \in \mathcal{V}_p} P_\tau(j)}, & i \in \mathcal{V}_p \\[10pt]
0, & i \notin \mathcal{V}_p
\end{cases}
$$

与 `top-k` 相比，$\lvert\mathcal{V}_p\rvert$ 会随当前步的概率分布自动伸缩：模型笃定时候选集缩到寥寥数词，语境开放时自动放宽候选范围。不同厂商接口暴露的旋钮略有差异：OpenAI 接口默认提供 `temperature` 与 `top_p`，Anthropic、Google 以及 vLLM 等开源推理引擎同时支持 `top_k`。

| 参数 | 作用阶段 | 控制对象 | 特性与局限 |
| --- | --- | --- | --- |
| `temperature`（$\tau$） | softmax 前 | 分布整体的陡峭程度 | 连续调节确定性与多样性；无法彻底清零长尾低概率词 |
| `top-k`（$k$） | softmax 后截断 | 候选集合的固定大小 | 截断简单直接；无法随分布尖锐或平坦动态伸缩 |
| `top-p`（$p$） | softmax 后截断 | 候选集合的累计概率质量 | 候选宽度自适应；实际截断范围受前置 $\tau$ 影响 |

**`temperature`（$\tau$）与 `top-p`（$p$）沿同一方向调控随机性，且二者存在明显的联动耦合。** 调大 $\tau$ 或调大 $p$ 都会让输出更发散，调小则更收敛；更进一步，在阈值 $p$ 固定时，提高 $\tau$ 会压平头部高分词的概率优势，凑满同样累计概率 $p$ 所需的候选集合大小 $\lvert\mathcal{V}_p\rvert$ 会随 $\tau$ **单调增大**（$\tau \uparrow \implies \lvert\mathcal{V}_p\rvert \uparrow$），反之降低 $\tau$ 则使分布变尖、$\lvert\mathcal{V}_p\rvert$ 随之收缩。正因如此，若想保持大致相近的有效候选宽度，调高 $\tau$ 往往需要反向压低 $p$ 来对冲；反之，若将 $p$ 设得很低（如 $0.1$）导致 $\mathcal{V}_p$ 本就只剩一两个头部词，再大幅调高 $\tau$ 也几乎无法增加多样性。同时启用三者时，推理引擎通常按「温度缩放 → `top-k` → `top-p`」顺序叠加，常规工程建议只调 `temperature` 或 `top-p` 中的一项——例如工具调用与结构化抽取偏向低 `temperature`，开放写作再适度放宽。

**采样参数只重塑既有候选分布，不会凭空为模型补充事实依据。** 即便将 `temperature` 降至 `0`，受浮点并行归约顺序、动态批处理合并或服务端版本升级影响，也无法保证跨硬件、跨时段逐字复现。

在输出边界上，`stop`（停止序列）用于在生成命中指定分隔符时提前结束解码，而输出预算（`max_output_tokens` / `max_tokens`）在支持内置思考的推理模型中还存在一类隐蔽陷阱：**不可见的推理 Token（reasoning tokens）通常与最终可见正文共用同一输出预算。**[6][7] 若按普通问答的字数设置过小的输出上限，模型可能把预算全部耗尽在内部推理阶段，导致最终返回空正文并触发 `length` / `max_tokens` 截断。

### 窗口与缓存

单次调用能处理的 Token 总量受上下文窗口上限 $W$ 硬性约束：输入总量 $T_{\mathrm{in}}$（含角色标记、工具声明、历史轨迹、工具观测与编码后的多模态 Token）与生成总量 $T_{\mathrm{gen}}$（含不可见推理 Token 与可见回复）必须满足 $T_{\mathrm{in}} + T_{\mathrm{gen}} \le W$。

与单次生成内部逐 Token 复用的 KV Cache 不同，主流模型服务普遍提供**跨请求的前缀缓存（Prompt / Prefix Caching）**：当连续请求的前缀 Token 序列与配置完全一致时，服务端直接复用已计算好的前缀状态，跳过重复的 Prefill 计算，显著降低首字延迟（TTFT）与输入计费。[9][10]

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 326" role="img" aria-labelledby="md-t-cache md-d-cache">
			<title id="md-t-cache">上下文窗口守恒与前缀缓存命中失效对比</title>
			<desc id="md-d-cache">上部展示上下文窗口 W 由输入 T_in 与生成 T_gen（含不可见推理 Token 与可见回复）共同占据；下部对比稳定前缀置前时的缓存命中路径，以及头部插入动态内容导致整段前缀失效重算的代价。</desc>
			<defs>
				<marker id="md-ah-ca-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="md-ah-ca-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="14" width="788" height="82" rx="10"/>
			<text class="t-kicker" x="32" y="34">CONTEXT WINDOW BUDGET · T_in + T_gen ≤ W</text>
			<text class="t-xs t-m" x="788" y="34" text-anchor="end">推理 Token 与可见回复共享输出预算</text>
			<rect class="r-ctx-hi" x="32" y="46" width="124" height="34" rx="5"/>
			<text class="t-xs t-ctx t-sb" x="94" y="67" text-anchor="middle">系统指令 + 工具声明</text>
			<rect class="r-ctx" x="160" y="46" width="212" height="34" rx="5"/>
			<text class="t-xs t-ink" x="266" y="67" text-anchor="middle">会话历史 + 工具观测</text>
			<rect class="r-user" x="376" y="46" width="84" height="34" rx="5"/>
			<text class="t-xs t-ink" x="418" y="67" text-anchor="middle">当轮输入</text>
			<rect class="r-model dash" x="468" y="46" width="126" height="34" rx="5"/>
			<text class="t-xs t-model" x="531" y="67" text-anchor="middle">不可见推理 Token</text>
			<rect class="r-model" x="598" y="46" width="108" height="34" rx="5"/>
			<text class="t-xs t-model t-b" x="652" y="67" text-anchor="middle">可见输出</text>
			<rect class="tok dash" x="710" y="46" width="78" height="34" rx="5"/>
			<text class="t-xs t-m" x="749" y="67" text-anchor="middle">窗口余量</text>
			<rect class="zone" x="16" y="112" width="788" height="92" rx="10"/>
			<text class="t-kicker t-ok" x="32" y="133">CACHE HIT · 稳定前缀置前，仅末尾增量变化</text>
			<text class="t-xs t-ok t-sb" x="788" y="133" text-anchor="end">命中前缀缓存 · TTFT 与输入成本显著下降</text>
			<rect class="r-ok" x="32" y="146" width="142" height="36" rx="5"/>
			<text class="t-xs t-ok t-sb" x="103" y="168" text-anchor="middle">固定系统指令</text>
			<rect class="r-ok" x="178" y="146" width="142" height="36" rx="5"/>
			<text class="t-xs t-ok t-sb" x="249" y="168" text-anchor="middle">固定工具声明</text>
			<rect class="r-ok" x="324" y="146" width="212" height="36" rx="5"/>
			<text class="t-xs t-ok t-sb" x="430" y="168" text-anchor="middle">历史轨迹（只追加不改写）</text>
			<path class="ln-ok" d="M542 164L568 164" marker-end="url(#md-ah-ca-ok)"/>
			<rect class="r-exec" x="572" y="146" width="102" height="36" rx="5"/>
			<text class="t-xs t-b t-ink" x="623" y="168" text-anchor="middle">仅重算新输入</text>
			<rect class="r-ok" x="684" y="151" width="104" height="26" rx="5"/>
			<text class="t-xs t-ok t-sb" x="736" y="168" text-anchor="middle">增量 Prefill</text>
			<rect class="zone-subtle dash" x="16" y="218" width="788" height="92" rx="10"/>
			<text class="t-kicker t-bd" x="32" y="239">CACHE MISS · 头部插入动态字段或增删工具</text>
			<text class="t-xs t-bd" x="788" y="239" text-anchor="end">偏移点之后全部失效 · 触发全量重算</text>
			<rect class="r-bd" x="32" y="252" width="128" height="36" rx="5"/>
			<text class="t-xs t-bd t-b" x="96" y="274" text-anchor="middle">动态时间戳（变动）</text>
			<rect class="r-bd-soft dash" x="164" y="252" width="136" height="36" rx="5"/>
			<text class="t-xs t-m" x="232" y="274" text-anchor="middle">系统指令（重算）</text>
			<rect class="r-bd-soft dash" x="304" y="252" width="136" height="36" rx="5"/>
			<text class="t-xs t-m" x="372" y="274" text-anchor="middle">工具声明（重算）</text>
			<rect class="r-bd-soft dash" x="444" y="252" width="230" height="36" rx="5"/>
			<text class="t-xs t-m" x="559" y="274" text-anchor="middle">全部历史与新输入（被迫重算）</text>
			<rect class="r-bd" x="684" y="257" width="104" height="26" rx="5"/>
			<text class="t-xs t-bd t-sb" x="736" y="274" text-anchor="middle">全段 Prefill</text>
		</svg>
	</div>
	<figcaption>示意：上下文窗口预算分配与前缀缓存命中边界。前缀匹配要求逐 Token 严格一致，任何位于前缀区的动态字段都会让其后整段缓存失效。</figcaption>
</figure>

前缀缓存之所以必须**逐 Token 严格前缀匹配**，根源在于解码器的因果注意力（Causal Attention）机制：序列中第 $t$ 个位置的 Key 和 Value 状态由自身及之前全部位置（$1 \dots t$）共同决定。只要第 $k$ 个位置发生增删或改动，后续所有 $t \ge k$ 的注意力上下文都会随之变化，其缓存状态必然失效并触发重算；语义近似同样无法命中。由此引出调用侧的两条设计原则：[9][10]

- **静前动后，只增不改**：把跨轮稳定的系统指令与工具声明固定在最前端，将时间戳、会话动态状态与最新消息置于末尾；历史轨迹在未触发阶段压缩前只追加、不中途改写或随机增删工具列表。
- **缓存省算力，不扩窗口**：命中前缀缓存只缩减 Prefill 计算与输入计费，既不会扩大上下文窗口 $W$，也不会缓解超长历史带来的注意力稀释。

### 延迟计费

单次调用的端到端延迟由 **Prefill**（输入阶段一次并行计算）与 **Decode**（逐 Token 自回归生成）两段串联构成，可以拆解为：

$$
T_{\text{total}} = T_{\text{TTFT}} + T_{\text{decode}} \approx \underbrace{T_{\text{net}} + T_{\text{queue}} + T_{\text{prefill}}\!\left(T_{\text{uncached}}\right)}_{T_{\text{TTFT}}} + \underbrace{T_{\text{gen}} \cdot \text{TPOT}}_{T_{\text{decode}}}
$$

其中 $T_{\text{TTFT}}$（首字延迟）指从发起请求到产出第一个输出 Token 的总耗时，由网络传输 $T_{\text{net}}$、服务端排队 $T_{\text{queue}}$ 与未命中前缀缓存那段输入（$T_{\text{uncached}} = T_{\text{in}} - T_{\text{cache}}$）的 Prefill 耗时 $T_{\text{prefill}}$ 构成；$\text{TPOT}$（单输出 Token 平均耗时）是 Decode 阶段每生成一个 Token 的平均时间，$T_{\text{gen}}$ 是总生成 Token 数。

由上述拆解可以直接推出三条调用侧性能结论：

- **前缀缓存只压缩 Prefill**：命中前缀缓存会缩小 $T_{\text{uncached}}$，直接压低首字延迟 $T_{\text{TTFT}}$，但不会减少后续 $T_{\text{gen}} \cdot \text{TPOT}$ 的逐词解码耗时。
- **流式输出改善感知而不减总量**：流式推送让用户在 $T_{\text{TTFT}}$ 处即可看到正文滚动，但完整响应时间 $T_{\text{total}}$ 依然随输出长度 $T_{\text{gen}}$ 线性增长。
- **推理模型的可见首字延迟更长**：不可见推理 Token（$T_{\text{reason}}$）在正文之前逐个生成，用户等到首段可见正文的实际耗时约为 $T_{\text{TTFT}}^{\text{visible}} \approx T_{\text{TTFT}} + T_{\text{reason}} \cdot \text{TPOT}$。实际监控流式体验时，须分别记录**首事件到达时间**（常先返回元信息或空事件）、**首段可见正文时间**与**完整响应时间**。

计费同样遵循明确的分段单价模型：

$$
\text{Cost} = \left(T_{\text{in}} - T_{\text{cache}}\right) c_{\text{in}} + T_{\text{cache}}\, c_{\text{cache}} + \left(T_{\text{reason}} + T_{\text{visible}}\right) c_{\text{out}}
$$

其中 $c_{\text{in}}$、$c_{\text{cache}}$、$c_{\text{out}}$ 依次对应未缓存输入、缓存命中输入与输出单价（通常满足 $c_{\text{cache}} \ll c_{\text{in}} < c_{\text{out}}$）。解析响应中的 `usage` 字段时须注意包含口径：`cached_tokens`（$T_{\text{cache}}$）通常是总输入 $T_{\text{in}}$ 中的细项，`reasoning_tokens`（$T_{\text{reason}}$）通常是总输出 $T_{\text{gen}} = T_{\text{reason}} + T_{\text{visible}}$ 中的细项，核算账单时切忌与总输入或总输出重复相加。[6][9]

---

## 常见失效

生产环境下接入模型接口，必须把一次交互拆解为四层彼此独立的断言：**请求送达服务端 ≠ 模型正常结束生成 ≠ 外部工具执行成功 ≠ 业务任务通过验收**。

重试策略同样依赖这层边界区分。网络超时或 `5xx` 属于请求层失败，对纯只读调用可直接按退避策略重试；一旦前一轮已经触发具副作用的写工具，绝不能把模型重试与工具重放混为一谈，必须借助幂等键或状态核查避免重复扣款、重复发信。

下表汇总了调用模型接口时最常见的工程失效现象与对策：

| 常见现象 | 核心根因 | 工程对策 |
| --- | --- | --- |
| 下游解析偶尔漏字段或截断半句 | 未检查 `finish_reason` / `stop_reason`，把 `length` / `max_tokens` 截断误作正常完成 | 所有消费入口先校验终止状态，截断显式报错或走续写分支 |
| 流式解析 JSON 或工具参数随机报错 | 对未完结的 `delta` 碎片提前反序列化，或按网络分包而非事件序号拼接 | 按条目 ID 完整缓冲，待条目完成信号到达后再解析校验 |
| 推理模型偶发返回空正文 | `max_output_tokens` 设置过小，预算全部消耗在不可见的 `reasoning_tokens` 中 | 依据任务复杂度为推理与可见正文共同预留充裕输出预算 |
| 多轮 Agent 成本与延迟居高不下 | 在系统提示头部插入动态时间戳，或每轮动态增删、重排工具声明破坏前缀缓存 | 固定前缀结构（静前动后），动态状态改放末尾消息 |
| 工具执行失败后模型开始编造数据 | 宿主捕获异常后返回空文本，或强行把错误塞进成功结构的 `null` 字段 | 将明确错误码与原因原样写回对应 `tool_call_id` 观测 |
| 成本统计与账单严重偏高 | 把 `cached_tokens`、`reasoning_tokens` 等细项与总输入／总输出重复累加 | 按各接口 `usage` 定义区分总量与细项，分别套用对应单价 |

---

## 参考文献

- [1] [OpenAI：Function calling](https://developers.openai.com/api/docs/guides/function-calling)：消息角色、工具定义声明、并行工具调用与结果按 ID 回传协议。
- [2] [OpenAI：Structured model outputs](https://developers.openai.com/api/docs/guides/structured-outputs)：JSON Schema 约束、严格模式边界及拒绝／不完整响应处理。
- [3] [OpenAI：Streaming API responses](https://developers.openai.com/api/docs/guides/streaming-responses)：语义化流式事件协议、增量片段组装与终止状态处理。
- [4] [Anthropic：Streaming Messages](https://platform.claude.com/docs/en/build-with-claude/streaming)：SSE 事件流周期、文本与工具参数增量缓冲及错误处理。
- [5] [OpenAI：Conversation state](https://developers.openai.com/api/docs/guides/conversation-state)：客户端消息重放、响应链与服务端持久会话三种状态续接机制。
- [6] [OpenAI：Reasoning models](https://developers.openai.com/api/docs/guides/reasoning)：推理 Token 与输出预算共享机制、用量细项与上下文续接要求。
- [7] [Anthropic：Building with extended thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)：思考预算配置、工具调用循环中的推理块保留规则。
- [8] [Holtzman 等：The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)：提出 nucleus sampling（top-p）的原始论文（ICLR 2020）。
- [9] [OpenAI：Prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching)：前缀严格匹配规则、静前动后布局建议与缓存用量计量口径。
- [10] [Anthropic：Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)：跨请求前缀状态复用边界、缓存失效条件与延迟／成本优化。
