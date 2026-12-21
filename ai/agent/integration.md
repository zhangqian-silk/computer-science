---
pageClass: cs-article
---

# Agent 工程接入

把一个能跑通演示的 Agent 真正接进业务应用、桌面编辑器或后台调度系统，难题往往不在模型本身，而在模型之外的整套 **Harness**（外层运行时框架）与边界治理：宿主怎么提交任务、怎么实时接住流式进展与双向审批、断线或换模型后怎么不重做已发生的外部动作，以及怎么把文件系统、网络和凭据死死锁在可控范围内 [1][2]。

工程接入的第一步，是把混成一团的「调 Agent」拆成五层正交职责——**模型生成、Runtime / Harness、应用协议、通信通道与资源隔离**。编程类 Agent（Coding Agent）只是带文件编辑和终端工具的一个子类；面向工单、文档、数据或审批的通用业务 Agent，同样遵循这套接入模型。

---

## 分层架构

### 协议与边界

SDK 常把中间几层打包在一起，而资源隔离则横跨运行时与它派生的全部子进程：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 368" role="img" aria-labelledby="ig-t-stack ig-d-stack">
			<title id="ig-t-stack">Agent 工程接入的五层职责与三类调用方向</title>
			<desc id="ig-d-stack">左侧以架构剖面展示五层正交职责：自上而下依次为模型接口、Runtime Harness、应用协议与通信通道四层，外侧与底侧由第 5 层带锁资源隔离壳包裹运行时及派生子进程；右侧用真实角色物象对照三类调用方向：宿主窗口与 Agent 双环双向接入、Agent 与外部工具服务单向 MCP 扩展、双 Agent 委派但共享底层 3D 圆柱资源。</desc>
			<defs>
				<marker id="ig-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-exec" x="24" y="28">FIVE RESPONSIBILITIES · 四层协议栈 + 横跨包裹的资源隔离边界</text>
			<text class="t-kicker" x="572" y="28">THREE DIRECTIONS · 三类调用方向</text>
			<line class="ln-soft dash" x1="546" y1="22" x2="546" y2="346"/>
			<rect class="zone-subtle dash" x="24" y="106" width="500" height="238" rx="14"/>
			<g transform="translate(42 314)">
				<rect class="ico ico-ok" x="2" y="6" width="10" height="8" rx="1.8"/>
				<path class="ico ico-ok" d="M4.2 6V4.2A2.8 2.8 0 0 1 9.8 4.2V6"/>
			</g>
			<text class="t-xs t-b t-ok" x="62" y="325">5. 资源隔离壳</text>
			<text class="t-xs t-m" x="156" y="325">锁死文件 · 网络 · 凭据 · 子进程（沙箱 · 容器 · microVM）</text>
			<rect class="r-model" x="42" y="46" width="464" height="46" rx="8"/>
			<circle class="card" cx="68" cy="69" r="11"/>
			<text class="step-num t-model" x="68" y="73" text-anchor="middle">1</text>
			<text class="t-s t-b t-ink" x="92" y="65">模型接口</text>
			<text class="t-xs t-m" x="92" y="82">接收上下文，产出回复或调用请求（无外部副作用）</text>
			<rect class="r-exec" x="42" y="122" width="464" height="50" rx="8"/>
			<circle class="card" cx="68" cy="147" r="11"/>
			<text class="step-num t-exec" x="68" y="151" text-anchor="middle">2</text>
			<text class="t-s t-b t-exec" x="92" y="143">Runtime / Harness</text>
			<text class="t-xs t-m" x="92" y="160">维护执行循环 · 装配上下文 · 落权限审批与预算</text>
			<rect class="r-ctx" x="42" y="186" width="464" height="48" rx="8"/>
			<circle class="card" cx="68" cy="210" r="11"/>
			<text class="step-num t-ctx" x="68" y="214" text-anchor="middle">3</text>
			<text class="t-s t-b t-ink" x="92" y="206">应用协议</text>
			<text class="t-xs t-m" x="92" y="223">定义会话 · 事件 · 审批与取消（JSON-RPC / ACP / 原生协议）</text>
			<rect class="r-obs" x="42" y="248" width="464" height="48" rx="8"/>
			<circle class="card" cx="68" cy="272" r="11"/>
			<text class="step-num t-obs" x="68" y="276" text-anchor="middle">4</text>
			<text class="t-s t-b t-ink" x="92" y="268">通信通道</text>
			<text class="t-xs t-m" x="92" y="285">搬运字节与分帧（stdio · HTTP/SSE · WebSocket · PTY）</text>
			<path class="ln-soft" d="M274 92V118" marker-end="url(#ig-ah-m)"/>
			<path class="ln-soft" d="M274 172V182"/>
			<path class="ln-soft" d="M274 234V244"/>
			<rect class="zone" x="572" y="46" width="324" height="90" rx="10"/>
			<text class="t-xs t-b t-model" x="588" y="68">宿主 ↔ Agent · 主接入面</text>
			<rect class="r-user" x="590" y="80" width="58" height="38" rx="6"/>
			<line class="ln-soft" x1="590" y1="91" x2="648" y2="91"/>
			<text class="t-xs t-sb t-ink" x="619" y="109" text-anchor="middle">宿主</text>
			<path class="ln-model" d="M654 94H734" marker-end="url(#ig-ah-mod)"/>
			<path class="ln-model dash" d="M734 106H654" marker-end="url(#ig-ah-mod)"/>
			<text class="t-xs t-model" x="694" y="88" text-anchor="middle">流式 / 审批</text>
			<circle class="r-model" cx="764" cy="99" r="20"/>
			<text class="t-xs t-b t-ink" x="764" y="103" text-anchor="middle">Agent</text>
			<text class="t-xs t-m" x="840" y="95" text-anchor="middle">ACP / 原生 RPC</text>
			<text class="t-xs t-m" x="840" y="111" text-anchor="middle">远程任务 API</text>
			<rect class="zone" x="572" y="150" width="324" height="86" rx="10"/>
			<text class="t-xs t-b" x="588" y="172">Agent ↔ 工具服务 · 能力扩展</text>
			<circle class="r-model" cx="614" cy="204" r="19"/>
			<text class="t-xs t-sb t-ink" x="614" y="208" text-anchor="middle">Agent</text>
			<path class="ln" d="M638 204H712" marker-end="url(#ig-ah-m)"/>
			<text class="t-xs t-mono t-b" x="675" y="196" text-anchor="middle">MCP</text>
			<rect class="r-exec" x="718" y="186" width="66" height="36" rx="7"/>
			<text class="t-xs t-sb t-ink" x="751" y="208" text-anchor="middle">工具服务</text>
			<text class="t-xs t-m" x="842" y="200" text-anchor="middle">发现与调用工具</text>
			<text class="t-xs t-m" x="842" y="216" text-anchor="middle">非会话协议</text>
			<rect class="zone" x="572" y="250" width="324" height="94" rx="10"/>
			<text class="t-xs t-b" x="588" y="272">Agent ↔ Agent · 任务委派与共享冲突</text>
			<circle class="r-model" cx="614" cy="306" r="18"/>
			<text class="t-xs t-sb t-ink" x="614" y="310" text-anchor="middle">主</text>
			<path class="ln" d="M636 306H676" marker-end="url(#ig-ah-m)"/>
			<circle class="r-model" cx="698" cy="306" r="18"/>
			<text class="t-xs t-sb t-ink" x="698" y="310" text-anchor="middle">子</text>
			<path class="ln-bd dash" d="M626 322C656 334 734 334 762 320" marker-end="url(#ig-ah-bd)"/>
			<path class="ln-bd dash" d="M718 306H756" marker-end="url(#ig-ah-bd)"/>
			<path class="r-bd" d="M764 294V322C764 326 778 329 794 329C810 329 824 326 824 322V294Z"/>
			<ellipse class="r-bd" cx="794" cy="294" rx="30" ry="6"/>
			<text class="t-xs t-bd t-sb" x="794" y="316" text-anchor="middle">共享库</text>
			<text class="t-xs t-m" x="862" y="302" text-anchor="middle">独立窗口</text>
			<text class="t-xs t-bd t-sb" x="862" y="318" text-anchor="middle">≠ 写隔离</text>
		</svg>
	</div>
	<figcaption>示意：换传输通道不应改变业务语义，换运行时却必须重核工具、审批与恢复边界；接入选型前先分清属于哪条调用方向。</figcaption>
</figure>

把方向分清楚能避免最常见的协议错配：

- **宿主 ↔ Agent**：使用原生 RPC、远程任务接口或 **ACP**（Agent Client Protocol，面向编辑器与 Coding Agent 的会话协议）[3]。
- **Agent ↔ 工具服务**：使用 **MCP**（Model Context Protocol）[4]。
- **Agent ↔ Agent**：重点防范「独立窗口共享同一份外部文件或数据库」引起的并发写冲突。

### Harness 原则

在接入具体业务前，还应先用「**任务清晰度 × 验证自动化程度**」把需求落位：软件工程之所以最早跑通自主 Coding Agent，核心在于编译器、类型系统、测试套件和 Git 天然构成了极强的自动验证与回滚基础设施。任何业务接入都应尽量把任务推向「目标明确、可自动验收」象限，守住四条 Harness 工程原则 [2][5]：

- **可执行约束优先于提示词**：凡是能靠代码校验、类型检查或权限规则拦死的边界，不只靠文字叮嘱。
- **优先投资自动验证**：用确定性测试、断言或状态回查替代人工目测验收。
- **反馈快、静、准**：把自动化校验反馈做成响应快、通过时安静、失败时精准给出修复指引。
- **同时检查结果与过程**：防止「删掉测试让构建通过」这类绕过验收的作弊行为。

---

## 接入选型

决定选型的不是接口名字，而是四个硬问题：**能不能接住中途审批、有没有明确的任务终态事件、断线后能不能恢复会话、取消能不能传到底层进程组。**

| 接入方式 | 状态与控制力 | 主要工程代价 | 适用条件 |
| --- | --- | --- | --- |
| 模型接口 + 自建 Harness | 工具、审批、预算、持久化与恢复全由自己掌控 | 必须自行补齐安全边界、重试幂等与故障恢复 [1] | 现有运行时不满足自有业务约束 |
| SDK 集成 | 类型化方法、回调或事件流；上限取决于底层运行时 | 省掉协议编解码，受语言与版本耦合限制 | 语言栈匹配，所需控制点均已暴露 |
| 远程任务接口（API） | 提交异步任务、查状态、订阅流、补输入与取消 | 服务端托管执行环境；需管鉴权、重试去重与结果留存 | 后台长任务、多语言业务服务 |
| 非交互式 CLI（Headless CLI） | 拉起子进程读结构化输出；续跑与审批看产品支持度 | 上手极快；需自管子进程生命周期、分帧与版本兼容 | CI、批处理、非交互流水线 |
| 产品原生 RPC | 直达该产品独有的会话、流式事件与审批方法 | 能力最全，但强绑定单一产品的方法集合 | 深度绑定单一运行时的桌面或平台集成 |
| ACP 等开放会话协议 | 统一初始化协商、会话与权限请求接口 [3] | 降低多编辑器 / 多 Agent 适配成本；独有能力需降级处理 | 代码编辑器与多种 Coding Agent 互操作 |
| PTY（伪终端） | 读写终端字节流；任务状态常需从画面启发式推断 | 不挑接口但极其脆弱：受光标重绘与界面改版影响大 | 毫无结构化接口，或产品本就要嵌入真实终端 |

选型补充两条实操细节：第一，适配器只能映射底层已暴露的能力，底层没给取消传播或审批回调，套壳协议变不出来；第二，给程序调的 CLI 应提供非交互模式、结构化输出与清晰退出码，缺参数立刻报错退出而不停在交互提示上。复杂终端界面（TUI）频繁局部重绘，剥离 ANSI 转义码往往还原不出真实画面，且长驻 TUI 做完一轮活未必退出进程。

---

## 流式容错

### 协议与崩溃恢复

工程上必须将**单次请求、单个任务、整个会话**拆开编号。若用 **JSON-RPC 2.0** 封装消息，带 `id` 的 `request` 必有响应，不带 `id` 的 `notification` 不回响应，取消只是应用层动作 [6]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 392" role="img" aria-labelledby="ig-t-life ig-d-life">
			<title id="ig-t-life">宿主会话审批回路与动作执行持久化顺序</title>
			<desc id="ig-d-life">上半部分以宿主与 Agent 双泳道时序轨道展示初始化握手、建或续会话、连续斜向流式事件、双向参数绑定审批回环与明确终态收口；下半部分以持久化时间轴展示请求校验、授权落库、受限执行产生副作用与持久化回执四步，并在执行与落盘回执之间撕出醒目的故障窗口裂隙，强调崩溃恢复必须先查外部真实状态或走幂等对账。</desc>
			<defs>
				<marker id="ig-ah2-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah2-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah2-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah2-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="28">SESSION &amp; APPROVAL · 宿主与 Agent 双向流式时序</text>
			<rect class="r-user" x="24" y="48" width="84" height="34" rx="6"/>
			<text class="t-xs t-b t-ink" x="66" y="69" text-anchor="middle">宿主 Host</text>
			<circle class="r-model" cx="66" cy="144" r="19"/>
			<text class="t-xs t-b t-ink" x="66" y="148" text-anchor="middle">Agent</text>
			<line class="ln-soft" x1="116" y1="65" x2="884" y2="65"/>
			<line class="ln-soft" x1="116" y1="144" x2="884" y2="144"/>
			<path class="ln" d="M162 71V136" marker-end="url(#ig-ah2-m)"/>
			<path class="ln dash" d="M180 138V73" marker-end="url(#ig-ah2-m)"/>
			<text class="t-xs t-sb" x="171" y="54" text-anchor="middle">① 初始化握手</text>
			<text class="t-xs t-m" x="171" y="168" text-anchor="middle">版本 · 认证 · 能力</text>
			<path class="ln" d="M306 71V136" marker-end="url(#ig-ah2-m)"/>
			<text class="t-xs t-sb" x="306" y="54" text-anchor="middle">② 建 / 续会话</text>
			<text class="t-xs t-m" x="306" y="168" text-anchor="middle">绑定范围与配置</text>
			<path class="ln" d="M412 138L438 73" marker-end="url(#ig-ah2-m)"/>
			<path class="ln" d="M446 138L472 73" marker-end="url(#ig-ah2-m)"/>
			<path class="ln" d="M480 138L506 73" marker-end="url(#ig-ah2-m)"/>
			<text class="t-xs t-sb" x="460" y="54" text-anchor="middle">③ 流式增量推送</text>
			<text class="t-xs t-m" x="460" y="168" text-anchor="middle">文本与工具交错到达</text>
			<path class="ln-wn" d="M614 138V73" marker-end="url(#ig-ah2-wn)"/>
			<circle class="r-wn" cx="652" cy="65" r="18"/>
			<g transform="translate(644 57)">
				<circle class="ico ico-wn" cx="8" cy="5" r="3"/>
				<path class="ico ico-wn" d="M2.5 14C3.2 11.2 5.3 9.8 8 9.8C10.7 9.8 12.8 11.2 13.5 14"/>
			</g>
			<path class="ln-wn" d="M690 71V136" marker-end="url(#ig-ah2-wn)"/>
			<text class="t-xs t-b t-wn" x="652" y="38" text-anchor="middle">④ 双向审批（绑定当次参数）</text>
			<text class="t-xs t-wn" x="652" y="168" text-anchor="middle">挂起等待 · 批准后再执行</text>
			<circle class="card" cx="834" cy="144" r="12"/>
			<rect class="f-mut" x="829" y="139" width="10" height="10" rx="1.5"/>
			<path class="ln" d="M834 128V73" marker-end="url(#ig-ah2-m)"/>
			<text class="t-xs t-sb" x="834" y="54" text-anchor="middle">⑤ 明确终态</text>
			<text class="t-xs t-m" x="834" y="172" text-anchor="middle">取消须确认停稳</text>
			<line class="ln-soft dash" x1="24" y1="192" x2="896" y2="192"/>
			<text class="t-kicker t-bd" x="24" y="218">EXECUTION &amp; DURABILITY · 单次外部动作持久化顺序与故障窗口</text>
			<path class="ln" d="M168 272H214" marker-end="url(#ig-ah2-m)"/>
			<path class="ln-exec" d="M372 272H418" marker-end="url(#ig-ah2-exec)"/>
			<path class="ln-bd dash" d="M562 272H730" marker-end="url(#ig-ah2-bd)"/>
			<rect class="r-ctx" x="24" y="242" width="140" height="60" rx="8"/>
			<text class="t-s t-b t-ink" x="94" y="267" text-anchor="middle">01 请求校验</text>
			<text class="t-xs t-m" x="94" y="286" text-anchor="middle">无副作用 · 可重生成</text>
			<rect class="r-obs" x="220" y="242" width="148" height="60" rx="8"/>
			<text class="t-s t-b t-ink" x="294" y="267" text-anchor="middle">02 授权并落库</text>
			<text class="t-xs t-m" x="294" y="286" text-anchor="middle">恢复前重验权限版本</text>
			<rect class="r-exec" x="424" y="242" width="134" height="60" rx="8"/>
			<text class="t-s t-b t-ink" x="491" y="267" text-anchor="middle">03 受限执行</text>
			<text class="t-xs t-exec" x="491" y="286" text-anchor="middle">外部副作用落地</text>
			<rect class="r-bd-soft dash" x="580" y="236" width="134" height="72" rx="10"/>
			<text class="t-xs t-b t-bd" x="647" y="260" text-anchor="middle">⚡ 故障窗口</text>
			<text class="t-xs t-m" x="647" y="286" text-anchor="middle">已发生 · 无本地回执</text>
			<path class="r-ok" d="M742 252V294C742 299 774 303 814 303C854 303 886 299 886 294V252Z"/>
			<ellipse class="r-ok" cx="814" cy="252" rx="72" ry="10"/>
			<text class="t-s t-b t-ink" x="814" y="278" text-anchor="middle">04 持久化回执</text>
			<text class="t-xs t-m" x="814" y="294" text-anchor="middle">日志与产物索引</text>
			<path class="ln-bd" d="M647 310V344H491V306" marker-end="url(#ig-ah2-bd)"/>
			<text class="t-xs t-b t-bd" x="569" y="368" text-anchor="middle">崩溃恢复：先查外部真实状态或幂等对账，绝不盲目重跑</text>
		</svg>
	</div>
	<figcaption>示意：审批结果必须绑定当次参数，绝不能授权后静默换参；崩溃恢复先查外部真实状态，不凭本地缺回执盲目重跑。</figcaption>
</figure>

### 超时与断流接管

生产流式接入按「传输分帧 → 超时识死 → 断流恢复 → 跨商接管」四个故障环节逐层兜底：

| 故障环节 | 本质风险 | 工程兜底 |
| --- | --- | --- |
| **传输分帧与限流** | 跨包粘帧、stdout 混入日志污染协议、下游慢消费耗尽内存 | 按行切分的 **JSONL / NDJSON** 跨读缓冲并限制单条大小，EOF 残余字节仅在完整合法时接收；子进程严守 stdout 跑协议、stderr 打日志；下游配防积压有界队列 |
| **三层超时识死** | 只设连接超时抓不住「连接活着但不再吐字节」的假死，或把深度思考误判卡死 | 同时配**连接超时、读取空闲超时和总时限**，并结合模型思考增量或心跳区分正常推理与真卡死 |
| **断流截断恢复** | 工具参数停在 `{"city":"东` 半截时，硬做续写闭合易补成语法合法但语义错乱的参数 | 长正文断流可按需续写，但半截工具参数严禁硬补闭合，必须留档并整步重新解析或重生成 |
| **中立轨迹跨商接管** | 主模型过载切去另一家模型时，各厂商私有推理字段与格式互不兼容，还易重复执行已成功工具 | 将**中立任务记录**（消息、工具名、参数、调用编号、真实结果与出处）与厂商原始响应分开存，切换时从干净中立轨迹重建输入 |

此外，断线重连或会话分叉（fork）必须区分三类恢复边界：

- **对话状态**：可完整还原，但记录本身不证明外部世界没有发生额外副作用。
- **运行环境**：持久化终端里的 `cd` 目录、虚拟环境和后台服务进程一旦随进程退出而丢失，靠日志变不回来，需先探活再重建。
- **外部业务资源**：已发邮件、已改数据库记录等外部状态，绝不会随会话分叉自动回滚。

---

## 异步事件驱动

现实任务并非总是「用户问一句、Agent 同步答一句」——等构建跑完、等客户回信、盯价格阈值或处理定时巡检都需要**异步与事件驱动**架构。把 Agent 放进完整的运行环境里看，与外界的全部交互类似分布式 Actor 模型的「收消息 / 发动作」，按方向分成对称两侧：

- **入站事件（Event / Trigger，外部 → 本 Agent）**：唤醒当前 Agent 的统一输入——人类消息（H2A）、其他 Agent 派活或回报（A2A），以及定时调度（Cron / Heartbeat）、Webhook 回调与后台作业完成；
- **出站工具（Tool，本 Agent → 外部）**：Agent 在推理循环内主动发起的结构化动作。同一跨主体动作在收发两端天然对称——A 调委派工具给 B，在 A 侧是出站工具，在 B 侧即是入站事件；异步回复、人工审批或定时到点后，又会作为新的入站事件回流唤醒 A。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 384" role="img" aria-labelledby="ig-t-sym ig-d-sym">
			<title id="ig-t-sym">事件驱动运行时的入站事件、出站工具与双主体视角对称</title>
			<desc id="ig-d-sym">上半区展示单个 Agent 主视角的方向边界：左侧为人像圆章、同构 Agent 双环与钟表盘三类入站事件源，经汇聚弧线唤醒中央同心双环的当前 Agent，再分流到右侧 3D 圆柱数据库代表的感知工具、迷你终端窗口代表的执行工具及同构对端圆环代表的协同工具；下半区以面对面双圆与双向对流弧线展示视角对称，同一条跨主体消息在发送方 A 侧是出站 Tool，在接收方 B 侧即为入站 Event，异步回复后沿虚线回流唤醒 A。</desc>
			<defs>
				<marker id="ig-ah-sym-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah-sym-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah-sym-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="36" y="30">INBOUND · 入站事件</text>
			<text class="t-kicker t-model" x="410" y="30" text-anchor="middle">CURRENT AGENT</text>
			<text class="t-kicker" x="784" y="30" text-anchor="end">OUTBOUND · 出站工具</text>
			<line class="ln-soft dash" x1="274" y1="44" x2="274" y2="246"/>
			<line class="ln-soft dash" x1="546" y1="44" x2="546" y2="246"/>
			<line class="ln-soft" x1="36" y1="262" x2="784" y2="262"/>
			<path class="ln" d="M242 76C296 76 296 130 342 130" marker-end="url(#ig-ah-sym-m)"/>
			<path class="ln-model" d="M242 148L342 148" marker-end="url(#ig-ah-sym-mod)"/>
			<path class="ln" d="M242 220C296 220 296 166 342 166" marker-end="url(#ig-ah-sym-m)"/>
			<path class="ln" d="M474 130C522 130 522 76 570 76" marker-end="url(#ig-ah-sym-m)"/>
			<path class="ln" d="M474 148L568 148" marker-end="url(#ig-ah-sym-m)"/>
			<path class="ln-obs" d="M474 166C522 166 522 220 572 220" marker-end="url(#ig-ah-sym-obs)"/>
			<path class="ln-model" d="M128 318Q410 282 688 318" marker-end="url(#ig-ah-sym-mod)"/>
			<path class="ln dash" d="M692 338Q624 352 562 355"/>
			<path class="ln dash" d="M258 355Q196 352 132 338" marker-end="url(#ig-ah-sym-m)"/>
			<circle class="f-mut" cx="292" cy="103" r="3"/>
			<circle class="f-mut" cx="292" cy="193" r="3"/>
			<circle class="r-model" cx="292" cy="128" r="9.5"/>
			<text class="step-num t-model" x="292" y="132" text-anchor="middle">1</text>
			<circle class="step-ring" cx="520" cy="90" r="9.5"/>
			<text class="step-num" x="520" y="94" text-anchor="middle">2</text>
			<circle class="r-user" cx="64" cy="76" r="22"/>
			<g transform="translate(56 68)">
				<circle class="ico ico-user" cx="8" cy="5" r="3.4"/>
				<path class="ico ico-user" d="M2.2 14.8C3 11.4 5.2 9.8 8 9.8C10.8 9.8 13 11.4 13.8 14.8"/>
			</g>
			<text class="t-s t-b" x="98" y="72">人类输入</text>
			<text class="t-xs t-mono t-m" x="160" y="72">H2A</text>
			<text class="t-xs t-m" x="98" y="91">提问 · 澄清 · 审批回复</text>
			<circle class="r-model" cx="64" cy="148" r="22"/>
			<circle class="r-model-ring dash" cx="64" cy="148" r="14"/>
			<circle class="f-model" cx="64" cy="148" r="3.5"/>
			<text class="t-s t-b" x="98" y="144">其他 Agent</text>
			<text class="t-xs t-mono t-m" x="176" y="144">A2A</text>
			<text class="t-xs t-m" x="98" y="163">上游派活 · 子 Agent 回报</text>
			<circle class="r-obs" cx="64" cy="220" r="22"/>
			<circle class="ln-soft" cx="64" cy="220" r="14"/>
			<path class="ico ico-obs" d="M64 211.5V220L70 223.5"/>
			<circle class="f-obs" cx="64" cy="208.5" r="1.1"/>
			<circle class="f-obs" cx="75.5" cy="220" r="1.1"/>
			<circle class="f-obs" cx="64" cy="231.5" r="1.1"/>
			<circle class="f-obs" cx="52.5" cy="220" r="1.1"/>
			<text class="t-s t-b" x="98" y="216">时间与系统</text>
			<text class="t-xs t-mono t-m" x="176" y="216">EVENT</text>
			<text class="t-xs t-m" x="98" y="235">定时到点 · Webhook · 完成</text>
			<circle class="r-model-ring dash" cx="410" cy="148" r="64"/>
			<circle class="r-model" cx="410" cy="148" r="46"/>
			<g transform="translate(400 114)">
				<path class="ico ico-model" d="M17 10A7 7 0 0 0 4.8 4.8"/>
				<path class="ico ico-model" d="M4.2 2.4V5.4H7.2"/>
				<path class="ico ico-model" d="M3 10A7 7 0 0 0 15.2 15.2"/>
				<path class="ico ico-model" d="M15.8 17.6V14.6H12.8"/>
			</g>
			<text class="t-b t-ink" x="410" y="154" text-anchor="middle">当前 Agent</text>
			<text class="t-xs t-m" x="410" y="172" text-anchor="middle">推理 · 决策</text>
			<text class="t-xs t-m" x="410" y="232" text-anchor="middle">被动唤醒 · 主动调用</text>
			<path class="r-ctx" d="M582 62V88C582 92.2 590 95.5 600 95.5C610 95.5 618 92.2 618 88V62Z"/>
			<ellipse class="r-ctx-hi" cx="600" cy="62" rx="18" ry="6.2"/>
			<path class="ln-soft" d="M582 75C582 79.2 590 82.5 600 82.5C610 82.5 618 79.2 618 75"/>
			<text class="t-s t-b" x="634" y="72">感知工具</text>
			<text class="t-xs t-ctx" x="784" y="72" text-anchor="end">读环境</text>
			<text class="t-xs t-m" x="634" y="91">搜索 · 查库 · 分段读文件</text>
			<rect class="r-exec" x="576" y="130" width="48" height="36" rx="6"/>
			<line class="r-exec-line" x1="576" y1="140" x2="624" y2="140"/>
			<circle class="f-bd" cx="583" cy="135" r="1.6"/>
			<circle class="f-wn" cx="589.5" cy="135" r="1.6"/>
			<circle class="f-ok" cx="596" cy="135" r="1.6"/>
			<path class="ico ico-exec" d="M584 148.5L589.5 153L584 157.5M593 157.5H603"/>
			<text class="t-s t-b" x="634" y="144">执行工具</text>
			<text class="t-xs t-exec" x="784" y="144" text-anchor="end">改环境</text>
			<text class="t-xs t-m" x="634" y="163">CLI · 写接口 · 注册监听</text>
			<circle class="r-obs" cx="600" cy="220" r="22"/>
			<circle class="ln-obs dash" cx="600" cy="220" r="14" opacity="0.5"/>
			<g transform="translate(592 212)">
				<path class="ico ico-obs" d="M2.5 5.5H13.5M10.8 3L13.5 5.5L10.8 8"/>
				<path class="ico" d="M13.5 10.5H2.5M5.2 8L2.5 10.5L5.2 13"/>
			</g>
			<text class="t-s t-b" x="634" y="216">协同工具</text>
			<text class="t-xs t-obs t-sb" x="784" y="216" text-anchor="end">跨主体</text>
			<text class="t-xs t-m" x="634" y="235">A2A 派活 · A2H 追问审批</text>
			<text class="t-kicker" x="36" y="282">PERSPECTIVE SYMMETRY · 视角对称：同一个跨主体动作在收发两端互为镜像</text>
			<circle class="r-model" cx="104" cy="328" r="24"/>
			<text class="t-b t-model" x="104" y="333" text-anchor="middle">A</text>
			<text class="t-xs t-m" x="104" y="368" text-anchor="middle">发送方 Agent A</text>
			<circle class="r-user" cx="716" cy="328" r="24"/>
			<text class="t-b t-user" x="716" y="333" text-anchor="middle">B</text>
			<text class="t-xs t-m" x="716" y="368" text-anchor="middle">接收方 Agent B / 人类</text>
			<path class="r-exec" d="M242 288H410V316H242A6 6 0 0 1 236 310V294A6 6 0 0 1 242 288Z"/>
			<path class="r-ctx" d="M410 288H578A6 6 0 0 1 584 294V310A6 6 0 0 1 578 316H410Z"/>
			<text class="t-xs t-exec t-b" x="316" y="306" text-anchor="middle">A 视角：出站 Tool</text>
			<text class="t-xs t-ctx t-b" x="504" y="306" text-anchor="middle">B 视角：入站 Event</text>
			<circle class="step-ring" cx="410" cy="302" r="9"/>
			<text class="t-xs t-b" x="410" y="305.5" text-anchor="middle">=</text>
			<text class="t-xs t-m" x="410" y="359" text-anchor="middle">B 回复 / 审批 / 定时到点 → 回流为 A 的入站 Event</text>
		</svg>
	</div>
	<figcaption>示意：上区以不同形态区分三类入站事件与三类出站工具，下区展示同一跨主体消息在收发两端的视角对称关系。</figcaption>
</figure>

落地异步运行时抓住两条工程要点：

- **把等待交给运行时，别让模型空转轮询**：后台命令或远端长任务返回任务 ID 后模型即结束本轮，由运行时按 Hooks、Cron、Heartbeat、Webhook 或超时过滤后再推入事件唤醒模型，避免每行日志都烧一次推理。
- **给通用助理配独立虚拟身份**：用专属邮箱、账号与受限沙箱工作区把助理的日常操作与用户主账号隔开，便于独立审计、撤销与控损。

---

## 四级执行隔离

执行环境隔离按边界强度逐级嵌套，成本与防护面同步递增 [7]：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 338" role="img" aria-labelledby="ig-t-iso ig-d-iso">
			<title id="ig-t-iso">四级执行环境隔离的同心嵌套边界与防线要点</title>
			<desc id="ig-d-iso">左侧以四层嵌套外壳自内向外展示单命令沙箱、运行时进程沙箱、容器与微虚拟机 microVM 的隔离递进关系；右侧逐层对应标出每一级框住的对象、仍会漏掉的逃逸面以及跨层级必须守住的四道通用防线（目录锁、双网络出口、短时凭据、防数据外泄）。</desc>
			<defs>
				<marker id="ig-ah-is-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah-is-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah-is-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ok" x="24" y="28">ISOLATION SHELLS · 四级逐层包裹边界</text>
			<text class="t-kicker" x="488" y="28">BOUNDARY &amp; GAPS · 框住 vs 漏掉</text>
			<rect class="r-ok dash" x="24" y="46" width="424" height="270" rx="14"/>
			<text class="t-xs t-b t-ok" x="42" y="68">L4 · 虚拟机 / microVM（独立 OS 内核）</text>
			<rect class="r-obs" x="46" y="84" width="380" height="214" rx="12"/>
			<text class="t-xs t-b t-obs" x="64" y="106">L3 · 容器（挂载 · 进程树 · 网络命名空间）</text>
			<rect class="r-ctx" x="68" y="122" width="336" height="158" rx="10"/>
			<text class="t-xs t-b t-ctx" x="86" y="144">L2 · 运行时进程沙箱（Seatbelt / Landlock）</text>
			<rect class="r-exec" x="92" y="164" width="288" height="96" rx="8"/>
			<text class="t-s t-b t-exec" x="236" y="196" text-anchor="middle">L1 · 单命令沙箱</text>
			<text class="t-xs t-m" x="236" y="218" text-anchor="middle">仅框住单条受控命令及有限子进程</text>
			<text class="t-xs t-m" x="236" y="238" text-anchor="middle">其余文件工具 / Hook / 远端接口须另管</text>
			<path class="ln-soft" d="M448 64H482" marker-end="url(#ig-ah-is-m)"/>
			<path class="ln-soft" d="M426 102H482" marker-end="url(#ig-ah-is-m)"/>
			<path class="ln-ctx" d="M404 140H482" marker-end="url(#ig-ah-is-ctx)"/>
			<path class="ln-exec" d="M380 212H482" marker-end="url(#ig-ah-is-exec)"/>
			<rect class="r-ok" x="488" y="44" width="408" height="44" rx="7"/>
			<text class="t-xs t-b t-ink" x="502" y="63">L4 microVM · 最强内核隔离</text>
			<text class="t-xs t-m" x="502" y="79">镜像与冷启动成本最高；仍须管共享卷、凭据与出口</text>
			<rect class="r-obs" x="488" y="96" width="408" height="44" rx="7"/>
			<text class="t-xs t-b t-ink" x="502" y="115">L3 容器 · 轻量隔离标准</text>
			<text class="t-xs t-m" x="502" y="131">与宿主共享内核；挂宿主目录或 docker.sock 即击穿</text>
			<rect class="r-ctx" x="488" y="148" width="408" height="44" rx="7"/>
			<text class="t-xs t-b t-ctx" x="502" y="167">L2 进程沙箱 · 本地研发高性价比</text>
			<text class="t-xs t-m" x="502" y="183">管不到外部常驻服务；须防环境变量继承与本地代理逃逸</text>
			<rect class="r-exec" x="488" y="200" width="408" height="44" rx="7"/>
			<text class="t-xs t-b t-ink" x="502" y="219">L1 单命令沙箱 · 最小兜底</text>
			<text class="t-xs t-m" x="502" y="235">低开销，但覆盖面窄，不能替代全运行时隔离</text>
			<rect class="r-wn" x="488" y="256" width="408" height="60" rx="8"/>
			<text class="t-xs t-b t-wn" x="502" y="276">四道跨层级通用防线（任一级均不可省）</text>
			<text class="t-xs t-m" x="502" y="294">① 锁敏目录防软链替换  ② 模型与工具分管白名单出口</text>
			<text class="t-xs t-m" x="502" y="309">③ 短时最小凭据不继承宿主 env  ④ 严防外部数据+外网+记忆外泄</text>
		</svg>
	</div>
	<figcaption>示意：隔离级别越往外防护面越广、启动代价越高；任何一级都必须叠加目录、网络出口、短时凭据与防间接注入四道防线。</figcaption>
</figure>

前缀排布上同样遵守稳定工具与规则前置、动态历史后置以复用前缀缓存 [8][9]。

---

## 上线验收

单用户低并发时宿主直连本地运行时最简单；进入多端、多租户异步调度阶段，再拆出**接入网关（认证/配额/路由）→ 协议适配与多端审批仲裁层 → 隔离执行单元 → 共享状态与产物存储**。同时把「生成草稿/变更方案」与「正式发送/写入/发布」拆成两道独立授权，对同一业务对象加版本乐观锁或串行锁，防止多会话并发写坏共享资源。在 Agent 高吞吐持续产出的仓库里，还需配套在后台定期运行的**巡检清理任务**，自动扫描过期文档与风格漂移，避免坏模式被后续运行不断复制放大 [5]。

上线验收别只看单次平均通过率——**`pass^k`（同一用例连续 $k$ 次全部通过的概率）** 与 **故障自动恢复率（Recovery Rate）** 才真正反映生产可靠性 [5]。接入前应固定运行时版本与协议 Schema，把八类故障跑成自动化契约测试：**正常完成、审批被拒、中途取消与进程组清理、部分写入后断线、重连续跑、重复提交去重、超大输出裁剪、队列积压限流**。

---

## 参考文献

- [1] [Anthropic：Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)：运行时循环设计、工作流与自主 Agent 的工程边界及工具接口建议。
- [2] [Anthropic：Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)：长程任务初始化与持续执行分离、进度文件交接与可恢复 Harness 架构。
- [3] [Agent Client Protocol：Protocol Overview](https://agentclientprotocol.com/protocol/overview)：编辑器与 Coding Agent 之间的初始化协商、会话与权限请求协议定位。
- [4] [Model Context Protocol：Architecture Overview](https://modelcontextprotocol.io/docs/learn/architecture)：Agent 与外部工具服务的发现调用边界，区分于宿主会话协议。
- [5] [OpenAI：Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/)：机械强制架构约束、快速精准的校验反馈、后台定期巡检清理与高吞吐验证实践。
- [6] [JSON-RPC Working Group：JSON-RPC 2.0 Specification](https://www.jsonrpc.org/specification)：带标识请求、无响应通知与错误对象的标准消息封装语义。
- [7] [Anthropic：Claude Code sandboxing](https://www.anthropic.com/engineering/claude-code-sandboxing)：文件系统可写范围与网络出口的双维操作系统级沙箱隔离实践。
- [8] [OWASP：LLM01:2025 Prompt Injection](https://github.com/OWASP/www-project-top-10-for-large-language-model-applications/blob/main/2_0_vulns/LLM01_PromptInjection.md)：外部不可信数据引发的间接提示注入风险与防外泄边界。
- [9] [Anthropic：Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)：前缀稳定排布、断点控制与缓存读写计费口径。
