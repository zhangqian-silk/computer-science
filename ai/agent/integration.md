---
pageClass: cs-article
---

# Agent 工程接入

把一个能跑通演示的 Agent 真正接进业务应用、桌面编辑器或后台调度系统，难题往往不在模型本身，而在模型之外的整套 **Harness**（外层运行时框架）与边界治理：宿主怎么提交任务、怎么实时接住流式进展与双向审批、断线或换模型后怎么不重做已发生的外部动作，以及怎么把文件系统、网络和凭据死死锁在可控范围内 [1][2]。

工程接入的第一步，是把混成一团的「调 Agent」拆成五层正交职责——**模型生成、Runtime / Harness、应用协议、通信通道与资源隔离**。编程类 Agent（Coding Agent）只是带文件编辑和终端工具的一个子类；面向工单、文档、数据或审批的通用业务 Agent，同样遵循这套接入模型。

---

## 五层架构与调用方向

SDK 常把中间几层打包在一起，而资源隔离则横跨运行时与它派生的全部子进程：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 306" role="img" aria-labelledby="ig-t-stack ig-d-stack">
			<title id="ig-t-stack">Agent 工程接入的五层职责与三类调用方向</title>
			<desc id="ig-d-stack">左侧按五层正交职责自上而下排列：模型生成接口、Runtime Harness、应用协议、通信通道以及横跨底层的资源隔离边界；右侧对照三类完全不同的调用方向：宿主与 Agent、Agent 与工具服务、Agent 与子 Agent。</desc>
			<defs>
				<marker id="ig-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="492" height="274" rx="10"/>
			<text class="t-kicker t-br" x="30" y="38">FIVE RESPONSIBILITIES · 五层职责分工</text>
			<rect class="zone-subtle" x="526" y="16" width="278" height="274" rx="10"/>
			<text class="t-kicker" x="540" y="38">DIRECTIONS · 三类调用方向</text>
			<path class="ln-br" d="M494 128L540 94" marker-end="url(#ig-ah-br)"/>
			<path class="ln" d="M494 172L540 172" marker-end="url(#ig-ah-m)"/>
			<path class="ln" d="M494 218L540 242" marker-end="url(#ig-ah-m)"/>
			<rect class="card" x="30" y="50" width="464" height="38" rx="6"/>
			<text class="t-s t-b" x="44" y="73">1. 模型接口</text>
			<text class="t-xs t-m" x="150" y="73">接收上下文，产出回复或调用提议（提议本身不产生副作用）</text>
			<rect class="card-accent" x="30" y="96" width="464" height="38" rx="6"/>
			<text class="t-s t-b t-br" x="44" y="119">2. Runtime / Harness</text>
			<text class="t-xs t-m" x="190" y="119">维护执行循环、装配上下文、落权限与预算</text>
			<rect class="card" x="30" y="142" width="464" height="38" rx="6"/>
			<text class="t-s t-b" x="44" y="165">3. 应用协议</text>
			<text class="t-xs t-m" x="150" y="165">定义会话、事件、审批与取消（JSON-RPC / ACP / 原生协议）</text>
			<rect class="card" x="30" y="188" width="464" height="38" rx="6"/>
			<text class="t-s t-b" x="44" y="211">4. 通信通道</text>
			<text class="t-xs t-m" x="150" y="211">搬运字节与分帧（stdio · HTTP/SSE · WebSocket · PTY）</text>
			<rect class="card-soft dash" x="30" y="234" width="464" height="42" rx="6"/>
			<text class="t-s t-b" x="44" y="259">5. 资源隔离</text>
			<text class="t-xs t-m" x="150" y="259">锁定文件、网络、凭据与系统调用（沙箱 · 容器 · microVM）</text>
			<rect class="card-accent" x="544" y="54" width="244" height="68" rx="6"/>
			<text class="t-s t-b t-br" x="558" y="76">宿主 ↔ Agent（主接入面）</text>
			<text class="t-xs t-m" x="558" y="95">提交任务、收流式进展、处理审批</text>
			<text class="t-xs t-m" x="558" y="111">例：原生 RPC · 远程任务 API · ACP</text>
			<rect class="card" x="544" y="138" width="244" height="64" rx="6"/>
			<text class="t-s t-b" x="558" y="160">Agent ↔ 工具服务（能力扩展）</text>
			<text class="t-xs t-m" x="558" y="179">跨进程发现并调用工具与只读资源</text>
			<text class="t-xs t-m" x="558" y="194">例：MCP（非编辑器会话协议）</text>
			<rect class="card" x="544" y="218" width="244" height="58" rx="6"/>
			<text class="t-s t-b" x="558" y="240">Agent ↔ Agent（任务委派）</text>
			<text class="t-xs t-m" x="558" y="259">独立上下文 ≠ 隔离共享业务资源</text>
		</svg>
	</div>
	<figcaption>示意：换传输通道不应改变业务语义，换运行时却必须重核工具、审批与恢复边界；接入选型前先分清属于哪条调用方向。</figcaption>
</figure>

把方向分清楚能避免最常见的协议错配：**宿主 ↔ Agent** 用原生 RPC、远程任务接口或 **ACP**（Agent Client Protocol，面向编辑器与 Coding Agent 的会话协议）[3]；**Agent ↔ 工具服务** 用 **MCP**（Model Context Protocol）[4]；**Agent ↔ Agent** 则要防范「独立窗口共享同一份外部文件或数据库」引起的并发写冲突。

### Harness 落地原则

在接入具体业务前，还应先用「**任务清晰度 × 验证自动化程度**」把需求落位：软件工程之所以最早跑通自主 Coding Agent，核心在于编译器、类型系统、测试套件和 Git 天然构成了极强的自动验证与回滚基础设施。任何业务接入都应尽量把任务推向「目标明确、可自动验收」象限，守住四条 Harness 工程原则：可执行约束优先于提示词、优先投资自动验证、把自动化校验反馈做成**响应快、通过时安静、失败时精准给出修复指引**，以及同时检查最终结果与执行过程（防止「删掉测试让构建通过」这类作弊）[2][5]。

---

## 接入方式与选型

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

## 协议与流式容错

工程上必须将**单次请求、单个任务、整个会话**拆开编号。若用 **JSON-RPC 2.0** 封装消息，带 `id` 的 `request` 必有响应，不带 `id` 的 `notification` 不回响应，取消只是应用层动作 [6]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 302" role="img" aria-labelledby="ig-t-life ig-d-life">
			<title id="ig-t-life">宿主会话审批回路与动作执行持久化顺序</title>
			<desc id="ig-d-life">上半部分展示宿主与 Agent 从初始化协商、建或恢复会话、流式推进任务、双向审批到明确终态的五步生命周期；下半部分强调单次外部动作的提议、授权、执行与记录四步先后关系，并标出执行与落盘之间无法消除的故障窗口，要求恢复时先查真实外部状态。</desc>
			<defs>
				<marker id="ig-ah2-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah2-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="788" height="120" rx="10"/>
			<text class="t-kicker" x="30" y="38">SESSION &amp; APPROVAL · 会话、流式进展与审批回路</text>
			<rect class="zone" x="16" y="152" width="788" height="134" rx="10"/>
			<text class="t-kicker t-br" x="30" y="174">EXECUTION &amp; DURABILITY · 动作持久化四步与故障窗口</text>
			<path class="ln" d="M162 84L188 84" marker-end="url(#ig-ah2-m)"/>
			<path class="ln" d="M318 84L344 84" marker-end="url(#ig-ah2-m)"/>
			<path class="ln-br" d="M474 84L500 84" marker-end="url(#ig-ah2-br)"/>
			<path class="ln" d="M636 84L662 84" marker-end="url(#ig-ah2-m)"/>
			<path class="ln" d="M168 214L194 214" marker-end="url(#ig-ah2-m)"/>
			<path class="ln-br" d="M342 214L368 214" marker-end="url(#ig-ah2-br)"/>
			<path class="ln-br dash" d="M518 214L638 214" marker-end="url(#ig-ah2-br)"/>
			<rect class="card" x="32" y="56" width="130" height="56" rx="6"/>
			<text class="t-s t-b" x="97" y="79" text-anchor="middle">1. 初始化协商</text>
			<text class="t-xs t-m" x="97" y="97" text-anchor="middle">版本 · 认证 · 能力</text>
			<rect class="card" x="192" y="56" width="126" height="56" rx="6"/>
			<text class="t-s t-b" x="255" y="79" text-anchor="middle">2. 建或续会话</text>
			<text class="t-xs t-m" x="255" y="97" text-anchor="middle">绑定范围与配置</text>
			<rect class="card" x="348" y="56" width="126" height="56" rx="6"/>
			<text class="t-s t-b" x="411" y="79" text-anchor="middle">3. 流式执行</text>
			<text class="t-xs t-m" x="411" y="97" text-anchor="middle">增量与工具交错到达</text>
			<rect class="card-accent" x="504" y="56" width="132" height="56" rx="6"/>
			<text class="t-s t-b t-br" x="570" y="79" text-anchor="middle">4. 双向审批</text>
			<text class="t-xs t-m" x="570" y="97" text-anchor="middle">绑定具体参数与目标</text>
			<rect class="card" x="666" y="56" width="122" height="56" rx="6"/>
			<text class="t-s t-b" x="727" y="79" text-anchor="middle">5. 明确终态</text>
			<text class="t-xs t-m" x="727" y="97" text-anchor="middle">取消后仍须确认停稳</text>
			<rect class="card" x="32" y="186" width="136" height="56" rx="6"/>
			<text class="t-s t-b" x="100" y="209" text-anchor="middle">01 提议与校验</text>
			<text class="t-xs t-m" x="100" y="227" text-anchor="middle">尚无副作用，可重生成</text>
			<rect class="card" x="198" y="186" width="144" height="56" rx="6"/>
			<text class="t-s t-b" x="270" y="209" text-anchor="middle">02 绑定授权并落库</text>
			<text class="t-xs t-m" x="270" y="227" text-anchor="middle">恢复前重验权限与版本</text>
			<rect class="card-accent" x="372" y="186" width="146" height="56" rx="6"/>
			<text class="t-s t-b t-br" x="445" y="209" text-anchor="middle">03 受限环境执行</text>
			<text class="t-xs t-m" x="445" y="227" text-anchor="middle">产生外部副作用</text>
			<rect class="card" x="642" y="186" width="146" height="56" rx="6"/>
			<text class="t-s t-b" x="715" y="209" text-anchor="middle">04 持久化回执</text>
			<text class="t-xs t-m" x="715" y="227" text-anchor="middle">写入日志与产物索引</text>
			<rect class="lbl-chip" x="540" y="202" width="76" height="24" rx="12"/>
			<text class="t-xs t-br t-sb" x="578" y="218" text-anchor="middle">故障窗口</text>
			<text class="t-xs t-m" x="410" y="272" text-anchor="middle">故障窗内崩溃会导致「动作已发生但本地无回执」→ 恢复时须先查外部真实状态或走幂等对账</text>
		</svg>
	</div>
	<figcaption>示意：审批结果必须绑定当次参数，绝不能授权后静默换参；崩溃恢复先查外部真实状态，不凭本地缺回执盲目重跑。</figcaption>
</figure>

### 分帧超时与轨迹接管

生产流式接入容易在四个细节出错：

- **分帧、通道分离与缓冲限流**：按行切分的 **JSONL / NDJSON**（换行分隔 JSON 流）必须跨读缓冲并限制单条大小，流结束（EOF）时的残余字节只在协议允许且完整时才收；子进程约定 stdout 跑协议、stderr 打日志；下游消费用有界队列控制速率，防止数据积压耗尽内存。
- **三层流式超时与卡死检测**：每个长连接必须同时配**连接超时、读取空闲超时和总时限**——光设连接超时抓不住「连接活着但半小时不再吐字节」的假死，同时要结合模型思考增量或心跳区分深度推理与真卡死。
- **截断工具参数不可直接续写硬闭合**：长正文断流可以续写，但工具调用参数若停在 `{"city":"东` 半截，硬做前缀续写极可能被补成语法合法却语义错乱的 `{"city":"东"}`，应把截断片段留档并整步重新解析或重生成。
- **中立业务轨迹支持跨厂商切换**：当主模型服务过载需无缝切到另一家模型继续任务时，各厂商的私有不透明推理字段和消息格式并不兼容。稳妥做法是将**中立任务记录**（消息、工具名、参数、调用编号、真实执行结果与出处）和厂商原始响应分开存；切换时按目标接口从干净的中立轨迹重建输入，既避免格式报错又防止重复执行已成功工具。

此外，断线重连或会话分叉（fork）必须区分三类恢复边界：**对话状态**可完整还原但不证明记录之外无副作用；**运行环境**（持久化终端里的 `cd` 目录、虚拟环境、后台服务进程）进程一死靠日志变不回来，需先探活再重建；**外部业务资源**（已发邮件、已改记录）绝不会随会话分叉自动回滚。

---

## 异步架构与资源隔离

现实任务并非总是「用户问一句、Agent 同步答一句」——等构建跑完、等客户回信、盯价格阈值或处理定时巡检都需要**异步与事件驱动**架构：

- **四类事件入口**：内部生命周期 **Hooks**、按时触发的 **Cron** 定时调度、周期唤醒巡检的 **Heartbeat**，以及接收外部回调的 **Webhook / 频道适配器**。
- **把等待交给运行时，别让模型空转轮询**：后台命令或远端长任务返回句柄后，模型即可结束本轮推理；由运行时按关键词、进展或超时过滤后再唤醒模型，避免每行日志都烧一次推理。
- **给通用助理配独立虚拟身份**：专属邮箱、账号与受限沙箱工作区把助理的日常操作与用户个人主账号隔开，既便于单独审计和撤销，也能在误操作时控制影响范围。

### 四级执行隔离与防线

执行环境隔离按风险与成本分为四级：

| 隔离级别 | 框住的对象 | 漏掉的部分与成本 |
| --- | --- | --- |
| 单命令沙箱 | 单条受控命令及其有限子进程 | 别的文件工具、Hook 脚本和远端接口得另行看管 |
| 运行时进程沙箱 | 整个本地运行时及派生子进程 [7] | 管不到外部常驻服务；须查环境变量继承与本地代理逃逸 |
| 容器 | 挂载目录、进程树与网络命名空间 | 通常与宿主机共享内核；挂宿主目录或控制套接字会击穿隔离 |
| 虚拟机 / 微虚拟机（microVM） | 独立操作系统内核与完整执行环境 | 仍要管共享目录、凭据与网络出口；镜像与冷启动成本最高 |

落实隔离还须守住四道防线：文件系统锁死敏感目录并防符号链接替换竞争；模型出口与工具出口分管网络白名单并拦重定向；按任务下发最小短时凭据不继承全量宿主环境；以及警惕**不可信外部数据**在同时具备私有数据访问、外网出口（数据外泄高危组合）与持久记忆时引发的跨会话数据外泄 [8]。前缀排布上保持稳定工具与规则在前、动态历史在后，有利于复用前缀缓存 [9]。

---

## 平台化与上线验收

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
