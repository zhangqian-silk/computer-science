---
pageClass: cs-article
---

# 扩展机制：Hook 与 Middleware

生产界越来越形成一个共识：**Agent = Model + Harness**——模型决定智能上限，而模型之外的那一整套代码、约束与验证反馈回路（Harness）决定你到底能稳定拿到多少表现 [1]。在「Prompt 工程 ⊂ 上下文工程 ⊂ Harness 工程」的演进里，每次 Agent 犯错，最高效的修法不是祈祷下一代模型变聪明，而是走一条**只进不退的固化循环**：把反复踩过的失败模式按强度固化成**文档 → 自定义 Linter 静态检查 → 生命周期钩子 → 带校验工具** [1][2]。

在循环的确定位置挂载外部代码、按其返回值决定继续、改写还是中止，就是 **Hook**（钩子，生命周期回调）；把多个扩展按固定规则编排在同一位置的机制，则是 **Middleware**（中间件）或责任链 [3][4]。任意扩展系统的运行时语义，都由三个正交维度唯一确定：

$$\text{Extension} = \bigl(\text{挂载点 } p,\;\; \text{返回值集合 } \mathcal{D},\;\; \text{组合规则 } \oplus\bigr), \qquad \mathcal{D} \subseteq \{\text{observe},\; \text{modify}(x'),\; \text{deny}(r),\; \text{synthesize}(y)\}$$

一句话记牢边界：**Skill 与 Subagent 是给模型的概率选项，斜杠命令是给用户的确定入口，Hook 是给系统的确定保证。**

---

## 挂载点与执行规律

Hook 沿主循环分布，挂载位置直接决定了它此刻能拿到什么数据，以及能不能挡住真实副作用。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 296" role="img" aria-labelledby="ex-t-hooks ex-d-hooks">
			<title id="ex-t-hooks">Agent 主循环上的 Hook 挂载点与副作用边界</title>
			<desc id="ex-d-hooks">上方展示从用户输入、组装上下文、模型请求、工具执行到结果回填与本轮收尾的主循环及各个 Hook 挂载瞬间；下方重点对照工具执行前后的能力分界：工具执行前是唯一能阻止外部副作用的位置，工具执行后副作用已经落地、只能修改回填给模型的观察结果。</desc>
			<defs>
				<marker id="ex-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ex-ah-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="788" height="148" rx="10"/>
			<text class="t-kicker" x="30" y="38">AGENT LOOP · 确定挂载点（圆点为 Hook 触发瞬间）</text>
			<rect class="zone" x="16" y="182" width="384" height="98" rx="10"/>
			<text class="t-kicker t-br" x="30" y="204">PRE-TOOL · 工具执行前（唯一防副作用点）</text>
			<rect class="zone-subtle dash" x="420" y="182" width="384" height="98" rx="10"/>
			<text class="t-kicker" x="434" y="204">POST-TOOL · 工具执行后（仅可改观察）</text>
			<path class="ln" d="M122 80L156 80" marker-end="url(#ex-ah-m)"/>
			<path class="ln" d="M262 80L296 80" marker-end="url(#ex-ah-m)"/>
			<path class="ln-br" d="M402 80L446 80" marker-end="url(#ex-ah-br)"/>
			<path class="ln-br" d="M558 80L594 80" marker-end="url(#ex-ah-br)"/>
			<path class="ln" d="M694 80L724 80" marker-end="url(#ex-ah-m)"/>
			<path class="ln dash" d="M644 106L644 142L349 142L349 110" marker-end="url(#ex-ah-m)"/>
			<path class="ln-br dash" d="M424 88L424 164L208 164L208 180"/>
			<path class="ln dash" d="M576 88L576 164L612 164L612 180"/>
			<rect class="card" x="28" y="56" width="94" height="48" rx="6"/>
			<text class="t-s t-b" x="75" y="77" text-anchor="middle">用户输入</text>
			<text class="t-xs t-m" x="75" y="93" text-anchor="middle">Turn Start</text>
			<rect class="card" x="160" y="56" width="102" height="48" rx="6"/>
			<text class="t-s t-b" x="211" y="77" text-anchor="middle">装配上下文</text>
			<text class="t-xs t-m" x="211" y="93" text-anchor="middle">Prompt / Tools</text>
			<rect class="card" x="300" y="56" width="102" height="48" rx="6"/>
			<text class="t-s t-b" x="351" y="77" text-anchor="middle">模型调用</text>
			<text class="t-xs t-m" x="351" y="93" text-anchor="middle">Model Call</text>
			<rect class="card-accent" x="450" y="56" width="108" height="48" rx="6"/>
			<text class="t-s t-b t-br" x="504" y="77" text-anchor="middle">工具执行</text>
			<text class="t-xs t-br t-sb" x="504" y="93" text-anchor="middle">唯一副作用点</text>
			<rect class="card" x="598" y="56" width="96" height="48" rx="6"/>
			<text class="t-s t-b" x="646" y="77" text-anchor="middle">结果回填</text>
			<text class="t-xs t-m" x="646" y="93" text-anchor="middle">Observation</text>
			<rect class="card" x="728" y="56" width="64" height="48" rx="6"/>
			<text class="t-s t-b" x="760" y="77" text-anchor="middle">收尾</text>
			<text class="t-xs t-m" x="760" y="93" text-anchor="middle">Stop</text>
			<circle class="step-ring" cx="140" cy="80" r="4.5"/>
			<circle class="step-ring" cx="280" cy="80" r="4.5"/>
			<circle class="step-ring-br" cx="424" cy="80" r="5.5"/>
			<circle class="step-ring-br" cx="576" cy="80" r="5.5"/>
			<circle class="step-ring" cx="710" cy="80" r="4.5"/>
			<rect class="lbl-chip" x="406" y="130" width="186" height="22" rx="11"/>
			<text class="t-xs t-m" x="499" y="145" text-anchor="middle">仍有工具调用则继续下一轮</text>
			<text class="t-s t-b" x="30" y="232">校验 · 改写参数 · 授权拒绝 · 转人工审批</text>
			<text class="t-xs t-m" x="30" y="254">拒绝在此真正生效：外部动作未发生，拒绝原因直接回填模型</text>
			<text class="t-s t-b" x="434" y="232">敏感字段脱敏 · 超长裁剪 · 结构整形 · 追加提醒</text>
			<text class="t-xs t-m" x="434" y="254">此时磁盘写入与网络请求已落地，拒绝无法撤销已发生的副作用</text>
		</svg>
	</div>
	<figcaption>示意：工具执行是循环里唯一产生外部副作用的节点；防副作用必须在它之前拦住，之后只能整理回填给模型的观察内容。</figcaption>
</figure>

五个常见挂载点里，**实测投入产出比最高的三类 Hook**往往不是花哨的插件，而是：每轮启动前自动探明并注入本地目录/环境的**上下文中间件**、工具执行前后识别重复空转并拉回正轨的**死循环检测**，以及收尾前跑测试/静态检查、不通过就打回继续修的**退出前强制自验证** [1]。另外，像会话启停、压缩前这类**纯通知点**不消费返回值，只做埋点与审计。

### 三条反直觉规律

跨产品调研里，有三条容易忽视的反直觉规律：

1. **阻断绝不撤销已发生的副作用**：把拦截挂在工具执行后，只能改模型看到的文本，磁盘写入和外发请求早已落地。
2. **外部进程退出码通常是三分，不是二分**：例如 Claude Code 与 Gemini CLI 均约定 `0` 为正常放行、特定码 `2` 才触发硬阻断并将 stderr 回填模型，而习惯写的 `exit 1` 往往只算非阻断告警，动作照常放行 [3][4]。
3. **多个白名单类限制过滤器取并集反而会放宽边界**：如果聚合规则把多个过滤器的「允许列表」取并集，多挂一个拦截器反而可能无意打开原本关闭的口子。

---

## 返回值协议与框架流派

一个挂载点的真实权力取决于运行时如何解释它的返回值：

| 返回值语义 | 运行时动作 | 典型用途 |
| --- | --- | --- |
| 观察（空返回） | 主流程原样继续 | 审计日志、耗时监控、轨迹上报 |
| 改写（`modify`） | 替换入参或输出后继续 | 补默认参数、拼装上下文、脱敏裁剪 |
| 阻断（`deny`） | 取消原动作，改变控制流 | 权限拦截、路径保护、收尾验收驳回 |
| 合成（`synthesize`） | 跳过真实执行，直接塞回合成结果 | 缓存命中、降级兜底、测试桩 |

四条协议底线缺一不可：**改写参数后必须重过校验与授权**（审计同时记下原始提议与最终执行值）；**业务拒绝（`deny` 回填原因让模型调整）与处理器抛异常（系统故障）必须分离**；**只读必须由忽略返回值的类型/通道保证**而非文档口头约定；**合成结果必须显式标记**以防模型把降级缓存当成实时执行结果。

各家框架在接口形状上分成两派，背后是「更怕哪种事故」的权衡：[5][6][7][8]

- **观察与管控分离派**（如 OpenAI Agents SDK、Vercel AI SDK）：埋点回调无返回值，改写和阻断拆进专门的护栏或 Middleware；好处是类型安全、埋点永远改不坏主业务，代价是策略入口分散。
- **观察与管控合一派**（如 Google ADK、Semantic Kernel、多数 CLI Hooks）：同一回调返回空即观察、返回对象即短路，或靠是否调 `next()` 决定放行；心智统一且易写重试和缓存，但漏调 `next()` 会静默跳过真实执行。

---

## 多扩展组合与失败策略

同一位置挂多个扩展时，组合形态分为观察者、责任链与洋葱中间件三种（在框架实现里，也可分为顺序返回状态更新的 **Node-style** 与环绕掌握下游调用权的 **Wrap-style** 两族）：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 262" role="img" aria-labelledby="ex-t-chain ex-d-chain">
			<title id="ex-t-chain">多扩展的三种组合形态：观察者、责任链与洋葱中间件</title>
			<desc id="ex-d-chain">分三栏对照多扩展组合模式：左侧观察者扇出并发执行且无返回路径，默认失败跳过；中间责任链按序依次判定，任一拒绝立刻短路；右侧洋葱中间件正序进入、经 next 调用真实目标后逆序返回，可包住重试与缓存。</desc>
			<defs>
				<marker id="ex-ah2-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ex-ah2-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="246" height="230" rx="10"/>
			<text class="t-kicker" x="30" y="38">1. OBSERVER · 观察者</text>
			<rect class="zone" x="282" y="16" width="246" height="230" rx="10"/>
			<text class="t-kicker" x="296" y="38">2. CHAIN · 责任链</text>
			<rect class="zone" x="548" y="16" width="256" height="230" rx="10"/>
			<text class="t-kicker t-br" x="562" y="38">3. MIDDLEWARE · 洋葱中间件</text>
			<path class="ln" d="M74 128L108 82" marker-end="url(#ex-ah2-m)"/>
			<path class="ln" d="M74 128L108 128" marker-end="url(#ex-ah2-m)"/>
			<path class="ln" d="M74 128L108 174" marker-end="url(#ex-ah2-m)"/>
			<path class="ln-br" d="M405 84L405 104" marker-end="url(#ex-ah2-br)"/>
			<path class="ln-br" d="M405 138L405 158" marker-end="url(#ex-ah2-br)"/>
			<rect class="card" x="28" y="106" width="46" height="44" rx="6"/>
			<text class="t-xs t-sb" x="51" y="132" text-anchor="middle">事件</text>
			<rect class="card" x="112" y="64" width="134" height="32" rx="6"/>
			<text class="t-xs" x="179" y="84" text-anchor="middle">审计记录（并发）</text>
			<rect class="card" x="112" y="112" width="134" height="32" rx="6"/>
			<text class="t-xs" x="179" y="132" text-anchor="middle">指标上报（并发）</text>
			<rect class="card" x="112" y="160" width="134" height="32" rx="6"/>
			<text class="t-xs" x="179" y="180" text-anchor="middle">调试追踪（并发）</text>
			<text class="t-xs t-m" x="139" y="226" text-anchor="middle">无返回路径 · 默认 fail-open</text>
			<rect class="card" x="304" y="54" width="202" height="30" rx="6"/>
			<text class="t-xs" x="405" y="73" text-anchor="middle">规则 1：路径拒绝检查</text>
			<rect class="card-accent" x="304" y="108" width="202" height="30" rx="6"/>
			<text class="t-xs t-br t-sb" x="405" y="127" text-anchor="middle">规则 2：命中 deny 即短路</text>
			<rect class="card-soft dash" x="304" y="162" width="202" height="30" rx="6"/>
			<text class="t-xs t-m" x="405" y="181" text-anchor="middle">规则 3：未执行（已截断）</text>
			<text class="t-xs t-m" x="405" y="226" text-anchor="middle">按序裁决 · 拒绝优先短路</text>
			<rect class="card-soft" x="560" y="54" width="232" height="146" rx="8"/>
			<text class="t-xs t-sb" x="676" y="73" text-anchor="middle">外层：限流 / 计时 / 重试</text>
			<rect class="card" x="574" y="83" width="204" height="106" rx="6"/>
			<text class="t-xs t-sb" x="676" y="102" text-anchor="middle">内层：缓存 / 脱敏 / 降级</text>
			<rect class="card-accent" x="622" y="116" width="108" height="58" rx="6"/>
			<text class="t-s t-b t-br" x="676" y="140" text-anchor="middle">核心 target</text>
			<text class="t-xs t-m" x="676" y="158" text-anchor="middle">next() 放行</text>
			<path class="ln-br" d="M604 114L604 170" marker-end="url(#ex-ah2-br)"/>
			<path class="ln dash" d="M748 172L748 116" marker-end="url(#ex-ah2-m)"/>
			<text class="t-xs t-br t-sb" x="589" y="148" text-anchor="middle">进</text>
			<text class="t-xs t-m" x="763" y="148" text-anchor="middle">出</text>
			<text class="t-xs t-m" x="676" y="226" text-anchor="middle">可调下游 0 / 1 / N 次 · 逆序收口</text>
		</svg>
	</div>
	<figcaption>示意：观察者适合无副作用埋点，责任链适合按优先级做互斥裁决，洋葱中间件天然承载重试、缓存和脱敏包装。</figcaption>
</figure>

### 策略聚合与失败取向

多 Hook 聚合与故障处置必须显式写进接口约定：

- **策略默认取严（拒绝优先）**：任一 Hook 返回 `deny` 即短路；若同事件并发无序触发，各 Hook 不能互相依赖改写结果，需要链式叠改则必须定序并明确字段合并还是整块覆盖。
- **失败取向按用途分离**：观测型走 `fail-open`（挂了记日志继续，不拖垮主流程）；策略型走 `fail-closed` 并配几秒级硬超时（护栏不可用时宁可暂停放行，同时回填「护栏暂不可用」而非「权限非法」以防模型误判试探）。最危险的事故是**隐式 `fail-open`**——例如外部脚本不小心往 stdout 多打了一行调试日志把 JSON 决策弄坏，宿主解析失败后静默按「无意见放行」处理，护栏形同虚设。

---

## 运行隔离与安全审查

| 对比维度 | 进程内函数 / 插件模块 | 每次触发启动的外部进程 |
| --- | --- | --- |
| 决策传回 | 返回对象、改写参数、抛异常或不调 `next()` | 退出码三分语义 + stdout 结构化 JSON（诊断日志严走 stderr） |
| 能力边界 | 同宿主语言；可持长驻状态、运行期动态注册工具 | 语言不限；每次干净短进程，无法持长驻连接 |
| 隔离与信任 | 与宿主同权，崩溃直达主进程，进程内难强杀超时 | 崩溃不波及宿主，超时可强杀进程组，且可对脚本内容算哈希校验信任 |

同为外部进程 Hook，为什么有的产品要求对脚本做内容哈希确认、有的直接执行？核心差别在**分发信任假设**：如果默认 Hook 只来自用户个人配置，信任门禁轻；如果允许仓库内嵌 Hook 随 `git clone` 一起落盘，陌生仓库的脚本就是直接的供应链攻击面，必须引入哈希信任确认与沙箱隔离。

### 七问速审清单

拿到任何一套陌生的 Agent 扩展机制，按以下**七个问题**五分钟就能摸透它的真实边界：

1. **挂载点在哪、够不够密？** 工具前后与退出前能否拦截，哪些点仅通知？
2. **返回值能干什么？** 能否改写、阻断、合成，业务拒绝和抛异常是否分开？
3. **多扩展怎么排与聚合？** 并发还是定序，拒绝是否无条件优先？
4. **故障与超时默认怎样？** 观测与策略是否分流，解析失败会不会隐式放行？
5. **改写后会不会重走校验与授权？** 审计是否同时留存原始与最终参数？
6. **跑在进程内还是外部进程？** 有没有超时强杀、仓库脚本信任哈希和沙箱兜底？
7. **挂起审批怎么恢复？** 恢复时是重放整个节点还是从快照续跑，副作用有没有锁在批准之后？

---

## 参考文献

- [1] [LangChain：Improving Deep Agents with harness engineering](https://blog.langchain.com/improving-deep-agents-with-harness-engineering/)：固定模型下通过本地上下文中间件、退出前强制验证与死循环检测带来显著任务通过率提升的实证。
- [2] [OpenAI：Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/)：将隐性规则提升为机械可执行的自定义 Linter、结构化测试与后台定期巡检清理实践。
- [3] [Anthropic：Claude Code Hooks Reference](https://docs.anthropic.com/en/docs/claude-code/hooks)：外部进程生命周期钩子、退出码三分语义与 JSON 决策协议。
- [4] [Google：Gemini CLI Hooks Reference](https://github.com/google-gemini/gemini-cli/tree/main/docs/hooks)：命令行 Agent 钩子挂载时机、结构化返回与拦截模型。
- [5] [Google：Agent Development Kit (ADK) — Callbacks](https://google.github.io/adk-docs/callbacks/)：模型请求与工具调用前后的回调点、返回值短路与改写控制流机制。
- [6] [OpenAI：OpenAI Agents SDK Documentation](https://openai.github.io/openai-agents-python/)：运行钩子、输入输出护栏与人工审批边界划分。
- [7] [Microsoft：Semantic Kernel — Filters](https://learn.microsoft.com/en-us/semantic-kernel/concepts/enterprise-readiness/filters)：围绕函数调用与提示渲染的洋葱中间件过滤链模型。
- [8] [Vercel：AI SDK Core — Language Model Middleware](https://ai-sdk.dev/docs/ai-sdk-core/middleware)：模型请求层的参数变换、结果包装、缓存与降级中间件接口。
