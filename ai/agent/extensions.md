---
pageClass: cs-article
---

# 扩展机制

生产界越来越形成一个共识：**Agent = Model + Harness**——模型决定智能上限，而模型之外的那一整套代码、约束与验证反馈回路（Harness）决定你到底能稳定拿到多少表现 [1]。在「Prompt 工程 ⊂ 上下文工程 ⊂ Harness 工程」的演进里，每次 Agent 犯错，最高效的修法不是祈祷下一代模型变聪明，而是走一条**只进不退的固化循环**：把反复踩过的失败模式按强度固化成**文档 → 自定义 Linter 静态检查 → 生命周期钩子 → 带校验工具** [1][2]。

在循环的确定位置挂载外部代码、按其返回值决定继续、改写还是中止，就是 **Hook**（钩子，生命周期回调）；把多个扩展按固定规则编排在同一位置的机制，则是 **Middleware**（中间件）或责任链 [3][4]。任意扩展系统的运行时语义，都由三个正交维度唯一确定：

$$\text{Extension} = \bigl(\text{挂载点 } p,\;\; \text{返回值集合 } \mathcal{D},\;\; \text{组合规则 } \oplus\bigr), \qquad \mathcal{D} \subseteq \{\text{observe},\; \text{modify}(x'),\; \text{deny}(r),\; \text{synthesize}(y)\}$$

一句话记牢边界：**Skill 与 Subagent 是给模型的概率选项，斜杠命令是给用户的确定入口，Hook 是给系统的确定保证。**

---

## 挂载点

Hook 沿主循环分布，挂载位置直接决定了它此刻能拿到什么数据，以及能不能挡住真实副作用。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 384" role="img" aria-labelledby="ex-t-hooks ex-d-hooks">
			<title id="ex-t-hooks">Agent 主循环上的 Hook 挂载点与副作用边界</title>
			<desc id="ex-d-hooks">上半部分展示 Agent 主循环轨道：用户输入人像圆章经上下文磁带与模型双环流向工具执行终端，执行前设品牌色副作用闸门线（PRE-TOOL），执行后设滤网点（POST-TOOL），再经退出前自验证抵达收尾。下半部分左右对照两处钩子的物理机制：左为 PRE-TOOL 三向分流阀门，可在零外部触碰下放行、改写重校验、硬阻断回填或挂起审批；右为 POST-TOOL 输出滤网，磁盘与外网副作用已落地不可撤回，仅对观察结果做脱敏、截断与格式整理。</desc>
			<defs>
				<marker id="ex-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ex-ah-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ex-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ex-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ex-ah-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="28">AGENT LOOP · 主循环挂载点（圆点为 Hook 触发点，竖线为副作用边界）</text>
			<line class="ln-br dash" x1="482" y1="62" x2="482" y2="146"/>
			<path class="ln" d="M88 86H156" marker-end="url(#ex-ah-m)"/>
			<path class="ln" d="M262 86H332" marker-end="url(#ex-ah-m)"/>
			<path class="ln-br" d="M406 86H516" marker-end="url(#ex-ah-br)"/>
			<path class="ln-br" d="M622 86H716" marker-end="url(#ex-ah-br)"/>
			<path class="ln" d="M778 86H840" marker-end="url(#ex-ah-m)"/>
			<path class="ln dash" d="M749 112V168H656M496 168H370V126" marker-end="url(#ex-ah-m)"/>
			<text class="t-xs t-m" x="576" y="172" text-anchor="middle">仍有工具调用 · 进入下一轮</text>
			<circle class="r-user" cx="62" cy="86" r="24"/>
			<g transform="translate(54 78)">
				<circle class="ico ico-user" cx="8" cy="5" r="3.2"/>
				<path class="ico ico-user" d="M2.5 14.5C3.2 11.4 5.3 9.8 8 9.8C10.7 9.8 12.8 11.4 13.5 14.5"/>
			</g>
			<text class="t-xs t-sb" x="62" y="128" text-anchor="middle">用户输入</text>
			<rect class="r-ctx" x="162" y="68" width="28" height="36" rx="4"/>
			<rect class="r-ctx" x="194" y="68" width="28" height="36" rx="4"/>
			<rect class="r-ctx-hi" x="226" y="68" width="32" height="36" rx="4"/>
			<text class="t-xs t-sb" x="210" y="128" text-anchor="middle">上下文装配</text>
			<circle class="r-model" cx="370" cy="86" r="32"/>
			<circle class="r-model-ring" cx="370" cy="86" r="21"/>
			<text class="t-s t-b t-ink" x="370" y="90" text-anchor="middle">模型</text>
			<text class="t-xs t-m" x="370" y="132" text-anchor="middle">生成调用请求</text>
			<rect class="r-exec" x="522" y="56" width="98" height="60" rx="8"/>
			<line class="r-exec-line" x1="522" y1="71" x2="620" y2="71"/>
			<circle class="f-bd" cx="534" cy="63.5" r="2.2"/>
			<circle class="f-wn" cx="543" cy="63.5" r="2.2"/>
			<circle class="f-ok" cx="552" cy="63.5" r="2.2"/>
			<text class="t-s t-b t-ink" x="571" y="91" text-anchor="middle">工具执行</text>
			<text class="t-xs t-exec" x="571" y="107" text-anchor="middle">唯一副作用点</text>
			<rect class="r-obs" x="722" y="64" width="54" height="44" rx="7"/>
			<line class="ln-soft" x1="732" y1="78" x2="766" y2="78"/>
			<line class="ln-soft" x1="732" y1="88" x2="760" y2="88"/>
			<line class="ln-soft" x1="732" y1="98" x2="752" y2="98"/>
			<text class="t-xs t-sb" x="749" y="128" text-anchor="middle">观察回填</text>
			<circle class="card" cx="868" cy="86" r="22"/>
			<rect class="f-mut" x="861" y="79" width="14" height="14" rx="2.5"/>
			<text class="t-xs t-sb" x="868" y="128" text-anchor="middle">收尾 Stop</text>
			<circle class="step-ring" cx="122" cy="86" r="5"/>
			<circle class="step-ring" cx="296" cy="86" r="5"/>
			<circle class="step-ring-br" cx="482" cy="86" r="7.5"/>
			<text class="t-xs t-b t-br" x="482" y="54" text-anchor="middle">PRE-TOOL</text>
			<circle class="step-ring-br" cx="668" cy="86" r="7.5"/>
			<text class="t-xs t-sb" x="668" y="54" text-anchor="middle">POST-TOOL</text>
			<circle class="step-ring" cx="810" cy="86" r="5"/>
			<text class="t-xs t-m" x="810" y="68" text-anchor="middle">自验证</text>
			<path class="ln-br dash" d="M482 146H240V196" marker-end="url(#ex-ah-br)"/>
			<path class="ln dash" d="M668 94V146H690V196" marker-end="url(#ex-ah-m)"/>
			<rect class="zone" x="24" y="200" width="424" height="164" rx="12"/>
			<text class="t-kicker t-br" x="42" y="224">PRE-TOOL 阀门 · 动作未发生（唯一防副作用点）</text>
			<path class="ln-br" d="M42 292H100" marker-end="url(#ex-ah-br)"/>
			<polygon class="r-exec" points="140,260 176,292 140,324 104,292"/>
			<text class="t-xs t-b t-ink" x="140" y="296" text-anchor="middle">闸门</text>
			<path class="ln-ok" d="M172 282C200 264 214 252 246 252" marker-end="url(#ex-ah-ok)"/>
			<path class="ln-bd" d="M176 292H246" marker-end="url(#ex-ah-bd)"/>
			<path class="ln-wn dash" d="M172 302C200 320 214 332 246 332" marker-end="url(#ex-ah-wn)"/>
			<rect class="r-ok" x="252" y="236" width="180" height="30" rx="6"/>
			<text class="t-xs t-sb t-ok" x="342" y="255" text-anchor="middle">allow / modify · 改参重校验</text>
			<rect class="r-bd" x="252" y="277" width="180" height="30" rx="6"/>
			<text class="t-xs t-b t-bd" x="342" y="296" text-anchor="middle">deny (exit 2) · 零触碰回填原因</text>
			<rect class="r-wn" x="252" y="318" width="180" height="30" rx="6"/>
			<text class="t-xs t-sb t-ink" x="342" y="337" text-anchor="middle">suspend · 挂起转人工审批</text>
			<rect class="zone-subtle dash" x="472" y="200" width="424" height="164" rx="12"/>
			<text class="t-kicker" x="490" y="224">POST-TOOL 滤网 · 副作用已落地（仅能洗观察）</text>
			<path class="r-ctx" d="M496 270V308C496 312 512 316 534 316C556 316 572 312 572 308V270Z"/>
			<ellipse class="r-ctx-hi" cx="534" cy="270" rx="38" ry="8"/>
			<text class="t-xs t-sb t-ink" x="534" y="298" text-anchor="middle">磁盘 / 外网</text>
			<text class="t-xs t-m" x="534" y="336" text-anchor="middle">已变更 · 不可撤回</text>
			<path class="ln" d="M578 292H618" marker-end="url(#ex-ah-m)"/>
			<path class="r-obs" d="M624 258L716 274V310L624 326Z"/>
			<text class="t-xs t-b t-ink" x="666" y="289" text-anchor="middle">输出滤网</text>
			<text class="t-xs t-m" x="666" y="305" text-anchor="middle">脱敏 · 截断</text>
			<path class="ln" d="M722 292H754" marker-end="url(#ex-ah-m)"/>
			<rect class="r-ok" x="760" y="264" width="120" height="56" rx="8"/>
			<text class="t-xs t-b t-ink" x="820" y="288" text-anchor="middle">干净观察结果</text>
			<text class="t-xs t-m" x="820" y="306" text-anchor="middle">格式整理 / 追加提醒</text>
		</svg>
	</div>
	<figcaption>示意：工具执行是循环里唯一产生外部副作用的节点；PRE-TOOL 是防副作用阀门，POST-TOOL 仅作输出滤网，无法撤回已落地的磁盘或网络变更。</figcaption>
</figure>

五个常见挂载点里，**实测投入产出比最高的三类 Hook**往往不是花哨的插件，而是：每轮启动前自动探明并注入本地目录/环境的**上下文中间件**、工具执行前后识别重复空转并拉回正轨的**死循环检测**，以及收尾前跑测试/静态检查、不通过就打回继续修的**退出前强制自验证** [1]。另外，像会话启停、压缩前这类**纯通知点**不消费返回值，只做埋点与审计。

### 三条反直觉规律

跨产品调研里，有三条容易忽视的反直觉规律：

1. **阻断绝不撤销已发生的副作用**：把拦截挂在工具执行后，只能改模型看到的文本，磁盘写入和外发请求早已落地。
2. **外部进程退出码通常是三分，不是二分**：例如 Claude Code 与 Gemini CLI 均约定 `0` 为正常放行、特定码 `2` 才触发硬阻断并将 stderr 回填模型，而习惯写的 `exit 1` 往往只算非阻断告警，动作照常放行 [3][4]。
3. **多个白名单类限制过滤器取并集反而会放宽边界**：如果聚合规则把多个过滤器的「允许列表」取并集，多挂一个拦截器反而可能无意打开原本关闭的口子。

---

## 返回值协议

一个挂载点的真实权力取决于运行时如何解释它的返回值：

| 返回值语义 | 运行时动作 | 典型用途 |
| --- | --- | --- |
| 观察（空返回） | 主流程原样继续 | 审计日志、耗时监控、轨迹上报 |
| 改写（`modify`） | 替换入参或输出后继续 | 补默认参数、拼装上下文、脱敏裁剪 |
| 阻断（`deny`） | 取消原动作，改变控制流 | 权限拦截、路径保护、收尾验收驳回 |
| 合成（`synthesize`） | 跳过真实执行，直接塞回合成结果 | 缓存命中、降级兜底、测试桩 |

四条协议底线缺一不可：

- **改写参数后必须重过校验与授权**：审计日志须同时记下原始参数与最终执行值。
- **业务拒绝与处理器故障必须分离**：`deny` 属于业务拒绝，应回填原因让模型调整；处理器抛异常属于系统故障，应走运行时故障处理。
- **只读必须由类型或通道保证**：通过忽略返回值而非文档口头约定，从机制上杜绝只读钩子篡改主流程。
- **合成结果必须显式标记**：防止模型把降级缓存或测试桩当成真实实时执行结果。

各家框架在接口形状上分成两派，背后是「更怕哪种事故」的权衡：[5][6][7][8]

- **观察与管控分离派**（如 OpenAI Agents SDK、Vercel AI SDK）：埋点回调无返回值，改写和阻断拆进专门的护栏或 Middleware；好处是类型安全、埋点永远改不坏主业务，代价是策略入口分散。
- **观察与管控合一派**（如 Google ADK、Semantic Kernel、多数 CLI Hooks）：同一回调返回空即观察、返回对象即短路，或靠是否调 `next()` 决定放行；心智统一且易写重试和缓存，但漏调 `next()` 会静默跳过真实执行。

---

## 组合模式

同一位置挂多个扩展时，组合形态分为观察者、责任链与洋葱中间件三种（在框架实现里，也可分为顺序返回状态更新的 **Node-style** 与环绕掌握下游调用权的 **Wrap-style** 两族）：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 318" role="img" aria-labelledby="ex-t-chain ex-d-chain">
			<title id="ex-t-chain">多扩展的三种组合形态：观察者、责任链与洋葱中间件</title>
			<desc id="ex-d-chain">三栏各自以几何拓扑直观对照三种扩展组合：左栏观察者由脉冲源并发扇出至审计、指标、追踪三个无回传端点；中栏责任链沿主轴顺序经过三道闸门，第二道命中拒绝即侧向短路返回，第三道未到达；右栏洋葱中间件绘为三层同心圆环，请求弧线依次穿透外环、中环直达核心 target 后逆序折返，同时示意中环缓存命中可直接零调用折返。</desc>
			<defs>
				<marker id="ex-ah2-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ex-ah2-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ex-ah2-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="28" y="30">1. OBSERVER · 观察者</text>
			<text class="t-kicker" x="328" y="30">2. CHAIN · 责任链</text>
			<text class="t-kicker t-model" x="620" y="30">3. MIDDLEWARE · 洋葱中间件</text>
			<line class="ln-soft dash" x1="306" y1="22" x2="306" y2="296"/>
			<line class="ln-soft dash" x1="598" y1="22" x2="598" y2="296"/>
			<circle class="r-user" cx="62" cy="156" r="24"/>
			<circle class="ln-soft" cx="62" cy="156" r="32" opacity="0.5"/>
			<text class="t-xs t-b t-ink" x="62" y="160" text-anchor="middle">事件</text>
			<path class="ln" d="M90 144C122 126 128 96 158 96" marker-end="url(#ex-ah2-m)"/>
			<path class="ln" d="M94 156H158" marker-end="url(#ex-ah2-m)"/>
			<path class="ln" d="M90 168C122 186 128 216 158 216" marker-end="url(#ex-ah2-m)"/>
			<rect class="r-obs" x="164" y="78" width="116" height="36" rx="18"/>
			<text class="t-xs t-sb t-ink" x="222" y="100" text-anchor="middle">审计日志</text>
			<rect class="r-obs" x="164" y="138" width="116" height="36" rx="18"/>
			<text class="t-xs t-sb t-ink" x="222" y="160" text-anchor="middle">指标上报</text>
			<rect class="r-obs" x="164" y="198" width="116" height="36" rx="18"/>
			<text class="t-xs t-sb t-ink" x="222" y="220" text-anchor="middle">调试追踪</text>
			<text class="t-xs t-m" x="158" y="280" text-anchor="middle">并发扇出 · 无回传 · fail-open</text>
			<path class="ln" d="M404 54V76" marker-end="url(#ex-ah2-m)"/>
			<path class="ln" d="M404 114V136" marker-end="url(#ex-ah2-m)"/>
			<path class="ln-soft dash" d="M404 176V200"/>
			<rect class="r-ok" x="330" y="80" width="148" height="34" rx="7"/>
			<text class="t-xs t-sb t-ink" x="394" y="101" text-anchor="middle">① 路径白名单</text>
			<path class="ico ico-ok" d="M454 97L458 101L466 92"/>
			<rect class="r-bd" x="330" y="140" width="148" height="36" rx="7"/>
			<text class="t-xs t-b t-bd" x="394" y="162" text-anchor="middle">② 策略命中 deny</text>
			<path class="ico ico-bd" d="M456 153L464 161M464 153L456 161"/>
			<path class="ln-bd" d="M478 158H518V224" marker-end="url(#ex-ah2-bd)"/>
			<text class="t-xs t-b t-bd" x="546" y="196" text-anchor="middle">立即短路</text>
			<text class="t-xs t-m" x="546" y="212" text-anchor="middle">返回拒绝</text>
			<rect class="card-soft dash" x="330" y="204" width="148" height="34" rx="7" opacity="0.65"/>
			<text class="t-xs t-m" x="404" y="225" text-anchor="middle">③ 后续规则（跳过）</text>
			<text class="t-xs t-m" x="452" y="280" text-anchor="middle">按序裁决 · 拒绝优先截断</text>
			<circle class="r-ctx" cx="762" cy="156" r="102"/>
			<circle class="r-obs" cx="762" cy="156" r="70"/>
			<circle class="r-model" cx="762" cy="156" r="34"/>
			<text class="t-xs t-m" x="762" y="74" text-anchor="middle">外环 · 限流 / 计时 / 重试</text>
			<text class="t-xs t-sb t-ink" x="762" y="106" text-anchor="middle">内环 · 缓存 / 脱敏</text>
			<text class="t-xs t-b t-model" x="762" y="153" text-anchor="middle">target</text>
			<text class="t-xs t-model" x="762" y="168" text-anchor="middle">next()</text>
			<path class="ln-model" d="M622 142H722" marker-end="url(#ex-ah2-mod)"/>
			<text class="t-xs t-b t-model" x="636" y="132">进</text>
			<path class="ln dash" d="M726 172H624" marker-end="url(#ex-ah2-m)"/>
			<text class="t-xs t-m" x="636" y="190">出</text>
			<path class="ln-soft dash" d="M706 142C696 154 696 160 706 172"/>
			<text class="t-xs t-m" x="762" y="213" text-anchor="middle">缓存命中可 0 次调核</text>
			<text class="t-xs t-m" x="762" y="280" text-anchor="middle">正序包入 · 0 / 1 / N 次调用 · 逆序收口</text>
		</svg>
	</div>
	<figcaption>示意：观察者适合无副作用埋点，责任链适合按优先级做互斥裁决，洋葱中间件天然承载重试、缓存与脱敏包装。</figcaption>
</figure>

### 聚合与失败策略

多 Hook 聚合与故障处置必须显式写进接口约定：

- **策略默认取严（拒绝优先）**：任一 Hook 返回 `deny` 即短路；若同事件并发无序触发，各 Hook 不能互相依赖改写结果，需要链式叠改则必须定序并明确字段合并还是整块覆盖。
- **失败取向按用途分离**：观测型走 `fail-open`（挂了记日志继续，不拖垮主流程）；策略型走 `fail-closed` 并配几秒级硬超时（护栏不可用时宁可暂停放行，同时回填「护栏暂不可用」而非「权限非法」以防模型误判试探）。最危险的事故是**隐式 `fail-open`**——例如外部脚本不小心往 stdout 多打了一行调试日志把 JSON 决策弄坏，宿主解析失败后静默按「无意见放行」处理，护栏形同虚设。

---

## 运行隔离

| 对比维度 | 进程内函数 / 插件模块 | 每次触发启动的外部进程 |
| --- | --- | --- |
| 决策传回 | 返回对象、改写参数、抛异常或不调 `next()` | 退出码三分语义 + stdout 结构化 JSON（诊断日志严走 stderr） |
| 能力边界 | 同宿主语言；可持长驻状态、运行期动态注册工具 | 语言不限；每次干净短进程，无法持长驻连接 |
| 隔离与信任 | 与宿主同权，崩溃直达主进程，进程内难强杀超时 | 崩溃不波及宿主，超时可强杀进程组，且可对脚本内容算哈希校验信任 |

同为外部进程 Hook，为什么有的产品要求对脚本做内容哈希确认、有的直接执行？核心差别在**分发信任假设**：如果默认 Hook 只来自用户个人配置，信任门禁轻；如果允许仓库内嵌 Hook 随 `git clone` 一起落盘，陌生仓库的脚本就是直接的供应链攻击面，必须引入哈希信任确认与沙箱隔离。

### 架构速审

拿到任何一套陌生的 Agent 扩展机制，沿以下**四个正交审视面**五分钟就能摸透它的真实边界：

| 审视面 | 必查问题 |
| --- | --- |
| **拦截面与返回语义** | 工具前后与退出前能否真正拦截，哪些点仅通知？返回值能否区分观察、改写、阻断、合成，业务拒绝和抛异常是否分离？ |
| **多扩展聚合与故障取向** | 多扩展是并发还是定序，拒绝是否无条件优先？观测与策略的故障超时是否分流，解析失败会不会隐式放行？ |
| **改写闭环与审批恢复** | 参数被改写后会否重走校验与授权，审计是否同时留存原始与最终参数？挂起审批恢复时是重放节点还是快照续跑，副作用是否锁在批准之后？ |
| **隔离与供应链信任** | 跑在进程内还是外部进程？有没有超时强杀、仓库内嵌脚本的内容哈希确认与沙箱兜底？ |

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
