---
pageClass: cs-article
---

# Harness 工程

把演示级 Agent 推进真实研发、桌面应用或后台调度系统，决定稳定上限的往往不是模型本身，而是包在执行循环之外的整套 **Harness**（外层运行时框架）[1][2]。在 Prompt 工程、上下文工程与 Harness 工程的三层演进里，前两者决定模型如何理解任务与看见信息，后者负责围绕核心执行循环补齐真实生产所需的全部运行边界。

构建或治理一套生产级 Harness，核心沿**四个正交工程面**展开，最终落到跨全链路的**生产治理与验收**：

- **循环控制**：用 Hook 与 Middleware 把确定性规则与自检嵌进主循环。
- **交互接口**：统一承接人机与程序会话入口，处理流式交互、双向审批与容错恢复。
- **异步调度**：用事件驱动接住长任务、定时与多 Agent 唤醒。
- **资源隔离**：用操作系统沙箱、容器与 microVM 锁死外部副作用。

---

## 全局边界与原则

### 运行拓扑

单次模型推理本身无副作用，只读上下文并输出回复或工具调用请求，真正的外部变更全部经由循环内的工具执行触发。Harness 沿着从上游触发到外部副作用的完整链路，将四个正交工程面各归其位：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 468" role="img" aria-labelledby="ig-t-stack ig-d-stack">
			<title id="ig-t-stack">Harness 运行时上下游全景与四大正交工程面</title>
			<desc id="ig-d-stack">自上而下展示 Harness 的完整物理拓扑：顶层为三类统一上游触发源（人类、外部系统、其他 Agent），三类主体皆可按需进入中层外侧入口与调度区——左侧 2 交互接口负责同步流式会话、审批与容错，右侧 3 异步调度负责事件驱动与长等待托管并复用同一套协议通道；下层由带锁虚线壳 4 资源隔离包裹受控执行区，内部左侧为核心执行循环（模型推理、工具执行、观察回填），右侧咬合 1 循环控制（Hook 与 Middleware）；最底层为受循环控制与资源隔离双重约束的外部世界副作用（本地环境与 CLI、外部业务 API 与 MCP、跨主体委派子 Agent 与外部通知）。</desc>
			<defs>
				<marker id="ig-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-exec" x="24" y="24">HARNESS RUNTIME · 从上游触发到下游副作用的四大正交工程面</text>
			<rect class="zone" x="24" y="40" width="832" height="52" rx="10"/>
			<text class="t-xs t-b t-m" x="42" y="70">上游触发源</text>
			<rect class="r-user" x="126" y="50" width="224" height="32" rx="7"/>
			<g transform="translate(142 58)">
				<circle class="ico ico-user" cx="8" cy="5" r="2.8"/>
				<path class="ico ico-user" d="M3 13.5C3.7 10.9 5.5 9.5 8 9.5C10.5 9.5 12.3 10.9 13 13.5"/>
			</g>
			<text class="t-xs t-sb t-ink" x="166" y="70">人类 · CLI / App / IDE</text>
			<rect class="r-ctx" x="366" y="50" width="234" height="32" rx="7"/>
			<rect class="ico ico-ctx" x="380" y="60" width="14" height="11" rx="2"/>
			<line class="ico ico-ctx" x1="383" y1="64" x2="391" y2="64"/>
			<text class="t-xs t-sb t-ink" x="404" y="70">外部系统 · 服务 / CI / 定时 / 回调</text>
			<rect class="r-model" x="616" y="50" width="222" height="32" rx="7"/>
			<circle class="r-model-ring" cx="635" cy="66" r="6"/>
			<circle class="f-model" cx="635" cy="66" r="2.2"/>
			<text class="t-xs t-sb t-ink" x="650" y="70">其他 Agent · 派活 / 回报</text>
			<path class="ln-ctx" d="M206 92V122" marker-end="url(#ig-ah-ctx)"/>
			<path class="ln-ctx dash" d="M222 124V94" marker-end="url(#ig-ah-ctx)"/>
			<text class="t-xs t-ctx" x="234" y="112">同步 / 流式</text>
			<path class="ln-obs" d="M658 92V122" marker-end="url(#ig-ah-obs)"/>
			<path class="ln-obs dash" d="M674 124V94" marker-end="url(#ig-ah-obs)"/>
			<text class="t-xs t-obs" x="686" y="112">异步事件</text>
			<rect class="r-ctx" x="24" y="126" width="380" height="78" rx="10"/>
			<circle class="card" cx="46" cy="149" r="10"/>
			<text class="step-num t-ctx" x="46" y="152.5" text-anchor="middle">2</text>
			<text class="t-s t-b t-ink" x="64" y="153">交互接口</text>
			<text class="t-xs t-ctx t-sb" x="390" y="153" text-anchor="end">会话协议与通信通道解耦</text>
			<text class="t-xs t-m" x="40" y="176">CLI / App · SDK · Headless CLI · RPC · ACP</text>
			<text class="t-xs t-m" x="40" y="193">统一会话、流式进展、双向审批与断流恢复</text>
			<path class="ln-obs" d="M474 159H408" marker-end="url(#ig-ah-obs)"/>
			<path class="ln-obs dash" d="M406 175H472" marker-end="url(#ig-ah-obs)"/>
			<text class="t-xs t-obs" x="440" y="149" text-anchor="middle">复用协议</text>
			<rect class="r-obs" x="476" y="126" width="380" height="78" rx="10"/>
			<circle class="card" cx="498" cy="149" r="10"/>
			<text class="step-num t-obs" x="498" y="152.5" text-anchor="middle">3</text>
			<text class="t-s t-b t-obs" x="516" y="153">异步调度</text>
			<text class="t-xs t-sb t-ink" x="842" y="153" text-anchor="end">事件驱动与长等待托管</text>
			<text class="t-xs t-m" x="492" y="176">多源事件队列 · 定时 / 回调 / 子任务回流唤醒</text>
			<text class="t-xs t-m" x="492" y="193">挂起等待交运行时（禁模型轮询）· 独立虚拟身份</text>
			<rect class="r-ok dash" x="24" y="232" width="832" height="142" rx="14"/>
			<path class="ln-ctx" d="M206 204V248" marker-end="url(#ig-ah-ctx)"/>
			<path class="ln-ctx dash" d="M222 250V206" marker-end="url(#ig-ah-ctx)"/>
			<rect class="r-model" x="44" y="252" width="340" height="80" rx="10"/>
			<text class="t-s t-b t-ink" x="60" y="274">核心执行循环</text>
			<text class="t-xs t-model" x="368" y="274" text-anchor="end">单次推理无副作用</text>
			<rect class="card" x="60" y="288" width="84" height="30" rx="6"/>
			<text class="t-xs t-sb t-ink" x="102" y="307" text-anchor="middle">模型推理</text>
			<path class="ln" d="M144 303H168" marker-end="url(#ig-ah-m)"/>
			<rect class="r-exec" x="172" y="288" width="84" height="30" rx="6"/>
			<text class="t-xs t-b t-exec" x="214" y="307" text-anchor="middle">工具执行</text>
			<path class="ln" d="M256 303H280" marker-end="url(#ig-ah-m)"/>
			<rect class="r-obs" x="284" y="288" width="84" height="30" rx="6"/>
			<text class="t-xs t-sb t-ink" x="326" y="307" text-anchor="middle">观察回填 ↺</text>
			<path class="ln-exec" d="M466 285H388" marker-end="url(#ig-ah-exec)"/>
			<path class="ln-exec dash" d="M386 301H464" marker-end="url(#ig-ah-exec)"/>
			<text class="t-xs t-exec" x="426" y="276" text-anchor="middle">12 类挂载</text>
			<rect class="r-exec" x="468" y="252" width="368" height="80" rx="10"/>
			<circle class="card" cx="490" cy="274" r="10"/>
			<text class="step-num t-exec" x="490" y="277.5" text-anchor="middle">1</text>
			<text class="t-s t-b t-exec" x="508" y="278">循环控制</text>
			<text class="t-xs t-sb t-ink" x="822" y="278" text-anchor="end">Hook / Middleware</text>
			<text class="t-xs t-m" x="484" y="300">执行前阻断改参（唯一防副作用闸）· 执行后脱敏截断</text>
			<text class="t-xs t-m" x="484" y="318">交卷前强制单测自检 · 多扩展聚合与失败取向控制</text>
			<path class="ln-exec" d="M214 318V398" marker-end="url(#ig-ah-exec)"/>
			<text class="t-xs t-exec t-sb" x="202" y="358" text-anchor="end">动作经隔离出壳</text>
			<circle class="card" cx="268" cy="354" r="9.5"/>
			<text class="step-num t-ok" x="268" y="357.5" text-anchor="middle">4</text>
			<g transform="translate(285 346)">
				<rect class="ico ico-ok" x="2" y="6" width="10" height="8" rx="1.8"/>
				<path class="ico ico-ok" d="M4.2 6V4.2A2.8 2.8 0 0 1 9.8 4.2V6"/>
			</g>
			<text class="t-s t-b t-ok" x="305" y="358">资源隔离</text>
			<text class="t-xs t-m" x="372" y="358">进程沙箱 · 容器 · 虚拟机 · 限制目录、网络、凭据与子进程</text>
			<rect class="zone" x="24" y="402" width="832" height="50" rx="10"/>
			<text class="t-xs t-b t-exec" x="42" y="431">外部副作用</text>
			<rect class="r-exec" x="126" y="411" width="224" height="32" rx="7"/>
			<text class="t-xs t-sb t-ink" x="238" y="431" text-anchor="middle">本地环境 · 文件 / Shell / CLI</text>
			<rect class="r-obs" x="366" y="411" width="234" height="32" rx="7"/>
			<text class="t-xs t-sb t-ink" x="483" y="431" text-anchor="middle">外部服务 · 业务 API / MCP</text>
			<rect class="r-model" x="616" y="411" width="222" height="32" rx="7"/>
			<text class="t-xs t-sb t-ink" x="727" y="431" text-anchor="middle">跨主体 · 委派子 Agent / 通知</text>
		</svg>
	</div>
	<figcaption>示意：三类上游触发源按需经交互接口或异步调度进入受控执行区，所有工具动作须依次穿过循环控制与资源隔离，才能作用于外部世界。</figcaption>
</figure>

### 核心工程原则

软件工程之所以最早跑通自主 Coding Agent，核心在于编译器、类型系统、测试套件和 Git 天然构成了确定性门禁、自动验证与低成本回滚这三项基础设施。任何业务场景下的 Harness 建设，本质都是在为任务搭建同一套工程底座，守住三条正交原则：

- **确定性门禁（防闯祸）**：凡是能靠生命周期钩子、结构化校验、类型检查或权限规则拦死的边界，都交给可执行代码机械把关，不依赖提示词口头叮嘱 [3]。
- **自动高信噪防作弊验证（保收敛）**：用确定性测试、断言或状态回查替代人工目测，做到响应快、通过时安静、失败时精准给出修复指引；同时校验最终结果与执行过程，防止通过删测试或改断言绕过验收 [2][3]。
- **可恢复与最小破坏半径（能收场）**：把长程状态外置成可断点续跑的检查点与进度工件，限制单次动作的影响范围并保留回滚或幂等对账路径，确保中途中断或出错后能安全收场 [2]。

---

## 循环控制

在提示词里反复强调「禁改 `.env`」「改完自动格式化」「收尾前跑单测」，本质仍是概率提醒；为了几条团队规则去改宿主源码又难以维护。**循环控制**通过生命周期扩展在固定节点强制运行外部代码，按返回值决定放行、改写还是阻断——在 CLI 中常表现为配置挂接的外部脚本，称 **Hook**（钩子）[4][5]；在框架与 SDK 中常表现为进程内注册的回调或 **Middleware**（中间件）[6][7][8]。

### 生命周期挂载点

一套完整的扩展体系覆盖 **12 类挂载点**：主循环内 6 个控制点串联单轮推理与工具执行，循环外 6 组覆盖会话、运行态维护、审批交互、多 Agent 协同与工作区变更。挂载位置直接决定扩展能拿到什么上下文，以及能不能挡住真实副作用。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 574" role="img" aria-labelledby="ex-t-hooks ex-d-hooks">
			<title id="ex-t-hooks">Agent 全生命周期 12 类挂载点全景与副作用边界</title>
			<desc id="ex-d-hooks">图分三层展示完整挂载点全集。顶层为主循环内的 6 个控制流挂载点，沿用户输入、上下文、模型推理、工具执行、观察回填至收尾顺序排布：1 UserPrompt、2 BeforeModel、3 AfterModel、4 PreTool（品牌色副作用边界线）、5 PostTool 与 6 Stop/Abort，上方独立回环表示仍有工具调用时返回模型继续下一轮。中层左右对照工具执行前后的物理边界：左为 PRE-TOOL 阀门，可在动作未发生时放行、改参重校验、硬阻断回填或挂起审批；右为 POST-TOOL 滤网，外部变更已落地不可撤回，仅对观察结果脱敏与截断。底层以 3×2 网格列出循环外的 6 组生命周期与环境挂载点：7 会话与规则、8 压缩与切模型、9 审批与通知、10 外部交互追问、11 多 Agent 协同、12 工作区与隔离树。</desc>
			<defs>
				<marker id="ex-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ex-ah-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ex-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ex-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ex-ah-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="24">01 · MAIN LOOP · 主循环内 6 个挂载点（编号圆点为 Hook 触发点，竖虚线为唯一副作用边界）</text>
			<path class="ln dash" d="M738 108V58Q738 50 730 50H618M436 50H324Q316 50 316 58V100" marker-end="url(#ex-ah-m)"/>
			<text class="t-xs t-m" x="527" y="54" text-anchor="middle">仍有工具调用 · 进入下一轮</text>
			<line class="ln-br dash" x1="482" y1="114" x2="482" y2="180"/>
			<path class="ln" d="M74 132H144" marker-end="url(#ex-ah-m)"/>
			<path class="ln" d="M208 132H284" marker-end="url(#ex-ah-m)"/>
			<path class="ln" d="M344 132H472"/>
			<path class="ln-br" d="M492 132H520" marker-end="url(#ex-ah-br)"/>
			<path class="ln-br" d="M618 132H708" marker-end="url(#ex-ah-br)"/>
			<path class="ln" d="M764 132H842" marker-end="url(#ex-ah-m)"/>
			<circle class="r-user" cx="52" cy="132" r="20"/>
			<g transform="translate(44 124)">
				<circle class="ico ico-user" cx="8" cy="5" r="3"/>
				<path class="ico ico-user" d="M2.8 14.2C3.5 11.4 5.4 9.8 8 9.8C10.6 9.8 12.5 11.4 13.2 14.2"/>
			</g>
			<text class="t-xs t-sb" x="52" y="172" text-anchor="middle">用户输入</text>
			<rect class="r-ctx" x="148" y="114" width="16" height="36" rx="3.5"/>
			<rect class="r-ctx" x="167" y="114" width="16" height="36" rx="3.5"/>
			<rect class="r-ctx-hi" x="186" y="114" width="18" height="36" rx="3.5"/>
			<text class="t-xs t-sb" x="176" y="172" text-anchor="middle">上下文</text>
			<circle class="r-model" cx="316" cy="132" r="26"/>
			<circle class="r-model-ring" cx="316" cy="132" r="17"/>
			<text class="t-s t-b t-ink" x="316" y="136" text-anchor="middle">模型</text>
			<text class="t-xs t-sb" x="316" y="172" text-anchor="middle">推理生成</text>
			<rect class="r-exec" x="526" y="102" width="88" height="60" rx="8"/>
			<line class="r-exec-line" x1="526" y1="116" x2="614" y2="116"/>
			<circle class="f-bd" cx="537" cy="109" r="2"/>
			<circle class="f-wn" cx="545" cy="109" r="2"/>
			<circle class="f-ok" cx="553" cy="109" r="2"/>
			<text class="t-s t-b t-ink" x="570" y="136" text-anchor="middle">工具执行</text>
			<text class="t-xs t-exec" x="570" y="152" text-anchor="middle">唯一副作用点</text>
			<rect class="r-obs" x="714" y="110" width="48" height="44" rx="7"/>
			<line class="ln-soft" x1="723" y1="123" x2="753" y2="123"/>
			<line class="ln-soft" x1="723" y1="132" x2="748" y2="132"/>
			<line class="ln-soft" x1="723" y1="141" x2="742" y2="141"/>
			<text class="t-xs t-sb" x="738" y="172" text-anchor="middle">观察回填</text>
			<circle class="card" cx="868" cy="132" r="20"/>
			<rect class="f-mut" x="862" y="126" width="12" height="12" rx="2"/>
			<text class="t-xs t-sb" x="868" y="172" text-anchor="middle">收尾</text>
			<circle class="step-ring" cx="110" cy="132" r="9"/>
			<text class="step-num" x="110" y="135.5" text-anchor="middle">1</text>
			<text class="t-xs t-sb t-mono" x="110" y="90" text-anchor="middle">UserPrompt</text>
			<text class="t-xs t-m" x="110" y="105" text-anchor="middle">输入校验/展开</text>
			<circle class="step-ring" cx="248" cy="132" r="9"/>
			<text class="step-num" x="248" y="135.5" text-anchor="middle">2</text>
			<text class="t-xs t-sb t-mono" x="248" y="90" text-anchor="middle">BeforeModel</text>
			<text class="t-xs t-m" x="248" y="105" text-anchor="middle">注上下文/短路</text>
			<circle class="step-ring" cx="392" cy="132" r="9"/>
			<text class="step-num" x="392" y="135.5" text-anchor="middle">3</text>
			<text class="t-xs t-sb t-mono" x="392" y="90" text-anchor="middle">AfterModel</text>
			<text class="t-xs t-m" x="392" y="105" text-anchor="middle">审查/防空转</text>
			<circle class="step-ring-br" cx="482" cy="132" r="10"/>
			<text class="step-num-on" x="482" y="135.5" text-anchor="middle">4</text>
			<text class="t-xs t-b t-br t-mono" x="482" y="90" text-anchor="middle">PreTool</text>
			<text class="t-xs t-br" x="482" y="105" text-anchor="middle">防副作用闸</text>
			<circle class="step-ring-br" cx="664" cy="132" r="10"/>
			<text class="step-num-on" x="664" y="135.5" text-anchor="middle">5</text>
			<text class="t-xs t-sb t-mono" x="664" y="90" text-anchor="middle">PostTool</text>
			<text class="t-xs t-m" x="664" y="105" text-anchor="middle">洗观察/失败</text>
			<circle class="step-ring" cx="804" cy="132" r="9"/>
			<text class="step-num" x="804" y="135.5" text-anchor="middle">6</text>
			<text class="t-xs t-sb t-mono" x="804" y="90" text-anchor="middle">Stop / Abort</text>
			<text class="t-xs t-m" x="804" y="105" text-anchor="middle">验收/中断</text>
			<path class="ln-br dash" d="M482 180Q482 188 474 188H244Q236 188 236 196V204" marker-end="url(#ex-ah-br)"/>
			<path class="ln dash" d="M664 144V204" marker-end="url(#ex-ah-m)"/>
			<rect class="zone" x="24" y="208" width="424" height="148" rx="12"/>
			<text class="t-kicker t-br" x="42" y="230">02 · PRE-TOOL 阀门 · 动作未发生（唯一防副作用点）</text>
			<path class="ln-br" d="M42 294H100" marker-end="url(#ex-ah-br)"/>
			<polygon class="r-exec" points="140,264 176,294 140,324 104,294"/>
			<text class="t-xs t-b t-ink" x="140" y="298" text-anchor="middle">闸门</text>
			<path class="ln-ok" d="M172 284C200 268 214 258 246 258" marker-end="url(#ex-ah-ok)"/>
			<path class="ln-bd" d="M176 294H246" marker-end="url(#ex-ah-bd)"/>
			<path class="ln-wn dash" d="M172 304C200 320 214 330 246 330" marker-end="url(#ex-ah-wn)"/>
			<rect class="r-ok" x="252" y="244" width="180" height="28" rx="6"/>
			<text class="t-xs t-sb t-ok" x="342" y="262" text-anchor="middle">allow / modify · 改参重校验</text>
			<rect class="r-bd" x="252" y="280" width="180" height="28" rx="6"/>
			<text class="t-xs t-b t-bd" x="342" y="298" text-anchor="middle">deny (exit 2) · 零触碰回填原因</text>
			<rect class="r-wn" x="252" y="316" width="180" height="28" rx="6"/>
			<text class="t-xs t-sb t-ink" x="342" y="334" text-anchor="middle">suspend · 挂起转人工审批</text>
			<rect class="zone-subtle dash" x="472" y="208" width="424" height="148" rx="12"/>
			<text class="t-kicker" x="490" y="230">02 · POST-TOOL 滤网 · 副作用已落地（仅能洗观察）</text>
			<path class="r-ctx" d="M496 274V310C496 314 512 318 534 318C556 318 572 314 572 310V274Z"/>
			<ellipse class="r-ctx-hi" cx="534" cy="274" rx="38" ry="8"/>
			<text class="t-xs t-sb t-ink" x="534" y="301" text-anchor="middle">磁盘 / 外网</text>
			<text class="t-xs t-m" x="534" y="338" text-anchor="middle">已变更 · 不可撤回</text>
			<path class="ln" d="M578 294H618" marker-end="url(#ex-ah-m)"/>
			<path class="r-obs" d="M624 262L716 276V312L624 326Z"/>
			<text class="t-xs t-b t-ink" x="666" y="291" text-anchor="middle">输出滤网</text>
			<text class="t-xs t-m" x="666" y="307" text-anchor="middle">脱敏 · 截断</text>
			<path class="ln" d="M722 294H754" marker-end="url(#ex-ah-m)"/>
			<rect class="r-ok" x="760" y="266" width="120" height="56" rx="8"/>
			<text class="t-xs t-b t-ink" x="820" y="290" text-anchor="middle">干净观察结果</text>
			<text class="t-xs t-m" x="820" y="308" text-anchor="middle">格式整理 / 追加提醒</text>
			<line class="ln-soft dash" x1="24" y1="374" x2="896" y2="374"/>
			<text class="t-kicker" x="24" y="396">03 · OUT-OF-LOOP · 循环外 6 组生命周期、交互与环境挂载点</text>
			<rect class="r-ctx" x="24" y="410" width="280" height="66" rx="10"/>
			<circle class="step-ring" cx="44" cy="431" r="9.5"/>
			<text class="step-num" x="44" y="434.5" text-anchor="middle">7</text>
			<text class="t-s t-b t-ink" x="61" y="435">会话与规则</text>
			<text class="t-xs t-ctx t-mono" x="290" y="435" text-anchor="end">Session / Rules</text>
			<text class="t-xs t-m" x="36" y="460">装环境与规则载入 · 会话结束归档计费</text>
			<rect class="r-obs" x="320" y="410" width="280" height="66" rx="10"/>
			<circle class="step-ring" cx="340" cy="431" r="9.5"/>
			<text class="step-num" x="340" y="434.5" text-anchor="middle">8</text>
			<text class="t-s t-b t-ink" x="357" y="435">压缩与切模型</text>
			<text class="t-xs t-obs t-mono" x="586" y="435" text-anchor="end">Compact / Switch</text>
			<text class="t-xs t-m" x="332" y="460">压缩前落盘与重载约束 · 切模型前校验</text>
			<rect class="r-wn" x="616" y="410" width="280" height="66" rx="10"/>
			<circle class="step-ring" cx="636" cy="431" r="9.5"/>
			<text class="step-num" x="636" y="434.5" text-anchor="middle">9</text>
			<text class="t-s t-b t-ink" x="653" y="435">审批与通知</text>
			<text class="t-xs t-wn t-mono" x="882" y="435" text-anchor="end">Perm / Notify</text>
			<text class="t-xs t-m" x="628" y="460">编程接管权限裁决 · 空闲与等待外部提醒</text>
			<rect class="r-user" x="24" y="490" width="280" height="66" rx="10"/>
			<circle class="step-ring" cx="44" cy="511" r="9.5"/>
			<text class="step-num" x="44" y="514.5" text-anchor="middle">10</text>
			<text class="t-s t-b t-ink" x="61" y="515">外部交互追问</text>
			<text class="t-xs t-user t-mono" x="290" y="515" text-anchor="end">Elicitation</text>
			<text class="t-xs t-m" x="36" y="540">拦截、审计或自动应答工具/MCP 参数追问</text>
			<rect class="r-model" x="320" y="490" width="280" height="66" rx="10"/>
			<circle class="step-ring" cx="340" cy="511" r="9.5"/>
			<text class="step-num" x="340" y="514.5" text-anchor="middle">11</text>
			<text class="t-s t-b t-ink" x="357" y="515">多 Agent 协同</text>
			<text class="t-xs t-model t-mono" x="586" y="515" text-anchor="end">Subagent / Task</text>
			<text class="t-xs t-m" x="332" y="540">子任务启停追踪 · 交卷验收与空闲门禁</text>
			<rect class="r-ok" x="616" y="490" width="280" height="66" rx="10"/>
			<circle class="step-ring" cx="636" cy="511" r="9.5"/>
			<text class="step-num" x="636" y="514.5" text-anchor="middle">12</text>
			<text class="t-s t-b t-ink" x="653" y="515">工作区与隔离树</text>
			<text class="t-xs t-ok t-mono" x="882" y="515" text-anchor="end">Config / Worktree</text>
			<text class="t-xs t-m" x="628" y="540">拦配置篡改 · 响应目录文件变更与工作树建删</text>
		</svg>
	</div>
	<figcaption>示意：主循环内 6 个挂载点串联单轮推理与工具执行，其中 PreTool 是唯一防副作用阀门、PostTool 仅作输出滤网；循环外 6 组挂载点覆盖会话、运行态维护、人机交互、多 Agent 协同与工作区环境。</figcaption>
</figure>

12 类挂载点构成了正交的完整生命周期设计；具体运行时会按产品定位开放子集（例如部分 CLI 只暴露工具与收尾点而不开放模型请求层，SDK 则偏重模型与工具中间件）[4][5][6][7][8]：

| 归属 | 挂载点（抽象事件族） | 触发时机 | 可用控制语义 | 典型用途 |
| --- | --- | --- | --- | --- |
| **主循环内** | ① 输入提交（`UserPromptSubmit` / `Expansion`） | 用户消息入窗及提示词展开前 | 改写、注入、阻断 | 敏感输入拦截、附加团队指令、展开快捷语 |
| **主循环内** | ② 模型请求前（`BeforeModel` / `PreModelRequest`） | 上下文拼装完毕、发往模型前 | 改写、阻断、缓存短路 | 注入分支与目录环境、动态裁工具、语义缓存直出 |
| **主循环内** | ③ 模型响应后（`AfterModel` / `MessageDisplay`） | 模型返回结果或渲染展示前 | 审查阻断、改写、重试 | 输出合规校验、识别重复空转死循环、展示脱敏 |
| **主循环内** | ④ 工具执行前（`PreToolUse` / `PreSkillCommand`） | 工具或技能脚本执行前（**唯一防副作用点**） | 放行、改参、阻断、挂起、合成 | 拦截 `.env` 与高危命令、路径白名单、人工审批 |
| **主循环内** | ⑤ 工具执行后（`PostToolUse` / `Failure` / `Batch`） | 单次成功、报错或整批调用结束后（副作用已落地） | 改写观察、追加提醒 | 输出脱敏与大日志截断、自动格式化、失败恢复引导 |
| **主循环内** | ⑥ 回合收尾与中断（`Stop` / `StopFailure` / `Interrupt`） | 模型准备交卷、API 异常中止或用户主动打断时 | 正常收尾可驳回打回循环；异常与中断用于清理告警 | 交卷前强制跑单测与静态检查（未过打回），异常或中断时清理现场与上报 |
| **循环外** | ⑦ 会话与规则（`SessionStart / End` / `InstructionsLoaded`） | 会话创建恢复、规则文件动态载入、以及会话结束时 | 启动与载入可注上下文；结束仅通知 | 初始化环境、首屏注入状态、审计规则加载、归档计费 |
| **循环外** | ⑧ 压缩与切模型（`Pre / PostCompact` / `ModelSwitch`） | 触发上下文压缩前后、运行中切换模型前后 | 通知、落盘或重载约束；切模型前可校验 | 压缩前抢救状态落盘、压缩后重挂约束、切模型配额与能力检查 |
| **循环外** | ⑨ 审批与通知（`PermissionRequest / Denied` / `Notification`） | 触发权限确认、权限被拒或会话空闲等待输入时 | 审批可编程裁决；通知纯只读 | 按组织策略自动批复低危权限、向桌面或 IM 推送等待提醒 |
| **循环外** | ⑩ 外部交互追问（`Elicitation` / `ElicitationResult`） | 外部工具或 MCP 在执行中途向用户追问参数前后 | 拦截、审计、预填应答或拒绝 | 阻断可疑外部弹窗、按策略自动填写非敏感参数、留痕审计 |
| **循环外** | ⑪ 多 Agent 协同（`SubagentStart / Stop` / `Task` / `TeammateIdle`） | 派生子任务启停、任务建完或协同成员空闲时 | 启动追踪；收尾与空闲可验收驳回继续执行 | 隔离核算子任务成本、交卷前独立校验产物、协同质量门禁 |
| **循环外** | ⑫ 工作区与隔离树（`ConfigChange` / `File / Cwd` / `Worktree`） | 配置、目录或文件热变更，以及创建与清理隔离工作树时 | 配置变更与工作树建删可拦截接管；目录文件变化热响应 | 阻断未授权配置篡改、热重载依赖环境、接管隔离分支初始化与清理 |

真实研发中，绝大多数稳定性收益集中在三处高杠杆扩展：上下文环境注入（②⑦）、执行前护栏与防空转检测（③④）、以及执行后自动格式化与退出前单测自检（⑤⑥）[9]。以最常见的「拦截修改 `.env` 文件」为例，外部进程型 Hook 的配置与脚本非常直观（以主流 CLI 的 JSON 协议为例）[4]：

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Edit|Write",
        "hooks": [{ "type": "command", "command": "python3 .hooks/protect_env.py" }]
      }
    ]
  }
}
```

```python
import json, sys

payload = json.load(sys.stdin)
path = payload.get("tool_input", {}).get("file_path", "")
if path.endswith(".env") or "/.env." in path:
    print("Blocked: .env files must be edited manually.", file=sys.stderr)
    sys.exit(2)
```

实现这类 Hook 时有两处容易踩坑的语义细节：

- **外部进程退出码通常是三分，不是二分**：主流 CLI 协议约定 `0` 为正常放行、特定码 `2` 才触发硬阻断并将 `stderr` 回填模型，习惯写的 `exit 1` 往往仅作非阻断告警，动作仍会照常执行 [4][5]。
- **`PreTool` 挂起与 `PermissionRequest` 分工明确**：前者返回 `suspend` 负责把某次高危工具调用送入审批流程，后者则在审批触发后接管裁决（如按组织策略自动批复低危请求或转发至外部审批通道）。

### 返回协议与组合

挂载点的实际控制力取决于运行时对返回值的解释：

| 返回值语义 | 运行时动作 | 典型用途 |
| --- | --- | --- |
| 观察（空返回） | 主流程原样继续 | 审计日志、耗时监控、轨迹上报 |
| 改写（`modify`） | 替换入参或输出后继续 | 补默认参数、拼装上下文、脱敏裁剪 |
| 阻断（`deny`） | 取消原动作，改变控制流 | 拦截 `.env` 写入、路径保护、收尾单测驳回 |
| 合成（`synthesize`） | 跳过真实执行，直接塞回合成结果 | 缓存命中、降级兜底、测试桩 |

允许扩展返回值改写执行流时，必须守住两条核心不变量：

- **改参不绕过防线（针对 `modify`）**：扩展修改工具入参或路径后，必须重新执行 Schema 校验与权限检查，审计日志同时留存原值与终值，防止合法低危调用被改写成越权动作。
- **合成结果不冒充真实执行（针对 `synthesize`）**：跳过真实工具塞回缓存、降级或测试桩输出时，必须显式标明非实时来源，避免模型误以为外部状态已真实变更或最新读取。

在「防止观测埋点误伤主流程」与「保持扩展写法统一」之间，各框架的接口形态由此分成两派 [6][7][8][10]：

| 接口流派 | 代表框架 | 接口设计 | 优势与代价 |
| --- | --- | --- | --- |
| **观察与管控分离派** | OpenAI Agents SDK、Vercel AI SDK | 埋点回调无返回值，改写与阻断拆进专门的护栏或 Middleware | 类型安全，埋点改不坏主业务；策略入口较分散 |
| **观察与管控合一派** | Google ADK、Semantic Kernel、多数 CLI Hooks | 同一回调返回空即观察、返回对象即短路，或靠调用 `next()` 放行 | 心智统一，易写重试与缓存；漏调 `next()` 会静默跳过执行 |

同一位置挂载多个扩展时，按数据流向分为观察者、责任链与洋葱中间件三种组合形态：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 318" role="img" aria-labelledby="ex-t-chain ex-d-chain">
			<title id="ex-t-chain">多扩展的三种组合形态：观察者、责任链与洋葱中间件</title>
			<desc id="ex-d-chain">三栏各自以几何拓扑直观对照三种扩展组合：左栏观察者由脉冲源并发扇出至审计、指标、追踪三个无回传端点；中栏责任链沿主轴顺序经过三道闸门，第二道命中拒绝即侧向短路返回，第三道未到达；右栏洋葱中间件绘为三层同心圆环，请求依次穿透外环、内环直达核心 target 后逆序折返，同时示意内环缓存命中可直接零调用折返。</desc>
			<defs>
				<marker id="ex-ah2-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ex-ah2-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ex-ah2-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ex-ah2-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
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
			<text class="t-xs t-m" x="158" y="284" text-anchor="middle">并发扇出 · 无回传 · fail-open</text>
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
			<text class="t-xs t-m" x="452" y="284" text-anchor="middle">按序裁决 · 拒绝优先截断</text>
			<circle class="r-ctx" cx="774" cy="156" r="106"/>
			<circle class="r-obs" cx="774" cy="156" r="72"/>
			<circle class="r-model" cx="774" cy="156" r="35"/>
			<text class="t-xs t-m" x="774" y="72" text-anchor="middle">限流 · 重试</text>
			<text class="t-xs t-sb t-ink" x="774" y="106" text-anchor="middle">缓存 · 脱敏</text>
			<text class="t-xs t-b t-model" x="774" y="153" text-anchor="middle">target</text>
			<text class="t-xs t-model" x="774" y="169" text-anchor="middle">next()</text>
			<text class="t-xs t-obs" x="774" y="212" text-anchor="middle">缓存短路</text>
			<path class="ln-model" d="M614 142H734" marker-end="url(#ex-ah2-mod)"/>
			<text class="t-xs t-b t-model" x="636" y="133" text-anchor="middle">进</text>
			<path class="ln dash" d="M736 170H616" marker-end="url(#ex-ah2-m)"/>
			<text class="t-xs t-m" x="636" y="187" text-anchor="middle">出</text>
			<circle class="f-obs" cx="722" cy="142" r="2.5"/>
			<path class="ln-obs dash" d="M722 142C708 148 708 164 719 169" marker-end="url(#ex-ah2-obs)"/>
			<text class="t-xs t-m" x="760" y="284" text-anchor="middle">正序进入 · 0 / 1 / N 次调用 · 逆序返回</text>
		</svg>
	</div>
	<figcaption>示意：观察者适合无副作用埋点，责任链适合按优先级做互斥裁决，洋葱中间件天然承载重试、缓存与脱敏包装。</figcaption>
</figure>

多扩展协同的聚合语义与故障策略须由运行时明确约定：

- **策略聚合遵循严格收缩原则**：任一扩展返回 `deny` 即刻短路终止；多条过滤规则组合时遵循「黑名单取并集、白名单取交集」，确保每增加一道护栏只会收紧而不会放宽边界（例如两条规则分别仅允许写入 `src/` 与 `docs/`，若对白名单误取并集，实际放行范围反而会扩大至两个目录）。
- **明确执行顺序与改写合并规则**：并行触发且无固定顺序的扩展彼此不可存在数据依赖；若多个扩展需要顺序改写同一份入参或输出，运行时必须定义明确的优先级顺序，并约定字段级合并与整块覆盖的语义。
- **区分业务拒绝与系统故障**：扩展合法返回 `deny` 属于业务拒绝，应将原因回填给模型以调整策略；扩展自身崩溃、超时或输出损坏则属于系统故障，须按职责分流处置——观测类遵循 fail-open（仅记录日志，不中断主流程），策略类遵循 fail-closed 并设置秒级超时，超时时向模型返回「护栏暂不可用」而非「权限不足」。实践中尤其要防范**隐式 fail-open**：外部脚本向 `stdout` 输出调试日志破坏 JSON 决策结构后，若宿主将解析失败静默视为放行，安全护栏即告失效。

### 运行形态与信任

循环控制的扩展代码在操作系统中有两种典型运行形态：一是在 SDK 或框架代码中直接注册**进程内回调函数**（与 Agent 主循环跑在同一进程内），二是在 CLI 配置中挂接**外部脚本子进程**（每到达挂载点即由宿主拉起独立短进程，执行完毕后退出）。两者在数据传递、状态保持与故障隔离上的取舍如下：

| 对比维度 | 进程内回调（SDK / 框架路线） | 外部短进程（CLI 路线） |
| --- | --- | --- |
| 决策返回与数据传递 | 直接访问内存对象、修改入参、抛出异常或控制 `next()` 调用 | 通过 `stdin` 接收输入，凭退出码与 `stdout` 结构化 JSON 返回决策（诊断日志必须输出至 `stderr`） |
| 语言与状态保持 | 须与宿主同语言；可直接复用内存缓存、长连接池，并动态注册工具 | 不限实现语言（Python、Shell、Go 等均可）；每次触发重新启动，无法维持内存常驻状态 |
| 故障隔离与超时控制 | 与宿主同权限且共享进程空间，崩溃或死循环会波及主进程，超时难以强杀 | 子进程崩溃不波及主进程，超时可直接通过操作系统信号终止整个进程组 |

采用外部脚本形态时，还须划清代码来源的信任边界：仅来自用户本机个人配置的 Hook 默认可控，可直接执行；一旦允许将 Hook 提交进代码仓库随项目共享，开发者在 `git clone` 陌生仓库后若未经确认便自动运行自带脚本，攻击者即可趁机窃取本机凭据或执行破坏命令。

因此，针对仓库内嵌脚本须建立**首次人工确认与内容哈希校验**机制：首次执行前由用户弹窗授权并记录脚本内容的哈希指纹，后续若脚本在 `git pull` 等更新中被篡改（哈希失配），即刻拦截并要求重新确认，同时叠加后文的操作系统隔离限制其权限范围。

---

## 交互接口

**交互接口**统一承接人机与程序两侧进入 Harness 的所有会话。设计的核心底线是**将会话协议（会话、流式事件、双向审批与取消语义）与底层通信通道（`stdio`、HTTP/SSE、WebSocket、PTY）解耦**：换传输通道不改业务语义，换底层运行时才重核工具、审批与恢复边界。

### 交互形态与协议

对外交互首先分清**人机前端界面**与**程序接入接口**：终端 CLI、桌面 App、Web 与 IDE 属于面向人类的前端外壳，负责渲染流式进展、审批弹窗与中断控制，底层直连运行时或消费跨进程会话协议。面向业务系统、编辑器宿主与自动化流水线的程序接口，按耦合方式与结构化程度递进分为五类：

| 程序接口 | 物理连接方式 | 控制能力与取舍 | 典型场景 |
| --- | --- | --- | --- |
| **进程内 SDK** | 作为代码库引入宿主进程，直接方法与回调调用 | 零协议编解码、事件流类型安全；强绑定编程语言与 SDK 版本 | 语言栈匹配，且所需控制点均已暴露 |
| **本机跨进程会话协议** | 拉起本机子进程或本地服务，双向传输 JSON-RPC 等结构化消息 | 完整支持多轮会话、流式进展与中途双向审批；单一产品深度集成用**原生 RPC**（能力最全），多编辑器与多 Agent 互通则用 **ACP**（Agent Client Protocol）等开放协议（独有能力降级）[11] | IDE 插件、桌面宿主与本地 Agent 协作平台 |
| **远程任务 API** | 通过 HTTP / SSE / WebSocket 连接远端托管执行环境 | 支持异步提交、订阅流、补输入与取消，跨语言通用；需自行治理鉴权、重试去重与结果留存 | 多语言业务服务、云端后台长任务 |
| **非交互式 CLI（Headless CLI）** | 拉起一次性命令行子进程，从 `stdout` 读取结构化 JSON 输出 | 上手最快，无协议适配门槛；需自管子进程生命周期与版本兼容，复杂中途审批支持有限 | CI、批处理脚本与非交互流水线 |
| **伪终端（PTY）** | 模拟键盘输入并读取终端字符流（无结构化协议时的兜底手段） | 不依赖目标工具暴露接口，但最为脆弱，终端局部重绘或界面改版极易导致状态推断失效 | 缺乏任何结构化接口，或产品本身需嵌入真实终端 |

封装或选型程序接口时，有两类常见落差需要提前规避：

- **协议封装无法补齐底层缺失的控制能力**：例如为仅支持单次运行的 CLI 外包一层 ACP 适配器接入 IDE，若底层进程本身不支持中途挂起审批或信号取消，外层协议只能退化为提前放行或强杀整个子进程，无法凭空提供双向审批能力。
- **自动化调用须规避交互阻塞与画面解析**：供脚本或调度器调用的 CLI 一旦在缺参数或确认环节停在 `Continue? [y/N]` 交互提示上就会永久卡死，必须提供非交互模式、结构化输出与明确退出码；同理，靠 PTY 抓取带局部重绘与 ANSI 控制符的交互式终端（TUI），不仅难以稳定解析输出，长驻界面在单轮任务完成后也不会退出进程，极难准确判定终态。

### 双向审批与容错

跨进程流式交互必须把**单次请求、单个任务、整个会话**拆开编号。若用 **JSON-RPC 2.0** 封装消息，带 `id` 的 `request` 必有响应，不带 `id` 的 `notification` 不回响应，取消则作为显式应用层动作传到底层进程组 [12]。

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

围绕长程流式会话与外部副作用，Harness 交互层需要专门兜住三类容错边界：

- **断线重连与会话分叉的三层恢复边界**：
  - **对话轨迹**：可从日志完整还原，但记录本身不证明外部世界未发生副作用。
  - **本机运行环境**：终端当前目录、虚拟环境与后台进程随进程退出而丢失，恢复时须先探活再重建。
  - **外部业务资源**：已发邮件、已写库记录等外部变更绝不会随会话分叉自动回滚。
- **跨厂商模型故障切换**：将厂商无关的标准任务记录（消息、工具名、参数、调用编号与真实结果）与厂商原始响应分开存储；主模型限流或故障切往另一家模型时，从标准记录重建上下文，避免私有字段不兼容或重复执行已成功工具。
- **长推理保活与假死区分**：模型深度思考期间可能长时间不输出可见正文，空闲超时检测须结合思考增量或心跳事件，避免把正常推理误判为连接假死而强行中断。

---

## 异步调度

同步请求—响应模式难以承载耗时构建、等待外部回复、定时巡检或多 Agent 协作。进入**异步调度**后，Harness 按分布式 Actor 模型将 Agent 的外部边界抽象为对称的两侧：来自外界的唤醒统称**入站事件（Event）**，Agent 在执行循环内主动发起的动作统称**出站工具（Tool）**；同一条跨主体消息在发送方表现为出站工具，在接收方即表现为入站事件。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 384" role="img" aria-labelledby="ig-t-sym ig-d-sym">
			<title id="ig-t-sym">事件驱动运行时的入站事件、出站工具与双主体视角对称</title>
			<desc id="ig-d-sym">上半区展示单个 Agent 主视角的方向边界：左侧为人像、同构 Agent 双环与钟表盘三类入站事件源，经汇聚弧线唤醒中央同心双环的当前 Agent，再分流到右侧 3D 圆柱数据库代表的感知工具、迷你终端窗口代表的执行工具及双向圆环代表的协同工具；下半区以面对面双圆展示视角对称，同一条跨主体消息在发送方 A 侧是出站 Tool，在接收方 B 侧即为入站 Event，异步回复后沿虚线回流唤醒 A。</desc>
			<defs>
				<marker id="ig-ah-sym-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah-sym-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="36" y="30">INBOUND · 入站事件</text>
			<text class="t-kicker t-model" x="410" y="30" text-anchor="middle">CURRENT AGENT</text>
			<text class="t-kicker" x="784" y="30" text-anchor="end">OUTBOUND · 出站工具</text>
			<line class="ln-soft" x1="36" y1="258" x2="784" y2="258"/>
			<path class="ln" d="M248 76C296 76 298 128 342 128" marker-end="url(#ig-ah-sym-m)"/>
			<path class="ln" d="M248 148H342" marker-end="url(#ig-ah-sym-m)"/>
			<path class="ln" d="M248 220C296 220 298 168 342 168" marker-end="url(#ig-ah-sym-m)"/>
			<text class="t-xs t-m" x="310" y="68" text-anchor="middle">唤醒</text>
			<path class="ln" d="M476 128C520 128 524 76 570 76" marker-end="url(#ig-ah-sym-m)"/>
			<path class="ln" d="M476 148H568" marker-end="url(#ig-ah-sym-m)"/>
			<path class="ln" d="M476 168C520 168 524 220 572 220" marker-end="url(#ig-ah-sym-m)"/>
			<text class="t-xs t-m" x="510" y="68" text-anchor="middle">调用</text>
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
			<circle class="r-model-ring dash" cx="410" cy="148" r="62"/>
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
			<text class="t-kicker" x="36" y="280">PERSPECTIVE SYMMETRY · 视角对称：同一个跨主体动作在收发两端互为镜像</text>
			<path class="ln-model" d="M128 318Q180 304 234 304"/>
			<path class="ln-model" d="M586 304Q640 304 688 318" marker-end="url(#ig-ah-sym-mod)"/>
			<path class="ln dash" d="M692 338Q624 352 562 355"/>
			<path class="ln dash" d="M258 355Q196 352 132 338" marker-end="url(#ig-ah-sym-m)"/>
			<circle class="r-model" cx="104" cy="328" r="24"/>
			<text class="t-b t-model" x="104" y="333" text-anchor="middle">A</text>
			<text class="t-xs t-m" x="104" y="368" text-anchor="middle">发送方 Agent A</text>
			<circle class="r-user" cx="716" cy="328" r="24"/>
			<text class="t-b t-user" x="716" y="333" text-anchor="middle">B</text>
			<text class="t-xs t-m" x="716" y="368" text-anchor="middle">接收方 Agent B / 人类</text>
			<path class="r-exec" d="M242 290H410V318H242A6 6 0 0 1 236 312V296A6 6 0 0 1 242 290Z"/>
			<path class="r-ctx" d="M410 290H578A6 6 0 0 1 584 296V312A6 6 0 0 1 578 318H410Z"/>
			<text class="t-xs t-exec t-b" x="316" y="308" text-anchor="middle">A 视角：出站 Tool</text>
			<text class="t-xs t-ctx t-b" x="504" y="308" text-anchor="middle">B 视角：入站 Event</text>
			<circle class="step-ring" cx="410" cy="304" r="9"/>
			<text class="t-xs t-b" x="410" y="307.5" text-anchor="middle">=</text>
			<text class="t-xs t-m" x="410" y="359" text-anchor="middle">B 回复 / 审批 / 定时到点 → 回流为 A 的入站 Event</text>
		</svg>
	</div>
	<figcaption>示意：入站事件从外部唤醒当前 Agent，出站工具作用于外部环境；同一跨主体消息在发送方与接收方互为镜像。</figcaption>
</figure>

落地异步运行时抓住两条核心约束：

- **长等待交给运行时，严禁模型空转轮询**：后台命令或远端长任务返回任务编号后当前回合立刻结束，由运行时按钩子、定时（Cron）、心跳、Webhook 或超时过滤后再投递事件唤醒模型，避免每吐一行日志就烧一次推理。
- **无人值守响应配独立虚拟身份**：异步调度意味着 Agent 会在无人在场时自动响应邮件、回调或定时任务并触发外部动作；若共用用户主账号，一旦被不可信外部消息诱导或误操作，破坏半径会直接波及主账号全部权限。给后台常驻助理配备专属邮箱、独立账号与受限工作区，才能把影响锁在可控范围内，并便于独立审计与随时撤销。

---

## 资源隔离

Hook 与 Middleware 仍运行在应用层，一旦遭遇命令拼接绕过、子进程逃逸或外部不可信数据引发的间接提示注入，就必须依靠操作系统与虚拟化层的**资源隔离**守住物理破坏半径 [13][14]。同时，物理沙箱也是**降低高频人工审批打扰**的前提：内核层锁死可写目录与网络白名单后，边界内的日常操作即可静默放行，仅在越界时才中断确认。隔离按边界强度分四级逐层嵌套，防护面与启动成本同步递增：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 302" role="img" aria-labelledby="ig-t-iso ig-d-iso">
			<title id="ig-t-iso">四级执行环境隔离的物理栈剖面对比</title>
			<desc id="ig-d-iso">横向四列同基准对比 L1 单命令沙箱、L2 运行时进程沙箱、L3 容器与 L4 microVM 的真实物理栈剖面：前三列底部均落在同一条共享宿主 OS 内核基准线上，安全隔离边界从 L1 仅包裹单条受控命令，逐步扩展到 L2 覆盖整个 Agent 进程树、L3 增加独立 Mount/PID/Net 命名空间；第四列 L4 microVM 则将隔离边界下沉至 Hypervisor 之上，引入完全独立的 Guest OS 内核。</desc>
			<defs>
				<marker id="ig-ah-iso-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ok" x="24" y="26">ISOLATION STACK · 四级隔离物理栈剖面</text>
			<text class="t-xs t-m" x="720" y="26" text-anchor="end">隔离强度与启动开销递增</text>
			<path class="ln" d="M730 22H852" marker-end="url(#ig-ah-iso-m)"/>
			<text class="t-s t-b t-exec" x="122" y="58" text-anchor="middle">L1 · 单命令沙箱</text>
			<text class="t-s t-b t-ctx" x="334" y="58" text-anchor="middle">L2 · 进程沙箱</text>
			<text class="t-s t-b t-model" x="546" y="58" text-anchor="middle">L3 · 容器</text>
			<text class="t-s t-b t-ok" x="758" y="58" text-anchor="middle">L4 · microVM</text>
			<rect class="r-exec dash" x="25" y="72" width="194" height="74" rx="10"/>
			<g transform="translate(56 85)">
				<rect class="ico ico-exec" x="2" y="5.5" width="9" height="7" rx="1.5"/>
				<path class="ico ico-exec" d="M4 5.5V4A2.5 2.5 0 0 1 9 4V5.5"/>
			</g>
			<text class="t-xs t-b t-exec" x="74" y="96">单条受控命令</text>
			<text class="t-xs t-m" x="122" y="120" text-anchor="middle">仅框住单命令与有限子进程</text>
			<rect class="card-soft" x="25" y="154" width="194" height="68" rx="8"/>
			<text class="t-xs t-sb t-ink" x="122" y="182" text-anchor="middle">Agent 主进程 · 其他工具</text>
			<text class="t-xs t-m" x="122" y="202" text-anchor="middle">文件 / Hook / 远端接口在壳外</text>
			<rect class="zone" x="25" y="230" width="194" height="34" rx="7"/>
			<text class="t-xs t-sb t-m" x="122" y="251" text-anchor="middle">共享宿主 OS 内核</text>
			<rect class="r-ctx" x="237" y="72" width="194" height="114" rx="10"/>
			<g transform="translate(262 84)">
				<rect class="ico ico-ctx" x="2" y="5.5" width="9" height="7" rx="1.5"/>
				<path class="ico ico-ctx" d="M4 5.5V4A2.5 2.5 0 0 1 9 4V5.5"/>
			</g>
			<text class="t-xs t-b t-ctx" x="280" y="95">Seatbelt / Landlock</text>
			<rect class="card" x="249" y="108" width="170" height="66" rx="7"/>
			<text class="t-xs t-sb t-ink" x="334" y="135" text-anchor="middle">Agent 主进程</text>
			<text class="t-xs t-m" x="334" y="155" text-anchor="middle">全部工具与派生子进程</text>
			<rect class="card-soft" x="237" y="194" width="194" height="28" rx="7"/>
			<text class="t-xs t-m" x="334" y="212" text-anchor="middle">策略过滤文件与网络系统调用</text>
			<rect class="zone" x="237" y="230" width="194" height="34" rx="7"/>
			<text class="t-xs t-sb t-m" x="334" y="251" text-anchor="middle">共享宿主 OS 内核</text>
			<rect class="r-model" x="449" y="72" width="194" height="150" rx="10"/>
			<g transform="translate(490 84)">
				<rect class="ico ico-model" x="2" y="5.5" width="9" height="7" rx="1.5"/>
				<path class="ico ico-model" d="M4 5.5V4A2.5 2.5 0 0 1 9 4V5.5"/>
			</g>
			<text class="t-xs t-b t-model" x="508" y="95">容器隔离边界</text>
			<rect class="card" x="461" y="108" width="170" height="54" rx="7"/>
			<text class="t-xs t-sb t-ink" x="546" y="131" text-anchor="middle">Agent 与工具进程树</text>
			<text class="t-xs t-m" x="546" y="149" text-anchor="middle">独立根文件系统</text>
			<rect class="card-soft" x="461" y="169" width="170" height="42" rx="7"/>
			<text class="t-xs t-sb t-ink" x="546" y="187" text-anchor="middle">独立命名空间</text>
			<text class="t-xs t-mono t-m" x="546" y="203" text-anchor="middle">Mount · PID · Net</text>
			<rect class="zone" x="449" y="230" width="194" height="34" rx="7"/>
			<text class="t-xs t-sb t-m" x="546" y="251" text-anchor="middle">共享宿主 OS 内核</text>
			<rect class="r-ok" x="661" y="72" width="194" height="150" rx="10"/>
			<g transform="translate(696 84)">
				<rect class="ico ico-ok" x="2" y="5.5" width="9" height="7" rx="1.5"/>
				<path class="ico ico-ok" d="M4 5.5V4A2.5 2.5 0 0 1 9 4V5.5"/>
			</g>
			<text class="t-xs t-b t-ok" x="714" y="95">虚拟机隔离边界</text>
			<rect class="card" x="673" y="108" width="170" height="54" rx="7"/>
			<text class="t-xs t-sb t-ink" x="758" y="131" text-anchor="middle">Agent 与工具进程树</text>
			<text class="t-xs t-m" x="758" y="149" text-anchor="middle">独立磁盘与网络栈</text>
			<rect class="r-ok dash" x="673" y="169" width="170" height="42" rx="7"/>
			<text class="t-xs t-b t-ok" x="758" y="194" text-anchor="middle">独立 Guest OS 内核</text>
			<rect class="card-soft" x="661" y="230" width="194" height="34" rx="7"/>
			<text class="t-xs t-sb t-ink" x="758" y="251" text-anchor="middle">Hypervisor / 硬件虚拟化</text>
			<text class="t-xs t-m" x="122" y="284" text-anchor="middle">最小兜底 · 覆盖面最窄</text>
			<text class="t-xs t-sb t-ctx" x="334" y="284" text-anchor="middle">本地研发首选 · 低开销</text>
			<text class="t-xs t-m" x="546" y="284" text-anchor="middle">多租户标准 · 禁挂敏感目录</text>
			<text class="t-xs t-m" x="758" y="284" text-anchor="middle">强内核隔离 · 启动成本最高</text>
		</svg>
	</div>
	<figcaption>示意：L1–L3 均共享宿主 OS 内核，安全边界随层级扩大；L4 microVM 将边界下沉至独立内核。</figcaption>
</figure>

选用容器（L3）时切忌挂载 `docker.sock` 或宿主敏感目录，否则隔离立刻失效。更关键的是，隔离壳本身只是一堵物理墙，绝大多数击穿并非内核逃逸，而是**穿透隔离墙的三类资源通道配置过宽**，或**合法权限在间接提示注入下被拼接成外泄链**：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 356" role="img" aria-labelledby="ig-t-def ig-d-def">
			<title id="ig-t-def">穿壳三通道防越权与会话信息流防外泄红线</title>
			<desc id="ig-d-def">左半区以垂直沙箱隔离墙为界，展示任一级隔离壳都必须收紧的三类穿墙资源通道：文件通道仅放行工作区写入并拦截软链逃逸至宿主敏感目录；网络通道将模型 API 与工具白名单域名分流且其余默认断网；凭据通道在沙箱内仅保留占位符，请求穿墙经外部代理核验目标域名后再动态替换为真实密钥。右半区展示会话级信息流红线：当高敏私有数据读取、不可信外部输入与无审批公网外发三项各自合法的能力汇入同一会话时，间接提示注入可不越权即外泄数据，须在能力编排上切断三者之一。</desc>
			<defs>
				<marker id="ig-ah-d-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah-d-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah-d-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah-d-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-wn" x="24" y="26">CHANNEL GATES · 三类穿壳资源通道（防越权）</text>
			<text class="t-kicker t-bd" x="628" y="26">INFO FLOW · 信息流红线（防合法外泄）</text>
			<line class="ln-soft dash" x1="604" y1="16" x2="604" y2="340"/>
			<rect class="zone" x="24" y="44" width="184" height="292" rx="10"/>
			<text class="t-xs t-b t-m" x="116" y="64" text-anchor="middle">沙箱内 · 受控进程</text>
			<line class="ln-bd dash" x1="232" y1="74" x2="232" y2="336"/>
			<circle class="r-bd" cx="232" cy="58" r="14"/>
			<g transform="translate(226 51)">
				<rect class="ico ico-bd" x="1.5" y="6" width="9" height="6.5" rx="1.2"/>
				<path class="ico ico-bd" d="M3.8 6V4.2A2.2 2.2 0 0 1 8.2 4.2V6"/>
			</g>
			<text class="t-xs t-m" x="418" y="64" text-anchor="middle">沙箱外 · 宿主与外部世界</text>
			<rect class="r-exec" x="40" y="84" width="152" height="50" rx="8"/>
			<text class="t-xs t-b t-exec" x="116" y="105" text-anchor="middle">① 文件系统读写</text>
			<text class="t-xs t-m" x="116" y="123" text-anchor="middle">工作区写入 · 路径解析</text>
			<path class="ln-ok" d="M192 98H318" marker-end="url(#ig-ah-d-ok)"/>
			<text class="t-xs t-ok t-sb" x="276" y="92" text-anchor="middle">仅写工作区</text>
			<rect class="r-ok" x="326" y="78" width="256" height="32" rx="7"/>
			<text class="t-xs t-b t-ok" x="454" y="98" text-anchor="middle">目标工作区目录（放行）</text>
			<path class="ln-bd dash" d="M192 122H260Q268 122 268 130V132Q268 136 276 136H318" marker-end="url(#ig-ah-d-bd)"/>
			<rect class="r-bd-soft" x="326" y="118" width="256" height="32" rx="7"/>
			<text class="t-xs t-b t-bd" x="454" y="138" text-anchor="middle">✕ 阻断软链逃逸 → .ssh / 凭据 / 配置</text>
			<rect class="r-ctx" x="40" y="168" width="152" height="52" rx="8"/>
			<text class="t-xs t-b t-ctx" x="116" y="190" text-anchor="middle">② 网络外发出口</text>
			<text class="t-xs t-m" x="116" y="208" text-anchor="middle">模型与工具出口分离</text>
			<path class="ln-model" d="M192 182H318" marker-end="url(#ig-ah-d-mod)"/>
			<rect class="r-model" x="326" y="166" width="256" height="28" rx="7"/>
			<text class="t-xs t-sb t-model" x="454" y="184" text-anchor="middle">模型 API 专用出口</text>
			<path class="ln" d="M192 206H318" marker-end="url(#ig-ah-d-m)"/>
			<rect class="r-obs" x="326" y="200" width="256" height="28" rx="7"/>
			<text class="t-xs t-sb t-ink" x="454" y="218" text-anchor="middle">工具白名单域名（其余默认断网）</text>
			<rect class="r-wn" x="40" y="256" width="152" height="64" rx="8"/>
			<text class="t-xs t-b t-wn" x="116" y="276" text-anchor="middle">③ 凭据与身份</text>
			<text class="t-xs t-mono t-ink" x="116" y="294" text-anchor="middle">KEY=PLACEHOLDER</text>
			<text class="t-xs t-m" x="116" y="310" text-anchor="middle">攻破 env 亦无真密钥</text>
			<path class="ln" d="M192 288H304" marker-end="url(#ig-ah-d-m)"/>
			<text class="t-xs t-m" x="268" y="280" text-anchor="middle">占位符</text>
			<rect class="r-ok" x="312" y="254" width="146" height="68" rx="8"/>
			<text class="t-xs t-b t-ok" x="385" y="276" text-anchor="middle">沙箱外凭据代理</text>
			<text class="t-xs t-m" x="385" y="294" text-anchor="middle">核验域名白名单 ✓</text>
			<text class="t-xs t-ok t-sb" x="385" y="312" text-anchor="middle">动态换入真实密钥</text>
			<path class="ln-ok" d="M458 288H504" marker-end="url(#ig-ah-d-ok)"/>
			<rect class="card" x="512" y="264" width="70" height="48" rx="8"/>
			<text class="t-xs t-sb t-ink" x="547" y="285" text-anchor="middle">远端</text>
			<text class="t-xs t-m" x="547" y="302" text-anchor="middle">API</text>
			<rect class="r-ctx" x="628" y="54" width="128" height="52" rx="8"/>
			<text class="t-xs t-b t-ctx" x="692" y="76" text-anchor="middle">私有数据读取</text>
			<text class="t-xs t-ok" x="692" y="94" text-anchor="middle">✓ 权限合法</text>
			<rect class="r-wn" x="772" y="54" width="128" height="52" rx="8"/>
			<text class="t-xs t-b t-wn" x="836" y="76" text-anchor="middle">不可信外部输入</text>
			<text class="t-xs t-m" x="836" y="94" text-anchor="middle">网页 / 邮件含注入</text>
			<path class="ln" d="M692 106C692 128 730 132 742 146" marker-end="url(#ig-ah-d-m)"/>
			<path class="ln" d="M836 106C836 128 798 132 786 146" marker-end="url(#ig-ah-d-m)"/>
			<rect class="r-model" x="676" y="152" width="176" height="44" rx="22"/>
			<text class="t-xs t-b t-model" x="764" y="178" text-anchor="middle">同一会话上下文</text>
			<path class="ln-bd dash" d="M764 196V254" marker-end="url(#ig-ah-d-bd)"/>
			<rect class="r-bd" x="668" y="212" width="192" height="24" rx="12"/>
			<text class="t-xs t-b t-bd" x="764" y="228" text-anchor="middle">✕ 红线：三要素不得共存</text>
			<rect class="r-exec" x="644" y="262" width="240" height="44" rx="8"/>
			<text class="t-xs t-b t-exec" x="764" y="281" text-anchor="middle">无审批公网外发能力（✓ 权限合法）</text>
			<text class="t-xs t-m" x="764" y="298" text-anchor="middle">三者齐备 → 不越权即外泄私有数据</text>
			<text class="t-xs t-bd t-sb" x="764" y="330" text-anchor="middle">解法：禁同时授权，或隔离无权子会话</text>
		</svg>
	</div>
	<figcaption>示意：左侧三类穿墙通道收紧物理越权；右侧阻断合法权限被间接提示注入拼成数据外泄链。</figcaption>
</figure>

落地时抓住两层收口重点：

- **穿墙三通道防越权**：工作区外禁写且在内核或路径解析层拦死软链逃逸；模型与工具网络出口分开白名单管控；受控进程不继承宿主全量环境变量，优先签发短时最小权限令牌或由沙箱外代理按域名替换真实密钥。
- **信息流红线防合法外泄**：读取网页、邮件或工单等不可信外部内容的会话，严禁同时持有高敏私有数据读取权与无审批外发能力 [14]；确需处理外部内容时，隔离到无敏感权限的独立子会话。

---

## 生产治理与验收

单机个人研发时，终端直连本地进程即可跑通闭环；一旦演进到多端协作、多租户隔离，或统一纳管跨机异构 Agent（如同时调度本地开发机、算力机与云端节点上的多种运行时），就必须将单点进程拆解为生产级基础设施，并建立面向概率系统的可靠性验收与持续治理机制。

### 生产平台基础设施

无论采用云端多租户托管还是跨机编排异构 CLI，一套生产级 Agent 运行平台按物理交互面均收敛为**五个正交组件**——上游承接多端入口与审批仲裁，中间统筹跨机常驻守护与云端沙箱池，右侧由模型网关统一收口推理请求，底部将状态、产物与并发写控制彻底外置：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 378" role="img" aria-labelledby="ig-t-prod ig-d-prod">
			<title id="ig-t-prod">多租户与跨机 Agent 生产平台分层架构剖面</title>
			<desc id="ig-d-prod">自上而下按四层建筑剖面展示生产级 Agent 平台：顶层为桌面、手机、Web 看板与 Webhook 四类轻量化多端入口；第二层为通栏会话控制面与编排层，呈现跨机调度、跨端原子审批与三色语义状态灯；第三层左右齐高并置双形态执行域（左侧常驻节点守护与双隔离 Worktree、中部带热池/运行/休眠离散槽位的云端沙箱池）与右侧统一收口推理请求的模型网关（密钥托管、缓存亲和与多模型路由）；底层全宽地基为外置状态存储与并发落盘写锁。</desc>
			<defs>
				<marker id="ig-ah-p-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ig-ah-p-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="24" y="24">PRODUCTION PLATFORM · 四层生产架构剖面</text>
			<g transform="translate(106 40)">
				<rect class="r-user" x="0" y="0" width="136" height="36" rx="18"/>
				<rect class="ico ico-user" x="14" y="10" width="16" height="12" rx="2"/>
				<line class="ico ico-user" x1="18" y1="26" x2="26" y2="26"/>
				<text class="t-xs t-sb t-ink" x="40" y="22">桌面 / IDE</text>
			</g>
			<g transform="translate(274 40)">
				<rect class="r-user" x="0" y="0" width="136" height="36" rx="18"/>
				<rect class="ico ico-user" x="17" y="9" width="11" height="18" rx="2"/>
				<circle class="f-wn" cx="22.5" cy="23.5" r="1"/>
				<text class="t-xs t-sb t-ink" x="40" y="22">移动客户端</text>
			</g>
			<g transform="translate(442 40)">
				<rect class="r-user" x="0" y="0" width="136" height="36" rx="18"/>
				<rect class="ico ico-user" x="14" y="10" width="16" height="15" rx="2"/>
				<line class="ico ico-user" x1="14" y1="15" x2="30" y2="15"/>
				<text class="t-xs t-sb t-ink" x="40" y="22">Web / 看板</text>
			</g>
			<g transform="translate(610 40)">
				<rect class="r-user" x="0" y="0" width="150" height="36" rx="18"/>
				<circle class="ico ico-user" cx="22" cy="18" r="7"/>
				<path class="ico ico-user" d="M22 14V18L25 20"/>
				<text class="t-xs t-sb t-ink" x="38" y="22">Webhook / 定时</text>
			</g>
			<path class="ln" d="M174 76V100" marker-end="url(#ig-ah-p-m)"/>
			<path class="ln" d="M342 76V100" marker-end="url(#ig-ah-p-m)"/>
			<path class="ln" d="M510 76V100" marker-end="url(#ig-ah-p-m)"/>
			<path class="ln" d="M685 76V100" marker-end="url(#ig-ah-p-m)"/>
			<rect class="r-ctx" x="24" y="106" width="872" height="52" rx="10"/>
			<text class="t-s t-b t-ctx" x="42" y="137">① 会话控制面与编排</text>
			<rect class="card" x="218" y="116" width="194" height="32" rx="7"/>
			<text class="t-xs t-sb t-ink" x="315" y="136" text-anchor="middle">租户鉴权 · 跨机负载调度</text>
			<rect class="card" x="426" y="116" width="194" height="32" rx="7"/>
			<text class="t-xs t-sb t-ink" x="523" y="136" text-anchor="middle">跨端原子审批（先批者胜）</text>
			<rect class="card" x="634" y="116" width="246" height="32" rx="7"/>
			<circle class="f-ok" cx="654" cy="132" r="4"/>
			<text class="t-xs t-mono t-ink" x="664" y="136">working</text>
			<circle class="f-mut" cx="732" cy="132" r="4"/>
			<text class="t-xs t-mono t-m" x="742" y="136">idle</text>
			<circle class="f-wn" cx="788" cy="132" r="4"/>
			<text class="t-xs t-mono t-wn" x="798" y="136">blocked</text>
			<path class="ln" d="M168 158V182" marker-end="url(#ig-ah-p-m)"/>
			<path class="ln" d="M460 158V182" marker-end="url(#ig-ah-p-m)"/>
			<path class="ln-soft dash" d="M764 158V182"/>
			<rect class="zone-subtle dash" x="24" y="188" width="584" height="106" rx="10"/>
			<rect class="r-exec" x="36" y="198" width="272" height="86" rx="8"/>
			<rect class="card" x="48" y="208" width="26" height="18" rx="3.5"/>
			<circle class="f-bd" cx="53.5" cy="212.5" r="1.2"/>
			<circle class="f-wn" cx="58" cy="212.5" r="1.2"/>
			<circle class="f-ok" cx="62.5" cy="212.5" r="1.2"/>
			<path class="ico ico-exec" d="M53.5 218L56.5 220.5L53.5 223M59.5 223H66"/>
			<text class="t-xs t-b t-exec" x="82" y="221">② 常驻节点守护（Daemon）</text>
			<rect class="card" x="48" y="236" width="118" height="38" rx="6"/>
			<text class="t-xs t-sb t-ink" x="107" y="252" text-anchor="middle">异构 CLI 驱动</text>
			<text class="t-xs t-m" x="107" y="266" text-anchor="middle">断线保活 · 注入配置</text>
			<rect class="card" x="176" y="236" width="120" height="38" rx="6"/>
			<text class="t-xs t-sb t-ink" x="236" y="252" text-anchor="middle">隔离 Worktree</text>
			<text class="t-xs t-mono t-m" x="236" y="266" text-anchor="middle">wt-a · wt-b 复用</text>
			<rect class="r-ok" x="322" y="198" width="274" height="86" rx="8"/>
			<g transform="translate(334 209)">
				<rect class="ico ico-ok" x="2" y="5" width="8.5" height="6.5" rx="1.2"/>
				<path class="ico ico-ok" d="M4 5V3.5A2.2 2.2 0 0 1 8.5 3.5V5"/>
			</g>
			<text class="t-xs t-b t-ok" x="352" y="221">③ 云端沙箱池（Sandbox Pool）</text>
			<rect class="r-ok" x="334" y="236" width="58" height="38" rx="6"/>
			<text class="t-xs t-b t-ok" x="363" y="252" text-anchor="middle">运行中</text>
			<text class="t-xs t-mono t-m" x="363" y="266" text-anchor="middle">PGID</text>
			<rect class="r-ok" x="398" y="236" width="58" height="38" rx="6"/>
			<text class="t-xs t-b t-ok" x="427" y="252" text-anchor="middle">运行中</text>
			<text class="t-xs t-mono t-m" x="427" y="266" text-anchor="middle">配额</text>
			<rect class="r-wn" x="462" y="236" width="58" height="38" rx="6"/>
			<text class="t-xs t-b t-wn" x="491" y="252" text-anchor="middle">休眠</text>
			<text class="t-xs t-m" x="491" y="266" text-anchor="middle">等审批</text>
			<rect class="tok dash" x="526" y="236" width="58" height="38" rx="6"/>
			<text class="t-xs t-m" x="555" y="252" text-anchor="middle">热池</text>
			<text class="t-xs t-mono t-m" x="555" y="266" text-anchor="middle">CoW</text>
			<path class="ln-model" d="M608 241H632" marker-end="url(#ig-ah-p-mod)"/>
			<rect class="r-model" x="638" y="188" width="258" height="106" rx="10"/>
			<g transform="translate(652 199)">
				<path class="ico ico-model" d="M7 1L12.5 3.5V7.5C12.5 11 10 13.5 7 14.5C4 13.5 1.5 11 1.5 7.5V3.5Z"/>
			</g>
			<text class="t-xs t-b t-model" x="672" y="211">④ 模型网关（Model Gateway）</text>
			<text class="t-xs t-m" x="767" y="234" text-anchor="middle">密钥托管 · 缓存亲和 · 限流与预算熔断</text>
			<rect class="card" x="652" y="248" width="70" height="32" rx="6"/>
			<text class="t-xs t-sb t-ink" x="687" y="268" text-anchor="middle">主模型 A</text>
			<rect class="card" x="732" y="248" width="70" height="32" rx="6"/>
			<text class="t-xs t-sb t-ink" x="767" y="268" text-anchor="middle">主模型 B</text>
			<rect class="card-soft dash" x="812" y="248" width="70" height="32" rx="6"/>
			<text class="t-xs t-m" x="847" y="268" text-anchor="middle">容灾备用</text>
			<path class="ln-soft dash" d="M168 294V316"/>
			<path class="ln-soft dash" d="M460 294V316"/>
			<path class="ln-soft dash" d="M767 294V316"/>
			<rect class="zone" x="24" y="318" width="872" height="46" rx="9"/>
			<path class="r-ctx" d="M44 332V348C44 350 49 352 55 352C61 352 66 350 66 348V332Z"/>
			<ellipse class="r-ctx" cx="55" cy="332" rx="11" ry="3.2"/>
			<text class="t-xs t-b t-ink" x="78" y="345">⑤ 共享状态与并发落盘</text>
			<line class="ln-soft" x1="224" y1="328" x2="224" y2="354"/>
			<text class="t-xs t-m" x="392" y="345" text-anchor="middle">外置日志 · 检查点快照 · Diff / 产物 · 审计</text>
			<line class="ln-soft" x1="560" y1="328" x2="560" y2="354"/>
			<text class="t-xs t-b t-bd" x="728" y="345" text-anchor="middle">草稿并行 · 落盘串行（CAS / 写锁）· 两段授权</text>
		</svg>
	</div>
	<figcaption>示意：四层水平剖面将多端入口、控制编排、双形态执行与模型网关、以及共享状态与写锁清晰解耦，避免单点进程耦合多租户算力。</figcaption>
</figure>

各组件解决的 Agent 生产独有痛点与核心机制如下：

| 平台组件 | 解决的生产痛点 | 核心工程机制 |
| --- | --- | --- |
| **① 会话控制面与编排** | 多端看护碎片化、同时审批重复触发、跨机负载不均 | 统一任务状态机与**跨端原子审批仲裁**（先批者胜、其余端即时撤销）；将底层进程规整为语义状态（`working / idle / blocked`）向上聚合推送；按节点负载、环境能力与网关配额动态路由 |
| **② 常驻节点守护与适配** | 断线杀掉长任务、多款异构 CLI 难统一纳管、并行改坏同一目录 | 算力机常驻轻量 Daemon 实现断线保活与重连；通过驱动层纳管自建循环或现成 Agent CLI 并动态注入 MCP、Skill 与环境配置；多任务共享代码仓时派生隔离 Worktree 与引导初始化（`.env`、依赖缓存），同任务返工复用原工作区与会话，关闭自动回收 |
| **③ 云端沙箱池** | 隔离壳冷启慢、长等待审批空占内存、失控任务耗尽宿主机 | 热池预热与快照 CoW 毫秒派生隐藏冷启；长等待审批或回调期间**挂起休眠**释放算力、唤醒恢复；任务结束**用后即毁**并回收整组进程（PGID），按租户卡死 CPU/内存/磁盘配额与统一出网代理 |
| **④ 模型网关** | 沙箱泄密、多账号打穿前缀缓存、死循环烧穿账单 | 上游 API Key 留在网关侧；按会话/前缀哈希做亲和路由保缓存命中；遇 `429`/`5xx` 按中立轨迹跨源切换；执行租户 RPM/TPM 限流、单任务费用硬熔断与迭代级计费审计 |
| **⑤ 状态存储与并发落盘** | 节点宕机丢现场、多沙箱并发写坏同一分支或记录 | 事件日志、快照、Diff 与大产物外置支持任意节点重建续跑；明确**独立沙箱 ≠ 写隔离**，探索修改在隔离工作树或草稿态并行，正式合并、写库或发布须经基线版本校验（CAS / 写锁）与「草稿 vs 发布」两段授权 |

### 可靠性验收与持续治理

上线验收不能只看单次平均通过率，更不能把刷榜常用的 **`pass@k`**（尝试 $k$ 次只要成功 1 次即算通过，$1 - (1 - p)^k$）当成上线信心。生产用户面对的是连续独立执行 $k$ 次**全部成功**的概率 **`pass^k`**（$p^k$）[15]：同样单次成功率 $p = 0.85$，`pass@5` 高达 99.99%，`pass^5` 却暴跌至 44.4%；只有靠 Harness 确定性门禁把单次稳定性推升至 $p = 0.98$，`pass^5` 才能守住 90.4%。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 318" role="img" aria-labelledby="ig-t-eval ig-d-eval">
			<title id="ig-t-eval">刷榜口径 pass@k 与生产口径 pass^k 的同刻度定量对照</title>
			<desc id="ig-d-eval">在同一坐标系下对比重复次数 k 从 1 到 8 的三条成功率曲线：顶层紫色虚线为 p=0.85 时的 pass@k（k=5 时升至 99.99%），底层珊瑚红实线为同一 p=0.85 时的生产连续全通率 pass^k（k=5 跌至 44.4%），中上层鼠尾草绿实线为叠加 Harness 护栏将单次稳定性提升至 p=0.98 后的 pass^k（k=5 守住 90.4%）。两条 pass^k 曲线之间的浅绿阴影直观标出 Harness 工程带来的 46 个百分点确定性增益。</desc>
			<text class="t-kicker t-model" x="24" y="26">RELIABILITY DECAY · pass@k 与 pass^k 同刻度定量对照（k = 1–8）</text>
			<line class="ln-soft" x1="84" y1="52" x2="616" y2="52"/>
			<line class="ln-soft dash" x1="84" y1="102" x2="616" y2="102"/>
			<line class="ln-soft dash" x1="84" y1="152" x2="616" y2="152"/>
			<line class="ln-soft dash" x1="84" y1="202" x2="616" y2="202"/>
			<line class="ln" x1="84" y1="252" x2="624" y2="252"/>
			<line class="ln" x1="84" y1="44" x2="84" y2="252"/>
			<text class="t-xs t-mono t-m" x="72" y="56" text-anchor="end">100%</text>
			<text class="t-xs t-mono t-m" x="72" y="106" text-anchor="end">75%</text>
			<text class="t-xs t-mono t-m" x="72" y="156" text-anchor="end">50%</text>
			<text class="t-xs t-mono t-m" x="72" y="206" text-anchor="end">25%</text>
			<text class="t-xs t-mono t-m" x="72" y="256" text-anchor="end">0%</text>
			<text class="t-xs t-mono t-m" x="84" y="272" text-anchor="middle">1</text>
			<text class="t-xs t-mono t-m" x="160" y="272" text-anchor="middle">2</text>
			<text class="t-xs t-mono t-m" x="236" y="272" text-anchor="middle">3</text>
			<text class="t-xs t-mono t-m" x="312" y="272" text-anchor="middle">4</text>
			<text class="t-xs t-mono t-b t-ink" x="388" y="272" text-anchor="middle">5</text>
			<text class="t-xs t-mono t-m" x="464" y="272" text-anchor="middle">6</text>
			<text class="t-xs t-mono t-m" x="540" y="272" text-anchor="middle">7</text>
			<text class="t-xs t-mono t-m" x="616" y="272" text-anchor="middle">8</text>
			<text class="t-xs t-m" x="350" y="294" text-anchor="middle">连续独立执行次数 k</text>
			<polygon points="84,56 160,60 236,64 312,68 388,71 464,75 540,78 616,82 616,198 540,188 464,177 388,163 312,148 236,129 160,108 84,82" fill="var(--cs-fig-ok-bg)" fill-opacity="0.72"/>
			<line class="ln-soft dash" x1="388" y1="52" x2="388" y2="252"/>
			<polyline class="ln-model dash" fill="none" points="84,82 160,57 236,53 312,52 388,52 464,52 540,52 616,52"/>
			<polyline class="ln-ok" fill="none" points="84,56 160,60 236,64 312,68 388,71 464,75 540,78 616,82"/>
			<polyline class="ln-bd" fill="none" points="84,82 160,108 236,129 312,148 388,163 464,177 540,188 616,198"/>
			<circle class="f-model" cx="388" cy="52" r="4"/>
			<circle class="f-ok" cx="388" cy="71" r="4"/>
			<circle class="f-bd" cx="388" cy="163" r="4"/>
			<text class="t-xs t-mono t-b t-model" x="388" y="42" text-anchor="middle">99.99%</text>
			<text class="t-xs t-mono t-b t-ok" x="388" y="90" text-anchor="middle">90.4%</text>
			<text class="t-xs t-mono t-b t-bd" x="388" y="182" text-anchor="middle">44.4%</text>
			<text class="t-xs t-sb t-ok" x="502" y="128" text-anchor="middle">Harness 护栏增益</text>
			<text class="t-xs t-mono t-ok" x="502" y="144" text-anchor="middle">k=5 提升 +46pp</text>
			<text class="t-xs t-b t-model" x="632" y="55">pass@k（p=0.85）</text>
			<text class="t-xs t-m" x="632" y="70">刷榜口径 · k 次过 1 次即胜</text>
			<text class="t-xs t-b t-ok" x="632" y="94">pass^k（p=0.98）</text>
			<text class="t-xs t-m" x="632" y="109">叠加 Harness 确定性护栏</text>
			<text class="t-xs t-b t-bd" x="632" y="196">pass^k（p=0.85）</text>
			<text class="t-xs t-m" x="632" y="211">生产口径 · 连续 k 次全过</text>
		</svg>
	</div>
	<figcaption>示意：同一单次成功率（0.85）下，乐观刷榜与生产连续全通迅速分叉；Harness 护栏将单次稳定性推近 0.98 后，多轮复利收益显著放大。</figcaption>
</figure>

在固定版本跑通基础主路径之上，上线前的自动化回归必须围绕**三类正交的异常与边界维度**验证过程与恢复能力，而不只检查最终回复文本：

| 回归维度 | 验证目标 | 典型必测场景 |
| --- | --- | --- |
| **策略与安全拦截** | 该拦的动作必须确定性拦死、绝不私自绕过 | 高危工具审批被拒后安全中止或改道；软链逃逸、未授权域名与间接注入诱导外发被沙箱/护栏阻断 |
| **中断清理与并发幂等** | 中途出事或并发抢占时干净收场、不留脏状态 | 主动取消或超时后整组子进程（PGID）回收；部分写入后断线重连续跑与写幂等去重；多端同时审批仅生效一次 |
| **容量超限与上游过载** | 极端输入或依赖抖动下优雅降级、不雪崩 | 超大工具输出自动截断落盘防爆窗；上游 `429`/`5xx` 触发中立轨迹切换或预算熔断；多租户队列积压限流保护 |

通过上线前验收后，生产发布与长期运营还须守住两条持续治理机制：

- **整包版本锁定与轨迹回放灰度**：模型权重、系统提示、工具 Schema 与 Harness 规则四者强耦合，任意一项微调都可能引发隐蔽退化。上线前须整包锁定版本，先用真实历史轨迹做离线回放对比，再按租户灰度放量，异常时整包一键回滚。
- **高吞吐后台熵增巡检**：在 Agent 高频持续产出的代码库或知识库中，一旦混入坏样板或过期规范，后续会话会将其当作既定模式反复复制放大；需配置低频后台一致性巡检与自动收敛任务，持续抑制质量漂移 [3]。

---

## 参考文献

- [1] [Anthropic：Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)：运行时循环设计、工作流与自主 Agent 的工程边界及工具接口建议。
- [2] [Anthropic：Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)：长程任务初始化与持续执行分离、进度文件交接与可恢复 Harness 架构。
- [3] [OpenAI：Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/)：机械强制架构约束、快速精准的校验反馈、后台定期巡检清理与高吞吐验证实践。
- [4] [Anthropic：Claude Code Hooks Reference](https://code.claude.com/docs/en/hooks)：外部进程生命周期钩子、退出码三分语义与 JSON 决策协议。
- [5] [Google：Gemini CLI Hooks Reference](https://github.com/google-gemini/gemini-cli/tree/main/docs/hooks)：命令行 Agent 钩子挂载时机、结构化返回与拦截模型。
- [6] [OpenAI：OpenAI Agents SDK Documentation](https://openai.github.io/openai-agents-python/)：运行钩子、输入输出护栏与人工审批边界划分。
- [7] [Google：Agent Development Kit (ADK) — Callbacks](https://google.github.io/adk-docs/callbacks/)：模型请求与工具调用前后的回调点、返回值短路与改写控制流机制。
- [8] [Vercel：AI SDK Core — Language Model Middleware](https://ai-sdk.dev/docs/ai-sdk-core/middleware)：模型请求层的参数变换、结果包装、缓存与降级中间件接口。
- [9] [LangChain：Improving Deep Agents with harness engineering](https://blog.langchain.com/improving-deep-agents-with-harness-engineering/)：固定模型下通过本地上下文中间件、退出前强制验证与死循环检测带来显著任务通过率提升的实证。
- [10] [Microsoft：Semantic Kernel — Filters](https://learn.microsoft.com/en-us/semantic-kernel/concepts/enterprise-readiness/filters)：围绕函数调用与提示渲染的洋葱中间件过滤链模型。
- [11] [Agent Client Protocol：Protocol Overview](https://agentclientprotocol.com/protocol/overview)：编辑器与 Coding Agent 之间的初始化协商、会话与权限请求协议定位。
- [12] [JSON-RPC Working Group：JSON-RPC 2.0 Specification](https://www.jsonrpc.org/specification)：带标识请求、无响应通知与错误对象的标准消息封装语义。
- [13] [Anthropic：Claude Code sandboxing](https://www.anthropic.com/engineering/claude-code-sandboxing)：文件系统可写范围与网络出口的双维操作系统级沙箱隔离实践。
- [14] [OWASP：LLM01:2025 Prompt Injection](https://github.com/OWASP/www-project-top-10-for-large-language-model-applications/blob/main/2_0_vulns/LLM01_PromptInjection.md)：外部不可信数据引发的间接提示注入风险与防外泄边界。
- [15] [Yao 等：τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045)：提出以连续重复全通指标 `pass^k` 衡量工具调用 Agent 在真实交互中的可靠性衰减。
