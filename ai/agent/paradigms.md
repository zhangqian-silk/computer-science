---
aside: false
pageClass: cs-article
---

# Agent 执行范式

将大语言模型（LLM）接入真实任务时，应用程序需要决定采用何种控制结构来组织模型调用、外部工具与多步流程。从最简单的单次请求，到固定路径的预定义工作流，再到由模型自主决定下一步的 Agent 与多 Agent 协作，这些组织方式统称为**执行范式**。

执行范式解决的不是“如何写好一条提示词”，也不是“如何部署模型推理”，而是**程序与模型之间如何划分控制权**。控制权留在代码侧，行为可预测、成本与权限边界清晰；控制权交给模型侧，系统能够应对开放路径与未知异常，同时也付出确定性下降、成本波动和验收难度上升的代价。

---

## 分类维度

单次生成、工具调用、多轮对话、Workflow、ReAct、Plan-and-Execute、Agent 与多 Agent 常被并列提及，但它们并非互不相干的标签，而是由三个正交维度共同决定的结构组合：

<div class="cs-table-wrap" tabindex="0">
	<table class="cs-line-table cs-cols-3">
		<colgroup><col><col><col></colgroup>
		<thead><tr><th scope="col">维度</th><th scope="col">取值区间</th><th scope="col">决定的系统性质</th></tr></thead>
		<tbody>
			<tr><th scope="row">控制流归属</th><td>代码固定 → 用户驱动 → 模型动态决定</td><td>步骤顺序、分支跳转与终止时机由谁拍板，直接决定系统的可预测性与灵活性</td></tr>
			<tr><th scope="row">观察反馈回路</th><td>无回填 → 预定义流转 → 自主闭环回填</td><td>外部执行产生的新事实能否在同一次任务内自动进入模型视野并修正后续动作</td></tr>
			<tr><th scope="row">执行上下文边界</th><td>单个上下文窗口 → 多个隔离上下文</td><td>中间过程是否相互可见，决定任务能否并行探索、按角色隔离权限与控制窗口膨胀</td></tr>
		</tbody>
	</table>
</div>

沿着这三个维度，LLM 应用构成一条连续的复杂度光谱，而非“普通程序”与“智能体”二元对立。

---

## 范式光谱与结构跃迁

每一种范式的出现，都对应上一级结构在真实任务中遇到的明确瓶颈。

### 单次生成、多轮对话与单步工具调用

处于光谱最左端的三类形态，共同特征是**不包含自动化的观察反馈闭环**：每次模型调用都只向前推进一步，下一步由程序或用户决定。

- **单次生成**：程序将指令、待处理材料与输出约束拼装为一次请求，取得模型响应后解析并结束。它适用于资料已经完备、交付物边界明确的任务（如分类、摘要、结构化信息抽取）。由于不接触外部环境，结果质量主要取决于输入完备度与模型能力。
- **多轮对话**：在单次生成的基础上引入跨轮消息历史，使模型能基于先前交流继续响应。每一轮仍由用户的新输入触发，程序按需选取或裁剪历史构造当轮输入，不存在自动续跑的内部循环。
- **单步工具调用**：当任务缺少实时数据或需要触发外部动作时，程序在请求中声明可用工具的名称与参数模式，模型输出结构化的**调用提议**（工具名与参数），程序校验并分派执行。单步模式下，执行结果直接返回给调用方或用户，不再回填给模型做二次决策。

单步工具调用确立了一条在后续更复杂范式中始终成立的分工边界：**模型只提出动作意图，不直接执行动作**；参数校验、权限检查与实际副作用均由宿主程序完成。

---

### 预定义工作流（Workflow）

当单次调用无法完成任务、需要组合多次模型调用与外部工具，且**业务步骤与分支条件可以预先枚举**时，系统跃迁至预定义工作流。工作流的核心特征是**控制流留在代码或有向图中**，模型只在指定节点承担理解、分类、改写或生成等局部语义任务。[1]

生产中最常见的确定性编排可归为四种基础图结构：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 760 364" role="img" aria-labelledby="pd-t-wf pd-d-wf">
			<title id="pd-t-wf">预定义工作流的四种基础编排结构</title>
			<desc id="pd-d-wf">四个分区分别展示顺序链、路由分发、并行聚合与评估优化四种由代码规定路径的工作流拓扑。</desc>
			<defs><marker id="pd-ah-wf" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0 0L10 5L0 10z"/></marker></defs>
			<!-- Panel 1: Chaining -->
			<rect class="bx dash" x="14" y="14" width="356" height="160" rx="8"/>
			<text class="t-b" x="30" y="40">1. 顺序链（Chaining）</text>
			<text class="t-s t-m" x="354" y="40" text-anchor="end">串行分步 + 门禁校验</text>
			<rect class="bx-br" x="30" y="76" width="76" height="44" rx="6"/>
			<text class="t-s t-b" x="68" y="103" text-anchor="middle">LLM 1</text>
			<path class="ln" d="M106 98L136 98" marker-end="url(#pd-ah-wf)"/>
			<rect class="bx-wn" x="138" y="76" width="84" height="44" rx="6"/>
			<text class="t-s t-b" x="180" y="103" text-anchor="middle">代码校验</text>
			<path class="ln" d="M222 98L252 98" marker-end="url(#pd-ah-wf)"/>
			<rect class="bx-br" x="254" y="76" width="76" height="44" rx="6"/>
			<text class="t-s t-b" x="292" y="103" text-anchor="middle">LLM 2</text>
			<text class="t-s t-m" x="30" y="152">每步产出先经程序校验，不合规即拦截或降级</text>
			<!-- Panel 2: Routing -->
			<rect class="bx dash" x="390" y="14" width="356" height="160" rx="8"/>
			<text class="t-b" x="406" y="40">2. 路由分发（Routing）</text>
			<text class="t-s t-m" x="730" y="40" text-anchor="end">意图分类 → 专用路径</text>
			<rect class="bx-in" x="406" y="76" width="86" height="44" rx="6"/>
			<text class="t-s t-b" x="449" y="103" text-anchor="middle">分类节点</text>
			<path class="ln" d="M492 98L538 98L538 66L586 66" marker-end="url(#pd-ah-wf)"/>
			<path class="ln" d="M492 98L538 98L538 126L586 126" marker-end="url(#pd-ah-wf)"/>
			<rect class="bx-ok" x="588" y="48" width="136" height="36" rx="6"/>
			<text class="t-s t-b" x="656" y="71" text-anchor="middle">路径 A（规则 / 轻模型）</text>
			<rect class="bx-br" x="588" y="108" width="136" height="36" rx="6"/>
			<text class="t-s t-b" x="656" y="131" text-anchor="middle">路径 B（专用提示 / 工具）</text>
			<text class="t-s t-m" x="406" y="162">隔离不同类型任务的提示词、模型档位与权限</text>
			<!-- Panel 3: Parallelization -->
			<rect class="bx dash" x="14" y="190" width="356" height="160" rx="8"/>
			<text class="t-b" x="30" y="216">3. 并行聚合（Parallelization）</text>
			<text class="t-s t-m" x="354" y="216" text-anchor="end">分片并行 / 多数投票</text>
			<rect class="bx" x="30" y="256" width="58" height="40" rx="6"/>
			<text class="t-s t-b" x="59" y="281" text-anchor="middle">输入</text>
			<path class="ln" d="M88 276L114 276L114 246L138 246" marker-end="url(#pd-ah-wf)"/>
			<path class="ln" d="M88 276L114 276L114 306L138 306" marker-end="url(#pd-ah-wf)"/>
			<rect class="bx-br" x="140" y="228" width="84" height="36" rx="6"/>
			<text class="t-s t-b" x="182" y="251" text-anchor="middle">子任务 A</text>
			<rect class="bx-br" x="140" y="288" width="84" height="36" rx="6"/>
			<text class="t-s t-b" x="182" y="311" text-anchor="middle">子任务 B</text>
			<path class="ln" d="M224 246L248 246L248 276L272 276" marker-end="url(#pd-ah-wf)"/>
			<path class="ln" d="M224 306L248 306L248 276L272 276" marker-end="url(#pd-ah-wf)"/>
			<rect class="bx-ok" x="274" y="256" width="76" height="40" rx="6"/>
			<text class="t-s t-b" x="312" y="281" text-anchor="middle">汇总程序</text>
			<text class="t-s t-m" x="30" y="340">降低端到端延迟，或通过独立评审提高置信度</text>
			<!-- Panel 4: Evaluator-Optimizer -->
			<rect class="bx dash" x="390" y="190" width="356" height="160" rx="8"/>
			<text class="t-b" x="406" y="216">4. 评估-优化（Evaluator-Optimizer）</text>
			<text class="t-s t-m" x="730" y="216" text-anchor="end">有界修订回路</text>
			<rect class="bx-br" x="406" y="244" width="90" height="42" rx="6"/>
			<text class="t-s t-b" x="451" y="270" text-anchor="middle">生成器</text>
			<path class="ln" d="M496 265L538 265" marker-end="url(#pd-ah-wf)"/>
			<rect class="bx-wn" x="540" y="244" width="90" height="42" rx="6"/>
			<text class="t-s t-b" x="585" y="270" text-anchor="middle">评估器</text>
			<path class="ln" d="M630 265L664 265" marker-end="url(#pd-ah-wf)"/>
			<rect class="bx-ok" x="666" y="244" width="64" height="42" rx="6"/>
			<text class="t-s t-b" x="698" y="270" text-anchor="middle">输出</text>
			<path class="ln" d="M585 286L585 314L451 314L451 288" marker-end="url(#pd-ah-wf)"/>
			<text class="t-s t-m" x="518" y="308" text-anchor="middle">未通过且未达上限：回传修改意见</text>
			<text class="t-s t-m" x="406" y="340">回路拓扑固定，由代码限定最大重试轮数</text>
		</svg>
	</div>
	<figcaption>示意：四种基础工作流拓扑。节点内可以是模型调用、确定性函数或外部接口，但节点间的流转条件全部由代码定义。</figcaption>
</figure>

<div class="cs-table-wrap" tabindex="0">
	<table class="cs-line-table cs-cols-3">
		<colgroup><col><col><col></colgroup>
		<thead><tr><th scope="col">工作流形态</th><th scope="col">适用问题</th><th scope="col">局限与代价</th></tr></thead>
		<tbody>
			<tr><th scope="row">顺序链（Chaining）</th><td>可清晰拆分为固定阶段、中间结果需格式或规则校验的任务</td><td>总延迟随阶段数线性累加；上游错误会向后传递</td></tr>
			<tr><th scope="row">路由分发（Routing）</th><td>输入类别差异明显，需按类型切换专用提示、工具集或不同价位模型</td><td>路由分类本身出错会把请求送入错误分支，需要兜底分支</td></tr>
			<tr><th scope="row">并行聚合（Parallelization）</th><td>子问题彼此独立（分片处理），或需多视角独立评审与投票</td><td>汇总阶段需处理冲突与去重；投票成倍增加调用开销</td></tr>
			<tr><th scope="row">评估-优化（Evaluator-Optimizer）</th><td>存在明确评价标准、且模型依据具体反馈可迭代修正产出的任务</td><td>若评估标准模糊或评估器本身不可靠，循环只会空耗预算</td></tr>
		</tbody>
	</table>
</div>

工作流的根本优势在于**确定性与边界清晰**：高风险判断（如退款金额上限、审批状态检查）直接用代码锁死，每个节点只获得最小必要权限，且整条链路易于做单测与回归。

其瓶颈同样来自确定性本身：每出现一种新的例外情况，开发者都必须补写分支规则。当任务路径高度依赖运行时才知晓的外部状态（例如排查一处未知线上故障，或根据测试报错反推代码修改方案），分支数量迅速膨胀，预先编排便不再经济。

---

### 自主 Agent

当解决路径无法事前穷举、**下一步动作必须依据上一步执行产生的真实观察动态决定**时，控制流从代码移交给模型，系统进入自主 Agent 范式。

定义自主 Agent 的不是是否挂接了检索、记忆或特定框架，而是这条由程序护航的**决策—校验—执行—观察**闭环：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 760 284" role="img" aria-labelledby="pd-t-loop pd-d-loop">
			<title id="pd-t-loop">自主 Agent 执行闭环与程序边界</title>
			<desc id="pd-d-loop">外层虚线框表示程序运行时边界。每一轮由程序构建上下文并调用模型；若模型给出动作提议，则经校验授权后在环境中执行，观察结果写回状态进入下一轮；若模型给出答复提议，则经完成验收后交付或回填反馈继续循环。</desc>
			<defs><marker id="pd-ah-loop" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0 0L10 5L0 10z"/></marker></defs>
			<!-- Runtime boundary -->
			<rect class="bx dash" x="16" y="14" width="728" height="256" rx="8"/>
			<text class="t-s t-m t-b" x="30" y="36">程序运行时边界（预算上限 · 权限校验 · 终止与验收）</text>
			<!-- Top row -->
			<rect class="bx" x="36" y="60" width="120" height="50" rx="6"/>
			<text class="t-b" x="96" y="82" text-anchor="middle">构建上下文</text>
			<text class="t-s t-m" x="96" y="100" text-anchor="middle">目标 + 历史观察</text>
			<path class="ln" d="M156 85L194 85" marker-end="url(#pd-ah-loop)"/>
			<rect class="bx-br" x="196" y="60" width="116" height="50" rx="6"/>
			<text class="t-b" x="254" y="82" text-anchor="middle">模型决策</text>
			<text class="t-s t-m" x="254" y="100" text-anchor="middle">输出提议</text>
			<path class="ln" d="M312 85L358 85" marker-end="url(#pd-ah-loop)"/>
			<!-- Branch diamond-like decision box -->
			<rect class="bx-in" x="360" y="60" width="116" height="50" rx="6"/>
			<text class="t-b" x="418" y="82" text-anchor="middle">响应类型</text>
			<text class="t-s t-m" x="418" y="100" text-anchor="middle">答复 / 动作</text>
			<!-- Right branch: final answer -> verify -> deliver -->
			<path class="ln" d="M476 85L526 85" marker-end="url(#pd-ah-loop)"/>
			<text class="t-s t-m" x="501" y="77" text-anchor="middle">答复</text>
			<rect class="bx-wn" x="528" y="60" width="100" height="50" rx="6"/>
			<text class="t-b" x="578" y="82" text-anchor="middle">完成验收</text>
			<text class="t-s t-m" x="578" y="100" text-anchor="middle">核查结果</text>
			<path class="ln" d="M628 85L662 85" marker-end="url(#pd-ah-loop)"/>
			<rect class="bx-ok" x="664" y="64" width="64" height="42" rx="6"/>
			<text class="t-s t-b" x="696" y="90" text-anchor="middle">交付</text>
			<!-- Verify failed -> back to state -->
			<path class="ln dash" d="M578 110L578 140L96 140L96 112" marker-end="url(#pd-ah-loop)"/>
			<text class="t-s t-m" x="336" y="134" text-anchor="middle">验收未通过：将失败依据写回状态，继续下一轮</text>
			<!-- Down branch: tool call -> validate -> execute -> observe -> loop back -->
			<path class="ln" d="M418 110L418 186L478 186" marker-end="url(#pd-ah-loop)"/>
			<text class="t-s t-m" x="434" y="168">动作提议</text>
			<rect class="bx-wn" x="480" y="162" width="112" height="50" rx="6"/>
			<text class="t-b" x="536" y="184" text-anchor="middle">校验与授权</text>
			<text class="t-s t-m" x="536" y="202" text-anchor="middle">参数 / 权限</text>
			<path class="ln" d="M592 187L624 187" marker-end="url(#pd-ah-loop)"/>
			<rect class="bx-ok" x="626" y="162" width="102" height="50" rx="6"/>
			<text class="t-b" x="677" y="184" text-anchor="middle">环境执行</text>
			<text class="t-s t-m" x="677" y="202" text-anchor="middle">产生新观察</text>
			<!-- Return loop from environment to build context -->
			<path class="ln" d="M677 212L677 248L96 248L96 112" marker-end="url(#pd-ah-loop)"/>
			<text class="t-s t-m" x="386" y="242" text-anchor="middle">观察反馈回路（返回值、报错或拒绝原因写回状态）</text>
		</svg>
	</div>
	<figcaption>示意：自主 Agent 的核心闭环。模型决定下一步提议，程序负责校验授权、执行环境动作、计入预算并在交付前验收。</figcaption>
</figure>

最小控制循环可用如下伪代码表达：

```python
def run_agent(goal, tools, budget):
    state = init_state(goal, budget)

    while not state.is_terminal():
        context = build_context(state, tools)
        decision = model_generate(context)
        state.record_usage(decision.usage)

        if state.budget_exceeded() or state.cancelled:
            return explicit_failure(state, reason="budget_or_cancelled")

        if not decision.tool_calls:
            verdict = verify_completion(decision.output, state)
            if verdict.passed:
                return success(decision.output, evidence=verdict.evidence)
            state.append_feedback(verdict.reason)
            continue

        for call in decision.tool_calls:
            auth = validate_and_authorize(call, state)
            observation = execute_tool(call) if auth.allowed else auth.rejection
            state.append_observation(call, observation)

    return explicit_failure(state, reason="max_steps_reached")
```

这条闭环能够稳定收敛，依赖三项不可省略的程序边界：

- **预算与显式终止**：步骤数、token 消耗、耗时或费用必须设有硬上限；触发上限时返回可解释的未完成状态，避免模型在错误路径上无限循环。
- **动作校验与权限拦截**：敏感或不可逆动作（如删除数据、对外发送消息、资金操作）必须在 `validate_and_authorize` 阶段经由程序规则或人工确认放行，拒绝信息本身作为观察回填给模型，供其改选替代方案。
- **基于外部状态的验收**：模型停止调用工具只代表“模型认为可以作答”，真正完成与否应尽量对照环境状态确认（如测试套件通过、接口返回成功回执、目标文件落盘）。

在相同的闭环底座之上，Agent 的内部**决策策略**仍有分化，核心区别在于“推理、规划与纠错”如何排布：

<div class="cs-table-wrap" tabindex="0">
	<table class="cs-line-table cs-cols-3">
		<colgroup><col><col><col></colgroup>
		<thead><tr><th scope="col">闭环策略</th><th scope="col">运行机制</th><th scope="col">优势与代价</th></tr></thead>
		<tbody>
			<tr><th scope="row">ReAct（边查边改）[2]</th><td>推理与行动交替进行，每一步依据刚返回的真实观察决定下一步动作</td><td>适应性强，遇错可立刻纠偏；步骤多时上下文持续拉长，易局部打转</td></tr>
			<tr><th scope="row">Plan-and-Execute（先规划后执行）[3]</th><td>先由模型生成多步计划，再逐项执行并在阶段节点按需重规划</td><td>全局目标更稳，适合长程多阶段任务；前期信息不足时初始计划易失效</td></tr>
			<tr><th scope="row">反思与独立审核（Reflexion / Evaluator）[4]</th><td>结合执行报错或独立上下文审核者的反馈，总结错误原因并发起新一轮尝试</td><td>可显著提高复杂任务的首次通过率；增加额外调用轮次，且自审易陷入自我肯定</td></tr>
		</tbody>
	</table>
</div>

三者并非互斥：工程实现中常见做法是用 Plan-and-Execute 维持宏观进度，在单个子步骤内按 ReAct 探索细节，在关键交付节点接入确定性测试或独立审核者把关。

---

### 多 Agent 协作

当单个 Agent 的循环遇到**上下文容量膨胀、子任务权限相互冲突、或需要从多个独立信息源并行探索**等瓶颈时，系统进一步演进为多 Agent 协作：由协调者将任务拆分给多个拥有**独立上下文与局部循环**的执行者，各自完成后回传结果并合并验证。[5]

多 Agent 与“单轮并行调用多个工具”在表面上都是并发执行，但在上下文边界上有本质区别：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 760 278" role="img" aria-labelledby="pd-t-ma pd-d-ma">
			<title id="pd-t-ma">单 Agent 并行工具调用与多 Agent 上下文隔离对比</title>
			<desc id="pd-d-ma">左侧展示单个 Agent 在同一上下文窗口内并行调用两个工具，所有原始结果均进入主上下文；右侧展示协调者将子任务分派给两个隔离上下文的子 Agent，各自完成多步探索后仅返回精炼结论。</desc>
			<defs><marker id="pd-ah-ma" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0 0L10 5L0 10z"/></marker></defs>
			<!-- Left: Single Agent Parallel Tools -->
			<rect class="bx dash" x="14" y="14" width="340" height="250" rx="8"/>
			<text class="t-b" x="30" y="40">单 Agent 并行调工具</text>
			<text class="t-s t-m" x="338" y="40" text-anchor="end">共享单一上下文</text>
			<rect class="bx-br" x="64" y="58" width="240" height="52" rx="6"/>
			<text class="t-b" x="184" y="81" text-anchor="middle">单一主上下文（唯一循环）</text>
			<text class="t-s t-m" x="184" y="99" text-anchor="middle">全部工具返回均写入此窗口</text>
			<path class="ln" d="M134 110L106 160" marker-end="url(#pd-ah-ma)"/>
			<path class="ln" d="M234 110L262 160" marker-end="url(#pd-ah-ma)"/>
			<path class="ln dash" d="M122 162L150 112" marker-end="url(#pd-ah-ma)"/>
			<path class="ln dash" d="M246 162L218 112" marker-end="url(#pd-ah-ma)"/>
			<rect class="bx-ok" x="48" y="164" width="116" height="44" rx="6"/>
			<text class="t-s t-b" x="106" y="191" text-anchor="middle">工具 A（原始返回）</text>
			<rect class="bx-ok" x="204" y="164" width="116" height="44" rx="6"/>
			<text class="t-s t-b" x="262" y="191" text-anchor="middle">工具 B（原始返回）</text>
			<text class="t-s t-m" x="30" y="236">适合：独立只读查询、返回体较小、无需各自</text>
			<text class="t-s t-m" x="30" y="253">多步探索的场景；无额外交接与同步开销。</text>
			<!-- Right: Multi-Agent Isolation -->
			<rect class="bx dash" x="374" y="14" width="372" height="250" rx="8"/>
			<text class="t-b" x="390" y="40">多 Agent 协作</text>
			<text class="t-s t-m" x="730" y="40" text-anchor="end">上下文与循环隔离</text>
			<rect class="bx-in" x="454" y="58" width="212" height="46" rx="6"/>
			<text class="t-b" x="560" y="80" text-anchor="middle">协调者（程序或主 Agent）</text>
			<text class="t-s t-m" x="560" y="96" text-anchor="middle">分派任务 · 汇总与验收</text>
			<path class="ln" d="M510 104L470 144" marker-end="url(#pd-ah-ma)"/>
			<path class="ln" d="M610 104L650 144" marker-end="url(#pd-ah-ma)"/>
			<path class="ln dash" d="M486 146L526 106" marker-end="url(#pd-ah-ma)"/>
			<path class="ln dash" d="M634 146L594 106" marker-end="url(#pd-ah-ma)"/>
			<rect class="bx-br" x="392" y="148" width="154" height="62" rx="6"/>
			<text class="t-s t-b" x="469" y="170" text-anchor="middle">子 Agent 1（独立窗口）</text>
			<text class="t-s t-m" x="469" y="188" text-anchor="middle">局部循环 + 专属工具</text>
			<text class="t-s t-m" x="469" y="203" text-anchor="middle">仅回传结论与证据</text>
			<rect class="bx-br" x="574" y="148" width="154" height="62" rx="6"/>
			<text class="t-s t-b" x="651" y="170" text-anchor="middle">子 Agent 2（独立窗口）</text>
			<text class="t-s t-m" x="651" y="188" text-anchor="middle">局部循环 + 专属工具</text>
			<text class="t-s t-m" x="651" y="203" text-anchor="middle">仅回传结论与证据</text>
			<text class="t-s t-m" x="390" y="236">适合：海量中间噪声需隔离消化、权限分域或</text>
			<text class="t-s t-m" x="390" y="253">独立并行调研；代价是 token 倍增与交接失真。</text>
		</svg>
	</div>
	<figcaption>示意：多 Agent 的结构收益来自上下文、局部循环与权限边界的隔离，而非“多起几个模型实例”。</figcaption>
</figure>

按协调方式，多 Agent 大体分为两类：

- **确定性编排协调**：任务拆分、并行调度与结果合并规则写在代码里，每个节点内部运行一个局部 Agent 循环。可控性强，适合分工固定的多阶段流水线。
- **主 Agent 动态分派**：由主 Agent 根据当前进展动态决定派生哪些子 Agent、分配什么子目标，再收集子任务结论继续推进。灵活度最高，但对交接信息完整性、冲突消解与总体成本控制要求也最高。

如果多个子 Agent 面对相同材料、缺乏清晰分工边界，或者子任务之间强依赖彼此的细粒度中间过程，拆分不仅无法提质，反而会因上下文割裂与重复消费 token 导致结果退化。[5]

---

### 混合编排

生产系统中，预定义工作流与自主 Agent 很少以纯形态单独存在，更常见的是**按确定性边界相互嵌套**：

- **Workflow 嵌套 Agent 节点**：整体主链路（鉴权、数据落库、审批流转、通知发布）由确定性工作流锁死，只在路径开放的局部环节（如故障根因排查、长文档跨源核证）调用一个受预算约束的自主 Agent 节点。
- **Agent 调用 Workflow 工具**：顶层由自主 Agent 面向开放需求做动态规划，但将高频、严苛且步骤稳定的子流程（如标准化发布流水线、带幂等与对账逻辑的退款流程）封装为单个确定性工具供 Agent 调用，避免模型每轮重复拼装易错步骤。

这一组合把“需要灵活判断的部分”与“必须严守规则的部分”拆开，兼顾适应性与可靠性。[1][6]

---

## 范式对照与判定边界

### 全景对照

<div class="cs-table-wrap" tabindex="0">
	<table class="cs-line-table cs-table--wide">
		<colgroup><col style="width: 14%"><col style="width: 18%"><col style="width: 18%"><col style="width: 24%"><col style="width: 26%"></colgroup>
		<thead><tr><th scope="col">范式</th><th scope="col">下一步由谁决定</th><th scope="col">观察反馈回路</th><th scope="col">典型结束依据</th><th scope="col">主要工程风险</th></tr></thead>
		<tbody>
			<tr><th scope="row">单次生成</th><td>程序</td><td>无</td><td>单次响应解析完毕</td><td>缺少外部事实依据，易幻觉或遗漏约束</td></tr>
			<tr><th scope="row">多轮对话</th><td>用户</td><td>无自动闭环</td><td>当轮回复完成</td><td>长对话历史累积导致注意力稀释与偏题</td></tr>
			<tr><th scope="row">单步工具调用</th><td>模型提议，程序执行</td><td>无回填</td><td>单次动作结果交付</td><td>工具契约模糊导致误选或参数错误</td></tr>
			<tr><th scope="row">预定义工作流</th><td>代码 / 有向图</td><td>按预定义边流转</td><td>到达图的终止节点</td><td>例外路径增多时分支维护成本陡增</td></tr>
			<tr><th scope="row">自主 Agent</th><td>模型（受程序围栏约束）</td><td>动态闭环回填</td><td>通过结果验收或触发预算上限</td><td>成本与耗时不可预测、错误级联、副作用失控</td></tr>
			<tr><th scope="row">多 Agent 协作</th><td>协调者 + 各局部循环</td><td>各子上下文内回填</td><td>子结果合并并通过总验收</td><td>token 消耗倍增、上下文割裂、结果冲突</td></tr>
		</tbody>
	</table>
</div>

### 常见概念边界

判断一个系统属于哪类范式，依据是**程序实际暴露并管理的控制结构**，而非 HTTP 请求次数、框架名称或提示词措辞。以下五组边界最容易在架构评审中混淆：

<div class="cs-facts">
	<div>
		<strong>调用多次模型 ≠ Agent</strong>
		<p>一段包含分类、改写、并行评审与固定次数重试的流水线，即使单次请求调用了十余次模型，只要跳转逻辑由代码规定，本质上仍是预定义工作流。</p>
	</div>
	<div>
		<strong>挂载了工具 ≠ Agent</strong>
		<p>模型能够输出函数调用参数，仅代表具备结构化动作接口；只有当工具执行的外部观察回填给模型、并由模型据此动态决定后续动作时，才构成自主闭环。</p>
	</div>
	<div>
		<strong>提示词里的 SOP ≠ Workflow</strong>
		<p>把操作步骤写成文本规则放入提示词，执行依赖模型逐 token 的概率遵循，跳步或违背时没有硬阻断；工作流则是代码层面的确定性控制流，约束由程序强制执行。</p>
	</div>
	<div>
		<strong>单 Agent 并行调工具 ≠ 多 Agent</strong>
		<p>同一轮中并行发起多个工具调用，所有输入与原始返回值仍共享同一个上下文窗口和主循环；多 Agent 的判据是存在多个隔离上下文与独立局部循环。</p>
	</div>
	<div>
		<strong>模型停止调用 ≠ 任务完成</strong>
		<p>响应中不再包含工具调用只代表一次生成结束，不代表外部目标已经达成。可靠闭环必须用可核查的外部状态或明确验收规则判定完成，否则模型可能口头宣称成功而动作并未落地。</p>
	</div>
</div>

---

## 工程选型与反模式

### 按复杂度递增的升级顺序

架构设计应遵循**最小必要复杂度**原则：从确定性最高、代价最低的范式起步，只有当评估中出现明确瓶颈时，才向下一级升级。[1][6] 每向右跨出一格，都以确定性、可测性与成本可预测性换取更强的路径适应能力。

<div class="cs-table-wrap" tabindex="0">
	<table class="cs-line-table cs-cols-3">
		<colgroup><col><col><col></colgroup>
		<thead><tr><th scope="col">任务特征</th><th scope="col">优先范式</th><th scope="col">升级带来的新增代价</th></tr></thead>
		<tbody>
			<tr><th scope="row">输入材料齐备，单步映射即可产出</th><td>单次生成</td><td>基准（延迟、费用与行为最稳定）</td></tr>
			<tr><th scope="row">需读取单一实时状态或执行明确单步操作</th><td>单步工具调用</td><td>引入参数校验、权限控制与外部接口容错</td></tr>
			<tr><th scope="row">步骤固定、分支可枚举，但需多阶段语义处理</th><td>预定义工作流</td><td>节点编排、中间状态校验与延迟累加</td></tr>
			<tr><th scope="row">主干规则严格，仅局部环节需要动态探索</th><td>混合编排（Workflow 嵌 Agent / Agent 调 Workflow）</td><td>需在确定性节点与自主节点之间定义清晰契约</td></tr>
			<tr><th scope="row">路径开放、强依赖中间观察纠偏与试错</th><td>自主 Agent</td><td>步数与费用波动、长上下文退化、需完备运行时围栏与验收</td></tr>
			<tr><th scope="row">单窗口噪声过载、需并行独立探索或分域权限隔离</th><td>多 Agent 协作</td><td>token 消耗成倍增长、任务交接失真、协调与冲突归并成本</td></tr>
		</tbody>
	</table>
</div>

### 典型误用与修正

<div class="cs-pair">
	<div class="is-bad">
		<span class="cs-pair__tag">选型过重</span>
		<p>将固定审批或标准数据抽取流程全部交给自主 Agent，在提示词里写满“先查 A，再核对 B，金额超过阈值必须拒绝”。</p>
		<p class="cs-pair__why">步骤本可枚举却交出控制权，既放大了延迟与费用，又把本应由代码强保证的合规边界降级为概率遵循。</p>
	</div>
	<div class="is-good">
		<span class="cs-pair__tag">修正做法</span>
		<p>改用预定义工作流：鉴权、阈值拦截与状态流转由代码执行，模型只负责非结构化材料抽取与摘要等语义节点。</p>
		<p class="cs-pair__why">确定性规则零漂移，模型只需专注其擅长的语义理解，回归测试与排障成本大幅下降。</p>
	</div>
</div>

<div class="cs-pair">
	<div class="is-bad">
		<span class="cs-pair__tag">选型过轻</span>
		<p>用硬编码工作流处理开放式代码排错或跨系统异常调查，每遇到一种新报错就追加一条 <code>if/else</code> 分支。</p>
		<p class="cs-pair__why">例外组合呈指数增长，工作流很快退化为脆弱的规则补丁堆，面对未见过的现象直接卡死。</p>
	</div>
	<div class="is-good">
		<span class="cs-pair__tag">修正做法</span>
		<p>将该调查环节升级为受预算与只读权限约束的自主 Agent 循环，让模型依据检索与运行反馈动态选择下一步排查动作。</p>
		<p class="cs-pair__why">用受控的动态闭环替代穷举分支，同时把修改、发布等高风险动作留在外层审批或确定性流程中。</p>
	</div>
</div>

<div class="cs-pair">
	<div class="is-bad">
		<span class="cs-pair__tag">伪多 Agent</span>
		<p>为一个单上下文即可容纳的任务硬拆出“需求分析 Agent、编写 Agent、审核 Agent”，各角色共享相同输入却串联多轮对话。</p>
		<p class="cs-pair__why">缺少真正的信息隔离或权限分域收益，反复复述相同上下文只造成延迟翻倍与交接信息损耗。</p>
	</div>
	<div class="is-good">
		<span class="cs-pair__tag">修正做法</span>
		<p>先收敛为单 Agent 或评估-优化工作流；仅当子任务产生大量必须隔离的中间噪声、或需要独立并行调研与独立审校视角时再拆分上下文。</p>
		<p class="cs-pair__why">每一次拆分都对应可验证的隔离收益，避免为架构形态本身支付额外复杂度。</p>
	</div>
</div>

---

## 参考文献

- [1] [Anthropic：Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)：工作流与自主 Agent 的核心划分、五种基础编排模式与“从简单方案起步”的工程原则。
- [2] [Yao 等：ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)：将推理轨迹与外部动作、观察交错结合的闭环范式。
- [3] [Wang 等：Plan-and-Solve Prompting: Improving Zero-Shot Chain-of-Thought Reasoning by Large Language Models](https://arxiv.org/abs/2305.04091)：先显式规划子步骤再顺序执行的任务分解思路。
- [4] [Shinn 等：Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366)：基于外部执行反馈生成语言反思并驱动跨轮纠偏的机制。
- [5] [Anthropic：How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)：协调者—工作者多 Agent 架构的上下文隔离收益、并行探索边界与 token 成本代价。
- [6] [Bojie Li：《深入理解 AI Agent：设计原理与工程实践》第 1 章](https://bojieli.github.io/ai-agent-book/astro/book/chapter1/)：工作流与自主编排的混合取舍及“复杂度由业务约束与实际失败驱动”的工程演进原则。
