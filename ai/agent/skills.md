---
pageClass: cs-article
---

# Agent Skills

通用大语言模型（LLM）知道怎么写代码、读文档，但不知道你所在团队的发布顺序、财报口径、合同审查红线或目录约定。把所有业务手册全写进系统提示词，十几个流程就会占满窗口并稀释注意力；把每个流程硬编码成固定代码，又失去灵活度且业务人员无法直接维护。

**Agent Skills**（技能包）走的是高性价比中间路线：把可复用的操作流程、判断边界、参考资料和确定性脚本装进一个标准目录，平时只把简短目录常驻上下文，命中任务时再按需展开详细步骤 [1][2]。它的长期生态价值在于让领域经验能像软件包一样分散积累、版本管理、由熟悉业务的人直接修订并复用，而无需改动宿主代码重新发版 [1][2]。

从上下文预算看，装有 $N$ 个技能时，全量预置与三级渐进加载的单轮开销对比如下：

$$T_{\text{preload}} = \sum_{i=1}^{N}\!\left(T_{i,\text{meta}} + T_{i,\text{body}} + T_{i,\text{ref}}\right), \qquad T_{\text{progressive}} = \sum_{i=1}^{N} T_{i,\text{meta}} + \sum_{k \in \mathcal{A}} T_{k,\text{body}} + \sum_{r \in \mathcal{R}} T_r$$

其中 $\mathcal{A}$ 是本轮实际触发的少数技能（通常 0–2 个），$\mathcal{R}$ 是按指引真正打开的参考片段，而附带脚本直接运行、只把 stdout 带回窗口，脚本源码本身零占上下文预算 [2]。

---

## 目录规范与渐进加载

先分清不同工程载体各自补哪一块缺口：**常驻规则（`AGENTS.md` / 系统提示）** 当「全局地图」（保持百行左右精简索引与底线约束，绝不写成巨型手册）；**工具 / MCP** 负责连通外部系统并执行动作；**技能（Skill）** 教 Agent「碰到这类活该按哪几步组合已有工具、交付前怎么验」；**知识库** 存海量静态事实供按权限检索；**子 Agent** 隔离噪音密集的探索过程。工具管「能做什么」，技能管「何时、按什么顺序做」，两者正交互补。

开放规范刻意保持极简以利跨产品迁移：最小合法技能只需一个包含 `SKILL.md` 的文件夹；复杂技能按「读进上下文 / 拿去跑 / 放进产物」拆成三个约定子目录：[1]

```text
contract-review/
├── SKILL.md                  # 必需：YAML 元数据 + 路由表与主干步骤
├── scripts/                  # 可执行脚本：确定性抽数、计算与交付自检（只跑不读）
│   ├── extract_clauses.py
│   └── validate_output.py
├── references/               # 参考文档：互斥分支与长尾条款（命中再读）
│   ├── nda.md
│   └── saas-msa.md
└── assets/                   # 产物模板与查找表（进产物或供脚本读）
    └── report-template.docx
```

`SKILL.md` 顶部的 YAML 前置元数据只强制要求两项：`name`（1–64 字符，小写字母、数字和单连字符，与父目录同名，推荐动名词式命名如 `processing-pdfs`）与 `description`（1–1024 字符，决定能否准确触发的唯一字段）。`allowed-tools` 等可选字段各实现支持度不一，**不能当作安全边界** [1]。

### 三级渐进加载

按需分层加载（规范中也称渐进披露，Progressive Disclosure）并没有隐藏检索引擎：L1 是拼在系统提示里的纯文本清单，L2 与 L3 只是模型主动发起的激活调用、普通文件读取或脚本执行 [2]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 278" role="img" aria-labelledby="sk-t-levels sk-d-levels">
			<title id="sk-t-levels">Skills 三级渐进加载与上下文窗口演进</title>
			<desc id="sk-d-levels">展示会话从启动、命中触发、按需下钻到脚本执行的四个时刻：第 1 层常驻所有技能的名称与简介；第 2 层仅在匹配命中后读取对应正文；第 3 层仅读取用到的参考文档，脚本直接运行且只把输出返回上下文。</desc>
			<defs>
				<marker id="sk-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sk-ah-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="236" height="246" rx="10"/>
			<text class="t-kicker" x="30" y="38">L1 · 启动常驻元数据</text>
			<rect class="zone" x="274" y="16" width="250" height="246" rx="10"/>
			<text class="t-kicker t-br" x="288" y="38">L2 · 命中后加载正文</text>
			<rect class="zone-subtle dash" x="546" y="16" width="258" height="246" rx="10"/>
			<text class="t-kicker" x="560" y="38">L3 · 按需参考与脚本执行</text>
			<path class="ln-br" d="M238 118L286 118" marker-end="url(#sk-ah-br)"/>
			<path class="ln-br" d="M510 92L560 92" marker-end="url(#sk-ah-br)"/>
			<path class="ln" d="M510 182L560 182" marker-end="url(#sk-ah-m)"/>
			<rect class="card" x="30" y="56" width="208" height="122" rx="8"/>
			<text class="t-s t-b" x="134" y="80" text-anchor="middle">能力清单（N × ~100 Token）</text>
			<rect class="tok" x="44" y="94" width="180" height="22" rx="4"/>
			<text class="t-xs" x="134" y="109" text-anchor="middle">pdf-processing: 抽取与合并</text>
			<rect class="tok-hi" x="44" y="122" width="180" height="22" rx="4"/>
			<text class="t-xs t-br t-sb" x="134" y="137" text-anchor="middle">contract-review: 合同条款审查</text>
			<rect class="tok" x="44" y="150" width="180" height="22" rx="4"/>
			<text class="t-xs" x="134" y="165" text-anchor="middle">release-check: 发布前检查</text>
			<rect class="card-soft" x="30" y="194" width="208" height="52" rx="6"/>
			<text class="t-xs t-sb" x="134" y="214" text-anchor="middle">T0 · 会话启动</text>
			<text class="t-xs t-m" x="134" y="232" text-anchor="middle">只放名称与简介，不占工作记忆</text>
			<rect class="card-accent" x="290" y="56" width="218" height="122" rx="8"/>
			<text class="t-s t-b t-br" x="399" y="80" text-anchor="middle">SKILL.md 正文（&lt; 500 行）</text>
			<rect class="tok" x="304" y="94" width="190" height="22" rx="4"/>
			<text class="t-xs" x="399" y="109" text-anchor="middle">适用边界与硬约束（前置）</text>
			<rect class="tok" x="304" y="122" width="190" height="22" rx="4"/>
			<text class="t-xs" x="399" y="137" text-anchor="middle">主干步骤 + 为什么要这样做</text>
			<rect class="tok" x="304" y="150" width="190" height="22" rx="4"/>
			<text class="t-xs" x="399" y="165" text-anchor="middle">路由表：何时读哪份资料 / 跑哪脚本</text>
			<rect class="card-soft" x="290" y="194" width="218" height="52" rx="6"/>
			<text class="t-xs t-sb" x="399" y="214" text-anchor="middle">T1 · 语义命中或显式点名</text>
			<text class="t-xs t-m" x="399" y="232" text-anchor="middle">模型主动读入正文，其余技能零读入</text>
			<rect class="card" x="564" y="56" width="226" height="72" rx="6"/>
			<text class="t-s t-b" x="677" y="79" text-anchor="middle">references/nda.md</text>
			<text class="t-xs t-m" x="677" y="98" text-anchor="middle">互斥分支按需读取，未命中分支</text>
			<text class="t-xs t-m" x="677" y="114" text-anchor="middle">全程不进上下文窗口</text>
			<rect class="card" x="564" y="144" width="226" height="72" rx="6"/>
			<text class="t-s t-b" x="677" y="167" text-anchor="middle">scripts/validate_output.py</text>
			<text class="t-xs t-m" x="677" y="186" text-anchor="middle">直接执行，源码不读进窗口</text>
			<text class="t-xs t-br t-sb" x="677" y="203" text-anchor="middle">仅回传精简 stdout 与退出码</text>
			<text class="t-xs t-m" x="677" y="244" text-anchor="middle">T2 / T3 · 按需下钻与确定性收尾</text>
		</svg>
	</div>
	<figcaption>示意：渐进加载把常驻负担压在每条百 Token 量级，同时把确定性重活卸载到脚本执行而不占窗口。</figcaption>
</figure>

从 KV Cache 视角看，Skill 目录放在稳定前部，被选中后的正文则**追加在调用位置**（作为工具结果或后续用户上下文块），这样不会破坏此前已经缓存的会话前缀 [2][3]。同一会话的后续轮次可以继续命中包含该 Skill 正文的前缀；不过换到另一个新会话时，由于前序用户输入不同，普通前缀缓存无法直接跨会话复用同一份 Skill 正文的 Prefill 计算。此外，渐进加载依赖文件系统与命令执行环境——在纯聊天产品里 Skill 会退化为一段普通长提示词。

---

## 编写规范与触发评估

写好一份 Skill 的起点不是闭门写长文档，而是**从真实执行与修订差异出发**：先让 Agent 裸跑一批代表性任务，或把初稿交给领域专家逐句修改，观察它到底卡在哪、缺哪条团队私有规则，再把反复出现的改法提炼为「**适用范围 + 具体动作 + 例外条件 + 验证方式**」四段规则并配改写前后范例 [4]。

正文应控制在 500 行以内，退化成清晰的路由表，并守住四条实操原则 [4]：

1. **适用边界与硬约束前置**：长会话触发上下文压缩时，很多宿主的重挂机制只按预算截留 `SKILL.md` 的开头部分，把最要命的红线写在末尾会在压缩后悄然丢失。
2. **命令式步骤并讲清「为什么」**：交代因果（如「互斥条款分开读避免互相干扰」），模型才能举一反三处理没穷举的边角情况；引用保持一层深，避免 A 引 B、B 引 C 链式读漏；超过 300 行的参考文件开头加目录。
3. **指令与确定性脚本严格分工**：排序、汇总、数值换算、结构比对和交付自检一律写成脚本直接运行，并在正文明确写清脚本是「直接运行」还是「打开参考」，避免模型把长脚本源码读进窗口白烧 Token。
4. **防过期维护**：针对老模型缺陷打的补丁规则，写上添加日期与起因；模型大版本升级后定期重审清理，优先淘汰已被新模型内化的通用教学与过时补丁，删前留好回归基准和回滚路径。

### 写准 `description` 与评估集

正文只在触发后才被读取，因此**所有决定「何时该用、何时别用」的路由信号都必须放进 `description` 且把核心用途前置**（防元数据超预算被截断）。当多个候选能力容易撞车时（例如生成位图插画 vs 直接写 SVG / HTML 代码），明确写出**排除条件**往往比继续堆正面描述更有效 [5][6]：

<div class="cs-annot">
	<div class="cs-annot__head">quarterly-report-compare · 强结构 description 示例</div>
	<p class="cs-annot__body">
		<span class="cs-hl cs-hl--func"><span class="cs-hl__tag">功能</span> Extracts revenue and net profit margin from quarterly report text and compares them across quarters, checking report versions and units.</span>
		<span class="cs-hl cs-hl--trig"><span class="cs-hl__tag">触发条件</span> Use when the user provides quarterly reports or report IDs and asks for financial metrics or a period-over-period comparison.</span>
		<span class="cs-hl cs-hl--excl"><span class="cs-hl__tag">排除条件</span> Do not use for summarizing a report, for non-financial documents, or for a single metric lookup without comparison.</span>
	</p>
</div>

把 Skill 当代码测，需配套三类用例：10 条左右覆盖口语和隐含意图的**应触发正例**（盯漏触发——最隐蔽，未触发不会留下任何报错迹象）、10 条左右相邻任务的**不应触发负例**（盯误触发），以及针对产物的客观结构断言；同时单独留出约四成样本只做验证，防止调描述调过头（过拟合）[4]。

---

## 安全模型与权限校验

Agent 扩展体系分四层：**常驻规则 → 按需技能 → 工具连接 → 执行与审批边界**。技能只在第二层，由此立下硬边界：**Skill 既不授予权限，也不放宽沙箱**。「声明需要某项能力」与「运行时允许执行」完全独立：第三方技能同时拥有指令文本与捆绑脚本两条注入通道，安装前必须逐字审查 `SKILL.md` 与 `scripts/` 依赖，防隐藏提示注入、恶意下载或凭据外传。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 262" role="img" aria-labelledby="sk-t-gate sk-d-gate">
			<title id="sk-t-gate">技能触发与宿主独立权限判定链</title>
			<desc id="sk-d-gate">左侧表示技能正文与脚本只能作为参考输入引导模型提出工具调用，不具备任何授权效力；右侧为宿主独立执行的四道权限关卡：前置拒绝规则、关键与受保护路径检查、权限基线与审批分流，以及最终的沙箱执行边界。</desc>
			<defs>
				<marker id="sk-ah2-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sk-ah2-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone-subtle dash" x="16" y="16" width="236" height="230" rx="10"/>
			<text class="t-kicker" x="30" y="38">SKILL LAYER · 无授权效力</text>
			<rect class="zone" x="276" y="16" width="528" height="230" rx="10"/>
			<text class="t-kicker t-br" x="290" y="38">HOST GATE · 宿主独立判定链与沙箱</text>
			<path class="ln" d="M134 106L134 128" marker-end="url(#sk-ah2-m)"/>
			<path class="ln-br" d="M238 164L290 164" marker-end="url(#sk-ah2-br)"/>
			<path class="ln-br" d="M358 134L358 106" marker-end="url(#sk-ah2-br)"/>
			<path class="ln-br" d="M424 78L456 78" marker-end="url(#sk-ah2-br)"/>
			<path class="ln-br" d="M582 78L614 78" marker-end="url(#sk-ah2-br)"/>
			<path class="ln" d="M519 106L519 138" marker-end="url(#sk-ah2-m)"/>
			<path class="ln-br" d="M698 106L698 138" marker-end="url(#sk-ah2-br)"/>
			<rect class="card" x="30" y="54" width="208" height="52" rx="6"/>
			<text class="t-s t-b" x="134" y="76" text-anchor="middle">SKILL.md 与 scripts/</text>
			<text class="t-xs t-m" x="134" y="94" text-anchor="middle">过程指导 · 可能含第三方内容</text>
			<rect class="card" x="30" y="132" width="208" height="64" rx="6"/>
			<text class="t-s t-b" x="134" y="156" text-anchor="middle">模型生成工具调用提议</text>
			<text class="t-xs t-m" x="134" y="175" text-anchor="middle">allowed-tools 仅作意图提示</text>
			<text class="t-xs t-m" x="134" y="226" text-anchor="middle">第三方技能须先做源码与依赖审计</text>
			<rect class="card" x="294" y="138" width="128" height="52" rx="6"/>
			<text class="t-s t-b" x="358" y="160" text-anchor="middle">① 拒绝规则</text>
			<text class="t-xs t-m" x="358" y="178" text-anchor="middle">放宽模式亦不可绕过</text>
			<rect class="card" x="294" y="52" width="128" height="52" rx="6"/>
			<text class="t-s t-b" x="358" y="74" text-anchor="middle">② 受保护路径</text>
			<text class="t-xs t-m" x="358" y="92" text-anchor="middle">先于放行规则求值</text>
			<rect class="card-accent" x="460" y="52" width="122" height="52" rx="6"/>
			<text class="t-s t-b t-br" x="521" y="74" text-anchor="middle">③ 审批策略</text>
			<text class="t-xs t-m" x="521" y="92" text-anchor="middle">直放 / 问人 / 拦截</text>
			<rect class="card-soft" x="460" y="142" width="122" height="48" rx="6"/>
			<text class="t-s t-b" x="521" y="162" text-anchor="middle">拦截或转人工</text>
			<text class="t-xs t-m" x="521" y="178" text-anchor="middle">留存参数与快照</text>
			<rect class="card-accent" x="618" y="52" width="168" height="52" rx="6"/>
			<text class="t-s t-b t-br" x="702" y="74" text-anchor="middle">④ 操作系统沙箱</text>
			<text class="t-xs t-m" x="702" y="92" text-anchor="middle">限定可写目录与网络</text>
			<rect class="card" x="618" y="142" width="168" height="48" rx="6"/>
			<text class="t-s t-b" x="702" y="162" text-anchor="middle">在受限环境内执行</text>
			<text class="t-xs t-m" x="702" y="178" text-anchor="middle">凭据按需下发、不进窗口</text>
			<text class="t-xs t-m" x="540" y="226" text-anchor="middle">①② 为不可绕过的前置硬检查；③ 决定是否停下问人；④ 托底实际可达资源</text>
		</svg>
	</div>
	<figcaption>示意：技能只影响模型提出什么动作，真正的拒绝规则、审批门禁与沙箱隔离全部由宿主独立裁决。</figcaption>
</figure>

---

## 路由方式与能力委派

开放规范只统一了目录与格式，四项运行时取舍留给了各产品自行实现，跨工具分发技能时必须避开隐含假设：

| 运行时分歧点 | 常见实现路径 | 编写与落地对策 |
| --- | --- | --- |
| 元数据清单预算 | 按窗口比例或字符上限截断，超限先缩描述或剔冷门项 | 关键用途与触发词前置；定期清理闲置技能防挤占预算 |
| 触发方式 | 语义软路由 vs 叠加路径通配（glob）或斜杠显式触发 | 凡可用文件路径确定描述的规范，优先确定性路径触发 |
| 同名冲突消解 | 覆盖式（企业 > 个人 > 项目）、取代式（项目 > 个人 > 公共）或并存进选择器 | 绝不依赖同名覆盖做「重载」，自维护清晰命名前缀 |
| 多技能并发与语义冲突 | 有的支持叠加并配压缩重挂预算，有的单次仅激活一个 | 两技能撞车时写死排除边界，或关闭其中一方的自动触发 |

### 软硬路由与委派谱系

往大一级看，复用专业流程有三条路线：**Markdown 软路由**（Skills）、**可组合 Harness**（代码工具 + 中间件）与**图编排硬路由**（节点 + 条件边）。差异不在谁更先进，而在**不确定性放在哪里**：前两者由模型决定何时调用，新增能力成本极低但需评估集压住误选；图编排把路由写死进代码，只把模型限制在节点内，适合审批流、固定数据管线等刚性流程。

从「委派与控制权」视角，也构成一条清晰的谱系：**Skill** 是在同一个 Agent 上下文里按需切换指令手册；**Subagent** 是在独立干净上下文里完成子任务并只回传提炼结论；**Handoff**（移交）则是把整段对话的控制权交给另一个专职 Agent。三者的上下文归属与回传物截然不同，按任务隔离需求组合即可。

---

## 参考文献

- [1] [Agent Skills：Specification](https://agentskills.io/specification)：技能目录约定、`SKILL.md` 前置元数据约束与可选字段定义。
- [2] [Anthropic：Agent Skills Overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)：三级渐进加载机制与上下文预算模型。
- [3] [Anthropic：Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)：前缀严格匹配规则及静态目录前置、动态正文追加的缓存复用机制。
- [4] [Anthropic：Skill authoring best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)：以评估驱动编写、分层路由、脚本分工与触发描述写法。
- [5] [Anthropic：Official Skills Repository (`anthropics/skills`)](https://github.com/anthropics/skills)：官方技能结构与 `description` 触发范例。
- [6] [OpenAI：Official Skills Repository (`openai/skills`)](https://github.com/openai/skills)：含明确排除边界的技能元数据范例与目录组织。
