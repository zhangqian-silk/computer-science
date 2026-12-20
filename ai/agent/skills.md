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

## 目录规范

先分清五类工程载体各自补哪一块缺口：

- **常驻规则（`AGENTS.md` / 系统提示）**：充当「全局地图」，保持百行左右精简索引与底线约束，绝不写成巨型手册。
- **工具 / MCP**：负责连通外部系统并执行动作。
- **技能（Skill）**：教 Agent「碰到这类活该按哪几步组合已有工具、交付前怎么验」。
- **知识库**：存放海量静态事实，按权限按需检索。
- **子 Agent**：隔离噪音密集的探索过程，避免占满主窗口。

**工具管「能做什么」，技能管「何时、按什么顺序做」，两者正交互补。**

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
		<svg viewBox="0 0 920 356" role="img" aria-labelledby="sk-t-levels sk-d-levels">
			<title id="sk-t-levels">Skills 三级渐进加载与上下文窗口演进</title>
			<desc id="sk-d-levels">上半区用三条水平对齐的上下文窗口容量条展示从 T0 启动、T1 命中触发到 T2/T3 按需执行的占用演进：启动时仅常驻极窄的 L1 技能元数据清单；命中后在尾部追加展开单个 SKILL.md 正文，保护前缀缓存；执行阶段仅按需读入单份参考片段，附带脚本直接送入下方沙箱终端运行且源码零占窗口，仅把精简 stdout 回填。</desc>
			<defs>
				<marker id="sk-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sk-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sk-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ok" x="24" y="28">CONTEXT WINDOW · 上下文窗口占用演进（前缀只增不改）</text>
			<text class="t-kicker" x="24" y="226">FILESYSTEM &amp; SANDBOX · 磁盘文件与脚本零占窗口执行</text>
			<line class="ln-soft" x1="24" y1="204" x2="896" y2="204"/>
			<text class="t-xs t-mono t-sb" x="24" y="72">T0 启动</text>
			<rect class="r-ctx-hi" x="108" y="50" width="128" height="34" rx="5"/>
			<text class="t-xs t-ctx t-sb" x="172" y="71" text-anchor="middle">L1 目录 (N×~100)</text>
			<rect class="tok dash" x="242" y="50" width="650" height="34" rx="5"/>
			<text class="t-xs t-m" x="567" y="71" text-anchor="middle">其余技能正文、参考资料与脚本全程留在磁盘 · 窗口余量充裕</text>
			<text class="t-xs t-mono t-sb" x="24" y="122">T1 命中</text>
			<rect class="r-ok" x="108" y="100" width="128" height="34" rx="5"/>
			<text class="t-xs t-ok" x="172" y="121" text-anchor="middle">L1 缓存命中</text>
			<rect class="r-user" x="242" y="100" width="110" height="34" rx="5"/>
			<text class="t-xs t-ink" x="297" y="121" text-anchor="middle">用户提问 u₁</text>
			<rect class="r-model" x="358" y="100" width="218" height="34" rx="5"/>
			<text class="t-xs t-model t-b" x="467" y="121" text-anchor="middle">L2 追加 SKILL.md 正文 (&lt;500 行)</text>
			<rect class="tok dash" x="582" y="100" width="310" height="34" rx="5"/>
			<text class="t-xs t-m" x="737" y="121" text-anchor="middle">窗口余量</text>
			<text class="t-xs t-mono t-sb" x="24" y="172">T2/T3</text>
			<rect class="r-ok" x="108" y="150" width="128" height="34" rx="5"/>
			<text class="t-xs t-ok" x="172" y="171" text-anchor="middle">L1 缓存命中</text>
			<rect class="r-user" x="242" y="150" width="110" height="34" rx="5"/>
			<text class="t-xs t-ink" x="297" y="171" text-anchor="middle">用户提问 u₁</text>
			<rect class="r-ok" x="358" y="150" width="218" height="34" rx="5"/>
			<text class="t-xs t-ok" x="467" y="171" text-anchor="middle">L2 SKILL.md 正文（已缓存）</text>
			<rect class="r-obs" x="582" y="150" width="136" height="34" rx="5"/>
			<text class="t-xs t-sb t-obs" x="650" y="171" text-anchor="middle">L3 nda.md 片段</text>
			<rect class="r-exec" x="724" y="150" width="108" height="34" rx="5"/>
			<text class="t-xs t-exec t-b" x="778" y="171" text-anchor="middle">stdout (2行)</text>
			<rect class="tok dash" x="838" y="150" width="54" height="34" rx="5"/>
			<path class="ln-model" d="M332 272C398 272 446 226 462 188" marker-end="url(#sk-ah-mod)"/>
			<path class="ln" d="M542 252C602 252 632 222 648 188" marker-end="url(#sk-ah-m)"/>
			<path class="ln" d="M554 316H648" marker-end="url(#sk-ah-m)"/>
			<path class="ln-exec" d="M778 276V188" marker-end="url(#sk-ah-exec)"/>
			<g transform="translate(26 258)">
				<path class="ico ico-ctx" d="M2 6A2 2 0 0 1 4 4H12L15 7.5H28A2 2 0 0 1 30 9.5V22A2 2 0 0 1 28 24H4A2 2 0 0 1 2 22Z"/>
			</g>
			<text class="t-s t-b" x="66" y="274">contract-review/</text>
			<text class="t-xs t-m" x="66" y="292">标准技能目录</text>
			<line class="ln-soft" x1="184" y1="274" x2="202" y2="274"/>
			<path class="r-model" d="M206 250H228L236 258V292H206Z"/>
			<path class="ln-soft" d="M228 250V258H236"/>
			<text class="t-xs t-mono t-b" x="246" y="269">SKILL.md</text>
			<text class="t-xs t-m" x="246" y="286">命中读入 L2</text>
			<path class="r-obs" d="M388 236H406L414 244V272H388Z"/>
			<path class="ln-soft" d="M406 236V244H414"/>
			<text class="t-xs t-mono t-sb" x="424" y="253">references/nda.md</text>
			<text class="t-xs t-m" x="424" y="268">命中分支按需读 L3</text>
			<text class="t-xs t-mono t-m" x="424" y="290">saas-msa.md（未命中 · 留磁盘）</text>
			<path class="r-exec" d="M388 300H406L414 308V336H388Z"/>
			<path class="ln-soft" d="M406 300V308H414"/>
			<text class="t-xs t-mono t-sb" x="424" y="317">scripts/validate.py</text>
			<text class="t-xs t-m" x="424" y="333">源码零进窗口 · 直接运行</text>
			<rect class="r-exec" x="654" y="280" width="166" height="58" rx="7"/>
			<line class="r-exec-line" x1="654" y1="293" x2="820" y2="293"/>
			<circle class="f-bd" cx="663" cy="286.5" r="1.7"/>
			<circle class="f-wn" cx="669.5" cy="286.5" r="1.7"/>
			<circle class="f-ok" cx="676" cy="286.5" r="1.7"/>
			<text class="t-xs t-mono t-sb t-ink" x="666" y="312">&gt;_ python validate.py</text>
			<text class="t-xs t-exec" x="666" y="329">仅回传 stdout 与退出码</text>
		</svg>
	</div>
	<figcaption>示意：三级渐进加载让 L1 元数据固定在前缀命中缓存，L2/L3 仅在命中后追加展开，确定性脚本直接在沙箱运行、源码不占上下文预算。</figcaption>
</figure>

从 KV Cache 视角看，Skill 目录放在稳定前缀，被选中后的正文则**追加在调用位置**（作为工具结果或后续用户上下文块），这样不会破坏此前已经缓存的会话前缀 [2][3]。同一会话的后续轮次可以继续命中包含该 Skill 正文的前缀；不过换到另一个新会话时，由于前序用户输入不同，普通前缀缓存无法直接跨会话复用同一份 Skill 正文的 Prefill 计算。此外，渐进加载依赖文件系统与命令执行环境——在纯聊天产品里 Skill 会退化为一段普通长提示词。

---

## 编写规范

写好一份 Skill 的起点不是闭门写长文档，而是**从真实执行与修订差异出发**：先让 Agent 裸跑代表任务、观察卡点与缺口，再把反复出现的改法提炼为「适用范围 + 动作 + 例外 + 验证」并控制正文在 500 行以内，守住四条底线 [4]：

| 编写原则 | 落地做法 | 背后原因 |
| --- | --- | --- |
| 硬约束前置 | 适用边界与红线写在 `SKILL.md` 最开头 | 长会话压缩重挂时常按预算截留开头，写末尾会被静默丢掉 |
| 讲清「为什么」 | 命令式步骤交代因果；引用保持一层深；超 300 行参考加目录 | 模型能举一反三应对未穷举边角，且避免 A→B→C 链式读漏 |
| 指令与脚本分工 | 排序、汇总、数值换算与自检写成脚本，正文写明「直接跑」 | 确定性计算零误差，且避免模型把长源码读进窗口白烧 Token |
| 防过期清理 | 给老模型补丁标日期与起因；模型大升级后按回归集淘汰冗余规则 | 及时剥离已被新模型内化的通用教学与过时补丁 |

### 触发描述

正文只在触发后才被读取，因此**所有决定「何时该用、何时别用」的路由信号都必须放进 `description` 且把核心用途前置**（防元数据超预算被截断）。当多个候选能力容易撞车时（例如生成位图插画 vs 直接写 SVG / HTML 代码），明确写出**排除条件**往往比继续堆正面描述更有效 [5][6]：

<div class="cs-annot">
	<div class="cs-annot__head">quarterly-report-compare · 强结构 description 示例</div>
	<p class="cs-annot__body">
		<span class="cs-hl cs-hl--func"><span class="cs-hl__tag">功能</span> Extracts revenue and net profit margin from quarterly report text and compares them across quarters, checking report versions and units.</span>
		<span class="cs-hl cs-hl--trig"><span class="cs-hl__tag">触发条件</span> Use when the user provides quarterly reports or report IDs and asks for financial metrics or a period-over-period comparison.</span>
		<span class="cs-hl cs-hl--excl"><span class="cs-hl__tag">排除条件</span> Do not use for summarizing a report, for non-financial documents, or for a single metric lookup without comparison.</span>
	</p>
</div>

把 Skill 当代码测，需配套三类用例，并单独留出约四成样本只做验证以防把描述调过头（过拟合）[4]：

- **应触发正例（约 10 条）**：覆盖口语和隐含意图，专盯漏触发——这类问题最隐蔽，未触发不会留下任何报错迹象。
- **不应触发负例（约 10 条）**：覆盖相邻任务，专盯误触发。
- **产物结构断言**：针对最终输出做客观格式与内容校验。

---

## 安全边界

Agent 扩展体系分四层：**常驻规则 → 按需技能 → 工具连接 → 执行与审批边界**。技能只在第二层，由此立下硬边界：**Skill 既不授予权限，也不放宽沙箱**。「声明需要某项能力」与「运行时允许执行」完全独立：第三方技能同时拥有指令文本与捆绑脚本两条注入通道，安装前必须逐字审查 `SKILL.md` 与 `scripts/` 依赖，防隐藏提示注入、恶意下载或凭据外传。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 300" role="img" aria-labelledby="sk-t-gate sk-d-gate">
			<title id="sk-t-gate">技能触发与宿主四道独立权限门禁</title>
			<desc id="sk-d-gate">左侧无授权效力的技能层仅通过文档与脚本引导模型发出工具调用请求；跨越宿主安全边界线后，依次经过拒绝规则硬挡板、受保护路径锁、审批策略盾牌（可分流至人像人工确认）以及带锁操作系统沙箱四道独立防线，方能在受限环境中执行。</desc>
			<defs>
				<marker id="sk-ah2-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sk-ah2-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sk-ah2-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="28">SKILL LAYER · 无授权效力</text>
			<text class="t-kicker t-ok" x="276" y="28">HOST GATE · 宿主独立四道安全门禁</text>
			<line class="ln-bd dash" x1="252" y1="24" x2="252" y2="276"/>
			<path class="ln" d="M126 110V148" marker-end="url(#sk-ah2-m)"/>
			<path class="ln" d="M210 176H298" marker-end="url(#sk-ah2-m)"/>
			<path class="ln" d="M352 176H436" marker-end="url(#sk-ah2-m)"/>
			<path class="ln" d="M490 176H572" marker-end="url(#sk-ah2-m)"/>
			<path class="ln-ok" d="M628 176H716" marker-end="url(#sk-ah2-ok)"/>
			<path class="ln-wn dash" d="M600 144V98" marker-end="url(#sk-ah2-wn)"/>
			<path class="r-ctx" d="M48 54H72L80 62V102H48Z"/>
			<path class="ln-soft" d="M72 54V62H80"/>
			<text class="t-s t-b" x="94" y="74">SKILL.md</text>
			<text class="t-xs t-mono t-m" x="94" y="92">+ scripts/</text>
			<rect class="r-model" x="34" y="152" width="176" height="48" rx="7"/>
			<text class="t-s t-b t-ink" x="122" y="173" text-anchor="middle">模型工具调用请求</text>
			<text class="t-xs t-m" x="122" y="191" text-anchor="middle">allowed-tools 仅作提示</text>
			<text class="t-xs t-m" x="122" y="238" text-anchor="middle">第三方技能须先做源码审计</text>
			<circle class="r-bd" cx="326" cy="176" r="24"/>
			<path class="ico ico-bd" d="M318 168L334 184M334 168L318 184"/>
			<text class="t-xs t-mono t-bd" x="326" y="138" text-anchor="middle">GATE 01</text>
			<text class="t-s t-b" x="326" y="220" text-anchor="middle">拒绝规则</text>
			<text class="t-xs t-m" x="326" y="238" text-anchor="middle">放宽模式亦不可绕过</text>
			<circle class="r-wn" cx="464" cy="176" r="24"/>
			<g transform="translate(454 166)">
				<rect class="ico ico-wn" x="2" y="8" width="16" height="11" rx="2"/>
				<path class="ico ico-wn" d="M5.5 8V5.2A4.5 4.5 0 0 1 14.5 5.2V8"/>
			</g>
			<text class="t-xs t-mono t-wn" x="464" y="138" text-anchor="middle">GATE 02</text>
			<text class="t-s t-b" x="464" y="220" text-anchor="middle">受保护路径</text>
			<text class="t-xs t-m" x="464" y="238" text-anchor="middle">先于放行规则求值</text>
			<path class="r-ok" d="M600 148L624 157V175C624 190 613 200 600 205C587 200 576 190 576 175V157Z"/>
			<path class="ico ico-ok" d="M592.5 176L597.5 181L608 170"/>
			<text class="t-s t-b t-ok" x="600" y="224" text-anchor="middle">审批策略</text>
			<text class="t-xs t-m" x="600" y="242" text-anchor="middle">直放 · 问人 · 拦截</text>
			<circle class="r-user" cx="600" cy="76" r="18"/>
			<g transform="translate(592 68)">
				<circle class="ico ico-user" cx="8" cy="5" r="3"/>
				<path class="ico ico-user" d="M2.5 14C3.3 11 5.3 9.5 8 9.5C10.7 9.5 12.7 11 13.5 14"/>
			</g>
			<text class="t-xs t-wn t-sb" x="628" y="74">人工确认拦截</text>
			<text class="t-xs t-m" x="628" y="90">留存参数与快照</text>
			<rect class="zone-subtle dash" x="720" y="114" width="176" height="128" rx="12"/>
			<rect class="r-exec" x="744" y="140" width="128" height="58" rx="7"/>
			<line class="r-exec-line" x1="744" y1="153" x2="872" y2="153"/>
			<circle class="f-bd" cx="753" cy="146.5" r="1.7"/>
			<circle class="f-wn" cx="759.5" cy="146.5" r="1.7"/>
			<circle class="f-ok" cx="766" cy="146.5" r="1.7"/>
			<text class="t-s t-b t-exec" x="808" y="176" text-anchor="middle">操作系统沙箱</text>
			<text class="t-xs t-m" x="808" y="191" text-anchor="middle">限目录 · 限网络</text>
			<text class="t-xs t-m" x="808" y="224" text-anchor="middle">凭据按需下发、不进窗口</text>
		</svg>
	</div>
	<figcaption>示意：技能只影响模型提出什么动作，真正的拒绝规则、路径保护、审批策略与操作系统沙箱全部由宿主独立裁决。</figcaption>
</figure>

---

## 路由委派

开放规范只统一了目录与格式，四项运行时取舍留给了各产品自行实现，跨工具分发技能时必须避开隐含假设：

| 运行时分歧点 | 常见实现路径 | 编写与落地对策 |
| --- | --- | --- |
| 元数据清单预算 | 按窗口比例或字符上限截断，超限先缩描述或剔冷门项 | 关键用途与触发词前置；定期清理闲置技能防挤占预算 |
| 触发方式 | 语义软路由 vs 叠加路径通配（glob）或斜杠显式触发 | 凡可用文件路径确定描述的规范，优先确定性路径触发 |
| 同名冲突消解 | 覆盖式（企业 > 个人 > 项目）、取代式（项目 > 个人 > 公共）或并存进选择器 | 绝不依赖同名覆盖做「重载」，自维护清晰命名前缀 |
| 多技能并发与语义冲突 | 有的支持叠加并配压缩重挂预算，有的单次仅激活一个 | 两技能撞车时写死排除边界，或关闭其中一方的自动触发 |

### 委派谱系

复用专业流程的三条路线（Markdown 软路由 Skills / 可组合 Harness / 代码图编排硬路由）核心差异只在**不确定性放在哪里**——开放任务交给前两者按评估集控误选，审批流等刚性管线把路由写死进图编排。而在运行时的**上下文归属与控制权**维度上，Skill、Subagent 与 Handoff 构成清晰的三级谱系：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 312" role="img" aria-labelledby="sk-t-deleg sk-d-deleg">
			<title id="sk-t-deleg">Skill、Subagent 与 Handoff 的上下文归属与控制权对照</title>
			<desc id="sk-d-deleg">三栏几何对照三种委派与能力切换形态：左侧 Skill 在同一个主上下文窗内加载操作手册，上下文共享且控制权不转移；中间 Subagent 保持主窗口清爽，派生独立子窗口消化冗长探索并仅回传精炼结论，控制权仍在主 Agent；右侧 Handoff 将整段对话控制权移交给另一专职 Agent B，由其直接接管后续交互。</desc>
			<defs>
				<marker id="sk-ah-dl-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sk-ah-dl-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sk-ah-dl-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sk-ah-dl-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-obs" x="28" y="28">01 · SKILL（同窗切手册）</text>
			<text class="t-kicker t-model" x="332" y="28">02 · SUBAGENT（独立子窗）</text>
			<text class="t-kicker t-exec" x="636" y="28">03 · HANDOFF（移交控制权）</text>
			<line class="ln-soft dash" x1="308" y1="22" x2="308" y2="290"/>
			<line class="ln-soft dash" x1="612" y1="22" x2="612" y2="290"/>
			<rect class="zone" x="28" y="48" width="256" height="196" rx="10"/>
			<text class="t-xs t-m" x="44" y="70">单一主上下文窗口</text>
			<circle class="r-model" cx="96" cy="144" r="30"/>
			<text class="t-xs t-b t-ink" x="96" y="148" text-anchor="middle">Agent A</text>
			<path class="ln-obs" d="M196 144H132" marker-end="url(#sk-ah-dl-obs)"/>
			<path class="r-obs" d="M202 114H244L256 126V174H202Z"/>
			<path class="ln-soft" d="M244 114V126H256"/>
			<text class="t-xs t-mono t-b t-obs" x="229" y="147" text-anchor="middle">SKILL</text>
			<text class="t-xs t-m" x="229" y="164" text-anchor="middle">按需展开</text>
			<text class="t-xs t-sb" x="156" y="218" text-anchor="middle">共享上下文 · 控制权不变</text>
			<text class="t-xs t-m" x="156" y="274" text-anchor="middle">适合：同会话内加载专业 SOP</text>
			<rect class="zone" x="332" y="48" width="256" height="84" rx="10"/>
			<text class="t-xs t-m" x="348" y="68">主窗口（清爽）</text>
			<circle class="r-model" cx="386" cy="98" r="22"/>
			<text class="t-xs t-b t-ink" x="386" y="102" text-anchor="middle">主 A</text>
			<rect class="r-ok" x="442" y="84" width="128" height="28" rx="5"/>
			<text class="t-xs t-ok t-sb" x="506" y="102" text-anchor="middle">仅收精炼结论</text>
			<path class="ln" d="M386 124V164" marker-end="url(#sk-ah-dl-m)"/>
			<text class="t-xs t-m" x="364" y="150" text-anchor="end">派活</text>
			<path class="ln-ok" d="M506 168V118" marker-end="url(#sk-ah-dl-ok)"/>
			<text class="t-xs t-ok" x="526" y="150">回传</text>
			<rect class="r-ctx dash" x="332" y="170" width="256" height="74" rx="10"/>
			<circle class="card" cx="386" cy="208" r="20"/>
			<text class="t-xs t-sb t-ink" x="386" y="212" text-anchor="middle">子 B</text>
			<text class="t-xs t-m" x="424" y="203">独立干净子窗口</text>
			<text class="t-xs t-m" x="424" y="220">消化海量探索与试错</text>
			<text class="t-xs t-m" x="460" y="274" text-anchor="middle">隔离噪音 · 主 Agent 保持主导</text>
			<rect class="zone-subtle" x="636" y="48" width="110" height="196" rx="10"/>
			<circle class="card" cx="691" cy="134" r="26"/>
			<text class="t-xs t-sb" x="691" y="138" text-anchor="middle">Agent A</text>
			<text class="t-xs t-m" x="691" y="182" text-anchor="middle">退居幕后</text>
			<text class="t-xs t-m" x="691" y="198" text-anchor="middle">交出话筒</text>
			<path class="ln-exec" d="M722 134H800" marker-end="url(#sk-ah-dl-exec)"/>
			<text class="t-xs t-exec t-b" x="762" y="122" text-anchor="middle">移交对话</text>
			<rect class="zone" x="782" y="48" width="114" height="196" rx="10"/>
			<circle class="r-exec" cx="839" cy="134" r="28"/>
			<text class="t-xs t-b t-ink" x="839" y="138" text-anchor="middle">专职 B</text>
			<text class="t-xs t-exec t-sb" x="839" y="182" text-anchor="middle">全权接管</text>
			<text class="t-xs t-m" x="839" y="198" text-anchor="middle">直接响应用户</text>
			<text class="t-xs t-m" x="766" y="274" text-anchor="middle">适合：客服转人工 / 跨领域专员</text>
		</svg>
	</div>
	<figcaption>示意：Skill、Subagent 与 Handoff 分别对应同窗加载、子窗隔离回传与控制权完全移交，按隔离诉求组合即可。</figcaption>
</figure>

---

## 参考文献

- [1] [Agent Skills：Specification](https://agentskills.io/specification)：技能目录约定、`SKILL.md` 前置元数据约束与可选字段定义。
- [2] [Anthropic：Agent Skills Overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)：三级渐进加载机制与上下文预算模型。
- [3] [Anthropic：Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)：前缀严格匹配规则及静态目录前置、动态正文追加的缓存复用机制。
- [4] [Anthropic：Skill authoring best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)：以评估驱动编写、分层路由、脚本分工与触发描述写法。
- [5] [Anthropic：Official Skills Repository (`anthropics/skills`)](https://github.com/anthropics/skills)：官方技能结构与 `description` 触发范例。
- [6] [OpenAI：Official Skills Repository (`openai/skills`)](https://github.com/openai/skills)：含明确排除边界的技能元数据范例与目录组织。
