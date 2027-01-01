---
pageClass: cs-article
---

# Agent Skills

通用大语言模型（LLM）知道怎么写代码、读文档，但不知道你所在团队的发布顺序、财报口径、合同审查红线或目录约定。把所有业务手册全写进系统提示词，十几个流程就会占满窗口并稀释注意力；把每个流程硬编码成固定代码，又失去灵活度且业务人员无法直接维护。

**Agent Skills**（技能包）走的是高性价比中间路线：把可复用的操作流程、判断边界、参考资料和确定性脚本装进一个标准目录，平时只把简短目录常驻上下文，命中任务时再按需展开详细步骤 [1][2]。它的长期生态价值在于让领域经验能像软件包一样分散积累、版本管理、由熟悉业务的人直接修订并复用，而无需改动宿主代码重新发版 [1][2]。

在实际落地时，什么内容该写进 Skill、什么该留在别处，可以按职责划清四条边界：

- **常驻规则（`AGENTS.md` 或系统提示）**：放每轮都必须遵守的全局约束与简短索引，控制在一百行左右，不写成业务手册。
- **工具与 MCP**：负责连通外部系统、管理本机或远端鉴权并提供可执行能力（含宿主机已有 CLI 与受控 MCP），管「能做什么」。
- **知识库**：存放海量静态资料与业务事实，按权限按需检索。
- **Skill**：沉淀针对某类任务的步骤、判断边界与参考口径，默认编排宿主已有的 CLI 与 MCP，仅把随技能分发的本地确定性计算或校验脚本放进 `scripts/`，管「按什么顺序组合工具并验收到位」。

从上下文预算看，装有 $N$ 个技能时，全量预置与三级渐进加载的单轮开销对比如下：

$$T_{\text{preload}} = \sum_{i=1}^{N}\!\left(T_{i,\text{meta}} + T_{i,\text{body}} + T_{i,\text{ref}}\right), \qquad T_{\text{progressive}} = \sum_{i=1}^{N} T_{i,\text{meta}} + \sum_{k \in \mathcal{A}} T_{k,\text{body}} + \sum_{r \in \mathcal{R}} T_r$$

其中 $\mathcal{A}$ 是本轮实际触发的少数技能（通常 0–2 个），$\mathcal{R}$ 是按指引真正打开的参考片段，而附带脚本直接运行、只把 stdout 带回窗口，脚本源码本身零占上下文预算 [2]。

---

## 目录规范

开放规范刻意保持极简以利跨产品迁移：最小合法技能只需一个包含 `SKILL.md` 的文件夹；复杂技能按「读进上下文 / 拿去跑 / 放进产物」拆成三个约定子目录：[1]

```text
release-notes/
├── SKILL.md                  # 必需：YAML 元数据 + 路由表与主干步骤
├── scripts/                  # 可执行脚本：确定性提取提交与格式自检（只跑不读）
│   ├── collect_commits.py
│   └── verify.py
├── references/               # 参考文档：互斥分支与特定口径（命中再读）
│   ├── api.md                # 破坏性接口变更与迁移指引写法
│   └── cve.md                # 安全漏洞修复与披露口径
└── assets/                   # 产物模板（进产物或供脚本读）
    └── release-template.md
```

`SKILL.md` 由顶部的 YAML 前置元数据与下方的 Markdown 操作正文组成。开放规范定义了六个标准字段 [1]：

| 字段 | 是否必填 | 约束与用途 |
| --- | --- | --- |
| `name` | 必填 | 1–64 字符，仅限小写字母、数字与单连字符（首尾非连字符），须与父目录同名 |
| `description` | 必填 | 1–1024 字符，决定能否被准确发现与触发的唯一路由字段 |
| `license` | 可选 | 许可证名称（如 Apache-2.0）或随目录附带的许可证文件 |
| `compatibility` | 可选 | 不超过 500 字符，声明所需的运行环境、命令行依赖或网络条件 |
| `metadata` | 可选 | 字符串键值映射（如 `author`、`version`），便于团队归属与版本管理 |
| `allowed-tools` | 可选（实验性） | 以空格分隔的工具名列表，仅作预授权意向提示；各产品工具命名与支持度不一，**不能当作安全边界** |

承接上面的 `release-notes/` 目录，一份完整的 `SKILL.md` 写法如下（编者示例）：

```markdown
---
name: release-notes
description: >-
  根据两个 Git Tag 之间的合并提交生成版本发布说明（Release Notes），按变更类别分组并
  校验破坏性变更与安全修复口径。当用户要求起草或核对发版说明、整理 Changelog 时使用；
  不用于日常提交信息润色、单次 PR 代码评审或执行发版推送。
license: Apache-2.0
compatibility: 需要在 Git 仓库内执行，依赖 git 与 Python 3.10+
metadata:
  author: platform-eng
  version: "1.2"
allowed-tools: Read Bash(git:*) Bash(python3:*)
---

# 版本发布说明生成

## 红线与边界
- 严禁创建 Git Tag、推送远端或直接发布 GitHub Release，只输出待审核的发布说明草稿。
- 凡涉及破坏性变更或安全修复且缺少迁移步骤、影响范围时，须标为「待模块负责人补充」。

## 执行步骤
1. 先运行 `python3 scripts/collect_commits.py <旧Tag> <新Tag>` 提取合并提交清单（直接执行，不读取脚本源码）。
2. 按实际包含的特殊变更按需打开对应口径文档，不一次读完整个 `references/` 目录：
   - 含破坏性接口变更：读 `references/api.md`
   - 含安全修复或 CVE：读 `references/cve.md`
3. 参照 `assets/release-template.md` 填写各节内容，为每条用户可见变更附对应 PR 链接。
4. 交付前运行 `python3 scripts/verify.py <草稿路径>`，确认版本号、分类标题与必填项校验通过后再回复。
```

---

## 三级渐进加载

按需分层加载（规范中也称渐进披露，Progressive Disclosure）没有独立的检索引擎：L1 是拼进系统提示词的纯文本清单，L2 与 L3 只是模型主动发起的文件读取或脚本执行 [2]。这套机制依赖文件系统和命令执行环境，在没有本地工具的纯聊天产品里，Skill 会退化为一段普通长提示词。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 364" role="img" aria-labelledby="sk-t-levels sk-d-levels">
			<title id="sk-t-levels">Skills 三级渐进加载与上下文窗口演进</title>
			<desc id="sk-d-levels">顶部用纤细括号归属磁盘上的 release-notes 技能目录，横向排布四个极简文件物象：同一份 SKILL.md 分别高亮顶部 YAML 元数据与主体正文、references 下命中的 api.md 与留盘的 cve.md，以及 scripts/verify.py。下方以 T0 启动、T1 命中与 T2/T3 三行阶梯展示上下文窗口逐轮向右增长且历史前缀转为缓存命中，四条垂直彩色箭头无遮挡地直达各自真正写入的阶段；其中 verify.py 经右侧空白处的迷你沙箱终端运行，源码不进窗口，仅把 2 行 stdout 落入 T2/T3。</desc>
			<defs>
				<marker id="sk-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sk-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sk-ah-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sk-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<path class="ln-soft" d="M106 48V40H792V48"/>
			<g transform="translate(306 15)">
				<path class="ico ico-ctx" d="M2 5A1.5 1.5 0 0 1 3.5 3.5H9L11 6H17.5A1.5 1.5 0 0 1 19 7.5V14A1.5 1.5 0 0 1 17.5 15.5H3.5A1.5 1.5 0 0 1 2 14Z"/>
			</g>
			<text class="t-xs t-mono t-b t-ctx" x="330" y="27">release-notes/</text>
			<text class="t-xs t-m" x="432" y="27">磁盘技能目录（全量留盘，按需加载）</text>
			<g transform="translate(114 58)">
				<path class="card" d="M0 0H26L34 8V42H0Z"/>
				<path class="ln-soft" d="M26 0V8H34"/>
				<rect class="r-ctx-hi" x="4" y="5" width="18" height="8" rx="2"/>
				<line class="ln-soft" x1="5" y1="21" x2="28" y2="21"/>
				<line class="ln-soft" x1="5" y1="28" x2="28" y2="28"/>
				<line class="ln-soft" x1="5" y1="35" x2="21" y2="35"/>
			</g>
			<text class="t-xs t-mono t-b t-ctx" x="158" y="74">SKILL.md</text>
			<text class="t-xs t-ink" x="158" y="92">YAML 头部</text>
			<g transform="translate(358 58)">
				<path class="card" d="M0 0H26L34 8V42H0Z"/>
				<path class="ln-soft" d="M26 0V8H34"/>
				<rect class="tok" x="4" y="5" width="18" height="7" rx="1.5"/>
				<rect class="r-model" x="4" y="16" width="26" height="21" rx="2.5"/>
			</g>
			<text class="t-xs t-mono t-b t-model" x="402" y="74">SKILL.md</text>
			<text class="t-xs t-ink" x="402" y="92">操作正文 (&lt;500 行)</text>
			<g transform="translate(540 58)">
				<path class="tok dash" d="M12 6H34L40 12V42H12Z"/>
				<path class="r-obs" d="M0 0H24L31 7V38H0Z"/>
				<path class="ln-soft" d="M24 0V7H31"/>
				<line class="ln-obs" x1="6" y1="16" x2="24" y2="16"/>
				<line class="ln-obs" x1="6" y1="23" x2="24" y2="23"/>
				<line class="ln-obs" x1="6" y1="30" x2="18" y2="30"/>
			</g>
			<text class="t-xs t-mono t-b t-obs" x="588" y="74">api.md</text>
			<text class="t-xs t-m" x="588" y="92">cve.md 留盘</text>
			<g transform="translate(678 58)">
				<path class="card" d="M0 0H24L31 7V40H0Z"/>
				<path class="ln-soft" d="M24 0V7H31"/>
				<path class="ico ico-exec" d="M8 18L13 22.5L8 27M16 27H24"/>
			</g>
			<text class="t-xs t-mono t-b t-ink" x="718" y="74">verify.py</text>
			<text class="t-xs t-m" x="718" y="92">源码不进窗</text>
			<line class="ln-soft dash" x1="892" y1="146" x2="892" y2="316"/>
			<text class="t-xs t-m" x="892" y="138" text-anchor="end">窗口上限 W</text>
			<path class="ln-ctx" d="M166 108V150" marker-end="url(#sk-ah-ctx)"/>
			<path class="ln-model" d="M422 108V206" marker-end="url(#sk-ah-mod)"/>
			<path class="ln-obs" d="M592 108V262" marker-end="url(#sk-ah-obs)"/>
			<path class="ln-exec" d="M728 106V156" marker-end="url(#sk-ah-exec)"/>
			<path class="ln-exec" d="M728 212V262" marker-end="url(#sk-ah-exec)"/>
			<rect class="r-exec" x="652" y="160" width="152" height="52" rx="7"/>
			<line class="r-exec-line" x1="652" y1="174" x2="804" y2="174"/>
			<circle class="f-bd" cx="661" cy="167" r="1.8"/>
			<circle class="f-wn" cx="668" cy="167" r="1.8"/>
			<circle class="f-ok" cx="675" cy="167" r="1.8"/>
			<text class="t-xs t-mono t-m" x="794" y="171" text-anchor="end">沙箱</text>
			<text class="t-xs t-mono t-b t-ink" x="728" y="198" text-anchor="middle">&gt;_ python verify.py</text>
			<text class="t-xs t-mono t-b" x="28" y="180">T0 启动</text>
			<rect class="r-ctx-hi" x="104" y="156" width="124" height="40" rx="6"/>
			<text class="t-xs t-b t-ctx" x="166" y="174" text-anchor="middle">L1 元数据</text>
			<text class="t-xs t-mono t-m" x="166" y="189" text-anchor="middle">N × ~100</text>
			<text class="t-xs t-mono t-b" x="28" y="236">T1 命中</text>
			<rect class="r-ok" x="104" y="212" width="124" height="40" rx="6"/>
			<text class="t-xs t-ok t-sb" x="166" y="236" text-anchor="middle">L1 缓存命中 ✓</text>
			<rect class="r-user" x="234" y="212" width="80" height="40" rx="6"/>
			<text class="t-xs t-ink" x="274" y="236" text-anchor="middle">提问 u₁</text>
			<rect class="r-model" x="320" y="212" width="204" height="40" rx="6"/>
			<text class="t-xs t-model t-b" x="422" y="236" text-anchor="middle">L2 追加 SKILL.md 正文</text>
			<text class="t-xs t-mono t-b" x="28" y="292">T2/T3</text>
			<rect class="r-ok" x="104" y="268" width="124" height="40" rx="6"/>
			<text class="t-xs t-ok t-sb" x="166" y="292" text-anchor="middle">L1 缓存命中 ✓</text>
			<rect class="r-user" x="234" y="268" width="80" height="40" rx="6"/>
			<text class="t-xs t-ink" x="274" y="292" text-anchor="middle">提问 u₁</text>
			<rect class="r-ok" x="320" y="268" width="204" height="40" rx="6"/>
			<text class="t-xs t-ok t-sb" x="422" y="292" text-anchor="middle">L2 SKILL.md（已缓存 ✓）</text>
			<rect class="r-obs" x="530" y="268" width="124" height="40" rx="6"/>
			<text class="t-xs t-obs t-b" x="592" y="292" text-anchor="middle">L3 api.md</text>
			<rect class="r-exec" x="660" y="268" width="136" height="40" rx="6"/>
			<text class="t-xs t-exec t-b" x="728" y="292" text-anchor="middle">stdout (2行)</text>
			<rect class="tok dash" x="802" y="268" width="84" height="40" rx="6"/>
			<text class="t-xs t-m" x="844" y="292" text-anchor="middle">余量</text>
			<path class="ln-ok" d="M104 322V330H524V322"/>
			<text class="t-xs t-ok t-sb" x="314" y="348" text-anchor="middle">稳定前缀区 · 跨轮直接命中 KV Cache</text>
			<path class="ln" d="M530 322V330H796V322"/>
			<text class="t-xs t-m" x="663" y="348" text-anchor="middle">尾部按需增量追加</text>
		</svg>
	</div>
	<figcaption>示意：三级渐进加载让 L1 元数据固定在前缀命中缓存，L2/L3 仅在命中后追加展开，确定性脚本直接在沙箱运行、源码不占上下文预算。</figcaption>
</figure>

需要注意，被选中的 `SKILL.md` 正文会作为工具结果或后续消息**追加在当前提问之后**，而不是回插进系统提示词。这样既不会打穿 L1 与历史对话的前缀缓存，也能让同一会话的后续轮次继续命中包含该正文的前缀 [2][3]；只是换到新会话时，由于前序提问不同，这部分正文仍需重新计算。

---

## 编写规范

写好一份 Skill 的起点不是闭门写长文档，而是**从真实执行与修订差异出发**：先让 Agent 裸跑代表任务、观察卡点与缺口，再把反复出现的改法提炼为「适用范围 + 动作 + 例外 + 验证」，在写作结构和长期维护上把握以下要点 [4]：

| 编写原则 | 落地做法 | 背后原因 |
| --- | --- | --- |
| 硬约束前置 | 适用边界与红线写在 `SKILL.md` 最开头 | 长会话压缩重挂时常按预算截留开头，写末尾会被静默丢掉 |
| 讲清「为什么」 | 命令式步骤交代因果，避免堆砌孤立禁令 | 模型能举一反三应对未穷举的边角情况 |
| 控制长度与层级 | 正文控制在 500 行内，参考引用保持一层深，超 300 行加目录 | 避免上下文膨胀，防止链式跳转读漏 |
| 防过期清理 | 给老模型补丁标日期与起因，模型大升级后按回归集淘汰冗余规则 | 及时剥离已被新模型内化的通用教学与过时补丁 |

### 触发描述

正文只在触发后才被读取，因此**所有决定「何时该用、何时别用」的路由信号都必须放进 `description` 且把核心用途前置**（防元数据超预算被截断）。当相邻能力容易撞车时（例如整理发版说明与润色提交信息、评审单次 PR），明确写出**排除条件**往往比继续堆正面描述更有效 [5][6]。

以前文的 `release-notes` 为例，实际写入 `SKILL.md` 的 `description` 原文如下：

```yaml
description: >-
  根据两个 Git Tag 之间的合并提交生成版本发布说明（Release Notes），按变更类别分组并
  校验破坏性变更与安全修复口径。当用户要求起草或核对发版说明、整理 Changelog 时使用；
  不用于日常提交信息润色、单次 PR 代码评审或执行发版推送。
```

这段描述按顺序承担三层路由职责：

- **核心功能前置**（首句）：直接交代输入、产出与关键校验动作，即使元数据列表因超预算被截断，最核心的用途仍保留在前面。
- **正面触发条件**（次句前半）：覆盖「发版说明」「Changelog」等常见问法，减少口语表达导致的漏触发。
- **负向排除边界**（次句后半）：把日常提交润色、单次 PR 评审和实际发版推送明确划出去，防止相邻 Git 任务误触发。

### 能力分工

技能命中并展开后，**`SKILL.md` 始终负责总编排**：告诉模型按什么顺序推进、什么步骤自己做、什么步骤交给外部执行。具体到每一步该怎么落地，按任务性质分三类：

| 执行方式（由 `SKILL.md` 编排） | 适用工作 | `release-notes` 中的做法 |
| --- | --- | --- |
| 模型直接完成 | 需要语义理解、上下文取舍与文字整理的判断性工作 | 按变更内容选择阅读 `api.md` 或 `cve.md`，归纳出用户可读的发布条目 |
| 指挥运行内置 `scripts/` | 随技能分发、纯本地、无外部鉴权的确定性计算与自检 | 正文明写直接运行 `scripts/collect_commits.py` 与 `scripts/verify.py`（只跑不读） |
| 指挥调用已有 CLI / MCP | 连接外部系统、依赖本机登录态或敏感凭据的成熟能力 | 在 `compatibility` 声明依赖 `git`；若需拉取远端 PR 详情，由正文引导调 `gh` CLI 或受控 MCP |

### 评估验证

写好正文与触发描述后，不能只靠目测拍板，要把 Skill 当代码测试 [4]。测试分为**触发路由评测**与**产物结构断言**两层，这套用例也是模型升级后清理冗余规则的回归基线：

- **触发路由评测**：单独留出约四成样本只做验证，防止把 `description` 调到过拟合：
  - **应触发正例（约 10 条）**：覆盖口语和隐含意图（如「帮我整理 v1.2 到 v1.3 的变更清单」），专盯最隐蔽的漏触发，因为未触发不会留下报错迹象。
  - **不应触发负例（约 10 条）**：覆盖相邻任务（如「润色刚才的提交信息」「评审这个 PR」），专盯误触发。
- **产物结构断言**：对最终输出做客观格式与内容校验（如 `release-notes` 中的版本号、变更分组、PR 链接与必填口径是否齐全）。

---

## 安全边界

Agent 的扩展能力按职责分为四层：常驻规则、按需技能、工具连接，以及执行与审批边界。Skill 只处于按需技能这一层，由此立下硬边界：**Skill 既不授予权限，也不放宽沙箱**。「声明需要某项能力」与「运行时允许执行」完全独立，模型根据技能发起的每一次调用，都必须完整经过宿主的四道独立门禁。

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

实际运行时，引导调用宿主机 CLI 与执行内置 `scripts/` 往往共用同一个 Shell 工具，但两者的风险面和审查重点不同：

- **引导调 MCP 或已有 CLI**：工具本身来自宿主可信环境，风险在于提示注入诱导的危险操作与本机登录态滥用。受控 MCP 天然具备结构化参数与宿主侧凭据隔离；裸 Shell 调用 `git`、`gh` 等 CLI 时，装前要查 `SKILL.md` 会引导拼出哪些写命令，运行时靠拒绝规则与按子命令分级的审批策略拦截。
- **执行内置 `scripts/`**：代码本身是第三方技能带来的不可信可执行内容，且审批弹窗只看得到 `python3 scripts/verify.py` 这类命令外壳，看不出脚本内部行为。绝不能因为放行了 `python3` 就无条件放行所有脚本。

落地时需靠「装前静态核查 + 运行时沙箱托底」两道防线配合：

- **装前分查说明文档与可执行脚本**：在 `SKILL.md` 与 `references/` 中检查是否夹带诱导跳过确认或读取 `~/.ssh`、`.env`、环境变量的指令；在 `scripts/` 中排查外连请求、动态执行（如 `curl | sh`、`eval`、运行时拉取远端包）与越界读写，凡夹带混淆代码或无法审计的预编译二进制一律拒装。
- **运行时不迷信命令前缀，靠操作系统沙箱托底**：Shell 支持管道、命令替换与子进程，单纯靠命令前缀白名单很容易被绕过。真正托底的是图中的最后防线：把子进程限制在当前工作目录内、默认断网或仅放行白名单域名，敏感凭据由宿主按需注入、不放进子进程环境变量。

---

## 规模与委派

当技能从单个目录走向多技能、多团队协作时，核心问题从「怎么写好一份」转向两件事：如何控制规模与层级，以及何时该跳出同窗技能、改用 Subagent 或 Handoff。

### 规模与分层

随着团队沉淀的技能增至几十上百个，L1 元数据会很快撞上预算截断、语义撞车与上下文噪音三个瓶颈。规模化治理的核心是把单次会话可见的活跃技能压在 **15–30 个以内**：按工作区或专职角色隔离安装，不把全公司技能堆进全局目录；凡可用文件路径或后缀确定匹配的规范，交给目录级 `AGENTS.md` 或路径规则加载，不挤占语义路由配额；低频技能关闭自动发现，仅保留斜杠显式触发。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 364" role="img" aria-labelledby="sk-t-scale sk-d-scale">
			<title id="sk-t-scale">技能规模收敛与跨团队扁平两层协作</title>
			<desc id="sk-d-scale">左半区以收敛漏斗展示百余个碎片技能如何通过目录路径规则与斜杠显式触发两条旁路分流，将单会话活跃 L1 清单压至 15 到 30 个并将巨型 CLI 聚为 3 到 7 个粗粒度域。右半区展示跨团队扁平两层协作：用户业务诉求优先命中上层业务 SOP 技能，由其显式激活下层中台 CLI 技能或派 Subagent 隔离重查询，底层直接调用宿主机 CLI 并实时查 --help；右侧保留淡虚线通用兜底路径，并标明嵌套不超过两层、安全红线从严生效。</desc>
			<defs>
				<marker id="sk-ah-sc-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sk-ah-sc-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sk-ah-sc-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sk-ah-sc-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="24" y="28">01 · 规模收敛 · 控在 15–30 活跃</text>
			<text class="t-kicker t-model" x="404" y="28">02 · 扁平两层协作 · 业务 × 中台</text>
			<line class="ln-soft dash" x1="376" y1="18" x2="376" y2="348"/>
			<rect class="tok-muted" x="34" y="54" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="56" y="54" width="18" height="12" rx="2.5"/>
			<rect class="tok-bd" x="78" y="54" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="100" y="54" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="122" y="54" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="144" y="54" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="166" y="54" width="18" height="12" rx="2.5"/>
			<rect class="tok-bd" x="188" y="54" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="210" y="54" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="232" y="54" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="254" y="54" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="276" y="54" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="298" y="54" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="320" y="54" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="45" y="72" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="67" y="72" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="89" y="72" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="111" y="72" width="18" height="12" rx="2.5"/>
			<rect class="tok-bd" x="133" y="72" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="155" y="72" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="177" y="72" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="199" y="72" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="221" y="72" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="243" y="72" width="18" height="12" rx="2.5"/>
			<rect class="tok-bd" x="265" y="72" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="287" y="72" width="18" height="12" rx="2.5"/>
			<rect class="tok-muted" x="309" y="72" width="18" height="12" rx="2.5"/>
			<text class="t-xs t-m" x="186" y="104" text-anchor="middle">100+ 碎片技能 · 易预算截断与语义撞车</text>
			<path class="ln-soft" d="M56 116L148 142H224L316 116"/>
			<path class="ln" d="M148 142C122 146 106 154 96 164" marker-end="url(#sk-ah-sc-m)"/>
			<path class="ln" d="M224 142C250 146 266 154 276 164" marker-end="url(#sk-ah-sc-m)"/>
			<path class="ln-ok" d="M186 142V254" marker-end="url(#sk-ah-sc-ok)"/>
			<rect class="card-soft" x="24" y="168" width="142" height="46" rx="7"/>
			<text class="t-xs t-b t-ink" x="95" y="187" text-anchor="middle">目录规则 / glob</text>
			<text class="t-xs t-m" x="95" y="203" text-anchor="middle">静态路径确定加载</text>
			<rect class="card-soft" x="206" y="168" width="142" height="46" rx="7"/>
			<text class="t-xs t-b t-ink" x="277" y="187" text-anchor="middle">/skill 显式触发</text>
			<text class="t-xs t-m" x="277" y="203" text-anchor="middle">低频退出自动发现</text>
			<rect class="r-ok" x="34" y="260" width="304" height="86" rx="9"/>
			<text class="t-s t-b t-ok" x="186" y="282" text-anchor="middle">活跃 L1 清单 · 15–30 个</text>
			<rect class="r-model" x="52" y="292" width="50" height="20" rx="4"/>
			<text class="t-xs t-model" x="77" y="306" text-anchor="middle">业务 1</text>
			<rect class="r-model" x="108" y="292" width="50" height="20" rx="4"/>
			<text class="t-xs t-model" x="133" y="306" text-anchor="middle">业务 2</text>
			<rect class="r-obs" x="164" y="292" width="46" height="20" rx="4"/>
			<text class="t-xs t-obs" x="187" y="306" text-anchor="middle">域 A</text>
			<rect class="r-obs" x="216" y="292" width="46" height="20" rx="4"/>
			<text class="t-xs t-obs" x="239" y="306" text-anchor="middle">域 B</text>
			<rect class="r-obs" x="268" y="292" width="46" height="20" rx="4"/>
			<text class="t-xs t-obs" x="291" y="306" text-anchor="middle">域 C</text>
			<text class="t-xs t-m" x="186" y="332" text-anchor="middle">工作区隔离 · 巨型 CLI 聚为 3–7 域 · 自维护前缀</text>
			<path class="ln-model" d="M512 88V118" marker-end="url(#sk-ah-sc-mod)"/>
			<text class="t-xs t-model" x="524" y="108">高特异优先命中（防截流）</text>
			<path class="ln" d="M512 180V212" marker-end="url(#sk-ah-sc-m)"/>
			<text class="t-xs t-m" x="524" y="201">显式激活 / 派 Subagent 隔离重查询</text>
			<path class="ln-exec" d="M512 272V294" marker-end="url(#sk-ah-sc-exec)"/>
			<text class="t-xs t-exec" x="524" y="287">执行命令 · 实时查 --help</text>
			<path class="ln-soft dash" d="M708 72H764Q772 72 772 80V238Q772 246 764 246H734" marker-end="url(#sk-ah-sc-m)"/>
			<text class="t-xs t-m" x="784" y="150">无专属 SOP 时</text>
			<text class="t-xs t-m" x="784" y="168">通用探索兜底</text>
			<circle class="r-user" cx="436" cy="72" r="18"/>
			<g transform="translate(428 64)">
				<circle class="ico ico-user" cx="8" cy="5" r="3"/>
				<path class="ico ico-user" d="M2.5 14C3.3 11 5.3 9.5 8 9.5C10.7 9.5 12.7 11 13.5 14"/>
			</g>
			<rect class="r-user" x="466" y="56" width="242" height="32" rx="16"/>
			<text class="t-xs t-b t-ink" x="587" y="76" text-anchor="middle">业务诉求：「核对发版审批与变更」</text>
			<rect class="r-model" x="416" y="124" width="312" height="56" rx="8"/>
			<g transform="translate(432 134)">
				<path class="card" d="M0 0H20L26 6V36H0Z"/>
				<path class="ln-soft" d="M20 0V6H26"/>
				<line class="ln-model" x1="5" y1="14" x2="20" y2="14"/>
				<line class="ln-model" x1="5" y1="21" x2="20" y2="21"/>
				<line class="ln-model" x1="5" y1="28" x2="15" y2="28"/>
			</g>
			<text class="t-s t-b t-ink" x="472" y="148">业务 SOP 技能</text>
			<text class="t-xs t-mono t-model" x="712" y="148" text-anchor="end">L1 业务部门</text>
			<text class="t-xs t-m" x="472" y="168">流程判断 · 业务口径 · 交付验收</text>
			<rect class="r-obs" x="416" y="218" width="312" height="56" rx="8"/>
			<g transform="translate(428 226)">
				<path class="tok dash" d="M10 5H28L33 10V36H10Z"/>
				<path class="card" d="M0 0H20L26 6V33H0Z"/>
				<path class="ln-soft" d="M20 0V6H26"/>
				<line class="ln-obs" x1="5" y1="14" x2="19" y2="14"/>
				<line class="ln-obs" x1="5" y1="21" x2="19" y2="21"/>
			</g>
			<text class="t-s t-b t-ink" x="472" y="242">中台 CLI 技能</text>
			<text class="t-xs t-mono t-obs" x="712" y="242" text-anchor="end">L2 中台部门</text>
			<text class="t-xs t-m" x="472" y="262">对象映射 · 鉴权踩坑 · 底层红线</text>
			<rect class="r-exec" x="416" y="298" width="312" height="48" rx="7"/>
			<line class="r-exec-line" x1="416" y1="315" x2="728" y2="315"/>
			<circle class="f-bd" cx="426" cy="306.5" r="1.8"/>
			<circle class="f-wn" cx="433" cy="306.5" r="1.8"/>
			<circle class="f-ok" cx="440" cy="306.5" r="1.8"/>
			<text class="t-xs t-mono t-m" x="716" y="310" text-anchor="end">宿主机 CLI</text>
			<text class="t-xs t-mono t-b t-ink" x="572" y="335" text-anchor="middle">&gt;_ mid-cli --help / &lt;subcmd&gt; --json</text>
			<rect class="r-bd-soft" x="752" y="298" width="148" height="48" rx="7"/>
			<text class="t-xs t-b t-bd" x="826" y="318" text-anchor="middle">嵌套 ≤ 2 层</text>
			<text class="t-xs t-m" x="826" y="335" text-anchor="middle">安全红线从严生效</text>
		</svg>
	</div>
	<figcaption>示意：左侧通过旁路分流与域聚合将活跃 L1 控制在 15–30 个；右侧以扁平两层承接业务 SOP 与中台 CLI 协作，并守住两层上限与安全红线从严原则。</figcaption>
</figure>

面对集成大量子系统的巨型 CLI，既不要按子命令拆成几十个碎片技能撑爆清单，也不要塞进唯一一个描述空洞的大技能导致路由失效。更稳的切法是按高频协同域聚成少数粗粒度技能（通常 3–7 个），用 `SKILL.md` 作轻量索引、子命令细节放 `references/` 按需展开，陌生参数直接让模型执行 `<cli> <subcmd> --help` 实时查询；涉及发布、审批或线上写库的高危子域则单独拆分并独立设红线。

在多团队协作中，业务部门调用中台部门的 CLI 时，上层「业务 SOP 技能」与下层「中台 CLI 技能」必然共存并形成依赖。应保持扁平两层结构（避免多层嵌套），在**职责与路由、衔接与隔离、冲突裁决**三方面划清边界：

- **职责与路由边界**：中台 CLI 技能沉淀跨业务通用的对象与 ID 映射、鉴权与限流踩坑、组合惯用法及底层红线，不机械抄写 `--help` 也不混入单业务特例；业务 SOP 技能专注业务场景、判断逻辑与交付验收，不复制粘贴中台参数手册。业务技能的 `description` 绑定高特异性业务场景，中台 CLI 技能定位为通用操作与排障兜底，避免业务诉求被通用 CLI 技能截流而漏掉业务红线。
- **显式衔接与重查询隔离**：业务技能在 `compatibility` 声明前置 CLI 与依赖技能；在支持多技能叠加的宿主中直接点名激活中台技能，跨宿主移植时则借力中台 CLI 自带的 `--help` 或指南命令读取约定，不赌隐式二次路由。若业务步骤需调用中台 CLI 做多轮翻页或大批量排查，可派生独立 Subagent 加载中台技能并只回传精炼结果，避免中间噪音冲淡主窗口。
- **冲突裁决原则**：两层规则发生冲突时，输出格式与业务口径以业务 SOP 技能为准，而安全边界与审批红线始终按更严格的一方执行。

### 同名覆盖

开放规范只规定了目录格式与 `name` 须和父目录同名，并未统一多作用域目录的覆盖顺序 [1]。当同一个技能名（如 `release-notes`）同时出现在企业托管、个人全局与当前仓库时，主流宿主走向了两种相反的优先级策略。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 320" role="img" aria-labelledby="sk-t-override sk-d-override">
			<title id="sk-t-override">同名 Skill 在不同宿主中的覆盖顺序与命名空间隔离对照</title>
			<desc id="sk-d-override">三栏共用相同的三行作用域基准线（顶行企业或管理员、中行个人全局、底行当前仓库）。左栏治理优先自上而下覆盖，企业托管胜出而当前仓库易被静默遮蔽；中栏就近优先自下而上覆盖，当前仓库胜出而个人与管理员被覆盖，与左栏方向完全相反；右栏展示推荐的命名空间隔离方案，三层各带前缀（org:release-notes、my-release-notes、proj-release-notes）全部共存且跨宿主零遮蔽。</desc>
			<defs>
				<marker id="sk-ah-ov-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="24" y="28">01 · 治理优先</text>
			<text class="t-xs t-m" x="24" y="46">如 Claude Code · 自上而下覆盖</text>
			<text class="t-kicker t-model" x="324" y="28">02 · 就近优先</text>
			<text class="t-xs t-m" x="324" y="46">如 Codex CLI · 自下而上覆盖</text>
			<text class="t-kicker t-ok" x="624" y="28">03 · 命名空间隔离（推荐）</text>
			<text class="t-xs t-m" x="624" y="46">自带前缀 · 跨宿主零遮蔽</text>
			<line class="ln-soft dash" x1="306" y1="18" x2="306" y2="302"/>
			<line class="ln-soft dash" x1="606" y1="18" x2="606" y2="302"/>
			<text class="t-xs t-b t-ok" x="36" y="76" text-anchor="middle">高</text>
			<path class="ln-ok" d="M36 242V86" marker-end="url(#sk-ah-ov-ok)"/>
			<text class="t-xs t-m" x="36" y="258" text-anchor="middle">低</text>
			<rect class="r-ok" x="56" y="66" width="232" height="54" rx="8"/>
			<text class="t-xs t-b t-ink" x="72" y="88">企业 / 托管</text>
			<text class="t-xs t-b t-ok" x="274" y="88" text-anchor="end">胜出 ✓</text>
			<text class="t-xs t-mono t-ok" x="72" y="107">release-notes</text>
			<rect class="tok-muted dash" x="56" y="136" width="232" height="54" rx="8"/>
			<text class="t-xs t-ink" x="72" y="158">个人全局 ~/</text>
			<text class="t-xs t-m" x="274" y="158" text-anchor="end">次优 · 盖过仓库</text>
			<text class="t-xs t-mono t-m" x="72" y="177">release-notes</text>
			<rect class="tok-muted dash" x="56" y="206" width="232" height="54" rx="8"/>
			<text class="t-xs t-m" x="72" y="228">当前仓库 ./</text>
			<text class="t-xs t-bd" x="274" y="228" text-anchor="end">易被静默遮蔽</text>
			<text class="t-xs t-mono t-m" x="72" y="247">release-notes</text>
			<text class="t-xs t-m" x="164" y="294" text-anchor="middle">防仓库劫持，但个人旧版易盖掉项目新版</text>
			<text class="t-xs t-m" x="336" y="76" text-anchor="middle">低</text>
			<path class="ln-ok" d="M336 84V240" marker-end="url(#sk-ah-ov-ok)"/>
			<text class="t-xs t-b t-ok" x="336" y="258" text-anchor="middle">高</text>
			<rect class="tok-muted dash" x="356" y="66" width="232" height="54" rx="8"/>
			<text class="t-xs t-m" x="372" y="88">管理员 / 内置</text>
			<text class="t-xs t-m" x="574" y="88" text-anchor="end">最低 · 兜底默认</text>
			<text class="t-xs t-mono t-m" x="372" y="107">release-notes</text>
			<rect class="tok-muted dash" x="356" y="136" width="232" height="54" rx="8"/>
			<text class="t-xs t-ink" x="372" y="158">个人全局 ~/</text>
			<text class="t-xs t-bd" x="574" y="158" text-anchor="end">被仓库覆盖</text>
			<text class="t-xs t-mono t-m" x="372" y="177">release-notes</text>
			<rect class="r-ok" x="356" y="206" width="232" height="54" rx="8"/>
			<text class="t-xs t-b t-ink" x="372" y="228">当前仓库 ./</text>
			<text class="t-xs t-b t-ok" x="574" y="228" text-anchor="end">胜出 ✓</text>
			<text class="t-xs t-mono t-ok" x="372" y="247">release-notes</text>
			<text class="t-xs t-m" x="464" y="294" text-anchor="middle">贴合当前项目，但换工具后生效版本反转</text>
			<rect class="r-ctx" x="628" y="66" width="264" height="54" rx="8"/>
			<text class="t-xs t-b t-ink" x="644" y="88">企业 / 插件</text>
			<text class="t-xs t-ok" x="878" y="88" text-anchor="end">共存 ✓</text>
			<text class="t-xs t-mono t-b t-ctx" x="644" y="107">org:release-notes</text>
			<rect class="r-model" x="628" y="136" width="264" height="54" rx="8"/>
			<text class="t-xs t-b t-ink" x="644" y="158">个人全局 ~/</text>
			<text class="t-xs t-ok" x="878" y="158" text-anchor="end">共存 ✓</text>
			<text class="t-xs t-mono t-b t-model" x="644" y="177">my-release-notes</text>
			<rect class="r-obs" x="628" y="206" width="264" height="54" rx="8"/>
			<text class="t-xs t-b t-ink" x="644" y="228">当前仓库 ./</text>
			<text class="t-xs t-ok" x="878" y="228" text-anchor="end">共存 ✓</text>
			<text class="t-xs t-mono t-b t-obs" x="644" y="247">proj-release-notes</text>
			<text class="t-xs t-ok t-sb" x="760" y="294" text-anchor="middle">用前缀消除同名，停用旧项走显式配置</text>
		</svg>
	</div>
	<figcaption>示意：治理优先与就近优先的覆盖方向完全相反；跨工具分发应通过命名前缀让各作用域技能清晰共存，避免静默遮蔽。</figcaption>
</figure>

- **治理优先（自上而下，如 Claude Code）**：企业托管 > 个人全局 > 当前仓库 > 插件。优点是组织合规与个人习惯不会被陌生仓库劫持；代价是仓库里提交的新版技能，极易被开发者个人目录里残留的同名旧版**静默遮蔽**。
- **就近优先（自下而上，如 Codex CLI）**：当前仓库 > 个人全局 > 管理员 > 内置默认。优点是离代码最近的规则直接生效；代价是同一台机器换一个客户端跑同一仓库，实际执行的技能版本可能完全反转，部分工具在交互选择器里还会并存显示多条同名项。

更隐蔽的风险在于，多数加载器遇到同名冲突时既不报错也不告警；部分并发扫描实现甚至会因文件读取顺序波动导致生效版本漂移，顺带打穿前缀缓存。因此跨工具分发的稳妥做法只有两条：**绝不依赖同名覆盖做「重载」**，统一用命名空间或前缀（如 `org:release-notes`、`proj-release-notes`）从源头消灭撞名；需要停用某作用域下的旧技能时，通过宿主配置显式禁用，而非靠同名遮蔽碰运气。

### 委派谱系

并非所有专业流程都该在当前会话里直接展开。按**上下文是否共享**与**控制权是否移交**两个维度，Skill、Subagent 与 Handoff 构成清晰的三级谱系：同会话内只需切一套专业手册时用 **Skill**；某一步探索噪音大、需要多轮翻页或试错时派 **Subagent** 隔离过程、只回传精炼结论；需要把整段对话直接转给另一专职角色接管时走 **Handoff**。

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

这三种形态面向的仍是需要模型灵活判断的开放任务；如果某条流程连分支路由都不允许概率波动（例如资金流转或强合规审批管线），直接用代码工作流写死即可，不要强塞进依赖语义触发的 Skill。

---

## 参考文献

- [1] [Agent Skills：Specification](https://agentskills.io/specification)：技能目录约定、`SKILL.md` 前置元数据约束与可选字段定义。
- [2] [Anthropic：Agent Skills Overview](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)：三级渐进加载机制与上下文预算模型。
- [3] [Anthropic：Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)：前缀严格匹配规则及静态目录前置、动态正文追加的缓存复用机制。
- [4] [Anthropic：Skill authoring best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices)：以评估驱动编写、分层路由、脚本分工与触发描述写法。
- [5] [Anthropic：Official Skills Repository (`anthropics/skills`)](https://github.com/anthropics/skills)：官方技能结构与 `description` 触发范例。
- [6] [OpenAI：Official Skills Repository (`openai/skills`)](https://github.com/openai/skills)：含明确排除边界的技能元数据范例与目录组织。
