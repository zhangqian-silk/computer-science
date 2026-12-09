---
pageClass: cs-article
---

# 上下文工程

大语言模型（LLM）本身不保存跨轮任务状态：当次请求没送进去的历史记录、文件内容和工具输出，模型一概看不到。上下文工程（Context Engineering）解决的正是这样一个持续筛选与动态组装问题——**当任务状态留在模型之外的存储里，每一轮推理前究竟该把哪组最小、高信息密度的 Token 送进有限窗口，执行完工具后又该把哪些新事实写回外部状态。**

把模型第 $k$ 轮实际看到的上下文记作 $C_k$，它由窗口外的全量状态 $\mathcal{S}_k$、当前目标 $g$ 与本轮新事件 $e_k$ 按需筛选组装而成：

$$C_k = \Pi\!\left(\mathcal{S}_k,\, g,\, e_k\right), \qquad \lvert C_k \rvert + T_{\text{gen}} \le W$$

其中 $W$ 是模型的上下文窗口上限，$T_{\text{gen}}$ 是为本轮推理与回复预留的输出预算。注意「最小高信息密度集合」不等于「越短越好」：该给的依据一点不能少，该砍的噪音一点不能留 [1]。上下文工程与 Prompt 工程是包含与演进关系：单轮问答里写好系统提示几乎就是全部，多轮 Agent 循环里系统提示往往只占很小比例，真正的重心是随步数膨胀的动态知识与累积轨迹。

---

## 窗口构成与硬约束

把单次请求送进模型的全部内容拆开，一共有七个组成部分，按跨轮变化规律归为三类性质：

| 组成部分 | 变化性质 | 典型位置与规模特征 | 核心管理方式 |
| --- | --- | --- | --- |
| 系统提示（System Prompt） | 静态 · 指令 | 位于最前部，跨轮固定 | 把规则写到恰当的抽象层级、结构化分节、最小起步迭代 |
| 工具定义（Tools / MCP） | 静态 · 指令 | 常驻前部；几十个工具即可占数千 Token | 裁出最小可用集，多工具时按需加载或在输出时屏蔽 |
| 少样本示例（Few-Shot） | 静态 · 指令 | 紧随指令或首轮示范 | 选典型且多样的范例，避免堆砌边界清单 |
| 检索到的知识（Knowledge） | 动态 · 知识 | 每轮可变，取决于召回策略 | 高频预装与按需检索结合，严格权限过滤与重排 |
| 记忆（Memory） | 动态 · 知识 | 按主体筛选注入，规模受控 | 常驻高频画像 + 长尾按需召回 |
| 消息历史（Messages） | 动态 · 累积 | 随步数单调膨胀 | 阶段摘要、裁剪与目标复述 |
| 工具返回值（Observations） | 动态 · 累积 | **最易失控**：单份日志或网页即可顶满窗口 | 源头分页裁剪、旧结果清理与大产物落盘留路径 |

线上绝大多数上下文事故都出在最后两项「累积内容」。很多人会问：「窗口都已经扩到百万 Token 了，还有必要折腾上下文工程吗？」有四道绕不开的硬约束：

1. **注意力预算有限**：自注意力让 $n$ 个 Token 两两交互，产生 $O(n^2)$ 对关系；序列越长，注意力被摊得越薄，且训练语料里长序列本身就稀缺。
2. **召回随长度衰减（Context Rot）**：随着上下文变长，模型准确提取中段细节的能力明显下滑（即中段信息易被忽略的 Lost in the Middle 现象），把资料塞进窗口不等于模型能真正用上 [2]。
3. **输入侧成本与首字延迟**：多步长任务每轮都在尾部追加新轨迹，输入输出比经常达到 $100:1$，账单与延迟几乎全卡在 Prefill 阶段；是否命中前缀缓存，单价可差一个数量级 [3]。
4. **状态会随循环腐坏**：错误推测、过期规则、重复试错和互相矛盾的口径会一起沉积下来。**窗口变大只是「更能装」，解决不了装进去的东西彼此矛盾。**

---

## 窗口与外部状态

单轮问答不需要复杂状态管理；一旦 Agent 需要查文件、跑测试、等反馈并连续推进多步，就形成了「从外部状态组装本轮上下文 → 模型决策 → 运行时执行并回写观察 → 重新组装下一轮」的闭环。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 296" role="img" aria-labelledby="ce-t-loop ce-d-loop">
			<title id="ce-t-loop">本轮上下文组装与观察回流闭环</title>
			<desc id="ce-d-loop">左侧为保存在窗口外的全量候选状态，包括系统规则、记忆、知识库与完整轨迹；经过权限、时效与预算筛选组装成中央的本轮上下文送入模型；模型输出最终回复或发起工具调用，工具执行结果经校验写回外部状态供下一轮重新组装。</desc>
			<defs>
				<marker id="ce-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ce-ah-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="232" height="222" rx="10"/>
			<text class="t-kicker" x="30" y="38">EXTERNAL STATE · 外部状态 Sₖ</text>
			<rect class="zone" x="292" y="16" width="228" height="222" rx="10"/>
			<text class="t-kicker t-br" x="306" y="38">CONTEXT WINDOW · 本轮上下文 Cₖ</text>
			<rect class="zone-subtle dash" x="564" y="16" width="240" height="222" rx="10"/>
			<text class="t-kicker" x="578" y="38">MODEL &amp; RUNTIME · 决策与执行</text>
			<path class="ln-br" d="M248 128L288 128" marker-end="url(#ce-ah-br)"/>
			<circle class="step-ring-br" cx="268" cy="108" r="9.5"/>
			<text class="step-num-on" x="268" y="112" text-anchor="middle">1</text>
			<path class="ln-br" d="M520 128L576 128" marker-end="url(#ce-ah-br)"/>
			<circle class="step-ring-br" cx="548" cy="108" r="9.5"/>
			<text class="step-num-on" x="548" y="112" text-anchor="middle">2</text>
			<path class="ln" d="M684 100L684 82" marker-end="url(#ce-ah-m)"/>
			<path class="ln-br" d="M684 156L684 174" marker-end="url(#ce-ah-br)"/>
			<path class="ln dash" d="M684 224L684 268L132 268L132 242" marker-end="url(#ce-ah-m)"/>
			<rect class="card" x="30" y="50" width="204" height="36" rx="6"/>
			<text class="t-s t-b" x="132" y="72" text-anchor="middle">系统规则 · 工具 · 技能索引</text>
			<rect class="card" x="30" y="94" width="204" height="36" rx="6"/>
			<text class="t-s t-b" x="132" y="116" text-anchor="middle">记忆（Memory）与知识库</text>
			<rect class="card" x="30" y="138" width="204" height="36" rx="6"/>
			<text class="t-s t-b" x="132" y="160" text-anchor="middle">完整轨迹与任务状态</text>
			<rect class="card-soft dash" x="30" y="182" width="204" height="40" rx="6"/>
			<text class="t-s t-b" x="132" y="206" text-anchor="middle">外部文件与历史日志</text>
			<rect class="card-accent" x="306" y="54" width="200" height="168" rx="8"/>
			<text class="t-s t-b t-br" x="406" y="80" text-anchor="middle">权限 · 时效 · 预算筛选 Π</text>
			<rect class="tok" x="320" y="92" width="172" height="24" rx="4"/>
			<text class="t-xs" x="406" y="108" text-anchor="middle">适用规则与候选工具</text>
			<rect class="tok" x="320" y="122" width="172" height="24" rx="4"/>
			<text class="t-xs" x="406" y="138" text-anchor="middle">目标与精简任务状态</text>
			<rect class="tok" x="320" y="152" width="172" height="24" rx="4"/>
			<text class="t-xs" x="406" y="168" text-anchor="middle">带版本与来源的相关证据</text>
			<rect class="tok-hi" x="320" y="182" width="172" height="24" rx="4"/>
			<text class="t-xs t-br t-sb" x="406" y="198" text-anchor="middle">近期轨迹与本轮新事件</text>
			<rect class="card" x="580" y="44" width="208" height="34" rx="6"/>
			<text class="t-s t-b" x="684" y="65" text-anchor="middle">直接回复 / 交付结果</text>
			<rect class="card" x="580" y="100" width="208" height="56" rx="6"/>
			<text class="t-s t-b" x="684" y="124" text-anchor="middle">模型条件推理</text>
			<text class="t-xs t-m" x="684" y="142" text-anchor="middle">仅看见本轮上下文 Cₖ</text>
			<rect class="card" x="580" y="178" width="208" height="46" rx="6"/>
			<text class="t-s t-b" x="684" y="198" text-anchor="middle">运行时校验并执行工具</text>
			<text class="t-xs t-m" x="684" y="214" text-anchor="middle">产出真实外部观察 oₖ</text>
			<rect class="lbl-chip" x="256" y="256" width="308" height="24" rx="12"/>
			<text class="t-xs t-m" x="410" y="272" text-anchor="middle">观察写入完整轨迹并更新状态 → 下一轮重新组装</text>
		</svg>
	</div>
	<figcaption>示意：完整历史、记忆与资料留在窗口外，只有经过筛选组装的本轮上下文进入当轮推理。</figcaption>
</figure>

**保存完整记录和拼装本轮输入是两件完全不同的事。** 外部状态按归属与更新责任分为四类：绑定单次任务的**轨迹与业务状态**、绑定用户或团队主体的**记忆**、随源文档版本同步的**领域知识库**，以及由外部系统现场返回的**实时工具观察**。

### 上下文装配原则

每一轮把外部状态拼进有限窗口时，可以围绕五条核心装配原则来做取舍：

1. **静态内容先做减法，按真实失败再补**：不要一上来把所有特例、边界条件和几十个工具全塞进前部。先用最小系统提示和最小工具集跑通基线，只在实测反复出错的地方逐条补规则或示例；静态内容越臃肿，越挤占窗口、稀释注意力 [1]。
2. **高频小内容预装，海量长尾内容留入口按需拉取**：项目规范、核心偏好这类体积小且每轮必用的信息提前注入；代码仓、长文档、大日志这类体积大且每次只看局部的材料，只在窗口里留路径、摘要或查询入口，让 Agent 运行时通过 `glob` / `grep` 等工具按需读取 [1]——本质上就是热数据常驻、冷数据留指针按需加载。
3. **进窗口前先过「权限、时效、预算」三道硬闸**：从记忆库、知识库或工具拉回来的候选内容不能原样拼进上下文——先在代码层完成主体与权限过滤（防越权泄漏），再剔除已被覆盖的过期版本（防新旧口径冲突），最后按各类材料的配额上限截断，避免单次大返回占满整轮窗口。
4. **善用元数据和首尾排布，帮模型省注意力**：文件路径、目录层级、来源出处和更新时间本身就在传递高密度线索（如 `tests/test_utils.py` 与 `src/core/utils.py` 一眼即可区分用途），把外部资料组织清楚就能少塞很多正文 [1]；同时结合注意力「首尾强、中段弱」的规律，把核心规则放最前、把本轮目标和最新关键证据放末尾 [2]。
5. **标清内容边界，避免外部文本与旧轨迹带偏模型**：多来源材料拼进同一窗口时，必须明确区分「系统规则」「外部不可信数据」「真实工具结果」与「模型上轮推测」——既防外部文本夹带提示注入，也防模型把早期的错误猜测或高度雷同的历史模板一路照抄下去（例如批量处理多份文档时，给提示表述或结果格式做些轻微变化，能避免模型机械沿用上一步的旧套路）[3]。

---

## 动态状态注入与目标复述

在几十轮的复杂任务里，原始轨迹记录的是「发生过什么」，而运行时还需要向窗口注入一份**当前状态快照**——包括当前目标、已验证事实、时间与工作目录、工具累计次数和剩余预算。一线 Agent 里常见做法包括 Claude Code 的 `<system-reminder>` 和 Codex CLI 的 `<environment_context>`，目的都是让模型扫一眼就能拿到最新环境与约束，而不必每轮重翻整段历史去推断或心算。

<div class="cs-spec">
	<div class="cs-spec__row"><span class="cs-spec__tag">当前目标</span><p class="cs-spec__body">修复订单接口失败测试（记录 #18），同商家拨号上限 3/3 已触顶</p></div>
	<div class="cs-spec__row"><span class="cs-spec__tag">已验证事实</span><p class="cs-spec__body">测试 A 已通过（回执 #17）；测试 B 复测仍失败（回执 #18）</p></div>
	<div class="cs-spec__row"><span class="cs-spec__tag">时间与环境</span><p class="cs-spec__body">当前时间 2026-12-09 10:30；工作目录 /workspace/app；距上次调用 4 分钟</p></div>
	<div class="cs-spec__row"><span class="cs-spec__tag">剩余预算</span><p class="cs-spec__body">已用工具调用 4 / 8 次；剩余时限 90 秒</p></div>
</div>

**这类运行时状态与计数必须由代码增量维护，不能让模型每轮自己数。** 原始记录里「找某条记录」和「汇总全部记录计数」是两回事：前者一次定位就行，后者让模型每次重扫全历史既消耗 Token 又容易漏记重算；更关键的是，计数和限额一旦算错就会直接误导下一步动作，最终拦截也仍须由运行时代码执行。

配合状态注入的另一项零架构改造成本技巧是**目标复述（Recitation）**——例如每完成一步就把更新后的 `todo.md` 写回上下文尾部。把全局计划持续推到最近注意力区域，能非常有效地缓解长任务中的目标漂移和中段信息忽略问题 [2][3]。

### 状态更新与缓存代价

随着步数推进，状态快照需要不断更新。常见有两种落位方式，背后是一笔非常清晰的 **KV Cache 成本账**：

- **每轮替换**：每次更新状态时，把上一轮插入的旧快照删掉，再把最新快照挂在当前末尾。窗口始终只有一份状态，看着最干净；但随着新消息不断往后追加，旧快照其实已经夹在对话中间了——删掉它会让**旧快照之后**已经缓存好的那段新消息全部失效重算。
- **持久追加**：保留历史里的旧快照不动，每次只在对话最末尾追加最新状态（甚至只追加相对上一份的增量变化）。前面的对话历史一字未改，前缀缓存全程有效；代价是后续每一轮都要多读一遍以前留下的旧状态记录。

设单条状态长 $S$ Token，每次替换导致旧状态之后需要重算的已缓存后缀平均长 $R$ Token，共注入 $N$ 次状态（$N > 1$），缓存读取单价是普通输入的 $\alpha$ 倍（如主流云接口中 $\alpha \approx 0.1$）[4]。以普通输入单价为单位，两者各自多出的增量成本约为：

$$C_{\text{替换}} \approx (N - 1)(1 - \alpha)R, \qquad C_{\text{追加}} \approx \frac{\alpha S N(N - 1)}{2}$$

比较两者即可得出简洁的工程判据：**当 $\frac{1}{2}\alpha S N < (1 - \alpha)R$ 时，持久追加更省；反之每轮替换更省。** 例如每次状态 $S = 100$ Token、注入 $N = 10$ 次、$\alpha = 0.1$：追加方案累计多付折合 $450$ 个普通输入 Token；若替换会让后面平均 $R = 1000$ Token 缓存失效，九次重算要多付折合 $8100$ 个 Token，显然追加划算得多；但如果旧状态本身就紧贴在缓存最末尾（$R = 0$），直接替换反而净省这 $450$ Token。

---

## 前缀缓存与工具屏蔽

在解码器的因果注意力（Causal Attention）机制下，第 $t$ 个 Token 的计算依赖前面全部 Token 的结果，因此主流推理服务的前缀缓存（Prompt Caching）都有一条硬前提：**这一轮与上一轮请求的开头必须严格逐字一致，从第一个变化的 Token 起，后面的内容都要从头重算** [4][5][6]。想在生产环境稳定命中前缀缓存，需要做好四件事 [3]：

1. **不变的内容放前面，每轮会变的内容放后面**：系统提示、工具定义这类跨轮不变的内容固定在请求最前部；当前时间、本轮检索结果、实时任务状态这类会变化的信息统一放到消息尾部。只要开头混进一个每轮都变的字段（例如精确到秒的时间戳），后面整段前缀缓存就会全部失效。
2. **历史消息只往后追加，并固定序列化顺序**：已经发给模型的历史对话和工具结果不要回头改写，新内容一律追加在末尾；同时保证每次组装请求时工具列表和 JSON 字段的排列顺序完全一致（例如固定按键名排序序列化），避免语义没变但字符顺序抖动，悄悄导致缓存失效。
3. **调云端接口时，按厂商规则开启缓存标记**：自动缓存型接口（如 OpenAI）只要开头逐字一致就会自动命中；手动标记型接口（如 Claude API）则需要在请求里显式加上缓存标记（如 `cache_control`），标在系统提示、工具定义或旧历史的末尾，服务端才会保留这段前缀的 KV Cache [4][5]。
4. **自建多机推理集群时，把同一会话尽量发给同一台机器**：自己用 vLLM 等引擎部署多台 GPU 节点时，除了打开引擎的前缀缓存开关，还要注意 KV Cache 存在各台机器各自的显存里、默认不跨机共享 [6]。如果网关用普通轮询把同一会话的第 1 轮发给机器 A、第 2 轮发给机器 B，显存里的缓存就用不上了；需要按会话 ID 做固定路由，让同一会话的连续请求尽量落到同一台机器上。

### 动态切换工具集

工具变多时，很多人本能地想「每换一个任务阶段，就把请求开头的 `tools` 列表增删一遍」。在缓存和模型理解两面看，中途硬改头部工具表往往得不偿失 [3]：一方面，`tools` 排在请求最前面，改动一个工具就会让后面整段历史的前缀缓存全部失效；另一方面，历史对话里还留着对已删工具的调用记录，模型看到「用过一个不存在的工具」很容易困惑或生成非法参数。

不破坏前缀缓存的前提下动态控制工具，按工具总数分为两种具体做法：

1. **工具不多（几十个，开局全放头部）→ 列表不动，生成时屏蔽**：请求最前面的 `tools` 列表从头到尾一字不改，保住前缀缓存；同时给同类工具起**统一前缀**（例如浏览器工具全叫 `browser_open` / `browser_click`，终端工具全叫 `shell_exec`）。到了只允许用浏览器的阶段，由代码状态机在解码层约束模型输出——当它准备输出工具名时，只放行以 `browser_` 开头的候选 Token，屏蔽掉其他工具名的概率 [3]。*（注：按前缀精细屏蔽需要自托管推理引擎或支持受限解码的接口；普通云 API 不开放这一层时，通常只能借助 `tool_choice` 做「禁止调用 / 自动选择 / 强制指定」的粗粒度切换。）*
2. **工具极多（几百上千个，开局塞不下）→ 延迟加载，查到后追加到末尾**：开局只在前部放少量核心工具外加一个「搜工具」入口（如启用延迟加载 `defer_loading` 配合 `tool_search`）[7]。跑到中途模型需要操作某个业务系统（例如 Jira）时，先调用 `tool_search("jira")`；运行时把查出来的 3 个 Jira 工具定义，**不是插回第 1 轮开头的 `tools` 数组里，而是作为当轮工具返回结果追加在对话末尾**。这样之前已算好的前缀缓存完好无损，从下一轮起模型也能正常调用这些新工具。

> [!NOTE] 前沿延伸：可编辑与可组合的 KV Cache
> 传统前缀缓存一旦改了前面的内容，后面就得整段重算；近期研究尝试通过调整旋转位置编码（RoPE），让不同技能说明或更正片段的 KV Cache 可以提前算好、再像搭积木一样拼进当前上下文，从而绕开全局重算。在通用推理引擎全面落地这类能力前，「不变的放前面、会变的放后面、历史只增不改」仍是工程黄金准则。

---

## 长任务治理与排障

面对持续膨胀的多轮上下文，所有治理手段都可以归纳为四个正交操作 [8]。它们不是随意任选的菜单，而是遵循**尽量先无损、最后再有损**的使用顺序：

1. **选择（Select）**：源头少拉噪音进来——按权限与相关性只挑本轮真正需要的规则、记忆和资料片段，不把整篇无关文档塞进窗口。
2. **隔离（Isolate）**：把噪音密集的探索拆出主窗口——例如翻查整个代码仓或抓取十几个网页时，交给子 Agent 在独立窗口里跑完，只把精炼结论回传给主对话。
3. **压缩（Compress）**：腾出已被旧内容占满的空间——优先清理可以随时重新读取的旧工具输出正文，实在装不下时再把早期阶段浓缩成结构化摘要。
4. **外置（Write）**：把大对象和关键状态写到窗口外的持久文件——例如大份测试日志、中间数据或进度清单直接落盘，上下文里只保留文件路径与一句话摘要，需要核对时再按路径读回。

实战中切忌一上来就对整段历史做有损摘要，那往往会提前丢掉「当时看不出重要、十步后才致命」的关键细节 [1]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 272" role="img" aria-labelledby="ce-t-ops ce-d-ops">
			<title id="ce-t-ops">长任务上下文的四种操作</title>
			<desc id="ce-d-ops">中央为本轮上下文；左上为选择，控制只引入与当前决策相关的候选；左下为外置，把大对象落盘并留下可读入口；右上为压缩，将旧阶段轨迹有损提炼为摘要；右下为隔离，将探索分支放进子 Agent 独立窗口并仅回传结论。</desc>
			<defs>
				<marker id="ce-ah-op-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ce-ah-op-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="788" height="240" rx="10"/>
			<text class="t-kicker" x="32" y="38">LONG-HORIZON CONTEXT OPERATIONS · 长任务上下文的四种操作</text>
			<path class="ln-br" d="M242 96L294 96" marker-end="url(#ce-ah-op-br)"/>
			<path class="ln" d="M298 186L246 186" marker-end="url(#ce-ah-op-m)"/>
			<path class="ln-br" d="M522 96L574 96" marker-end="url(#ce-ah-op-br)"/>
			<path class="ln dash" d="M578 186L526 186" marker-end="url(#ce-ah-op-m)"/>
			<rect class="card" x="34" y="62" width="208" height="68" rx="8"/>
			<text class="t-kicker t-br" x="48" y="82">SELECT · 选择</text>
			<text class="t-s t-b" x="48" y="102">只引入本轮所需候选</text>
			<text class="t-xs t-m" x="48" y="119">权限过滤 + 相关性精选</text>
			<rect class="card-soft" x="34" y="152" width="208" height="68" rx="8"/>
			<text class="t-kicker" x="48" y="172">WRITE · 外置</text>
			<text class="t-s t-b" x="48" y="192">大对象写盘留恢复入口</text>
			<text class="t-xs t-m" x="48" y="209">路径 · 版本 · 摘要指针</text>
			<rect class="card-accent" x="298" y="62" width="224" height="158" rx="10"/>
			<text class="t-kicker t-br" x="410" y="84" text-anchor="middle">ACTIVE CONTEXT</text>
			<text class="t-b" x="410" y="106" text-anchor="middle">本轮上下文 Cₖ</text>
			<rect class="tok" x="316" y="118" width="188" height="22" rx="4"/>
			<text class="t-xs" x="410" y="133" text-anchor="middle">规则 · 目标 · 状态</text>
			<rect class="tok" x="316" y="146" width="188" height="22" rx="4"/>
			<text class="t-xs" x="410" y="161" text-anchor="middle">当前证据与近期观察</text>
			<rect class="tok-muted" x="316" y="174" width="188" height="22" rx="4"/>
			<text class="t-xs t-m" x="410" y="189" text-anchor="middle">旧阶段摘要与恢复句柄</text>
			<rect class="card" x="578" y="62" width="208" height="68" rx="8"/>
			<text class="t-kicker t-br" x="592" y="82">COMPRESS · 压缩</text>
			<text class="t-s t-b" x="592" y="102">缩短旧轨迹，保留要点</text>
			<text class="t-xs t-m" x="592" y="119">先清理可重取结果再摘要</text>
			<rect class="card-soft dash" x="578" y="152" width="208" height="68" rx="8"/>
			<text class="t-kicker" x="592" y="172">ISOLATE · 隔离</text>
			<text class="t-s t-b" x="592" y="192">独立分支放进子窗口</text>
			<text class="t-xs t-m" x="592" y="209">只把精炼结论回传主干</text>
			<text class="t-xs t-m" x="410" y="244" text-anchor="middle">选型共同判据：信息移出后能否恢复、恢复成本多高、本步是否需要原始细节</text>
		</svg>
	</div>
	<figcaption>示意：选择、外置、压缩与隔离分别作用于本轮上下文的不同边界，按无损优先次序组合使用。</figcaption>
</figure>

### 常见失效模式

当长任务越跑越偏时，第一步永远是**拉出完整轨迹，统计七类内容的 Token 占比**，再用四种标准失效模式做精准归因，而不是盲改提示词 [9]：

| 失效模式 | 典型表现 | 针对性修法 |
| --- | --- | --- |
| 上下文中毒（Context Poisoning） | 幻觉或错误推测混进历史，被后续步骤反复当作既定事实引用 | 清除被证伪的结论，严格区分「实测回执」与「模型推测」 |
| 上下文干扰（Context Distraction） | 过度沉溺旧轨迹，忘记早期目标或重复历史里的低效套路 | 主动压缩与裁剪旧轨迹，用目标复述把未完成项推到末尾 |
| 上下文混淆（Context Confusion） | 塞了太多无关资料或近义工具，模型把冗余信息错捡来用 | 裁出最小可用工具集，收紧召回条数并写清排他边界 |
| 上下文冲突（Context Clash） | 新旧需求、分片输入或口径变更直接自相矛盾 | 需求尽量一次给全；变更时显式声明覆盖关系，脏到不可收拾就开新会话 |

排查中毒时必须分清一条极微妙的边界：**要清的是被证伪的错误结论，要留的是真实的失败证据（失败动作与报错堆栈）。** 把失败报错一擦了之，模型就失去了纠偏依据，下一轮极容易原样重犯 [3]。

衡量一次上下文改动是否真有效，遵循固定优先级：**先看任务完成率、工具与引用正确率，再看步数、输入 Token 总量、KV Cache 命中率和首字延迟。** 成功率不降而步数与 Token 显著下降才是真优化；靠删关键证据换来的短输入，或是靠沿用过期前缀换来的高缓存命中，都是负优化。

---

## 参考文献

- [1] [Anthropic：Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)：上下文筛选目标、最小系统提示基线、按需探索与长任务上下文管理实践。
- [2] [Liu 等：Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)：长上下文中证据位置变化引发的注意力稀释现象。
- [3] [Manus：Context Engineering for AI Agents: Lessons from Building Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)：前缀缓存实践、解码期屏蔽工具、目标复述与保留失败证据的实战总结。
- [4] [Anthropic：Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)：跨请求严格前缀匹配、缓存断点、读取计费倍率与输入排布规则。
- [5] [OpenAI：Prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching)：静态前缀置前与增量尾部对缓存命中和首字延迟的影响。
- [6] [vLLM：Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching/)：推理引擎层面基于前缀哈希的 KV Cache 复用机制。
- [7] [Anthropic：Introducing advanced tool use on the Claude Developer Platform](https://www.anthropic.com/engineering/advanced-tool-use)：大规模工具下的延迟加载（`defer_loading`）与按需工具搜索（`tool_search`）机制。
- [8] [LangChain：Context Engineering for Agents](https://blog.langchain.com/context-engineering-for-agents/)：围绕上下文的选择、外置、压缩与隔离四类操作划分。
- [9] [Drew Breunig：How Contexts Fail and How to Fix Them](https://www.dbreunig.com/2025/06/22/how-contexts-fail-and-how-to-fix-them.html)：长上下文中毒、干扰、混淆与冲突四种标准失效模式及其对应修法。
