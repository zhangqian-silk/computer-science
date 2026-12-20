---
pageClass: cs-article
---

# 上下文工程

大语言模型（LLM）本身不保存跨轮任务状态：当次请求没送进去的历史记录、文件内容和工具输出，模型一概看不到。上下文工程（Context Engineering）解决的正是这样一个持续筛选与动态组装问题——**当任务状态留在模型之外的存储里，每一轮推理前究竟该把哪组最小、高信息密度的 Token 送进有限窗口，执行完工具后又该把哪些新事实写回外部状态。**

把模型第 $k$ 轮实际看到的上下文记作 $C_k$，它由窗口外的全量状态 $\mathcal{S}_k$、当前目标 $g$ 与本轮新事件 $e_k$ 按需筛选组装而成：

$$C_k = \Pi\!\left(\mathcal{S}_k,\, g,\, e_k\right), \qquad \lvert C_k \rvert + T_{\text{gen}} \le W$$

其中 $W$ 是模型的上下文窗口上限，$T_{\text{gen}}$ 是为本轮推理与回复预留的输出预算。注意「最小高信息密度集合」不等于「越短越好」：该给的依据一点不能少，该砍的噪音一点不能留 [1]。上下文工程与 Prompt 工程是包含与演进关系：单轮问答里写好系统提示几乎就是全部，多轮 Agent 循环里系统提示往往只占很小比例，真正的重心是随步数膨胀的动态知识与累积轨迹。

---

## 窗口硬约束

把单次请求送进模型的全部内容拆开，一共有七个组成部分，按跨轮变化规律归为三类性质：

| 组成部分 | 变化性质 | 典型位置与规模特征 | 核心管理方式 |
| --- | --- | --- | --- |
| 系统提示（System Prompt） | 静态 · 指令 | 位于最开头，跨轮固定 | 把规则写到恰当的抽象层级、结构化分节、最小起步迭代 |
| 工具定义（Tools / MCP） | 静态 · 指令 | 常驻前缀区；几十个工具即可占数千 Token | 裁出最小可用集，多工具时按需加载或在输出时屏蔽 |
| 少样本示例（Few-Shot） | 静态 · 指令 | 紧随指令或首轮示范 | 选典型且多样的范例，避免堆砌边界清单 |
| 检索到的知识（Knowledge） | 动态 · 知识 | 每轮可变，取决于召回策略 | 高频预装与按需检索结合，严格权限过滤与重排 |
| 记忆（Memory） | 动态 · 知识 | 按主体筛选注入，规模受控 | 常驻高频画像 + 长尾按需召回 |
| 消息历史（Messages） | 动态 · 累积 | 随步数单调膨胀 | 阶段摘要、裁剪与目标复述 |
| 工具返回值（Observations） | 动态 · 累积 | **最易失控**：单份日志或网页即可顶满窗口 | 源头分页裁剪、旧结果清理与大产物落盘留路径 |

线上绝大多数上下文事故都出在最后两项「累积内容」。很多人会问：「窗口都已经扩到百万 Token 了，还有必要折腾上下文工程吗？」答案是绕不开**模型质量、系统成本、状态信噪比**三道硬边界：

1. **模型质量边界（注意力稀释与召回退化）**：自注意力让 $n$ 个 Token 两两交互，产生 $O(n^2)$ 对关系；序列越长注意力越分散，且长序列训练样本更稀缺，导致模型提取中段细节的能力随长度下滑（Context Rot / Lost in the Middle）[2]——资料塞进窗口不等于模型能真正用上。
2. **系统成本边界（输入算力与首字延迟）**：多步长任务每轮都在尾部追加新轨迹，输入输出比常达 $100:1$，账单与延迟几乎全卡在 Prefill 阶段；前缀缓存命中与否，单价可差一个数量级 [3]。
3. **状态信噪比边界（信息污染与口径冲突）**：多轮试错中错误推测、过期规则、重复日志与互相矛盾的口径会一起沉积下来。**窗口变大只能容纳更多内容，却解决不了内部信息彼此冲突。**

---

## 外部状态边界

单轮问答不需要复杂状态管理；一旦 Agent 需要查文件、跑测试、等反馈并连续推进多步，就形成了「从外部状态组装本轮上下文 → 模型决策 → 运行时执行并回写观察 → 重新组装下一轮」的闭环。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 332" role="img" aria-labelledby="ce-t-loop ce-d-loop">
			<title id="ce-t-loop">外部持久状态与本轮上下文组装闭环</title>
			<desc id="ce-d-loop">左侧以文档、3D 圆柱库、只追加磁带与文件夹区分窗口外四类持久状态；经中间的权限、时效与预算筛选漏斗组装为紧凑的本轮上下文磁带送入右侧推理与执行引擎；模型可直接回复交付，或经终端执行器产生真实观测后沿底部虚线回流写回外部状态。</desc>
			<defs>
				<marker id="ce-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ce-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ce-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="28">EXTERNAL STATE · 窗口外全量状态 Sₖ</text>
			<text class="t-kicker t-ctx" x="464" y="28" text-anchor="middle">ACTIVE CONTEXT · 本轮上下文 Cₖ</text>
			<text class="t-kicker" x="896" y="28" text-anchor="end">MODEL &amp; RUNTIME</text>
			<line class="ln-soft dash" x1="274" y1="42" x2="274" y2="262"/>
			<line class="ln-soft dash" x1="654" y1="42" x2="654" y2="262"/>
			<path class="ln" d="M242 74C268 74 274 134 298 134" marker-end="url(#ce-ah-m)"/>
			<path class="ln" d="M242 132H298" marker-end="url(#ce-ah-m)"/>
			<path class="ln-ctx" d="M242 190C268 190 274 152 298 152" marker-end="url(#ce-ah-ctx)"/>
			<path class="ln dash" d="M242 242C272 242 276 164 298 164" marker-end="url(#ce-ah-m)"/>
			<path class="ln-ctx" d="M366 148H418" marker-end="url(#ce-ah-ctx)"/>
			<path class="ln-ctx" d="M622 148H704" marker-end="url(#ce-ah-ctx)"/>
			<path class="ln" d="M792 114V86" marker-end="url(#ce-ah-m)"/>
			<path class="ln-exec" d="M792 182V208" marker-end="url(#ce-ah-exec)"/>
			<path class="ln dash" d="M792 260V294Q792 304 782 304H642"/>
			<path class="ln dash" d="M312 304H142Q132 304 132 294V268" marker-end="url(#ce-ah-m)"/>
			<path class="r-ctx" d="M32 54H54L62 62V92H32Z"/>
			<path class="ln-soft" d="M54 54V62H62"/>
			<text class="t-s t-b" x="76" y="71">规则与工具索引</text>
			<text class="t-xs t-m" x="76" y="88">system · tools · skills</text>
			<path class="r-ctx" d="M30 120V142C30 145.5 38 148 47 148C56 148 64 145.5 64 142V120Z"/>
			<ellipse class="r-ctx-hi" cx="47" cy="120" rx="17" ry="5.2"/>
			<text class="t-s t-b" x="76" y="129">记忆与领域知识库</text>
			<text class="t-xs t-m" x="76" y="146">跨会话沉淀 · 版本化资料</text>
			<rect class="r-ctx" x="28" y="176" width="12" height="22" rx="2"/>
			<rect class="r-ctx" x="42" y="176" width="12" height="22" rx="2"/>
			<rect class="r-ctx-hi" x="56" y="176" width="12" height="22" rx="2"/>
			<text class="t-s t-b" x="76" y="187">完整轨迹与任务状态</text>
			<text class="t-xs t-m" x="76" y="204">只追加事件日志（唯一真相）</text>
			<g transform="translate(34 226)">
				<path class="ico ico-ctx" d="M2 5.5A1.5 1.5 0 0 1 3.5 4H9.5L11.5 6.5H22A1.5 1.5 0 0 1 23.5 8V17A1.5 1.5 0 0 1 22 18.5H3.5A1.5 1.5 0 0 1 2 17Z"/>
			</g>
			<text class="t-s t-b" x="76" y="239">外部大文件与日志</text>
			<text class="t-xs t-m" x="76" y="256">留路径指针 · 按需切片读取</text>
			<path class="r-obs" d="M302 108L362 126V170L302 188Z"/>
			<text class="t-s t-b t-ink" x="330" y="146" text-anchor="middle">筛选</text>
			<text class="t-xs t-math t-obs" x="330" y="164" text-anchor="middle">Π</text>
			<text class="t-xs t-m" x="332" y="210" text-anchor="middle">权限 · 时效 · 预算</text>
			<rect class="r-ctx" x="422" y="64" width="200" height="168" rx="10"/>
			<text class="t-xs t-ctx t-sb" x="522" y="86" text-anchor="middle">受限窗口内的本轮输入</text>
			<rect class="tok" x="438" y="98" width="168" height="24" rx="4"/>
			<text class="t-xs" x="522" y="114" text-anchor="middle">稳定前缀：规则 · 工具定义</text>
			<rect class="tok" x="438" y="128" width="168" height="24" rx="4"/>
			<text class="t-xs" x="522" y="144" text-anchor="middle">带版本与来源的精选证据</text>
			<rect class="tok" x="438" y="158" width="168" height="24" rx="4"/>
			<text class="t-xs" x="522" y="174" text-anchor="middle">近期轨迹与目标状态快照</text>
			<rect class="r-user" x="438" y="188" width="168" height="24" rx="4"/>
			<text class="t-xs t-ink t-sb" x="522" y="204" text-anchor="middle">本轮新事件与最新观测</text>
			<rect class="r-ok" x="724" y="46" width="136" height="36" rx="18"/>
			<text class="t-s t-b t-ok" x="792" y="69" text-anchor="middle">直接回复交付</text>
			<rect class="r-model" x="708" y="116" width="168" height="64" rx="10"/>
			<text class="t-s t-b t-ink" x="792" y="144" text-anchor="middle">LLM 条件推理</text>
			<text class="t-xs t-m" x="792" y="164" text-anchor="middle">仅看见当轮组装结果 Cₖ</text>
			<rect class="r-exec" x="708" y="210" width="168" height="48" rx="7"/>
			<line class="r-exec-line" x1="708" y1="222" x2="876" y2="222"/>
			<circle class="f-bd" cx="717" cy="216" r="1.7"/>
			<circle class="f-wn" cx="723.5" cy="216" r="1.7"/>
			<circle class="f-ok" cx="730" cy="216" r="1.7"/>
			<text class="t-xs t-sb t-ink" x="792" y="242" text-anchor="middle">校验并执行工具 → 观测 oₖ</text>
			<text class="t-xs t-m" x="476" y="308" text-anchor="middle">新观测写回完整日志并更新外部状态 → 下一轮重新组装</text>
		</svg>
	</div>
	<figcaption>示意：完整轨迹、记忆与大文件留在窗口外，每轮经权限、时效与预算筛选后组装出紧凑上下文送入推理。</figcaption>
</figure>

**保存完整记录和拼装本轮输入是两件完全不同的事。** 外部状态按归属与更新责任分为四类：绑定单次任务的**轨迹与业务状态**、绑定用户或团队主体的**记忆**、随源文档版本同步的**领域知识库**，以及由外部系统现场返回的**实时工具观察**。

### 装配原则

每一轮把外部状态拼进窗口时，按「选什么、拦什么、放哪里、怎么隔离」四个正交问题守住装配底线：

| 装配问题 | 核心做法 | 避坑要点 |
| --- | --- | --- |
| **选什么（分层供给）** | 静态规则与最小工具集从简起步、按实测失败补齐 [1]；高频小约定热预装，海量长尾文件与日志只留路径指针按需读 | 切忌一上来堆满特例清单或把长尾全文全塞进默认窗口 |
| **拦什么（前置硬闸）** | 进窗前由代码依次执行**权限过滤 → 过期版本剔除 → 分类配额截断** | 防止越权泄漏、新旧口径冲突或单条大返回导致窗口溢出 |
| **放哪里（位置与元数据）** | 借清晰目录与文件命名传递低成本语义线索 [1]；核心规则放最开头、本轮目标与最新证据放最末尾 [2] | 规避中段信息易被忽略（Lost in the Middle） |
| **怎么隔离（角色与防惯性）** | 明确区分指令、不可信外部数据、真实回执与模型推测；批量模板引入轻微变化打破惯性 [3] | 防止间接提示注入，以及长循环里机械照抄旧套路 |

---

## 动态状态注入

在几十轮的复杂任务里，原始轨迹记录的是「发生过什么」，而运行时还需要向窗口注入一份**当前状态快照**——包括当前目标、已验证事实、时间与工作目录、工具累计次数和剩余预算。一线 Agent 里常见做法包括 Claude Code 的 `<system-reminder>` 和 Codex CLI 的 `<environment_context>`，目的都是让模型扫一眼就能拿到最新环境与约束，而不必每轮重翻整段历史去推断或心算。

<div class="cs-spec">
	<div class="cs-spec__row"><span class="cs-spec__tag">当前目标</span><p class="cs-spec__body">修复订单接口失败测试（记录 #18），同商家拨号上限 3/3 已触顶</p></div>
	<div class="cs-spec__row"><span class="cs-spec__tag">已验证事实</span><p class="cs-spec__body">测试 A 已通过（回执 #17）；测试 B 复测仍失败（回执 #18）</p></div>
	<div class="cs-spec__row"><span class="cs-spec__tag">时间与环境</span><p class="cs-spec__body">当前时间 2026-12-09 10:30；工作目录 /workspace/app；距上次调用 4 分钟</p></div>
	<div class="cs-spec__row"><span class="cs-spec__tag">剩余预算</span><p class="cs-spec__body">已用工具调用 4 / 8 次；剩余时限 90 秒</p></div>
</div>

**这类运行时状态与计数必须由代码增量维护，不能让模型每轮自己数。** 原始记录里「找某条记录」和「汇总全部记录计数」是两回事：前者一次定位就行，后者让模型每次重扫全历史既消耗 Token 又容易漏记重算；更关键的是，计数和限额一旦算错就会直接误导下一步动作，最终拦截也仍须由运行时代码执行。

配合状态注入的另一项零架构改造成本技巧是**目标复述（Recitation）**——例如每完成一步就把更新后的 `todo.md` 写回上下文尾部。把全局计划持续推到最近注意力区域，能非常有效地缓解长任务中的目标漂移和中段信息忽略问题 [2][3]。

### 缓存代价

状态快照随步数持续更新，落位方式直接决定 **KV Cache 成本账**：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 318" role="img" aria-labelledby="ce-t-state ce-d-state">
			<title id="ce-t-state">动态状态注入的每轮替换与持久追加缓存代价对比</title>
			<desc id="ce-d-state">上下两条 Token 磁带对照两种状态更新策略的 KV Cache 影响：上方每轮替换策略删掉位于历史中段的旧状态 S₁ 并在尾部放入新状态 S₂，导致旧位置之后长度 R 的已缓存历史全部失效重算；下方持久追加策略保留旧状态 S₁ 原地不动，仅在最末尾追加 S₂，前序缓存全段命中，只多付极低倍率的旧状态缓存读费。</desc>
			<defs>
				<marker id="ce-ah-st-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ce-ah-st-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-bd" x="24" y="28">STRATEGY A · 每轮替换（删旧插新：看着干净，却击穿后段缓存）</text>
			<rect class="tok" x="24" y="48" width="160" height="36" rx="5"/>
			<text class="t-xs t-sb" x="104" y="70" text-anchor="middle">System + Tools + 早期</text>
			<rect class="r-bd dash" x="190" y="48" width="76" height="36" rx="5"/>
			<text class="t-xs t-bd t-sb" x="228" y="70" text-anchor="middle">✕ 删旧 S₁</text>
			<rect class="r-bd-soft dash" x="272" y="48" width="356" height="36" rx="5"/>
			<text class="t-xs t-bd t-b" x="450" y="70" text-anchor="middle">后续已缓存历史 R（因前缀改动全部失效重算）</text>
			<rect class="r-exec" x="634" y="48" width="82" height="36" rx="5"/>
			<text class="t-xs t-exec t-sb" x="675" y="70" text-anchor="middle">新状态 S₂</text>
			<text class="t-xs t-bd t-b" x="734" y="64">增量代价：</text>
			<text class="t-xs t-mono t-bd" x="734" y="81">(N-1)(1-α)R</text>
			<path class="ln-bd" d="M272 98H628" opacity="0.6"/>
			<line class="ln-bd" x1="272" y1="93" x2="272" y2="103" opacity="0.6"/>
			<line class="ln-bd" x1="628" y1="93" x2="628" y2="103" opacity="0.6"/>
			<text class="t-xs t-m" x="450" y="116" text-anchor="middle">每次替换都要按高价重算长度 R 的整段前缀</text>
			<line class="ln-soft dash" x1="24" y1="142" x2="896" y2="142"/>
			<text class="t-kicker t-ok" x="24" y="170">STRATEGY B · 持久追加（历史只增不改：前段全命中，仅多读极短旧状态）</text>
			<rect class="r-ok" x="24" y="190" width="160" height="36" rx="5"/>
			<text class="t-xs t-ok t-sb" x="104" y="212" text-anchor="middle">System + Tools + 早期</text>
			<rect class="r-ok" x="190" y="190" width="76" height="36" rx="5"/>
			<text class="t-xs t-ok" x="228" y="212" text-anchor="middle">留 S₁ (S)</text>
			<rect class="r-ok" x="272" y="190" width="356" height="36" rx="5"/>
			<text class="t-xs t-ok t-sb" x="450" y="212" text-anchor="middle">后续历史 R · 前缀缓存 100% 命中 ✓</text>
			<rect class="r-exec" x="634" y="190" width="82" height="36" rx="5"/>
			<text class="t-xs t-b t-ink" x="675" y="212" text-anchor="middle">追加 S₂</text>
			<text class="t-xs t-b t-ok" x="734" y="206">增量代价：</text>
			<text class="t-xs t-mono t-m" x="734" y="223">½ α S N(N-1)</text>
			<path class="ln-ok" d="M24 240H628"/>
			<line class="ln-ok" x1="24" y1="235" x2="24" y2="245"/>
			<line class="ln-ok" x1="628" y1="235" x2="628" y2="245"/>
			<text class="t-xs t-ok" x="326" y="258" text-anchor="middle">整段前序零重算，仅以低倍率 α（约 0.1）重复读取历史 S</text>
			<rect class="r-ctx" x="180" y="276" width="560" height="30" rx="15"/>
			<text class="t-xs t-sb t-ink" x="460" y="295" text-anchor="middle">工程判据：当 ½ α S N &lt; (1 - α) R 时选持久追加；仅当旧状态紧贴末尾（R ≈ 0）才选替换</text>
		</svg>
	</div>
	<figcaption>示意：每轮替换看似整洁，实则反复击穿旧快照之后的整段缓存 R；多轮任务里仅在末尾持久追加（或只追增量变化）往往省出一个数量级。</figcaption>
</figure>

设单条状态长 $S$、替换击穿的缓存后缀均长 $R$、共注入 $N$ 次、缓存读价倍率 $\alpha \approx 0.1$ [4]，两者增量成本分别为 $C_{\text{替换}} \approx (N-1)(1-\alpha)R$ 与 $C_{\text{追加}} \approx \frac{1}{2}\alpha S N(N-1)$。以 $S=100, N=10, R=1000$ 为例，追加仅多付折合 $450$ Token，而替换重算高达 $8100$ Token；唯独旧状态本就在最末尾（$R=0$）时替换才更省。

---

## 前缀缓存

因果注意力决定第 $t$ 个 Token 依赖前序全部位置，因此前缀缓存有一条铁律：**从头起逐 Token 严格一致，任一改动之后全段重算** [4][5][6]。生产环境稳住命中率靠四条规则 [3]：

| 命中环节 | 正确做法 | 常见击穿原因 |
| --- | --- | --- |
| 前后排布 | 静态指令与工具放最前，时间/检索/状态放尾部 | 开头混入精确到秒的时间戳，每轮首块全失效 |
| 历史与序列化 | 已发消息只追加不回改；工具表与 JSON 按固定键序序列化 | 中途改写旧消息，或无序 Map 序列化造成字符抖动 |
| 云接口断点 | 自动缓存型（OpenAI）保前一致；手动型（Claude）在静态尾标 `cache_control` [4][5] | 漏打缓存断点，或断点标在高频变动块之后 |
| 自托管多机 | 开启 vLLM 等自动前缀缓存 [6]，并按会话 ID 做固定路由 | 轮询把同会话连续请求打到不同 GPU 节点，显存缓存不共享 |

### 工具集切换

中途硬改请求头部的 `tools` 列表会直接击穿整段历史缓存，还会让模型面对「历史里调过、现在消失了」的工具产生困惑 [3]。不破坏缓存的动态工具控制按规模分两种做法：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 364" role="img" aria-labelledby="ce-t-cache ce-d-cache">
			<title id="ce-t-cache">前缀缓存保护与两种动态工具切换策略对比</title>
			<desc id="ce-d-cache">三条水平对齐的上下文磁带对比工具切换对前缀缓存的影响：顶部反例展示中途修改头部 tools 列表导致其后整段历史缓存失效重算；中间方案一展示几十个工具场景下头部定义原地不动、命中全部前缀缓存，仅在最右端解码器按命名前缀屏蔽当前不可用工具；底部方案二展示数百个工具场景下头部只放核心工具与 tool_search，按需检索出的新工具定义作为工具返回追加在对话末尾，前序缓存保持完整命中。</desc>
			<defs>
				<marker id="ce-ah-c-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ce-ah-c-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="28">反例 · 中途硬改头部 tools 列表（缓存全线击穿）</text>
			<rect class="tok" x="24" y="44" width="110" height="36" rx="5"/>
			<text class="t-xs t-sb" x="79" y="66" text-anchor="middle">System Prompt</text>
			<rect class="r-bd" x="140" y="44" width="152" height="36" rx="5"/>
			<text class="t-xs t-bd t-b" x="216" y="66" text-anchor="middle">改增删 tools 列表 ✕</text>
			<rect class="r-bd-soft dash" x="298" y="44" width="440" height="36" rx="5"/>
			<text class="t-xs t-m" x="518" y="66" text-anchor="middle">后续全部对话与观察历史 · 前缀失效，整段重算 Prefill</text>
			<text class="t-xs t-m" x="756" y="66">成本暴涨 + 困惑</text>
			<line class="ln-soft dash" x1="24" y1="100" x2="896" y2="100"/>
			<text class="t-kicker t-br" x="24" y="126">方案一 · 几十个工具：头部定义不动 + 解码层按前缀屏蔽</text>
			<rect class="r-ok" x="24" y="142" width="110" height="38" rx="5"/>
			<text class="t-xs t-ok" x="79" y="165" text-anchor="middle">System 命中 ✓</text>
			<rect class="r-ok" x="140" y="142" width="152" height="38" rx="5"/>
			<text class="t-xs t-ok" x="216" y="165" text-anchor="middle">全量 tools 原地不动 ✓</text>
			<rect class="r-ok" x="298" y="142" width="290" height="38" rx="5"/>
			<text class="t-xs t-ok t-sb" x="443" y="165" text-anchor="middle">完整对话历史 · 前缀缓存命中 ✓</text>
			<path class="ln-br" d="M594 161H646" marker-end="url(#ce-ah-c-br)"/>
			<rect class="r-model" x="652" y="132" width="240" height="58" rx="8"/>
			<text class="t-xs t-b t-ink" x="772" y="153" text-anchor="middle">解码层状态机屏蔽（Logit Mask）</text>
			<text class="t-xs t-mono t-m" x="772" y="173" text-anchor="middle">放行 browser_* · 屏蔽 shell_*</text>
			<text class="t-xs t-m" x="24" y="202">注：云 API 不开放解码掩码时，可用 tool_choice 做禁止 / 自动 / 强制指定粗粒度切换</text>
			<line class="ln-soft dash" x1="24" y1="224" x2="896" y2="224"/>
			<text class="t-kicker t-br" x="24" y="250">方案二 · 数百个工具：头部极简 + tool_search 延迟加载并追加到末尾</text>
			<rect class="r-ok" x="24" y="268" width="110" height="38" rx="5"/>
			<text class="t-xs t-ok" x="79" y="291" text-anchor="middle">System 命中 ✓</text>
			<rect class="r-ok" x="140" y="268" width="152" height="38" rx="5"/>
			<text class="t-xs t-ok" x="216" y="291" text-anchor="middle">核心工具 + tool_search ✓</text>
			<rect class="r-ok" x="298" y="268" width="260" height="38" rx="5"/>
			<text class="t-xs t-ok t-sb" x="428" y="291" text-anchor="middle">此前历史 · 前缀缓存命中 ✓</text>
			<path class="ln-br" d="M564 287H604" marker-end="url(#ce-ah-c-br)"/>
			<rect class="card" x="610" y="268" width="128" height="38" rx="5"/>
			<text class="t-xs t-mono t-sb" x="674" y="291" text-anchor="middle">search("jira")</text>
			<path class="ln-br" d="M744 287H768" marker-end="url(#ce-ah-c-br)"/>
			<rect class="r-exec" x="774" y="262" width="118" height="50" rx="6"/>
			<text class="t-xs t-b t-ink" x="833" y="283" text-anchor="middle">末尾追加 3 个</text>
			<text class="t-xs t-mono t-exec" x="833" y="300" text-anchor="middle">jira_* 定义</text>
			<text class="t-xs t-m" x="24" y="334">新工具不回插第 1 轮头部，而是随工具结果追加到尾部（defer_loading），下轮即可调用且不伤旧缓存</text>
		</svg>
	</div>
	<figcaption>示意：控制工具可用集合绝不回头修改头部声明——中等数量靠解码层按前缀屏蔽，超大规模靠 tool_search 查出后追加到对话尾部。</figcaption>
</figure>

两套方案分别对应「自托管 / 支持受限解码 + 统一前缀命名（`browser_` / `shell_`）」[3] 与「超大规模工具库 + `defer_loading` 延迟加载」[7]。

> [!NOTE] 前沿延伸：可编辑与可组合的 KV Cache
> 近期研究尝试通过调整旋转位置编码（RoPE），让不同技能或更正片段的 KV Cache 提前算好并像积木一样拼入上下文以绕开全局重算；在通用推理引擎全面普及前，「静前动后、只增不改」仍是工程底线。

---

## 长任务排障

面对持续膨胀的多轮上下文，所有治理动作归为四种正交操作 [8]，实战严格遵守**先无损、后有损**的顺序（切忌一上来就对整段历史做有损摘要，那会提前丢掉「当时不起眼、十步后致命」的细节 [1]）：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 356" role="img" aria-labelledby="ce-t-ops ce-d-ops">
			<title id="ce-t-ops">长任务上下文的四种操作机理对比</title>
			<desc id="ce-d-ops">2×2 对照矩阵展示四种上下文治理操作的具象视觉变化：01 选择通过滤网仅挑出高相关片段进入窗口；02 隔离把高噪音探索拆入独立子窗口并只回传短结论；03 压缩将长历史条折叠成短摘要保留近期原文；04 外置将超大日志落盘为折角文件，窗口内仅留路径指针。</desc>
			<defs>
				<marker id="ce-ah-op-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ce-ah-op-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ce-ah-op-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="434" height="154" rx="10"/>
			<text class="t-kicker t-obs" x="34" y="38">01</text>
			<text class="t-s t-b" x="56" y="39">选择（Select）</text>
			<text class="t-xs t-m" x="434" y="38" text-anchor="end">源头少拉噪音</text>
			<rect class="tok-muted" x="34" y="56" width="56" height="16" rx="3"/>
			<rect class="r-ctx-hi" x="34" y="76" width="56" height="16" rx="3"/>
			<rect class="tok-muted" x="34" y="96" width="56" height="16" rx="3"/>
			<rect class="r-ctx-hi" x="34" y="116" width="56" height="16" rx="3"/>
			<path class="ln" d="M96 94H142" marker-end="url(#ce-ah-op-m)"/>
			<path class="r-obs" d="M148 64L198 78V110L148 124Z"/>
			<text class="t-xs t-sb t-ink" x="172" y="98" text-anchor="middle">滤网</text>
			<path class="ln-ok" d="M198 94H250" marker-end="url(#ce-ah-op-ok)"/>
			<rect class="r-ok" x="256" y="64" width="174" height="60" rx="7"/>
			<text class="t-xs t-ok" x="268" y="82">主窗口（仅收精选）</text>
			<rect class="r-ctx-hi" x="268" y="92" width="68" height="20" rx="4"/>
			<rect class="r-ctx-hi" x="344" y="92" width="72" height="20" rx="4"/>
			<text class="t-xs t-m" x="34" y="156">按权限与相关性只挑本步真正需要的规则与证据</text>
			<rect class="zone" x="470" y="16" width="434" height="154" rx="10"/>
			<text class="t-kicker t-model" x="488" y="38">02</text>
			<text class="t-s t-b" x="510" y="39">隔离（Isolate）</text>
			<text class="t-xs t-m" x="888" y="38" text-anchor="end">探索噪音出主窗</text>
			<rect class="r-model" x="488" y="62" width="146" height="64" rx="7"/>
			<text class="t-xs t-model t-sb" x="500" y="80">主窗口（保持清爽）</text>
			<rect class="r-ok" x="500" y="90" width="56" height="22" rx="4"/>
			<text class="t-xs t-ok" x="528" y="105" text-anchor="middle">结论 A</text>
			<rect class="r-ok" x="564" y="90" width="56" height="22" rx="4"/>
			<text class="t-xs t-ok" x="592" y="105" text-anchor="middle">结论 B</text>
			<path class="ln dash" d="M700 74H640" marker-end="url(#ce-ah-op-m)"/>
			<path class="ln dash" d="M700 112H640" marker-end="url(#ce-ah-op-m)"/>
			<rect class="r-ctx dash" x="704" y="54" width="182" height="34" rx="6"/>
			<text class="t-xs t-m" x="716" y="75">子窗口 A：消化海量原文与试错</text>
			<rect class="r-ctx dash" x="704" y="96" width="182" height="34" rx="6"/>
			<text class="t-xs t-m" x="716" y="117">子窗口 B：消化独立检索分支</text>
			<text class="t-xs t-m" x="488" y="156">子 Agent 独自消化冗长过程，只把提炼结论回传主干</text>
			<rect class="zone" x="16" y="186" width="434" height="154" rx="10"/>
			<text class="t-kicker t-ctx" x="34" y="208">03</text>
			<text class="t-s t-b" x="56" y="209">压缩（Compress）</text>
			<text class="t-xs t-m" x="434" y="208" text-anchor="end">先清旧正文再摘要</text>
			<rect class="tok-muted" x="34" y="232" width="110" height="24" rx="4"/>
			<text class="t-xs t-m" x="89" y="248" text-anchor="middle">旧工具大段正文</text>
			<rect class="tok-muted" x="148" y="232" width="96" height="24" rx="4"/>
			<text class="t-xs t-m" x="196" y="248" text-anchor="middle">早期多轮对话</text>
			<rect class="r-ok" x="248" y="232" width="84" height="24" rx="4"/>
			<text class="t-xs t-ok" x="290" y="248" text-anchor="middle">近期原文</text>
			<path class="ln-exec" d="M180 262V278" marker-end="url(#ce-ah-op-exec)"/>
			<rect class="r-ctx" x="34" y="284" width="116" height="24" rx="4"/>
			<text class="t-xs t-sb t-ink" x="92" y="300" text-anchor="middle">占位符 + 阶段摘要</text>
			<rect class="r-ok" x="156" y="284" width="84" height="24" rx="4"/>
			<text class="t-xs t-ok" x="198" y="300" text-anchor="middle">近期原文</text>
			<rect class="tok dash" x="246" y="284" width="184" height="24" rx="4"/>
			<text class="t-xs t-m" x="338" y="300" text-anchor="middle">释放出的窗口余量</text>
			<text class="t-xs t-m" x="34" y="328">先无损清理可重取工具结果，逼近上限再做有损摘要</text>
			<rect class="zone" x="470" y="186" width="434" height="154" rx="10"/>
			<text class="t-kicker t-exec" x="488" y="208">04</text>
			<text class="t-s t-b" x="510" y="209">外置（Write）</text>
			<text class="t-xs t-m" x="888" y="208" text-anchor="end">大产物落盘留指针</text>
			<rect class="r-ctx" x="488" y="238" width="212" height="58" rx="7"/>
			<text class="t-xs t-m" x="500" y="256">主窗口仅留短指针</text>
			<rect class="r-ctx-hi" x="500" y="264" width="188" height="22" rx="4"/>
			<text class="t-xs t-mono t-ctx" x="594" y="279" text-anchor="middle">ptr → ./logs/test.log</text>
			<path class="ln-exec" d="M700 267H766" marker-end="url(#ce-ah-op-exec)"/>
			<path class="r-exec" d="M774 234H802L812 244V292H774Z"/>
			<path class="r-exec-line" d="M802 234V244H812"/>
			<line class="r-exec-line" x1="782" y1="256" x2="804" y2="256"/>
			<line class="r-exec-line" x1="782" y1="266" x2="804" y2="266"/>
			<line class="r-exec-line" x1="782" y1="276" x2="798" y2="276"/>
			<text class="t-xs t-sb" x="826" y="258">磁盘落盘</text>
			<text class="t-xs t-m" x="826" y="276">50KB 全量</text>
			<text class="t-xs t-m" x="826" y="292">按需切片读</text>
			<text class="t-xs t-m" x="488" y="328">把大日志与中间清单写到窗口外，需要核对时按路径读回</text>
		</svg>
	</div>
	<figcaption>示意：选择、隔离、压缩与外置四类操作对上下文窗口的具象作用方式，实战中遵循先无损、后有损的次序组合。</figcaption>
</figure>

### 常见失效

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
