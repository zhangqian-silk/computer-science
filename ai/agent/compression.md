---
pageClass: cs-article
---

# 上下文压缩

通过精选输入、外置大对象和子 Agent 隔离可以把大部分噪音挡在窗口之外；但只要单条任务跑上几十轮，持续累积的对话、源码读取与测试日志仍会逼近窗口上限。**上下文压缩**解决的正是窗口变满之后的减法工程：在不破坏审计真相、尽量少击穿前缀缓存的前提下，把旧历史压下来并让任务顺畅续跑。

除了缓解长上下文带来的成本上升与注意力衰减（Context Rot），生产环境里做压缩还服务于两个常被忽略的目的：[1][2]

1. **把冗长过程沉淀为高密度阶段结论**：当一轮排查经过几十步试错才定位出根因，把散落明细收束成「问题、验证结果与下一步」能显著减轻后续推理的反复扫描负担 [1]。
2. **避免模型因剩余空间不足而草率收尾（Context Anxiety）**：部分模型感知到上下文逼近上限时会提前匆忙收尾或偷工减料，需要通过结构化压缩或分阶段交接提前腾出余量；不过这一倾向往往随新一代模型演进而减弱，模型升级后应复审早期的强制重置逻辑，避免沦为多余束缚 [2]。

---

## 架构与分层

动手压缩之前，先立住两张全局地图：底层数据怎样存放才不毁真相，以及整条压缩流水线按什么次序逐级推进。

### 三层存储解耦

直接在原始消息数组上删改正文，很快就会陷入「删了无法审计回滚、不删超出下轮窗口」的两难。正确结构是把**持久事件日志、带标记的上下文视图、单轮请求体**彻底拆成三层：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 320" role="img" aria-labelledby="cmp-t-layers cmp-d-layers">
			<title id="cmp-t-layers">事件日志、上下文视图与单轮请求体的三层解耦</title>
			<desc id="cmp-d-layers">左侧纵向标注三层职责，右侧水平对齐展示同一批事件如何逐层转换：顶层持久事件日志只追加不改写，完整留存大工具输出与写回执；中层带标记上下文视图为各条附加 pinned、cleared 加路径指针等标签而不动原文；底层单轮请求体按视图把旧大结果折叠成极短占位符后送入右侧推理执行，新事件再沿右侧虚线追加回顶层日志。</desc>
			<defs>
				<marker id="cmp-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="cmp-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="cmp-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="24" y="54">01 · EVENT LOG</text>
			<text class="t-xs t-m" x="24" y="72">只追加完整真相</text>
			<path class="r-ctx" d="M126 48V70C126 73 133 75.5 142 75.5C151 75.5 158 73 158 70V48Z"/>
			<ellipse class="r-ctx-hi" cx="142" cy="48" rx="16" ry="4.8"/>
			<text class="t-kicker t-exec" x="24" y="148">02 · CONTEXT VIEW</text>
			<text class="t-xs t-m" x="24" y="166">只改标签不碰原文</text>
			<text class="t-kicker t-ok" x="24" y="246">03 · REQUEST BODY</text>
			<text class="t-xs t-m" x="24" y="264">临时请求体发完即弃</text>
			<path class="ln" d="M226 82V128" marker-end="url(#cmp-ah-m)"/>
			<path class="ln-exec" d="M394 82V128" marker-end="url(#cmp-ah-exec)"/>
			<path class="ln" d="M566 82V128" marker-end="url(#cmp-ah-m)"/>
			<path class="ln" d="M684 82V128" marker-end="url(#cmp-ah-m)"/>
			<path class="ln" d="M226 172V226" marker-end="url(#cmp-ah-m)"/>
			<path class="ln-exec" d="M394 172C394 200 338 200 338 226" marker-end="url(#cmp-ah-exec)"/>
			<path class="ln" d="M566 172C566 200 456 200 456 226" marker-end="url(#cmp-ah-m)"/>
			<path class="ln" d="M684 172C684 200 572 200 572 226" marker-end="url(#cmp-ah-m)"/>
			<path class="ln-model" d="M740 251H776" marker-end="url(#cmp-ah-mod)"/>
			<path class="ln dash" d="M840 212V60H742" marker-end="url(#cmp-ah-m)"/>
			<rect class="r-ctx" x="174" y="42" width="104" height="38" rx="5"/>
			<text class="t-xs t-sb t-ink" x="226" y="65" text-anchor="middle">e₁ 规则 / 约束</text>
			<rect class="tok-muted" x="284" y="42" width="220" height="38" rx="5"/>
			<text class="t-xs t-m" x="394" y="65" text-anchor="middle">e₂ 读大文件（50k Token）</text>
			<rect class="r-ctx" x="510" y="42" width="112" height="38" rx="5"/>
			<text class="t-xs t-sb t-ink" x="566" y="65" text-anchor="middle">e₃ 写回执</text>
			<rect class="r-obs" x="628" y="42" width="108" height="38" rx="5"/>
			<text class="t-xs t-obs t-sb" x="682" y="65" text-anchor="middle">e₄ 最新观测</text>
			<rect class="r-ctx" x="174" y="134" width="104" height="36" rx="18"/>
			<text class="t-xs t-mono t-sb t-ink" x="226" y="156" text-anchor="middle">pinned</text>
			<rect class="r-exec" x="284" y="134" width="220" height="36" rx="18"/>
			<text class="t-xs t-mono t-exec t-b" x="394" y="156" text-anchor="middle">cleared + ptr(./log)</text>
			<rect class="r-ctx" x="510" y="134" width="112" height="36" rx="18"/>
			<text class="t-xs t-mono t-sb t-ink" x="566" y="156" text-anchor="middle">pinned 事实</text>
			<rect class="r-ok" x="628" y="134" width="108" height="36" rx="18"/>
			<text class="t-xs t-mono t-ok t-sb" x="682" y="156" text-anchor="middle">active</text>
			<rect class="r-ctx" x="174" y="232" width="104" height="38" rx="5"/>
			<text class="t-xs t-sb t-ink" x="226" y="255" text-anchor="middle">e₁ 原文保留</text>
			<rect class="r-exec" x="284" y="232" width="108" height="38" rx="5"/>
			<text class="t-xs t-exec t-b" x="338" y="255" text-anchor="middle">[占位符+路径]</text>
			<rect class="r-ctx" x="398" y="232" width="116" height="38" rx="5"/>
			<text class="t-xs t-sb t-ink" x="456" y="255" text-anchor="middle">e₃ 事实保留</text>
			<rect class="r-obs" x="520" y="232" width="104" height="38" rx="5"/>
			<text class="t-xs t-obs t-sb" x="572" y="255" text-anchor="middle">e₄ 最新观测</text>
			<rect class="r-ok dash" x="630" y="232" width="106" height="38" rx="5"/>
			<text class="t-xs t-ok" x="683" y="255" text-anchor="middle">释放余量</text>
			<rect class="r-model" x="780" y="216" width="122" height="68" rx="9"/>
			<text class="t-s t-b t-ink" x="841" y="244" text-anchor="middle">推理与执行</text>
			<text class="t-xs t-m" x="841" y="264" text-anchor="middle">产出新事件 e₅</text>
			<text class="t-xs t-m" x="854" y="130">追加回日志</text>
			<text class="t-xs t-m" x="854" y="148">大产物落盘</text>
		</svg>
	</div>
	<figcaption>示意：事件日志只追加不改写，压缩只调整视图层标签，使单轮请求体里的旧大结果折叠为短占位符并释放窗口余量。</figcaption>
</figure>

### 五级压缩流水线

在视图层动手做减法时，生产级压缩是一条从零模型调用到有损重写的五级流水线，每一层都在替下一层减负 [1][3][4]：

| 层级 | 触发时机 | 具体动作 | 模型调用 | 可逆性 |
| --- | --- | --- | --- | --- |
| L0 源头裁剪 | 工具返回前 | 接口自带分页、字段白名单；大输出先落盘再返短预览 | 零 | 可逆（读盘） |
| L1 即时卸载 | 单条结果超限或模型判定无关 | 立刻转为「结论 + 路径/索引」，不让无用正文每轮白白分散注意力、多算 Token | 零 | 可逆（读盘/重抓） |
| L2 批量清理 | 越过清理线或缓存自然过期空闲时 | 保留最近几轮原文不动，按工具属性成批替换较早的只读结果正文 | 零 | 可逆（重取） |
| L3 读时视图 | 接近摘要线但想保留本地原貌 | 本地不改写历史消息，仅发请求时按阶段临时拼出压缩视图，需要时可还原原文重发 | 极少 | 可回滚 |
| L4 全量摘要 | 越过摘要线、手动触发或超限兜底 | 将整段旧历史重写为结构化摘要，并分通道重新注入关键状态 | 一次采样 | 有损 |

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 286" role="img" aria-labelledby="cmp-t-saw cmp-d-saw">
			<title id="cmp-t-saw">长会话中的多级水位线与锯齿形 Token 曲线</title>
			<desc id="cmp-d-saw">横轴为会话轮次推进，纵轴为活跃上下文 Token 数。上方三条水平参考线依次为硬窗口上限、全量摘要触发线与批量清理触发线。曲线随工具观察上升，触达清理线时先通过 L2 批量清理小幅回落，继续逼近摘要线时触发 L4 全量摘要大幅回落，形成可控锯齿。</desc>
			<rect class="zone" x="16" y="16" width="788" height="254" rx="10"/>
			<text class="t-kicker" x="32" y="38">SAWTOOTH CONTEXT BUDGET · 定性示意（非特定产品实测值）</text>
			<path class="ln-bd" d="M76 64L776 64" stroke-dasharray="4 4" opacity="0.7"/>
			<text class="t-xs t-bd" x="772" y="58" text-anchor="end">硬上限 W_eff</text>
			<path class="ln-exec dash" d="M76 96L776 96"/>
			<text class="t-xs t-exec t-sb" x="86" y="88" text-anchor="start">L4 全量摘要线（W_eff − B_out）</text>
			<path class="ln-ctx" d="M76 140L776 140" stroke-dasharray="2 4"/>
			<text class="t-xs t-ctx" x="86" y="126" text-anchor="start">L2 批量清理线（攒够 ΔT_min 触发）</text>
			<path class="ln-soft" d="M76 232L776 232"/>
			<path class="ln-soft" d="M76 58L76 232"/>
			<text class="t-xs t-m" x="66" y="68" text-anchor="end">100%</text>
			<text class="t-xs t-m" x="66" y="144" text-anchor="end">60%</text>
			<text class="t-xs t-m" x="66" y="236" text-anchor="end">0%</text>
			<path class="ln-model" d="M84 218 L174 184 L268 140 L288 170 L360 130 L422 96 L444 198 L526 162 L592 140 L612 166 L692 96 L714 194 L768 166"/>
			<circle class="r-ctx-hi" cx="268" cy="140" r="10"/>
			<text class="step-num t-ctx" x="268" y="144" text-anchor="middle">L2</text>
			<circle class="r-exec" cx="422" cy="96" r="11"/>
			<text class="step-num t-exec" x="422" y="100" text-anchor="middle">L4</text>
			<circle class="r-ctx-hi" cx="592" cy="140" r="10"/>
			<text class="step-num t-ctx" x="592" y="144" text-anchor="middle">L2</text>
			<circle class="r-exec" cx="692" cy="96" r="11"/>
			<text class="step-num t-exec" x="692" y="100" text-anchor="middle">L4</text>
			<text class="t-xs t-m" x="426" y="256" text-anchor="middle">会话轮次推进 → （最近保护窗内保持原文，较早结果先清正文、最后才全量摘要）</text>
		</svg>
	</div>
	<figcaption>定性示意：L2 先清理可重取的工具正文缓释压力，仅在逼近绝对缓冲线时触发 L4 全量摘要。</figcaption>
</figure>

**最典型的反模式是一上来就只做全量摘要。** 摘要天然擅长保住主线，却极易静默吞掉附录表格里的具体数值、版本号或边界条件，且一旦丢失无法还原。整条流水线由此分成两个先后分明的工程阶段：先靠 **L1–L2 可恢复清理**把水位压平，逼近硬上限时再启用 **L4 结构化摘要与续跑**兜底 [1][3]。

---

## 可恢复清理

在触发有损摘要之前，压缩的核心动作是把历史里的冗余正文清出窗口。落地这一阶段必须依次回答三个问题：**哪些能清、怎么改不破协议、什么时候清不亏缓存。**

### 清理对象与判定准则

判断一条旧工具结果能不能清出窗口，遵守一条硬原则：只有当 Agent 之后还能廉价重建这份信息，且移除它不会掩盖已经发生的外部副作用时，才允许把正文换成带结论与路径的占位符 [1][3]。

按**重建成本**与**是否产生外部副作用**两个本质判据，所有工具结果（含 Shell 的四种形态）自然落进三个处置区域：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 332" role="img" aria-labelledby="cmp-t-quad cmp-d-quad">
			<title id="cmp-t-quad">按外部副作用与重建成本划分的可恢复压缩决策区</title>
			<desc id="cmp-d-quad">二维坐标决策图以纵轴区分纯只读与产生外部副作用、横轴区分重建成本低到高：上半整条区域为不可逆写入红区，无论重建成本高低均固定为事实凭证绝不清理；下半纯只读区以竖虚线一分为二，左下低成本区优先清理正文仅留路径索引，右下高成本区保留浓缩正文。</desc>
			<defs>
				<marker id="cmp-ah-q-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<line class="ln" x1="84" y1="286" x2="84" y2="32" marker-end="url(#cmp-ah-q-m)"/>
			<line class="ln" x1="84" y1="286" x2="888" y2="286" marker-end="url(#cmp-ah-q-m)"/>
			<text class="t-xs t-b t-bd" x="74" y="102" text-anchor="end">有副作用</text>
			<text class="t-xs t-m" x="74" y="118" text-anchor="end">改变外部</text>
			<text class="t-xs t-b t-ok" x="74" y="220" text-anchor="end">纯只读</text>
			<text class="t-xs t-m" x="74" y="236" text-anchor="end">无副作用</text>
			<text class="t-xs t-m" x="96" y="310">重建成本低（可廉价重读）</text>
			<text class="t-xs t-m" x="876" y="310" text-anchor="end">重建成本高（重跑昂贵）→</text>
			<line class="ln-bd dash" x1="84" y1="160" x2="884" y2="160" opacity="0.65"/>
			<line class="ln-soft dash" x1="492" y1="164" x2="492" y2="282"/>
			<rect class="r-bd-soft" x="96" y="44" width="780" height="104" rx="10"/>
			<text class="t-s t-b t-bd" x="116" y="68">固定为事实凭证 · 绝不清理</text>
			<text class="t-xs t-m" x="858" y="68" text-anchor="end">清掉会失去「世界已变更」凭证并诱发重复写</text>
			<rect class="card" x="116" y="84" width="168" height="44" rx="6"/>
			<text class="t-xs t-sb t-ink" x="200" y="103" text-anchor="middle">改文件 / git commit</text>
			<text class="t-xs t-m" x="200" y="119" text-anchor="middle">留路径与提交哈希</text>
			<rect class="card" x="298" y="84" width="176" height="44" rx="6"/>
			<text class="t-xs t-sb t-ink" x="386" y="103" text-anchor="middle">部署 / 外发 / 删数据</text>
			<text class="t-xs t-m" x="386" y="119" text-anchor="middle">留事务号与结果状态</text>
			<rect class="card" x="488" y="84" width="168" height="44" rx="6"/>
			<text class="t-xs t-sb t-ink" x="572" y="103" text-anchor="middle">记忆工具写入回执</text>
			<text class="t-xs t-m" x="572" y="119" text-anchor="middle">留笔记路径与状态</text>
			<rect class="card" x="670" y="84" width="188" height="44" rx="6"/>
			<text class="t-xs t-sb t-ink" x="764" y="103" text-anchor="middle">Shell 写命令（mv / rm）</text>
			<text class="t-xs t-m" x="764" y="119" text-anchor="middle">转为事实凭证留存</text>
			<rect class="r-ok" x="96" y="172" width="384" height="102" rx="10"/>
			<text class="t-s t-b t-ok" x="114" y="196">优先清理正文 · 留路径索引</text>
			<rect class="card" x="114" y="208" width="168" height="24" rx="4"/>
			<text class="t-xs t-ink" x="198" y="224" text-anchor="middle">读文件 / 目录列举</text>
			<rect class="card" x="294" y="208" width="170" height="24" rx="4"/>
			<text class="t-xs t-ink" x="379" y="224" text-anchor="middle">代码搜索 / 网页列表</text>
			<rect class="card" x="114" y="238" width="168" height="24" rx="4"/>
			<text class="t-xs t-ink" x="198" y="254" text-anchor="middle">Shell 只读（ls / status）</text>
			<rect class="card" x="294" y="238" width="170" height="24" rx="4"/>
			<text class="t-xs t-ink" x="379" y="254" text-anchor="middle">大日志落盘（npm test）</text>
			<rect class="r-ctx" x="504" y="172" width="372" height="102" rx="10"/>
			<text class="t-s t-b t-ctx" x="522" y="196">保留浓缩正文 · 不轻易裁剪</text>
			<rect class="card" x="522" y="210" width="164" height="50" rx="6"/>
			<text class="t-xs t-sb t-ink" x="604" y="231" text-anchor="middle">子 Agent 探索回传</text>
			<text class="t-xs t-m" x="604" y="248" text-anchor="middle">数万 Token 浓缩成果</text>
			<rect class="card" x="698" y="210" width="162" height="50" rx="6"/>
			<text class="t-xs t-sb t-ink" x="779" y="231" text-anchor="middle">长任务与进程状态</text>
			<text class="t-xs t-m" x="779" y="248" text-anchor="middle">留 PID/汇总 · 日志落盘</text>
		</svg>
	</div>
	<figcaption>示意：只要改变外部状态，无论重建成本高低一律留作事实凭证；纯只读结果再按重建成本高低决定清正文留索引还是保留浓缩成果。</figcaption>
</figure>

| 结果性质 | 典型工具 | 默认处置 | 必须保留的回查索引 |
| --- | --- | --- | --- |
| **低成本可重取的只读结果** | 读文件、目录列举、代码搜索、网页检索列表与未采纳正文 | **优先清理正文**（已采纳网页先提炼结论+引文再清正文） | 文件路径、查询词与行号范围，或原始 URL |
| **重跑昂贵的浓缩成果** | 子 Agent 探索回传、后台长任务汇总状态 | **不裁剪正文**（已是大量探索后的浓缩产物） | 摘要与任务 ID，压缩后经附件重注入 |
| **改变外部状态的写入回执** | 改文件、提交、部署、外发消息、删除、记忆工具写入回执 | **固定为事实绝不清理**（清掉会失去「世界已变更」凭证并诱发重复写） | 事务号、提交哈希、笔记路径与写入状态 |

其中 **Shell 工具最难一刀切**，因为它同时横跨四种形态：只读探查（`ls`、`git status`）最优先清理；大输出（`npm test`、长日志）从源头用 `grep`/`head` 收窄或落盘；写操作（`mv`、`rm`、`git commit`）必须转为事实凭证留存；长驻进程（`dev server`）只留进程 ID（PID）与最新状态，历史日志写盘。

### 协议约束与思考块联动

确定清理对象后，真正在消息数组里改写旧工具结果时，必须守住两条协议级硬红线：既不能破坏 `tool_use` 与 `tool_result` 的调用编号配对，也要处理修改前文引发的思考块签名连坐失效 [3][5]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 354" role="img" aria-labelledby="cmp-t-think cmp-d-think">
			<title id="cmp-t-think">工具结果配对留壳与思考块前缀签名链断裂对比</title>
			<desc id="cmp-d-think">上下双轨分别展示两类协议级硬约束：上轨对比工具清理的正确做法（保留 tool_use 壳并将 tool_result 替换为占位符维持 id 配对）与反例（整条删除 tool_result 导致调用号悬空拒收）；下轨展示前缀绑定签名协议下，第 1 轮旧文件被原地改短后导致第 2 轮带加密签名的思考块验签链断裂并报错，下方并列给出客户端联动清除旧思考块与服务端上下文编辑两条解法。</desc>
			<defs>
				<marker id="cmp-ah-t-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="cmp-ah-t-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="cmp-ah-t-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ok" x="24" y="28">01 · TOOL PAIRING · 清理工具正文必须保留配对壳（严禁整条删除）</text>
			<rect class="r-ctx" x="24" y="44" width="128" height="46" rx="6"/>
			<text class="t-xs t-mono t-b t-ink" x="88" y="64" text-anchor="middle">tool_use</text>
			<text class="t-xs t-mono t-m" x="88" y="81" text-anchor="middle">id: call_123</text>
			<path class="ln-ok" d="M154 67H210" marker-end="url(#cmp-ah-t-ok)"/>
			<text class="t-xs t-ok t-sb" x="182" y="58" text-anchor="middle">配对 ✓</text>
			<rect class="r-ok" x="214" y="44" width="328" height="46" rx="6"/>
			<text class="t-xs t-mono t-b t-ok" x="378" y="63" text-anchor="middle">tool_result（call_123）</text>
			<text class="t-xs t-m" x="378" y="81" text-anchor="middle">[已清理：pytest 通过 · 日志 ./logs/123.log]</text>
			<text class="t-xs t-ok" x="24" y="112">协议编号完整 ✓ · 省掉大正文且可按路径回查</text>
			<line class="ln-soft dash" x1="564" y1="40" x2="564" y2="118"/>
			<rect class="r-ctx" x="584" y="44" width="112" height="46" rx="6"/>
			<text class="t-xs t-mono t-b t-ink" x="640" y="64" text-anchor="middle">tool_use</text>
			<text class="t-xs t-mono t-m" x="640" y="81" text-anchor="middle">call_123</text>
			<path class="ln-bd dash" d="M698 67H748" marker-end="url(#cmp-ah-t-bd)"/>
			<text class="t-xs t-bd t-b" x="723" y="58" text-anchor="middle">悬空 ✕</text>
			<rect class="r-bd-soft dash" x="752" y="44" width="144" height="46" rx="6"/>
			<text class="t-xs t-b t-bd" x="824" y="64" text-anchor="middle">整条删掉 result</text>
			<text class="t-xs t-m" x="824" y="81" text-anchor="middle">接口直接 400 拒收</text>
			<text class="t-xs t-bd" x="584" y="112">破坏调用编号配对 ✕</text>
			<line class="ln-soft dash" x1="24" y1="138" x2="896" y2="138"/>
			<text class="t-kicker t-model" x="24" y="166">02 · PRESERVED THINKING · 前缀绑定签名协议下，改前文会破坏后续思考块验签</text>
			<rect class="tok" x="24" y="184" width="116" height="48" rx="6"/>
			<text class="t-xs t-sb t-ink" x="82" y="205" text-anchor="middle">System + Tools</text>
			<text class="t-xs t-m" x="82" y="222" text-anchor="middle">未改动</text>
			<path class="ln" d="M142 208H164" marker-end="url(#cmp-ah-t-m)"/>
			<rect class="r-exec" x="168" y="184" width="178" height="48" rx="6"/>
			<text class="t-xs t-b t-exec" x="257" y="205" text-anchor="middle">T1 读大文件（已改短）</text>
			<text class="t-xs t-m" x="257" y="222" text-anchor="middle">第 10 轮原地换占位符</text>
			<path class="ln-bd" d="M348 208H422" marker-end="url(#cmp-ah-t-bd)"/>
			<text class="t-xs t-bd t-sb" x="385" y="198" text-anchor="middle">前文已变</text>
			<rect class="r-bd" x="426" y="184" width="232" height="48" rx="6"/>
			<text class="t-xs t-b t-bd" x="542" y="205" text-anchor="middle">T2 带签名 Thinking（原样留着）</text>
			<text class="t-xs t-mono t-m" x="542" y="222" text-anchor="middle">sig = hash(上文) ✕ 链断裂</text>
			<path class="ln-bd" d="M660 208H712" marker-end="url(#cmp-ah-t-bd)"/>
			<rect class="r-bd-soft" x="716" y="184" width="180" height="48" rx="6"/>
			<text class="t-xs t-b t-bd" x="806" y="205" text-anchor="middle">服务端验签失败</text>
			<text class="t-xs t-m" x="806" y="222" text-anchor="middle">400 报错或强丢思考块</text>
			<rect class="r-ok" x="24" y="264" width="420" height="68" rx="8"/>
			<text class="t-xs t-b t-ok" x="42" y="288">解法 A · 客户端联动清除</text>
			<text class="t-xs t-m" x="42" y="308">改写 T1 时，把排在修改点之后的旧思考块一并删除</text>
			<text class="t-xs t-m" x="42" y="324">仅保留最新一轮思考，避免携带已失效的旧签名</text>
			<rect class="r-ctx" x="466" y="264" width="430" height="68" rx="8"/>
			<text class="t-xs t-b t-ctx" x="484" y="288">解法 B · 服务端上下文编辑（Context Editing）</text>
			<text class="t-xs t-m" x="484" y="308">客户端照发完整原历史，由服务端统一执行清理规则</text>
			<text class="t-xs t-m" x="484" y="324">协议内部协同处理 clear_tool_uses 与 clear_thinking</text>
		</svg>
	</div>
	<figcaption>示意：工具结果必须保留 tool_use/tool_result 编号配对；前缀绑定签名协议下修改旧消息会破坏后续思考块哈希链，须联动清除或交由服务端统一编辑。</figcaption>
</figure>

- **工具结果留壳换占位符**：绝不能把 `tool_result` 从消息数组里整条删除，而应保留 `tool_use`，将 `tool_result` 正文替换为带结论和恢复入口的结构化占位符 [3]：

```json
{
  "type": "tool_result",
  "tool_use_id": "call_123",
  "content": "[已清理正文：pytest 全部通过（退出码 0）；完整日志见 ./logs/pytest-123.log]"
}
```

- **思考块（Thinking）直接整段清理并联动清除**：思考块不属于可恢复对象，也不参与调用编号配对，普通场景下可直接整段删掉（只留在思考里、没写进正式回复或持久文件的结论下一轮会消失）。在前缀绑定签名协议（如 Claude 的 Preserved Thinking）下 [5]，原地改短早期工具结果会让后续带签名的思考块验签失败，因此客户端清理时必须**连同修改点之后的旧思考块一并移除**，或交由服务端上下文编辑统一清理 [3][5]。

### 缓存账本与清理时机

前缀缓存要求从开头起严格逐字一致，这在执行清理时带来一个反直觉的现实：**「轻量中途清理」在缓存账本上一点都不轻。** 删改历史靠前位置的一条 50k Token 旧日志，会让排在它**之后**的 300k Token 全部缓存失效重算，失效量反而是清理量的数倍：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 356" role="img" aria-labelledby="cmp-t-cache cmp-d-cache">
			<title id="cmp-t-cache">中途轻清的缓存反亏账本与两种低损清理时机</title>
			<desc id="cmp-d-cache">三条左对齐的上下文 Token 磁带对比三种清理时机：顶轨展示靠前删掉 50k 旧日志导致后续 300k 已缓存历史全部失效重算，省小亏大；中轨展示攒够最小清理量后一次批量清理 180k，用一次重算换取多轮减负；底轨展示在会话静置超过缓存有效期 TTL 后顺手清理最老可重取结果，边际缓存损失几乎为零。</desc>
			<text class="t-kicker t-bd" x="24" y="28">反例 · 靠前位置频繁小步轻清（清 50k 却击穿后面 300k，反亏）</text>
			<rect class="r-ok" x="24" y="42" width="120" height="38" rx="5"/>
			<text class="t-xs t-ok" x="84" y="65" text-anchor="middle">前缀命中 ✓</text>
			<rect class="r-bd" x="150" y="42" width="104" height="38" rx="5"/>
			<text class="t-xs t-b t-bd" x="202" y="65" text-anchor="middle">清 50k ✕</text>
			<rect class="r-bd-soft dash" x="260" y="42" width="448" height="38" rx="5"/>
			<text class="t-xs t-bd t-sb" x="484" y="65" text-anchor="middle">后续 300k 已缓存历史 · 全线失效按全价重算 Prefill</text>
			<text class="t-xs t-b t-bd" x="726" y="57">省 50k · 亏 300k</text>
			<text class="t-xs t-m" x="726" y="74">失效量 = 清理量 × 6</text>
			<line class="ln-soft dash" x1="24" y1="102" x2="896" y2="102"/>
			<text class="t-kicker t-ctx" x="24" y="130">策略 A · 攒够最小清理量 ΔT_min 再批量清理（让释放收益盖过重算差价）</text>
			<rect class="r-ok" x="24" y="144" width="120" height="38" rx="5"/>
			<text class="t-xs t-ok" x="84" y="167" text-anchor="middle">前缀命中 ✓</text>
			<rect class="r-exec" x="150" y="144" width="244" height="38" rx="5"/>
			<text class="t-xs t-b t-exec" x="272" y="167" text-anchor="middle">一次批量清掉多条旧正文（释放 180k）</text>
			<rect class="r-ctx" x="400" y="144" width="174" height="38" rx="5"/>
			<text class="t-xs t-ink" x="487" y="167" text-anchor="middle">仅重算近期轨迹</text>
			<rect class="r-ok dash" x="580" y="144" width="128" height="38" rx="5"/>
			<text class="t-xs t-ok t-sb" x="644" y="167" text-anchor="middle">腾出大块余量 ✓</text>
			<text class="t-xs t-b t-ctx" x="726" y="159">一次重算换多轮减负</text>
			<text class="t-xs t-m" x="726" y="176">提高阈值 · 降低频次</text>
			<line class="ln-soft dash" x1="24" y1="204" x2="896" y2="204"/>
			<text class="t-kicker t-ok" x="24" y="232">策略 B · 挑缓存自然过期的空闲窗口顺手清理（边际缓存代价 ≈ 0）</text>
			<rect class="tok-muted dash" x="24" y="246" width="120" height="38" rx="5"/>
			<text class="t-xs t-m" x="84" y="269" text-anchor="middle">静置超 TTL</text>
			<rect class="r-ok" x="150" y="246" width="192" height="38" rx="5"/>
			<text class="t-xs t-b t-ok" x="246" y="269" text-anchor="middle">顺手清理最老可重取结果 ✓</text>
			<rect class="tok-muted dash" x="348" y="246" width="226" height="38" rx="5"/>
			<text class="t-xs t-m" x="461" y="269" text-anchor="middle">旧缓存本已过期 · 顺便重建</text>
			<rect class="r-ok" x="580" y="246" width="128" height="38" rx="5"/>
			<text class="t-xs t-ok t-b" x="644" y="269" text-anchor="middle">额外击穿 ≈ 0 ✓</text>
			<text class="t-xs t-b t-ok" x="726" y="261">边际缓存损失最低</text>
			<text class="t-xs t-m" x="726" y="278">最划算的清理时机</text>
			<rect class="r-ctx" x="116" y="308" width="688" height="30" rx="15"/>
			<text class="t-xs t-sb t-ink" x="460" y="327" text-anchor="middle">服务端上下文编辑（Context Editing）同样遵循前缀失效规律，仍须把触发线与 ΔT_min 设高</text>
		</svg>
	</div>
	<figcaption>示意：靠前位置小步轻清常导致后段大面积缓存失效反亏；压缩时机应选择攒够批量门槛或缓存自然过期的空闲窗口。</figcaption>
</figure>

决定「何时动手清理」时，通常遵循两条时机策略：[3][6]

- **攒够最小清理量 $\Delta T_{\min}$ 再动手**：若一次清理释放的体积抵不上后续多轮重算前缀的差价，宁可暂不清，攒够一批再统一处理。
- **挑缓存本就过期的空闲窗口清理**：若距上次请求已超过服务端缓存有效期（会话静置较久），此时改动历史前缀的边际缓存代价几乎为零，顺手清理最老的可重取结果最划算。

采用**服务端上下文编辑（Context Editing）**时，客户端照常发送完整历史，仅附带声明式规则交由服务端在推理前统一清理 `clear_tool_uses` 与 `clear_thinking`，天然避开本地改写的配对破坏和思考块验签报错 [3]。常用规则围绕两组开关展开：

- **控节奏（触发阈值 + 最小清理量）**：例如设定输入超过 100k Token 启动，且至少腾出 $\Delta T_{\min}$ 空间才真正动手；
- **保关键（近期保留 + 豁免名单）**：保留最近几次工具调用不动，并将记忆或写入类工具加入白名单免于清理（配合记忆工具时，还可在临近清理前提醒模型先把重要事实落盘）。

需要注意，**服务端清理并不能绕开缓存失效**：清理点之后的对话缓存依然会重算（开头的系统提示与工具定义不受影响），因此仍须把触发阈值和最小清理量设高，避免频繁清理导致前缀反复重算 [3][6]。

---

## 摘要与续跑

当多轮清理之后窗口仍持续逼近上限，流水线进入 L4 全量摘要阶段：用一次有损重写压缩旧轨迹，再把关键运行态完整装配回清爽的新窗口。

### 触发阈值与护栏

全量摘要的触发阈值通常设为固定**绝对缓冲**，而不是窗口百分比：

$$T_{\text{trigger}} = W_{\text{eff}} - B_{\text{out}}$$

其中 $W_{\text{eff}}$ 是有效窗口上限，$B_{\text{out}}$ 是为下一轮推理、工具调用或生成摘要预留的固定输出余量。生成一次完整摘要所需的输出长度不会随着窗口扩到 1M Token 而线性涨十倍；按固定百分比在大窗口上会浪费数十万可用空间，在小窗口上又容易预留不够直接触顶 [3]。

工程上通常把全量摘要配齐三路触发与两道防失控护栏：

- **三路触发**：
  - **自动触发**：达到阈值后默认静默完成，不弹窗追问中断任务。
  - **手动带焦点触发**：由用户发起，可指定本次重点保留某个模块的排查细节。
  - **超限紧急兜底**：单轮突然涌入超大内容、服务端返回 `Prompt Too Long`（HTTP 413）时触发抢救压缩。
- **两道防失控护栏**：
  - **摘要期间禁用工具调用**：防止摘要模型又去调工具引发递归。
  - **连续失败熔断器**：连续压缩失败数次即停止自动重试，避免重试风暴耗尽额度。

### 定向摘要与四路恢复

摘要写法直接决定信息保留率：

| 摘要策略 | 做法 | 效果与短板 |
| --- | --- | --- |
| 逐条独立摘要 | 每条消息或工具结果各自压缩 | 跨条目重复保留相同背景，去重效率低 |
| 合并摘要 | 多段历史合在一起总结 | 去重较好，但不知道下一步目标，易误压关键线索 |
| **定向摘要（推荐）** | 传入当前目标与已有进展，只留支撑证据、已改对象与缺口 | 最高压缩比下保住续跑所需的关键细节 |

全量压缩后能让 Agent 无缝续跑的关键不是一段孤立总结，而是**四路互不干扰的分通道恢复**：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 330" role="img" aria-labelledby="cmp-t-resume cmp-d-resume">
			<title id="cmp-t-resume">全量压缩后的四路分通道续跑装配</title>
			<desc id="cmp-d-resume">左侧为逼近上限的旧会话长轨迹，经中间压缩边界切开后，通过四条并行独立通道装配进右侧清爽的新上下文窗口：通道一将定向摘要先在 analysis 草稿块梳理再剥离草稿、仅把结构化 summary 与原需求和日志路径注入；通道二从磁盘直接重读最新系统规则文件而不经摘要转述；通道三按固定预算重挂近期活跃文件与已激活技能开头硬约束；通道四由运行时注入运行中子 Agent 与后台任务状态附件，防止压缩后失忆重复派发。</desc>
			<defs>
				<marker id="cmp-ah-r-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="cmp-ah-r-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="28">OLD WINDOW · 满载旧轨迹</text>
			<text class="t-kicker t-model" x="224" y="28">FOUR PARALLEL CHANNELS · 四路独立重装</text>
			<text class="t-kicker t-ok" x="896" y="28" text-anchor="end">NEW WINDOW · 清爽续跑</text>
			<line class="ln-soft dash" x1="196" y1="38" x2="196" y2="306"/>
			<rect class="tok-muted" x="24" y="54" width="144" height="240" rx="8"/>
			<rect class="tok" x="38" y="70" width="116" height="24" rx="4"/>
			<text class="t-xs t-m" x="96" y="86" text-anchor="middle">规则 + 旧历史</text>
			<rect class="tok" x="38" y="102" width="116" height="36" rx="4"/>
			<text class="t-xs t-m" x="96" y="124" text-anchor="middle">数十轮工具轨迹</text>
			<rect class="tok" x="38" y="146" width="116" height="36" rx="4"/>
			<text class="t-xs t-m" x="96" y="168" text-anchor="middle">报错与排查明细</text>
			<rect class="r-bd" x="38" y="190" width="116" height="36" rx="4"/>
			<text class="t-xs t-bd t-sb" x="96" y="212" text-anchor="middle">触达 L4 压缩线</text>
			<text class="t-xs t-m" x="96" y="274" text-anchor="middle">全文落盘留档</text>
			<path class="ln-model" d="M168 112C196 112 204 78 228 78" marker-end="url(#cmp-ah-r-mod)"/>
			<rect class="tok-muted dash" x="234" y="52" width="112" height="46" rx="6"/>
			<text class="t-xs t-mono t-m" x="290" y="72" text-anchor="middle">&lt;analysis&gt;</text>
			<text class="t-xs t-m" x="290" y="88" text-anchor="middle">草稿梳理后剥离</text>
			<path class="ln-model" d="M350 75H384" marker-end="url(#cmp-ah-r-mod)"/>
			<rect class="r-model" x="390" y="48" width="246" height="54" rx="7"/>
			<text class="t-xs t-b t-model" x="513" y="70" text-anchor="middle">① 结构化 &lt;summary&gt; 本体</text>
			<text class="t-xs t-m" x="513" y="89" text-anchor="middle">原需求逐字保留 · 改动/报错 · 日志路径</text>
			<path class="r-ctx" d="M234 120H256L264 128V162H234Z"/>
			<path class="ln-soft" d="M256 120V128H264"/>
			<path class="ln" d="M270 141H384" marker-end="url(#cmp-ah-r-m)"/>
			<rect class="r-ctx" x="390" y="116" width="246" height="50" rx="7"/>
			<text class="t-xs t-b t-ink" x="513" y="137" text-anchor="middle">② 系统提示与根规则（磁盘直读）</text>
			<text class="t-xs t-m" x="513" y="155" text-anchor="middle">绝不经摘要转述 · 硬约束跨压缩不走样</text>
			<rect class="r-obs" x="234" y="186" width="32" height="38" rx="4"/>
			<text class="t-xs t-mono t-obs" x="250" y="209" text-anchor="middle">MD</text>
			<path class="ln" d="M270 205H384" marker-end="url(#cmp-ah-r-m)"/>
			<rect class="r-obs" x="390" y="180" width="246" height="50" rx="7"/>
			<text class="t-xs t-b t-ink" x="513" y="201" text-anchor="middle">③ 活跃文件与技能摘要重挂</text>
			<text class="t-xs t-m" x="513" y="219" text-anchor="middle">按固定预算重读 · 技能硬约束须写开头</text>
			<circle class="r-exec" cx="250" cy="268" r="18"/>
			<circle class="r-exec-line dash" cx="250" cy="268" r="11" fill="none"/>
			<path class="ln" d="M272 268H384" marker-end="url(#cmp-ah-r-m)"/>
			<rect class="r-exec" x="390" y="244" width="246" height="50" rx="7"/>
			<text class="t-xs t-b t-ink" x="513" y="265" text-anchor="middle">④ 子 Agent 与后台任务附件</text>
			<text class="t-xs t-m" x="513" y="283" text-anchor="middle">运行时直接注入状态 · 防失忆重复派发</text>
			<path class="ln-model" d="M642 75C672 75 676 114 704 114" marker-end="url(#cmp-ah-r-mod)"/>
			<path class="ln" d="M642 141C670 141 676 142 704 142" marker-end="url(#cmp-ah-r-m)"/>
			<path class="ln" d="M642 205C672 205 676 170 704 170" marker-end="url(#cmp-ah-r-m)"/>
			<path class="ln" d="M642 269C676 269 678 198 704 198" marker-end="url(#cmp-ah-r-m)"/>
			<rect class="r-ok" x="710" y="64" width="186" height="220" rx="10"/>
			<text class="t-xs t-b t-ok" x="803" y="88" text-anchor="middle">续跑新上下文</text>
			<rect class="r-ctx" x="726" y="100" width="154" height="24" rx="4"/>
			<text class="t-xs t-ink" x="803" y="116" text-anchor="middle">磁盘最新系统规则</text>
			<rect class="r-model" x="726" y="130" width="154" height="24" rx="4"/>
			<text class="t-xs t-model" x="803" y="146" text-anchor="middle">定向 &lt;summary&gt; + 续跑</text>
			<rect class="r-obs" x="726" y="160" width="154" height="24" rx="4"/>
			<text class="t-xs t-ink" x="803" y="176" text-anchor="middle">活跃文件 + 技能摘要</text>
			<rect class="r-exec" x="726" y="190" width="154" height="24" rx="4"/>
			<text class="t-xs t-ink" x="803" y="206" text-anchor="middle">运行中子任务状态</text>
			<rect class="tok dash" x="726" y="222" width="154" height="46" rx="4"/>
			<text class="t-xs t-m" x="803" y="249" text-anchor="middle">充裕窗口余量</text>
		</svg>
	</div>
	<figcaption>示意：把规则重读、活跃文件重挂与子任务状态从摘要正文拆离，才能防止多轮压缩后约束走样或重复派活。</figcaption>
</figure>

最后守住两条防退化底线：第一，**重要任务的语义压缩别图便宜换弱模型**，弱模型容易丢边界条件，且换模型无法复用原前缀缓存，综合往往不省反亏 [1][6]；第二，**层叠摘要「体积在涨、分辨率在跌」**，多次压缩后绝不能凭摘要回忆改过什么，最终验收必须从 `git diff` 或真实磁盘重新核验。

---

## 参考文献

- [1] [Anthropic：Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)：工具结果清理、可恢复压缩、结构化笔记与阶段摘要实践。
- [2] [Anthropic：Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)：长程任务中的 Context Anxiety、跨窗口状态交接与随模型演进精简 Harness 的经验。
- [3] [Anthropic：Context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing)：服务端工具结果清理、保留最近条数、最小清理量门槛与思考块清理机制。
- [4] [OpenAI：Conversations and compaction](https://developers.openai.com/api/docs/guides/conversation-state)：长会话状态管理、自动压缩触发与结构化续跑实践。
- [5] [Anthropic：Building with extended thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)：多轮工具循环中的思考块加密签名、前缀校验与保留规则。
- [6] [Anthropic：Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)：前缀严格匹配规则、断点位置与修改历史导致的缓存重算代价。
