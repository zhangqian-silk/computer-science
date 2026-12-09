---
pageClass: cs-article
---

# 上下文压缩

通过精选输入、外置大对象和子 Agent 隔离可以把大部分噪音挡在窗口之外；但只要单条任务跑上几十轮，持续累积的对话、源码读取与测试日志仍会逼近窗口上限。**上下文压缩**解决的正是窗口变满之后的减法工程——在不丢审计真相、尽量不击穿前缀缓存的前提下，把旧历史压下来并让任务顺畅续跑。

除了缓解长上下文带来的成本上升与注意力衰减（Context Rot），生产环境里做压缩还服务于两个常被忽略的目的：[1][2]

1. **把冗长过程沉淀为高密度阶段结论**：当一轮排查经过几十步试错才定位出根因，把散落明细收束成「问题、验证结果与下一步」能显著减轻后续推理的反复扫描负担 [1]。
2. **避免模型因剩余空间不足而草率收尾（Context Anxiety）**：部分模型感知到上下文逼近上限时会提前匆忙收尾或偷工减料，需要通过结构化压缩或分阶段交接提前腾出余量；不过这一倾向往往随新一代模型演进而减弱，模型升级后应复审早期的强制重置逻辑，避免沦为多余束缚 [2]。

---

## 三层解耦与清理策略

直接在原始消息数组上删改正文，很快就会陷入「删了无法审计回滚、不删超出下轮窗口」的两难。正确结构是把**持久事件日志、带标记的上下文视图、单轮请求载荷**彻底拆成三层：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 278" role="img" aria-labelledby="cmp-t-layers cmp-d-layers">
			<title id="cmp-t-layers">事件日志、上下文视图与请求载荷的三层解耦</title>
			<desc id="cmp-d-layers">从左到右依次为只追加的持久事件日志、附加保留与清理标记的上下文视图、按需组装出的单轮请求载荷，以及模型决策与工具执行；执行产生的新事件追加回事件日志，大文件产物通过旁路持久化并用句柄引用。</desc>
			<defs>
				<marker id="cmp-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="cmp-ah-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="788" height="204" rx="10"/>
			<text class="t-kicker" x="32" y="38">THREE-LAYER DECOUPLING · 事实保存与单轮可见性分离</text>
			<path class="ln" d="M196 122L224 122" marker-end="url(#cmp-ah-m)"/>
			<path class="ln-br" d="M398 122L426 122" marker-end="url(#cmp-ah-br)"/>
			<path class="ln" d="M600 122L628 122" marker-end="url(#cmp-ah-m)"/>
			<path class="ln dash" d="M710 182L710 248L114 248L114 186" marker-end="url(#cmp-ah-m)"/>
			<rect class="card" x="32" y="62" width="164" height="120" rx="8"/>
			<text class="t-kicker" x="44" y="82">01 · EVENT LOG</text>
			<text class="t-s t-b" x="44" y="102">持久事件日志</text>
			<text class="t-xs t-m" x="44" y="124">全量消息与原始观察</text>
			<text class="t-xs t-m" x="44" y="142">只追加，不就地改写</text>
			<text class="t-xs t-m" x="44" y="160">审计与回放唯一真相</text>
			<rect class="card-accent" x="228" y="62" width="170" height="120" rx="8"/>
			<text class="t-kicker t-br" x="240" y="82">02 · CONTEXT VIEW</text>
			<text class="t-s t-b t-br" x="240" y="102">带标记上下文视图</text>
			<text class="t-xs t-m" x="240" y="124">pinned：强制保留</text>
			<text class="t-xs t-m" x="240" y="142">cleared：正文转占位符</text>
			<text class="t-xs t-m" x="240" y="160">recovery：绑定恢复句柄</text>
			<rect class="card" x="430" y="62" width="170" height="120" rx="8"/>
			<text class="t-kicker" x="442" y="82">03 · PAYLOAD</text>
			<text class="t-s t-b" x="442" y="102">单轮请求载荷</text>
			<text class="t-xs t-m" x="442" y="124">按视图临时过滤组装</text>
			<text class="t-xs t-m" x="442" y="142">大结果仅留结论与指针</text>
			<text class="t-xs t-m" x="442" y="160">本轮发送后即可丢弃</text>
			<rect class="card-soft" x="632" y="62" width="156" height="120" rx="8"/>
			<text class="t-kicker" x="644" y="82">04 · STEP RUN</text>
			<text class="t-s t-b" x="644" y="102">推理与工具执行</text>
			<text class="t-xs t-m" x="644" y="124">产出回复或工具调用</text>
			<text class="t-xs t-m" x="644" y="142">真实环境返回新观察</text>
			<text class="t-xs t-m" x="644" y="160">大产物先落盘留路径</text>
			<rect class="lbl-chip" x="278" y="236" width="268" height="24" rx="12"/>
			<text class="t-xs t-m" x="412" y="252" text-anchor="middle">新事件追加回日志，压缩只作用在上下文视图</text>
		</svg>
	</div>
	<figcaption>示意：事件日志只追加不删改，压缩改变的是旧事实在下一轮请求载荷中的呈现形态。</figcaption>
</figure>

### 可恢复清理与有损摘要

在视图层动手做减法时，真正属于压缩的核心手段只有两类，二者按损失代价严格分先后：[1][3]

| 压缩手段 | 移出窗口的内容 | 可否重新取回 | 主要代价 | 适用对象 |
| --- | --- | --- | --- | --- |
| ① 可恢复清理（优先） | 旧 `tool_result` 正文与过时思考块，保留 `tool_use` 壳 | 可以（重调或读盘） | 清理点之后的缓存前缀可能失效 | 体积大且可重取的读文件、搜索、只读命令输出 |
| ② 结构化摘要（兜底） | 逐字对话与旧推理过程，换阶段摘要 | 仅保留高层要点 | 额外一次模型采样 + **精确冷门细节永久丢失** | 清理后仍逼近上限的长会话与跨阶段沉淀 |

**最典型的反模式是一上来就只做全量摘要**：摘要天然擅长保住主线，却极易静默吞掉附录表格里的具体数值、版本号或边界条件，且一旦丢失无法还原。正确顺序是先靠可恢复清理把水位压平，最后才把有损摘要留作兜底。

---

## 可恢复压缩与内容边界

判断一条旧工具结果能不能清出窗口，遵守一条硬原则——**可恢复压缩**：只有当 Agent 之后还能廉价重建这份信息，且移除它不会掩盖已经发生的外部副作用时，才允许把正文换成带结论与路径的占位符 [1][3]。

| 工具结果类型 | 默认处置 | 原因 | 必须保留的恢复句柄 |
| --- | --- | --- | --- |
| 文件读取、目录列举、代码搜索 | 可直接清理正文 | 只读幂等，磁盘本身更权威 | 文件路径、查询词与行号范围 |
| 网页检索列表与未采纳正文 | 读完/判定无关即清 | 信噪比极低；已采纳网页先提炼结论+引文再清正文 | 原始 URL（天然最稳定的句柄） |
| 写文件、提交、部署、发送、删除 | **固定为事实，不清理** | 结果是「世界已被改变」的唯一凭证，清掉可能诱发重复写 | 事务号、提交哈希、回执与目标对象 |
| 子 Agent 回传与后台任务状态 | **不裁剪** | 已经是数万 Token 探索后的浓缩产物，重跑极贵 | 摘要与任务编号，压缩后经附件重注入 |
| 记忆工具自身写入回执 | 排除清理 | 刚落盘的笔记立刻被清会失去写入确认 | 笔记路径与写入状态 |

### Shell 输出与占位符

**Shell 工具最难处理**，因为它同时横跨四种截然不同的形态：只读探查（`ls`、`git status`）最优先清理；大输出（`npm test`、长日志）最好从源头收窄（`grep` / `head` / 落盘）压根别进上下文；写操作（`mv`、`rm`、`git commit`）必须转为事实凭证留存；长驻进程（`dev server`）只留进程句柄与最新状态，历史日志写文件。

清理时绝不能把 `tool_result` 从消息数组里整条删除（会破坏调用编号配对导致接口拒收），而是保留 `tool_use`，将 `tool_result` 正文替换为**带结论和恢复入口的结构化占位符**：[3]

```json
{
  "type": "tool_result",
  "tool_use_id": "call_123",
  "content": "[已清理正文：pytest 全部通过（退出码 0）；完整日志见 ./logs/pytest-123.log]"
}
```

### 思考块与工具结果

向用户发出正式回复并不会自动触发压缩，但跨轮保留规则上，思考块（Thinking）和工具结果（`tool_result`）完全不同 [3]：

- **普通场景下，旧思考块可直接整段删掉**：思考块不参与 `tool_use` / `tool_result` 编号配对，不需要留占位符；许多接口默认只保留最后一轮的思考过程。这也意味着**只留在思考里、没写进正式回复或持久文件的结论，下一轮就会消失**。
- **遇到「前缀绑定签名」协议时，修改前文会让后续思考块失效**：为了防篡改与防蒸馏，部分模型协议（如 Claude 的 Preserved Thinking）会给每个思考块附带加密签名，并将**生成它之前的全部上文**（系统提示、工具定义与此前消息）一并纳入校验 [4]。举个例子：第 1 轮读了一份大文件，第 2 轮模型基于它生成了带签名的思考块；如果第 10 轮你把第 1 轮的旧文件结果原地改成了短占位符，却把第 2 轮的思考块原样留着，下次发请求时服务端一验签发现前文已变、签名对不上，就会按配置直接返回 400 报错或自动丢弃受影响的思考块。
- **对应解法有两条**：在客户端手动清理旧消息时，把**排在修改点之后的旧思考块一并删掉**；或者直接改用厂商提供的服务端上下文编辑接口（Context Editing），由服务端在协议内部统一清理旧工具结果和旧思考块，避免触发客户端验签报错 [3][4]。

---

## 分层压缩流水线

生产级压缩是一条从零调用到有损重写的五级流水线，每一层都在替下一层减负 [1][3][5]：

| 层级 | 触发时机 | 具体动作 | 模型调用 | 可逆性 |
| --- | --- | --- | --- | --- |
| L0 源头裁剪 | 工具返回前 | 接口自带分页、字段白名单；大输出先落盘再返短预览 | 零 | 可逆（读盘） |
| L1 即时卸载 | 单条结果超限或模型判定无关 | 立刻转为「结论 + 句柄」，不让无用正文每轮白白分散注意力、多算 Token | 零 | 可逆（读盘/重抓） |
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
			<path class="ln-soft" d="M76 64L776 64" stroke-dasharray="4 4"/>
			<text class="t-xs t-m" x="772" y="58" text-anchor="end">硬上限 W_eff</text>
			<path class="ln-br dash" d="M76 96L776 96"/>
			<text class="t-xs t-br t-sb" x="86" y="88" text-anchor="start">L4 全量摘要线（W_eff − B_out）</text>
			<path class="ln-soft" d="M76 140L776 140" stroke-dasharray="2 4"/>
			<text class="t-xs t-m" x="86" y="132" text-anchor="start">L2 批量清理线（攒够 ΔT_min 触发）</text>
			<path class="ln-soft" d="M76 232L776 232"/>
			<path class="ln-soft" d="M76 58L76 232"/>
			<text class="t-xs t-m" x="66" y="68" text-anchor="end">100%</text>
			<text class="t-xs t-m" x="66" y="144" text-anchor="end">60%</text>
			<text class="t-xs t-m" x="66" y="236" text-anchor="end">0%</text>
			<path class="ln-br" d="M84 218 L174 184 L268 140 L288 170 L360 130 L422 96 L444 198 L526 162 L592 140 L612 166 L692 96 L714 194 L768 166"/>
			<circle class="step-ring" cx="268" cy="140" r="10"/>
			<text class="step-num" x="268" y="144" text-anchor="middle">L2</text>
			<circle class="step-ring-br" cx="422" cy="96" r="11"/>
			<text class="step-num-on" x="422" y="100" text-anchor="middle">L4</text>
			<circle class="step-ring" cx="592" cy="140" r="10"/>
			<text class="step-num" x="592" y="144" text-anchor="middle">L2</text>
			<circle class="step-ring-br" cx="692" cy="96" r="11"/>
			<text class="step-num-on" x="692" y="100" text-anchor="middle">L4</text>
			<text class="t-xs t-m" x="426" y="256" text-anchor="middle">会话轮次推进 → （最近保护窗内保持原文，较早结果先清正文、最后才全量摘要）</text>
		</svg>
	</div>
	<figcaption>定性示意：L2 先清理可重取的工具正文缓释压力，仅在逼近绝对缓冲线时触发 L4 全量摘要。</figcaption>
</figure>

全量摘要的触发阈值通常设为固定**绝对缓冲**，而不是窗口百分比：

$$T_{\text{trigger}} = W_{\text{eff}} - B_{\text{out}}$$

其中 $W_{\text{eff}}$ 是有效窗口上限，$B_{\text{out}}$ 是为下一轮推理、工具调用或生成摘要预留的固定输出余量。因为生成一次完整摘要所需的输出长度并不会随着窗口扩到 100 万 Token 而线性涨十倍；按固定百分比在大窗口上会浪费数十万可用空间，在小窗口上又容易预留不够直接触顶 [3]。

工程上通常把全量摘要配齐三路触发与两道防失控护栏：

- **三路触发**：达到阈值后的**自动触发**（默认静默完成，不弹窗追问中断任务）、用户发起的**手动带焦点触发**（例如指定本次重点保留某个模块的排查细节），以及单轮突然涌入超大内容、服务端返回 `Prompt Too Long`（HTTP 413）时的**超限紧急兜底**。
- **两道防失控护栏**：生成摘要期间**禁用工具调用**（防止摘要模型又去调工具引发递归），并配**连续失败熔断器**（连续压缩失败数次即停止自动重试，避免重试风暴耗尽额度）。

### 压缩与缓存权衡

前缀缓存要求从开头起严格逐字一致，这在压缩时带来一个反直觉的现实：**「轻量中途清理」在缓存账本上一点都不轻。** 删改历史靠前位置的一条 5 万 Token 旧日志，会让排在它**之后**的 30 万 Token 全部缓存失效重算——失效量反而是清理量的数倍。因此决定「何时动手清理」时，通常遵循两条时机策略：[3][6]

- **攒够最小清理量 $\Delta T_{\min}$ 再动手**：若一次清理释放的体积抵不上后续多轮重算前缀的差价，宁可暂不清，攒够一批再统一处理。
- **挑缓存本就过期的空闲窗口清理**：若距上次请求已超过服务端缓存有效期（会话静置较久），此时改动历史前缀的边际缓存代价几乎为零，顺手清理最老的可重取结果最划算。

如果不想在客户端手动改写消息数组，部分模型接口还提供**服务端上下文编辑**（Context Editing）能力 [3]：客户端照常发送完整历史，仅附带声明式规则，交由服务端在推理前统一清理旧工具结果（`clear_tool_uses`）与旧思考块（`clear_thinking`），天然避开本地改写引发的配对破坏和思考块验签报错。常用规则围绕两组开关展开：

- **控节奏（触发阈值 + 最小清理量）**：例如设定输入超过 100k Token 启动，且至少腾出 $\Delta T_{\min}$ 空间才真正动手；
- **保关键（近期保留 + 豁免名单）**：保留最近几次工具调用不动，并将记忆或写入类工具加入白名单免于清理（配合记忆工具时，还可在临近清理前提醒模型先把重要事实落盘）。

需要注意，**服务端清理并不能绕开缓存失效**：清理点之后的对话缓存依然会重算（最前部的系统提示与工具定义不受影响），因此仍须把触发阈值和最小清理量设高，避免频繁触发清理导致前缀反复重算 [3][6]。

---

## 摘要与续跑恢复

同样是做摘要，写法不同对 Token 消耗和关键信息保留率影响极大：

- **逐条独立摘要**：把每条旧消息或工具结果各自压缩一遍，容易在不同条目里反复保留同一段背景，去重效率低。
- **合并摘要**：把多段历史合在一起总结，能去掉跨条目重复，但摘要器不知道任务下一步还要查什么，容易把后面刚巧用得上的线索压掉。
- **定向摘要（推荐）**：把**当前任务目标和已有进展**一并交给摘要器，要求只保留支撑结论的证据出处、已修改对象以及尚未解决的缺口，能在最高压缩比下保住后续推进所需的关键细节。

### 分通道续跑与退化防控

做全量压缩时，真正让 Agent 压完还能无缝接着推进的不是一段孤零零的总结，而是**四路互不干扰的信息分通道恢复**：

1. **摘要本体**：建议采用「草稿 + 正文」两段式输出——先让模型在 `<analysis>` 块里梳理哪些细节该留、哪些该删，再输出结构化的 `<summary>`；回填上下文时把 `<analysis>` 剥掉，既提高摘要质量又不白占刚腾出的空间。正文需覆盖根目标、改过的文件与关键片段、遇到过的报错与修法、待办与下一步，**用户的原始需求尽量逐字保留**，并附一句「本会话是续跑而非新开」的衔接提示与完整日志文件路径。
2. **系统提示与根记忆文件**：不塞进摘要正文让模型转述，而是下一轮直接从磁盘重新读取最新规则文件，确保全局硬约束跨压缩永不走样。
3. **最近活跃文件与调用过的技能**：按预算重新读入最近编辑的少量核心文件，并按固定 Token 预算把已激活技能正文的前部重新挂回上下文（因此技能里的硬约束应写在文件开头）。
4. **子 Agent 与后台任务状态**：由运行时把运行中的子任务状态以结构化附件直接重新注入，防止主 Agent 压缩后失忆、重复派发同一任务。

关于摘要本身，最后记住两条实战经验：第一，**重要长任务的语义压缩不要图便宜换弱小模型**——弱模型容易丢掉关键条件与例外，且换模型无法复用原模型系统提示的前缀缓存，综合算下来往往不省反亏 [1][6]；第二，**多次压缩后的层叠摘要「体积在涨、分辨率在跌」**——五次压缩后摘要会越滚越粗，因此最终验收或汇总改动时，绝不能凭摘要回忆「我之前改过哪些文件」，必须从 `git diff` 或真实磁盘现场重新核验。

---

## 参考文献

- [1] [Anthropic：Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)：工具结果清理、可恢复压缩、结构化笔记与阶段摘要实践。
- [2] [Anthropic：Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)：长程任务中的 Context Anxiety、跨窗口状态交接与随模型演进精简 Harness 的经验。
- [3] [Anthropic：Context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing)：服务端工具结果清理、保留最近条数、最小清理量门槛与思考块清理机制。
- [4] [Anthropic：Building with extended thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)：多轮工具循环中的思考块加密签名、前缀校验与保留规则。
- [5] [OpenAI：Conversations and compaction](https://developers.openai.com/api/docs/guides/conversation-state)：长会话状态管理、自动压缩触发与结构化续跑实践。
- [6] [Anthropic：Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)：前缀严格匹配规则、断点位置与修改历史导致的缓存重算代价。
