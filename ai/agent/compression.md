---
pageClass: cs-article
---

# 上下文压缩

通过精选输入、外置大对象和子 Agent 隔离可以把大部分噪音挡在窗口之外；但只要单条任务跑上几十轮，持续累积的对话、源码读取与测试日志仍会逼近窗口上限。**上下文压缩**解决的正是窗口变满之后的减法工程——在不丢审计真相、尽量不击穿前缀缓存的前提下，把旧历史压下来并让任务顺畅续跑。

除了缓解长上下文带来的成本上升与注意力衰减（Context Rot），生产环境里做压缩还服务于两个常被忽略的目的：[1][2]

1. **把冗长过程沉淀为高密度阶段结论**：当一轮排查经过几十步试错才定位出根因，把散落明细收束成「问题、验证结果与下一步」能显著减轻后续推理的反复扫描负担 [1]。
2. **避免模型因剩余空间不足而草率收尾（Context Anxiety）**：部分模型感知到上下文逼近上限时会提前匆忙收尾或偷工减料，需要通过结构化压缩或分阶段交接提前腾出余量；不过这一倾向往往随新一代模型演进而减弱，模型升级后应复审早期的强制重置逻辑，避免沦为多余束缚 [2]。

---

## 三层解耦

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

### 清理与摘要

在视图层动手做减法时，真正属于压缩的核心手段只有两类，二者按损失代价严格分先后：[1][3]

| 压缩手段 | 移出窗口的内容 | 可否重新取回 | 主要代价 | 适用对象 |
| --- | --- | --- | --- | --- |
| ① 可恢复清理（优先） | 旧 `tool_result` 正文与过时思考块，保留 `tool_use` 壳 | 可以（重调或读盘） | 清理点之后的缓存前缀可能失效 | 体积大且可重取的读文件、搜索、只读命令输出 |
| ② 结构化摘要（兜底） | 逐字对话与旧推理过程，换阶段摘要 | 仅保留高层要点 | 额外一次模型采样 + **精确冷门细节永久丢失** | 清理后仍逼近上限的长会话与跨阶段沉淀 |

**最典型的反模式是一上来就只做全量摘要**：摘要天然擅长保住主线，却极易静默吞掉附录表格里的具体数值、版本号或边界条件，且一旦丢失无法还原。正确顺序是先靠可恢复清理把水位压平，最后才把有损摘要留作兜底。

---

## 可恢复压缩

判断一条旧工具结果能不能清出窗口，遵守一条硬原则——**可恢复压缩**：只有当 Agent 之后还能廉价重建这份信息，且移除它不会掩盖已经发生的外部副作用时，才允许把正文换成带结论与路径的占位符 [1][3]。

按**重建成本**与**是否产生外部副作用**两个本质判据，所有工具结果归为三类：

| 结果性质 | 典型工具 | 默认处置 | 必须保留的回查索引 |
| --- | --- | --- | --- |
| **低成本可重取的只读结果** | 读文件、目录列举、代码搜索、网页检索列表与未采纳正文 | **优先清理正文**（已采纳网页先提炼结论+引文再清正文） | 文件路径、查询词与行号范围，或原始 URL |
| **重跑昂贵的浓缩成果** | 子 Agent 探索回传、后台长任务汇总状态 | **不裁剪正文**（已是数万 Token 探索后的浓缩产物） | 摘要与任务 ID，压缩后经附件重注入 |
| **改变外部状态的写入回执** | 改文件、提交、部署、外发消息、删除、记忆工具写入回执 | **固定为事实绝不清理**（清掉会失去「世界已变更」凭证并诱发重复写） | 事务号、提交哈希、笔记路径与写入状态 |

### 命令行输出

**Shell 工具最难处理**，因为它同时横跨四种截然不同的形态：

- **只读探查**（`ls`、`git status`）：最优先清理。
- **大输出**（`npm test`、长日志）：最好从源头收窄（`grep` / `head` / 落盘），尽量不进入上下文。
- **写操作**（`mv`、`rm`、`git commit`）：必须转为事实凭证留存。
- **长驻进程**（`dev server`）：只留进程 ID（PID）与最新状态，历史日志写文件。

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

## 压缩流水线

生产级压缩是一条从零调用到有损重写的五级流水线，每一层都在替下一层减负 [1][3][5]：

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

全量摘要的触发阈值通常设为固定**绝对缓冲**，而不是窗口百分比：

$$T_{\text{trigger}} = W_{\text{eff}} - B_{\text{out}}$$

其中 $W_{\text{eff}}$ 是有效窗口上限，$B_{\text{out}}$ 是为下一轮推理、工具调用或生成摘要预留的固定输出余量。因为生成一次完整摘要所需的输出长度并不会随着窗口扩到 100 万 Token 而线性涨十倍；按固定百分比在大窗口上会浪费数十万可用空间，在小窗口上又容易预留不够直接触顶 [3]。

工程上通常把全量摘要配齐三路触发与两道防失控护栏：

- **三路触发**：
  - **自动触发**：达到阈值后默认静默完成，不弹窗追问中断任务。
  - **手动带焦点触发**：由用户发起，可指定本次重点保留某个模块的排查细节。
  - **超限紧急兜底**：单轮突然涌入超大内容、服务端返回 `Prompt Too Long`（HTTP 413）时触发抢救压缩。
- **两道防失控护栏**：
  - **摘要期间禁用工具调用**：防止摘要模型又去调工具引发递归。
  - **连续失败熔断器**：连续压缩失败数次即停止自动重试，避免重试风暴耗尽额度。

### 缓存权衡

前缀缓存要求从开头起严格逐字一致，这在压缩时带来一个反直觉的现实：**「轻量中途清理」在缓存账本上一点都不轻。** 删改历史靠前位置的一条 5 万 Token 旧日志，会让排在它**之后**的 30 万 Token 全部缓存失效重算——失效量反而是清理量的数倍。因此决定「何时动手清理」时，通常遵循两条时机策略：[3][6]

- **攒够最小清理量 $\Delta T_{\min}$ 再动手**：若一次清理释放的体积抵不上后续多轮重算前缀的差价，宁可暂不清，攒够一批再统一处理。
- **挑缓存本就过期的空闲窗口清理**：若距上次请求已超过服务端缓存有效期（会话静置较久），此时改动历史前缀的边际缓存代价几乎为零，顺手清理最老的可重取结果最划算。

如果不想在客户端手动改写消息数组，部分模型接口还提供**服务端上下文编辑**（Context Editing）能力 [3]：客户端照常发送完整历史，仅附带声明式规则，交由服务端在推理前统一清理旧工具结果（`clear_tool_uses`）与旧思考块（`clear_thinking`），天然避开本地改写引发的配对破坏和思考块验签报错。常用规则围绕两组开关展开：

- **控节奏（触发阈值 + 最小清理量）**：例如设定输入超过 100k Token 启动，且至少腾出 $\Delta T_{\min}$ 空间才真正动手；
- **保关键（近期保留 + 豁免名单）**：保留最近几次工具调用不动，并将记忆或写入类工具加入白名单免于清理（配合记忆工具时，还可在临近清理前提醒模型先把重要事实落盘）。

需要注意，**服务端清理并不能绕开缓存失效**：清理点之后的对话缓存依然会重算（开头的系统提示与工具定义不受影响），因此仍须把触发阈值和最小清理量设高，避免频繁触发清理导致前缀反复重算 [3][6]。

---

## 摘要续跑

摘要写法直接决定信息保留率：

| 摘要策略 | 做法 | 效果与短板 |
| --- | --- | --- |
| 逐条独立摘要 | 每条消息或工具结果各自压缩 | 跨条目重复保留相同背景，去重效率低 |
| 合并摘要 | 多段历史合在一起总结 | 去重较好，但不知道下一步目标，易误压关键线索 |
| **定向摘要（推荐）** | 传入当前目标与已有进展，只留支撑证据、已改对象与缺口 | 最高压缩比下保住续跑所需的关键细节 |

### 退化防控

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

最后牢记两条防退化底线：第一，**重要任务的语义压缩别图便宜换弱模型**——弱模型易丢边界条件，且换模型无法复用原前缀缓存，综合往往不省反亏 [1][6]；第二，**层叠摘要「体积在涨、分辨率在跌」**——多次压缩后绝不能凭摘要回忆改过什么，最终验收必须从 `git diff` 或真实磁盘重新核验。

---

## 参考文献

- [1] [Anthropic：Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)：工具结果清理、可恢复压缩、结构化笔记与阶段摘要实践。
- [2] [Anthropic：Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)：长程任务中的 Context Anxiety、跨窗口状态交接与随模型演进精简 Harness 的经验。
- [3] [Anthropic：Context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing)：服务端工具结果清理、保留最近条数、最小清理量门槛与思考块清理机制。
- [4] [Anthropic：Building with extended thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)：多轮工具循环中的思考块加密签名、前缀校验与保留规则。
- [5] [OpenAI：Conversations and compaction](https://developers.openai.com/api/docs/guides/conversation-state)：长会话状态管理、自动压缩触发与结构化续跑实践。
- [6] [Anthropic：Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)：前缀严格匹配规则、断点位置与修改历史导致的缓存重算代价。
