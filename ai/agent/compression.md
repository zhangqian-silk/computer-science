---
pageClass: cs-article
---

# 上下文压缩

精选输入、大产物落盘和子 Agent 隔离可以把大部分噪音挡在窗口之外；但只要单条任务跑上几十轮，持续累积的对话、源码读取与测试日志仍会逼近窗口上限。**上下文压缩**解决的正是窗口变满之后的减法工程：在不破坏审计真相、尽量少击穿前缀缓存的前提下，把旧历史压下来并让任务顺畅续跑。

及时压缩不只是为了省钱。历史越积越长，模型注意力越容易被旧噪音分散（Context Rot），部分模型临近上限时还会草草收尾（Context Anxiety）；把冗长的排查过程收束成简明的阶段结论，既能稳住后续推理质量，也能留出足够余量让任务平稳推进 [1][2]。

---

## 存储解耦与两道防线

### 三层存储解耦

直接在原始消息数组上删改正文，很快就会陷入「删了无法审计回滚、不删超出下轮窗口」的两难。可靠的结构是把**持久事件日志、带标记的上下文视图、单轮请求体**拆成三层：底层事件日志只追加不改写，完整留存原始对话与落盘路径；压缩动作只改中层视图上的状态标签；每轮调用模型前，再按视图临时拼出请求体发完即弃。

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

### 两道压缩防线

在视图层动手做减法时，**最常见的反模式是一上来就做全量摘要**。摘要擅长保住主线，却极易静默吞掉附录里的具体数值、版本号或边界条件，而且一旦丢失无法还原 [1][3]。因此，除工具返回前的源头分页与大输出落盘外，窗口内的压缩按**是否可逆**自然分成先后两道防线 [1][3][4]：

| 阶段 | 触发条件 | 动作与模型开销 | 可逆性 |
| --- | --- | --- | --- |
| **第一道 · 可恢复清理** | 越过清理水位或缓存自然过期时 | 保留最近几轮原文不动，将较早的只读工具正文替换为「结论 + 路径」占位符；**零模型调用** | 可逆（按路径重读或重查） |
| **第二道 · 全量摘要与续跑** | 多轮清理后仍逼近硬上限，或手动/超限兜底 | 将整段旧历史重写为结构化摘要，并通过多路独立通道重装关键运行态；**一次模型采样** | 有损（需落盘留档与核验） |

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 286" role="img" aria-labelledby="cmp-t-saw cmp-d-saw">
			<title id="cmp-t-saw">长会话中的两级水位线与锯齿形 Token 曲线</title>
			<desc id="cmp-d-saw">横轴为会话轮次推进，纵轴为活跃上下文 Token 数。上方三条水平参考线依次为硬窗口上限、全量摘要触发线与可恢复清理触发线。曲线随工具观察上升，触达清理线时先通过可恢复清理小幅回落，继续逼近摘要线时触发全量摘要大幅回落，形成可控锯齿。</desc>
			<rect class="zone" x="16" y="16" width="788" height="254" rx="10"/>
			<text class="t-kicker" x="32" y="38">SAWTOOTH CONTEXT BUDGET · 定性示意（非特定产品实测值）</text>
			<path class="ln-bd" d="M76 64L776 64" stroke-dasharray="4 4" opacity="0.7"/>
			<text class="t-xs t-bd" x="772" y="58" text-anchor="end">硬上限 W_eff</text>
			<path class="ln-exec dash" d="M76 96L776 96"/>
			<text class="t-xs t-exec t-sb" x="86" y="88" text-anchor="start">全量摘要线（W_eff − B_out）</text>
			<path class="ln-ctx" d="M76 140L776 140" stroke-dasharray="2 4"/>
			<text class="t-xs t-ctx" x="86" y="126" text-anchor="start">可恢复清理线（攒够 ΔT_min 触发）</text>
			<path class="ln-soft" d="M76 232L776 232"/>
			<path class="ln-soft" d="M76 58L76 232"/>
			<text class="t-xs t-m" x="66" y="68" text-anchor="end">100%</text>
			<text class="t-xs t-m" x="66" y="144" text-anchor="end">60%</text>
			<text class="t-xs t-m" x="66" y="236" text-anchor="end">0%</text>
			<path class="ln-model" d="M84 218 L174 184 L268 140 L288 170 L360 130 L422 96 L444 198 L526 162 L592 140 L612 166 L692 96 L714 194 L768 166"/>
			<circle class="r-ctx-hi" cx="268" cy="140" r="14"/>
			<text class="t-xs t-b t-ctx" x="268" y="144" text-anchor="middle">清</text>
			<circle class="r-exec" cx="422" cy="96" r="14"/>
			<text class="t-xs t-b t-exec" x="422" y="100" text-anchor="middle">摘</text>
			<circle class="r-ctx-hi" cx="592" cy="140" r="14"/>
			<text class="t-xs t-b t-ctx" x="592" y="144" text-anchor="middle">清</text>
			<circle class="r-exec" cx="692" cy="96" r="14"/>
			<text class="t-xs t-b t-exec" x="692" y="100" text-anchor="middle">摘</text>
			<text class="t-xs t-m" x="426" y="256" text-anchor="middle">会话轮次推进 → （最近保护窗内保持原文，较早结果先清正文、逼近上限再摘要）</text>
		</svg>
	</div>
	<figcaption>定性示意：先靠零成本的可恢复清理缓释水位，仅在逼近绝对缓冲线时触发一次有损全量摘要。</figcaption>
</figure>

在真实生产 Harness 中，这两道防线通常会进一步拆成逐级升级的细粒度管线。以 **Claude Code** 为例（基于社区对其近期版本的工程拆解，部分高阶特性受功能开关门控），整套减法链路按触发时机与开销依次配合：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 444" role="img" aria-labelledby="cmp-t-cc5 cmp-d-cc5">
			<title id="cmp-t-cc5">Claude Code 五层渐进上下文压缩与异步会话记忆协同图</title>
			<desc id="cmp-d-cc5">上方四行按触发时机从早到晚展示同一条上下文磁带的四级变形：源头落盘截断将超长工具日志正文写盘仅留极短预览进窗；规则微压缩在每轮请求前通过协议遮罩挖空早期内置工具正文而保留近期保护窗；上下文折叠在逼近高水位前将多轮冗长交互压成紧凑投影视图；自动全量摘要在触达缓冲线时通过单轮无工具调用生成带边界标记的结构化摘要并配连续三次失败熔断器。下方独立并行泳道展示后台异步按 Token 增量提炼的会话记忆文件，在全量压缩或跨会话恢复时向上提供恢复锚点或替代临时摘要。</desc>
			<defs>
				<marker id="cmp-ah-c5-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="cmp-ah-c5-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="cmp-ah-c5-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="cmp-ah-c5-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="24">PROGRESSIVE REDUCTION · 同一条上下文磁带的四级瘦身变形（越往下成本越高）</text>
			<text class="t-xs t-b t-ink" x="24" y="64">01 · 源头落盘截断</text>
			<text class="t-xs t-m" x="24" y="80">工具返回入口 · 零成本</text>
			<rect class="tok-muted" x="184" y="50" width="176" height="38" rx="5"/>
			<text class="t-xs t-m" x="272" y="73" text-anchor="middle">超长输出（如 60k 日志）</text>
			<path class="ln-ok" d="M364 69H426" marker-end="url(#cmp-ah-c5-ok)"/>
			<text class="t-xs t-ok" x="395" y="61" text-anchor="middle">截断</text>
			<rect class="r-ok" x="432" y="50" width="172" height="38" rx="5"/>
			<text class="t-xs t-ok t-sb" x="518" y="73" text-anchor="middle">[极短预览 + 文件路径]</text>
			<path class="ln dash" d="M608 69H672" marker-end="url(#cmp-ah-c5-m)"/>
			<text class="t-xs t-m" x="640" y="61" text-anchor="middle">正文写盘</text>
			<path class="r-ctx" d="M680 48H704L712 56V90H680Z"/>
			<path class="ln-soft" d="M704 48V56H712"/>
			<line class="ln-soft" x1="686" y1="64" x2="706" y2="64"/>
			<line class="ln-soft" x1="686" y1="72" x2="706" y2="72"/>
			<line class="ln-soft" x1="686" y1="80" x2="700" y2="80"/>
			<text class="t-xs t-b t-ink" x="724" y="65">磁盘原始日志</text>
			<text class="t-xs t-mono t-m" x="724" y="82">./tmp/out.log</text>
			<text class="t-xs t-b t-ink" x="24" y="134">02 · 规则微压缩</text>
			<text class="t-xs t-m" x="24" y="150">每轮请求前 · 零成本</text>
			<rect class="r-ctx" x="184" y="120" width="84" height="38" rx="5"/>
			<text class="t-xs t-ink" x="226" y="143" text-anchor="middle">系统 / 规则</text>
			<rect class="r-exec dash" x="274" y="120" width="114" height="38" rx="5"/>
			<text class="t-xs t-exec t-sb" x="331" y="143" text-anchor="middle">旧读正文 [遮罩]</text>
			<rect class="r-exec dash" x="394" y="120" width="114" height="38" rx="5"/>
			<text class="t-xs t-exec t-sb" x="451" y="143" text-anchor="middle">旧搜正文 [遮罩]</text>
			<rect class="r-ok" x="514" y="120" width="156" height="38" rx="5"/>
			<text class="t-xs t-ok t-sb" x="592" y="143" text-anchor="middle">近期保护窗（原文）</text>
			<text class="t-xs t-b t-exec" x="688" y="134">仅清 8 类内置工具</text>
			<text class="t-xs t-m" x="688" y="151">热缓存走 cache_edits 挖空</text>
			<text class="t-xs t-b t-ink" x="24" y="204">03 · 上下文折叠</text>
			<text class="t-xs t-m" x="24" y="220">高水位前 · 门控演进</text>
			<rect class="tok" x="184" y="190" width="60" height="38" rx="5"/>
			<text class="t-xs t-m" x="214" y="213" text-anchor="middle">T1</text>
			<rect class="tok" x="250" y="190" width="76" height="38" rx="5"/>
			<text class="t-xs t-m" x="288" y="213" text-anchor="middle">T2 ··· T5</text>
			<rect class="tok" x="332" y="190" width="54" height="38" rx="5"/>
			<text class="t-xs t-m" x="359" y="213" text-anchor="middle">T6</text>
			<path class="ln-ctx" d="M390 209H428" marker-end="url(#cmp-ah-c5-ctx)"/>
			<text class="t-xs t-ctx" x="409" y="201" text-anchor="middle">折叠</text>
			<rect class="r-ctx-hi" x="434" y="190" width="132" height="38" rx="5"/>
			<text class="t-xs t-ctx t-b" x="500" y="213" text-anchor="middle">紧凑投影视图</text>
			<rect class="r-obs" x="572" y="190" width="98" height="38" rx="5"/>
			<text class="t-xs t-obs t-sb" x="621" y="213" text-anchor="middle">活跃文件引用</text>
			<text class="t-xs t-b t-ctx" x="688" y="204">尽量延后有损摘要</text>
			<text class="t-xs t-m" x="688" y="221">压冗长交互 · 留约束指针</text>
			<text class="t-xs t-b t-model" x="24" y="274">05 · 自动全量摘要</text>
			<text class="t-xs t-m" x="24" y="290">触达缓冲线 · 调模型</text>
			<rect class="tok-muted" x="184" y="260" width="144" height="38" rx="5"/>
			<text class="t-xs t-m" x="256" y="283" text-anchor="middle">整段旧历史轨迹</text>
			<path class="ln-model" d="M332 279H398" marker-end="url(#cmp-ah-c5-mod)"/>
			<text class="t-xs t-model" x="365" y="271" text-anchor="middle">无工具单轮</text>
			<line class="ln-bd" x1="406" y1="254" x2="406" y2="304"/>
			<rect class="r-model" x="412" y="260" width="136" height="38" rx="5"/>
			<text class="t-xs t-model t-b" x="480" y="283" text-anchor="middle">边界 + &lt;summary&gt;</text>
			<rect class="r-ok dash" x="554" y="260" width="116" height="38" rx="5"/>
			<text class="t-xs t-ok t-sb" x="612" y="283" text-anchor="middle">释放窗口余量</text>
			<rect class="r-bd-soft" x="688" y="258" width="208" height="42" rx="7"/>
			<text class="t-xs t-b t-bd" x="792" y="276" text-anchor="middle">熔断器 · 连续 3 次失败停试</text>
			<text class="t-xs t-m" x="792" y="292" text-anchor="middle">防止异常陷入重试风暴</text>
			<line class="ln-soft dash" x1="24" y1="330" x2="462" y2="330"/>
			<line class="ln-soft dash" x1="692" y1="330" x2="896" y2="330"/>
			<text class="t-kicker t-ok" x="24" y="356">ASYNC PARALLEL TRACK · 后台异步持久化保底（不阻塞主循环）</text>
			<text class="t-xs t-b t-ok" x="24" y="392">04 · 会话记忆外置</text>
			<text class="t-xs t-m" x="24" y="408">按增量异步提炼</text>
			<rect class="r-obs" x="184" y="376" width="176" height="44" rx="7"/>
			<text class="t-xs t-b t-ink" x="272" y="395" text-anchor="middle">后台按 Token 增量提炼</text>
			<text class="t-xs t-m" x="272" y="411" text-anchor="middle">与主推理并行 · 定期写盘</text>
			<path class="ln" d="M364 398H406" marker-end="url(#cmp-ah-c5-m)"/>
			<rect class="r-ctx" x="412" y="376" width="258" height="44" rx="7"/>
			<path class="card" d="M424 384H440L446 390V412H424Z"/>
			<path class="ln-soft" d="M440 384V390H446"/>
			<text class="t-xs t-mono t-b t-ink" x="456" y="395">session-memory.md</text>
			<text class="t-xs t-m" x="456" y="411">状态 · 规格 · 文件 · 报错教训</text>
			<path class="ln-ok dash" d="M480 374V304" marker-end="url(#cmp-ah-c5-ok)"/>
			<text class="t-xs t-ok t-sb" x="492" y="334">恢复锚点 / 条件满足时替代临时摘要</text>
			<text class="t-xs t-b t-ink" x="688" y="394">全量压缩或跨会话恢复时</text>
			<text class="t-xs t-m" x="688" y="411">直接重装关键事实防失忆</text>
		</svg>
	</div>
	<figcaption>示意：前三级在主链路中逐级瘦身，会话记忆在下方并行落盘，仅在仍触达缓冲线时才触发带熔断护栏的全量摘要。</figcaption>
</figure>

1. **源头落盘与截断**：工具返回超出单次安全预算的超大正文（如长测试日志、大文件读取）直接写入磁盘，窗口里只留极短预览与文件路径，从入口挡住单次爆窗。
2. **规则微压缩（Microcompact）**：挂在每轮请求前的零模型成本热路径上，按内置工具白名单与近期保护窗，清除或通过协议遮罩隐藏过时的工具结果正文，不改动整体对话主线。
3. **上下文折叠（Context Collapse，门控演进）**：在窗口逼近高水位但尚未必须重写全历史前，先把较早的冗长交互段落折叠为更紧凑的投影视图，保留活跃文件与约束引用，尽量延后有损摘要。
4. **会话记忆异步外置（Session Memory，并行保底）**：不阻塞主循环，后台按 Token 增量定期将当前状态、任务规格、关键文件与踩坑教训提炼成结构化 Markdown 笔记落盘；发生全量压缩或跨会话恢复时，既可直接作为恢复锚点，条件满足时也能替代临时摘要调用。
5. **自动全量摘要与熔断（AutoCompact / Full Compact）**：多轮清理后仍触达绝对缓冲线（或用户手动执行 `/compact`）时，才发起一次单轮无工具的模型调用生成带边界标记的结构化摘要，并配连续失败熔断器兜底，防止异常时陷入重试循环。

整套管线的取舍始终一致：能靠入口落盘、纯规则清理和局部折叠解决的，绝不提前动用有损摘要。

---

## 可恢复清理

第一道防线的核心是在不调用模型、不损失事实的前提下，将历史中占空间最大的旧工具正文移出窗口。工程落地依次解决三个问题：**清理对象的判定、改写时的协议约束，以及兼顾前缀缓存的清理时机。**

### 清理对象与判定准则

一条旧工具结果能不能清出窗口，取决于两个正交判据：**是否改变了外部状态**，以及**之后重新获取的成本高不高** [1][3]。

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

这条划分背后有三条容易踩坑的工程细节：

- **写入回执不是噪音，而是幂等凭证**：清掉一次部署、发消息或修改文件的回执，模型就会以为动作没做过而再次发起重复写；因此上方红区一律保留事务号、提交哈希或目标路径，不参与清理。
- **Shell 工具不能按工具名一刀切**：同样是执行命令，`ls` 与 `git status` 属于最优先清理的廉价只读结果；`npm test` 产生的大日志应在源头收窄或落盘；`mv`、`rm`、`git commit` 必须按写入凭证留存；后台常驻进程（如 `dev server`）则只留进程号（PID）与最新状态，把历史输出写盘。
- **超大工具入参与历史图像同步治理**：历史膨胀不只来自工具返回结果——带有整文件正文的写文件工具入参，在旧轮次里同样可以按需替换为文件路径与摘要说明；历史截图、PDF 页面与二进制附件的 Token 密度极低且很少再被反复查看，进入全量压缩前应优先剥离图像本体，只保留文件名与简短描述。

### 协议约束与思考块联动

确定清理对象后，真正在消息数组里改写旧工具结果时，必须守住两条协议级约束：维持 `tool_use` 与 `tool_result` 的调用编号配对，并处理修改前文引发的思考块验签失效 [3][5]。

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

- **工具结果留壳换占位符**：绝不能把 `tool_result` 整条删除，而应保留 `tool_use` 并将正文替换为带结论与回查路径的短占位符 [3]：

```json
{
  "type": "tool_result",
  "tool_use_id": "call_123",
  "content": "[已清理正文：pytest 全部通过（退出码 0）；完整日志见 ./logs/pytest-123.log]"
}
```

- **思考块（Thinking）联动清除**：思考块既不参与调用配对也不具备可恢复路径，普通场景下可直接整段移除（只留在思考里、未写入正式回复或文件的结论下一轮就会消失）。但在前缀绑定签名协议（如 Claude 的 Preserved Thinking）下 [5]，改短早期工具结果会让后续带签名的思考块验签失败，客户端清理时必须**连同修改点之后的旧思考块一并移除**；如果平台提供服务端上下文编辑（Context Editing），客户端也可照发完整历史，改用声明式规则把工具与思考块清理交给服务端协同完成 [3][5]。

### 缓存账本与清理时机

前缀缓存要求从开头起严格逐字一致，这带来一个反直觉的账本现实：**「轻量中途清理」在缓存账本上往往并不轻。** 改短历史靠前位置的一条 50k Token 旧日志，会让排在它**之后**的 300k Token 全部缓存失效重算，失效量反而是清理量的数倍：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 404" role="img" aria-labelledby="cmp-t-cache cmp-d-cache">
			<title id="cmp-t-cache">中途轻清的缓存反亏账本与三种低损清理策略</title>
			<desc id="cmp-d-cache">四条左对齐的上下文 Token 磁带对比反例与三种缓存清理策略：第一轨展示靠前删掉 50k 旧日志导致后续 300k 已缓存历史全部失效重算，省小亏大；第二轨策略 A 展示攒够最小清理量后一次批量清理 180k，用一次重算换取多轮减负；第三轨策略 B 展示会话静置超过缓存有效期 TTL 后顺手替换最老可重取结果，边际缓存损失几乎为零；第四轨策略 C 展示依赖服务端协议支持的缓存遮罩，本地原文不动而由服务端在已建缓存视图内挖空旧槽位，后续已缓存历史继续命中。</desc>
			<text class="t-kicker t-bd" x="24" y="28">反例 · 靠前位置频繁小步轻清（清 50k 却击穿后面 300k，反亏）</text>
			<rect class="r-ok" x="24" y="42" width="120" height="38" rx="5"/>
			<text class="t-xs t-ok" x="84" y="65" text-anchor="middle">前缀命中 ✓</text>
			<rect class="r-bd" x="150" y="42" width="104" height="38" rx="5"/>
			<text class="t-xs t-b t-bd" x="202" y="65" text-anchor="middle">清 50k ✕</text>
			<rect class="r-bd-soft dash" x="260" y="42" width="448" height="38" rx="5"/>
			<text class="t-xs t-bd t-sb" x="484" y="65" text-anchor="middle">后续 300k 已缓存历史 · 全线失效按全价重算 Prefill</text>
			<text class="t-xs t-b t-bd" x="726" y="57">省 50k · 亏 300k</text>
			<text class="t-xs t-m" x="726" y="74">失效量 = 清理量 × 6</text>
			<line class="ln-soft dash" x1="24" y1="100" x2="896" y2="100"/>
			<text class="t-kicker t-ctx" x="24" y="126">策略 A · 攒够最小清理量 ΔT_min 再批量清（通用 · 摊薄重算差价）</text>
			<rect class="r-ok" x="24" y="140" width="120" height="38" rx="5"/>
			<text class="t-xs t-ok" x="84" y="163" text-anchor="middle">前缀命中 ✓</text>
			<rect class="r-exec" x="150" y="140" width="244" height="38" rx="5"/>
			<text class="t-xs t-b t-exec" x="272" y="163" text-anchor="middle">一次批量清掉多条旧正文（释放 180k）</text>
			<rect class="r-ctx" x="400" y="140" width="174" height="38" rx="5"/>
			<text class="t-xs t-ink" x="487" y="163" text-anchor="middle">仅重算近期轨迹</text>
			<rect class="r-ok dash" x="580" y="140" width="128" height="38" rx="5"/>
			<text class="t-xs t-ok t-sb" x="644" y="163" text-anchor="middle">腾出大块余量 ✓</text>
			<text class="t-xs t-b t-ctx" x="726" y="155">一次重算换多轮减负</text>
			<text class="t-xs t-m" x="726" y="172">提高阈值 · 降低频次</text>
			<line class="ln-soft dash" x1="24" y1="198" x2="896" y2="198"/>
			<text class="t-kicker t-ok" x="24" y="224">策略 B · 趁缓存自然过期（超 TTL）顺手清（通用 · 边际代价 ≈ 0）</text>
			<rect class="tok-muted dash" x="24" y="238" width="120" height="38" rx="5"/>
			<text class="t-xs t-m" x="84" y="261" text-anchor="middle">静置超 TTL</text>
			<rect class="r-ok" x="150" y="238" width="192" height="38" rx="5"/>
			<text class="t-xs t-b t-ok" x="246" y="261" text-anchor="middle">顺手替换最老可重取结果 ✓</text>
			<rect class="tok-muted dash" x="348" y="238" width="226" height="38" rx="5"/>
			<text class="t-xs t-m" x="461" y="261" text-anchor="middle">旧缓存本已过期 · 顺便重建</text>
			<rect class="r-ok" x="580" y="238" width="128" height="38" rx="5"/>
			<text class="t-xs t-ok t-b" x="644" y="261" text-anchor="middle">额外击穿 ≈ 0 ✓</text>
			<text class="t-xs t-b t-ok" x="726" y="253">冷路径最划算</text>
			<text class="t-xs t-m" x="726" y="270">无需特殊协议支持</text>
			<line class="ln-soft dash" x1="24" y1="296" x2="896" y2="296"/>
			<text class="t-kicker t-model" x="24" y="322">策略 C · 协议级热缓存遮罩（依赖服务端支持 · 如 Claude Code cache_edits）</text>
			<rect class="r-ok" x="24" y="336" width="120" height="38" rx="5"/>
			<text class="t-xs t-ok" x="84" y="359" text-anchor="middle">前缀命中 ✓</text>
			<rect class="r-model dash" x="150" y="336" width="176" height="38" rx="5"/>
			<text class="t-xs t-b t-model" x="238" y="359" text-anchor="middle">旧槽位 [cache_edits 挖空]</text>
			<rect class="r-ok" x="332" y="336" width="242" height="38" rx="5"/>
			<text class="t-xs t-ok t-sb" x="453" y="359" text-anchor="middle">后续已缓存历史 · 继续命中 ✓</text>
			<rect class="r-ctx" x="580" y="336" width="128" height="38" rx="5"/>
			<text class="t-xs t-ink" x="644" y="359" text-anchor="middle">本地原文一字不动</text>
			<text class="t-xs t-b t-model" x="726" y="351">高频清理不破前缀 ✓</text>
			<text class="t-xs t-m" x="726" y="368">需 API 协议层协同</text>
		</svg>
	</div>
	<figcaption>示意：靠前小步轻清易引发后段大面积缓存重算；工程上按是否具备服务端协议支持，对应批量清理、超 TTL 顺手清理与协议级缓存遮罩三种策略。</figcaption>
</figure>

围绕这笔缓存账本，工程上共有三种低损清理策略 [3][6]：

- **策略 A · 攒够最小清理量 $\Delta T_{\min}$ 再批量清**：不改缓存协议时，无论是客户端改写还是常规服务端上下文编辑，修改点之后的对话缓存都会重算；把触发线和批量门槛设高，攒够一大批再统一动手，让释放收益盖过重算差价，同时保留最近几轮原文不动。
- **策略 B · 趁缓存自然过期顺手清**：距上次请求已超过服务端缓存有效期（TTL）时，旧缓存本就会重算；此时顺手把最老的可重取结果替换成占位符（如 `[Old tool result content cleared]`），以近乎为零的边际代价轻装重建。
- **策略 C · 协议级热缓存遮罩（如 `cache_edits`）**：每轮请求前按内置工具白名单（Bash、Read、Grep、Glob、WebFetch、WebSearch、FileEdit、FileWrite 这 8 类，自定义 MCP 默认豁免）与近期保护窗（`keep_recent`）挑出旧结果；执行时本地消息数组一字不动，只随请求附带 `cache_edits` 字段，指示服务端在已建好的缓存视图里将对应槽位挖空而不触发前缀重写，同时通知本地缓存检测器预期读取量会下降，避免误报缓存断裂。

从工程取舍看，**策略 A** 通用但门槛调优麻烦且每次仍会重算后段前缀，**策略 C** 能在热缓存期高频清理却强依赖模型服务端协议支持。因此，同时掌控客户端与 API 的 **Claude Code** 组合使用了**策略 B（冷缓存超 TTL 占位替换）与策略 C（热缓存 `cache_edits` 遮罩）**；而只掌控客户端的常规 Harness 拿不到协议层能力，通常以策略 B 吃下最划算的空闲窗口，再用策略 A 在连续长会话中兜底。

无论采用哪一种策略，把清理或全量摘要时的重算范围锁死在对话区内，还需守住两条静态前缀习惯 [6]：

- **头部末尾单独打缓存断点**：在系统提示与工具定义末尾放一个独立缓存断点，确保对话区无论怎么清理或改写摘要，都不会牵连最前面庞大的静态前缀。
- **禁工具不改头部定义**：需要临时禁用某个工具时，不要直接从头部工具列表里删减，改在解码阶段遮蔽或由运行时拦截，保持头部字节序列始终不变。

---

## 全量摘要与续跑

当多轮清理之后活跃窗口仍持续逼近硬上限，系统进入第二道防线：用一次有损摘要压缩旧轨迹，再把关键运行态完整装配回清爽的新窗口。

### 触发阈值、落盘与护栏

全量摘要的触发阈值通常设为固定**绝对缓冲**，而不是窗口百分比：

$$T_{\text{trigger}} = W_{\text{eff}} - B_{\text{out}}$$

其中 $W_{\text{eff}}$ 是有效窗口上限，$B_{\text{out}}$ 是为下一轮推理、工具调用或生成摘要预留的固定输出余量。生成一次摘要所需的输出长度不会随窗口扩到 1M Token 而线性涨十倍；按固定百分比在大窗口上会白白浪费数十万可用空间，在小窗口上又容易预留不够直接触顶 [3]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 472" role="img" aria-labelledby="cmp-t-trigger cmp-d-trigger">
			<title id="cmp-t-trigger">固定绝对缓冲阈值对比与全量摘要触发落盘护栏链路</title>
			<desc id="cmp-d-trigger">上区右端对齐对比 128k 与 1M 窗口：固定绝对缓冲 B_out 在不同窗口保持恒定输出余量，而按固定 80% 比例在小窗口会侵占输出余量、在大窗口则白白浪费大片可用空间。下区展示自动水位、手动 /compact 与 HTTP 413 三路触发扇入压缩前落盘关口，先将长期决策、偏好与进度写入外部笔记，再进入带 tools=[] 禁递归护栏的全量摘要采样；成功进入四路续跑重装，失败进入连续失败熔断器，未达上限重试、触顶即截停保留现场。</desc>
			<defs>
				<marker id="cmp-ah-tf-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="cmp-ah-tf-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="cmp-ah-tf-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="26">01 · TRIGGER THRESHOLD · 为什么留固定绝对缓冲 B_out，而不是窗口百分比</text>
			<text class="t-xs t-b t-ink" x="632" y="45" text-anchor="end">统一按 80% 触发</text>
			<text class="t-xs t-bd t-sb" x="688" y="45" text-anchor="middle">小窗 W_eff</text>
			<text class="t-xs t-b t-ink" x="24" y="66">按固定比例（80%）触发的弊端：</text>
			<text class="t-xs t-m" x="24" y="84">同样大小的 B_out，在小窗装不下、在大窗剩太多</text>
			<text class="t-xs t-sb t-ink" x="444" y="76" text-anchor="end">小窗口（如 128k）</text>
			<rect class="r-ctx" x="456" y="56" width="180" height="32" rx="5"/>
			<text class="t-xs t-ink" x="546" y="76" text-anchor="middle">前 80% 历史</text>
			<rect class="r-ok" x="636" y="56" width="52" height="32" rx="4"/>
			<text class="t-xs t-ok t-sb" x="662" y="76" text-anchor="middle">20%</text>
			<rect class="r-bd" x="688" y="56" width="52" height="32" rx="4"/>
			<text class="t-xs t-bd t-b" x="714" y="76" text-anchor="middle">超出 ✕</text>
			<text class="t-xs t-bd t-sb" x="752" y="76">剩余 20% &lt; B_out，直接触顶</text>
			<path class="ln-bd" d="M636 92 V97 H740 V92"/>
			<text class="t-xs t-bd" x="688" y="110" text-anchor="middle">所需 B_out（撞穿小窗上限）</text>
			<text class="t-xs t-m" x="876" y="114" text-anchor="end">大窗 W_eff</text>
			<text class="t-xs t-sb t-ink" x="24" y="142">大窗口（如 1M）</text>
			<rect class="r-ctx" x="128" y="122" width="508" height="32" rx="5"/>
			<text class="t-xs t-ink" x="382" y="142" text-anchor="middle">前 80% 历史上下文</text>
			<rect class="r-ok" x="636" y="122" width="104" height="32" rx="5"/>
			<text class="t-xs t-ok t-b" x="688" y="142" text-anchor="middle">固定输出 B_out</text>
			<rect class="r-bd-soft dash" x="740" y="122" width="136" height="32" rx="5"/>
			<text class="t-xs t-bd" x="808" y="142" text-anchor="middle">浪费区（未用尽）</text>
			<line class="ln-ctx dash" x1="636" y1="49" x2="636" y2="91"/>
			<line class="ln-ctx dash" x1="636" y1="116" x2="636" y2="160"/>
			<line class="ln-bd" x1="688" y1="50" x2="688" y2="91"/>
			<line class="ln-soft dash" x1="876" y1="118" x2="876" y2="160"/>
			<text class="t-xs t-ok t-sb" x="688" y="173" text-anchor="middle">上下等宽的 B_out</text>
			<text class="t-xs t-bd" x="808" y="173" text-anchor="middle">白白空出大片空间</text>
			<line class="ln-soft dash" x1="24" y1="192" x2="896" y2="192"/>
			<text class="t-kicker" x="24" y="212">02 · TRIGGER, FLUSH &amp; GUARDRAILS · 先落盘保真，再在双护栏下执行有损摘要</text>
			<path class="ln" d="M216 258 C246 258 248 304 272 304" marker-end="url(#cmp-ah-tf-m)"/>
			<path class="ln" d="M216 320 H272" marker-end="url(#cmp-ah-tf-m)"/>
			<path class="ln-bd dash" d="M216 382 C246 382 248 336 272 336" marker-end="url(#cmp-ah-tf-bd)"/>
			<path class="ln dash" d="M350 354 V388" marker-end="url(#cmp-ah-tf-m)"/>
			<path class="ln" d="M424 320 H480" marker-end="url(#cmp-ah-tf-m)"/>
			<path class="ln-ok" d="M672 302 C704 302 704 264 732 264" marker-end="url(#cmp-ah-tf-ok)"/>
			<path class="ln-bd" d="M672 338 C704 338 704 364 732 364" marker-end="url(#cmp-ah-tf-bd)"/>
			<path class="ln dash" d="M760 404 V428 Q760 436 752 436 H586 Q578 436 578 428 V370" marker-end="url(#cmp-ah-tf-m)"/>
			<path class="ln-bd" d="M848 404 V426" marker-end="url(#cmp-ah-tf-bd)"/>
			<rect class="r-ctx" x="24" y="236" width="192" height="44" rx="7"/>
			<line class="ln-ctx dash" x1="34" y1="254" x2="54" y2="254"/>
			<path class="ln-ctx" d="M36 266 L44 258 L52 248"/>
			<text class="t-xs t-b t-ink" x="64" y="255">自动静默触发</text>
			<text class="t-xs t-m" x="64" y="271">触达 T_trigger，不打断</text>
			<rect class="r-user" x="24" y="298" width="192" height="44" rx="7"/>
			<circle class="r-user" cx="44" cy="314" r="4.5"/>
			<path class="r-user" d="M36 328 C36 321 52 321 52 328"/>
			<text class="t-xs t-b t-ink" x="64" y="317">手动触发 /compact</text>
			<text class="t-xs t-m" x="64" y="333">可附焦点定向保留</text>
			<rect class="r-bd-soft" x="24" y="360" width="192" height="44" rx="7"/>
			<path class="r-bd" d="M44 371 L53 389 H35 Z"/>
			<line class="ln-bd" x1="44" y1="377" x2="44" y2="383"/>
			<circle class="f-bd" cx="44" cy="386" r="1.1"/>
			<text class="t-xs t-b t-bd" x="64" y="379">HTTP 413 紧急抢救</text>
			<text class="t-xs t-m" x="64" y="395">Prompt Too Long 兜底</text>
			<rect class="r-obs" x="276" y="286" width="148" height="68" rx="8"/>
			<text class="t-s t-b t-ink" x="350" y="314" text-anchor="middle">压缩前落盘</text>
			<text class="t-xs t-obs" x="350" y="334" text-anchor="middle">Pre-Compaction Flush</text>
			<text class="t-xs t-m" x="360" y="376">写入长期事实</text>
			<path class="r-ctx" d="M294 394 H316 L324 402 V436 H294 Z"/>
			<path class="ln-soft" d="M316 394 V402 H324"/>
			<line class="ln-soft" x1="300" y1="410" x2="318" y2="410"/>
			<line class="ln-soft" x1="300" y1="418" x2="318" y2="418"/>
			<line class="ln-soft" x1="300" y1="426" x2="314" y2="426"/>
			<text class="t-xs t-b t-ink" x="334" y="412">外部笔记 / 记忆文件</text>
			<text class="t-xs t-m" x="334" y="429">决策 · 偏好 · 阶段进度</text>
			<rect class="r-model" x="484" y="274" width="188" height="92" rx="10"/>
			<text class="t-s t-b t-model" x="578" y="302" text-anchor="middle">全量摘要采样</text>
			<text class="t-xs t-m" x="578" y="320" text-anchor="middle">单次无工具模型调用</text>
			<rect class="r-wn" x="498" y="332" width="160" height="24" rx="12"/>
			<text class="t-xs t-wn t-sb" x="578" y="348" text-anchor="middle">护栏 1：tools=[] 禁递归</text>
			<text class="t-xs t-ok t-sb" x="702" y="256" text-anchor="middle">成功 ✓</text>
			<rect class="r-ok" x="736" y="238" width="160" height="52" rx="8"/>
			<text class="t-xs t-b t-ok" x="816" y="260" text-anchor="middle">四路续跑重装</text>
			<text class="t-xs t-m" x="816" y="278" text-anchor="middle">清爽新窗继续执行</text>
			<text class="t-xs t-bd t-sb" x="702" y="376" text-anchor="middle">失败 ✕</text>
			<rect class="r-bd-soft" x="736" y="328" width="160" height="76" rx="8"/>
			<text class="t-xs t-b t-bd" x="816" y="348" text-anchor="middle">护栏 2：失败熔断器</text>
			<rect class="r-bd" x="757" y="356" width="34" height="20" rx="4"/>
			<text class="t-xs t-b t-bd" x="774" y="370" text-anchor="middle">✕</text>
			<rect class="r-bd" x="799" y="356" width="34" height="20" rx="4"/>
			<text class="t-xs t-b t-bd" x="816" y="370" text-anchor="middle">✕</text>
			<rect class="r-bd" x="841" y="356" width="34" height="20" rx="4"/>
			<text class="t-xs t-b t-bd" x="858" y="370" text-anchor="middle">✕</text>
			<text class="t-xs t-m" x="816" y="394" text-anchor="middle">连续触顶即停试</text>
			<text class="t-xs t-m" x="669" y="454" text-anchor="middle">未达上限重试</text>
			<text class="t-xs t-bd t-sb" x="848" y="446" text-anchor="middle">熔断停试 · 保留现场</text>
		</svg>
	</div>
	<figcaption>示意：固定绝对缓冲保证不同窗口都留出恰当的输出余量；三路触发进入摘要前先落盘长期事实，并靠禁用工具与失败熔断防止递归和重试风暴。</figcaption>
</figure>

工程落地时，先按场景承接五类触发入口：

| 触发入口 | 触发条件 | 核心作用 |
| --- | --- | --- |
| **自动水位触发** | 活跃上下文触达 $T_{\text{trigger}}$ | 默认主路径，静默压缩不打断长任务 |
| **用户手动触发** | 执行 `/compact`（可附焦点）或 `/autocompact` 调阈值 | 按需提前收束，定向保留指定模块的排查细节 |
| **空闲窗口触发** | 会话超一定体积且长时间静置 | 趁缓存已过期顺手压缩，边际缓存代价最低 |
| **模型自主触发** | 封装为压缩工具，由模型在子任务收尾后调用 | 选在结论已落盘的干净节点主动触发，再由缓冲线兜底 |
| **超限抢救触发** | 单轮涌入超大内容触发 `HTTP 413`（Prompt Too Long） | 截断头部后执行紧急压缩，防止会话直接中断 |

无论哪路触发，真正执行摘要前后必须守住三道关口：

- **切点对齐完整回合**：切点绝不能落在 `tool_use` 与 `tool_result` 之间，也不能从中间劈开尚未收敛的工具调用循环，避免新窗口带着残缺调用链续跑。
- **压缩前先落盘（Pre-Compaction Flush）**：在执行有损摘要前，先将尚未固化的长期决策、用户偏好与阶段进度写回外部笔记或记忆文件，确保关键事实独立留档 [1][3]。
- **单轮禁工具与失败熔断**：摘要采样必须单轮封顶且禁用全部工具（如 Claude Code 派生共享前缀的摘要调用并强制 `maxTurns=1`）。线上实测表明，即便强模型在共享前缀下仍有约 2%–3% 的概率惯性调工具，被拒后会返回空文本导致压缩失败；因此必须同步配连续失败熔断器（如连败 3 次即停用自动压缩并告警），防止重试风暴空耗额度。

### 摘要策略与四路恢复

客户端摘要方案的核心是把旧历史压缩为高信噪比的可读摘要，按组织方式分为三档：

| 摘要写法 | 做法 | 效果与短板 |
| --- | --- | --- |
| 逐条独立摘要 | 每条消息或工具结果各自压缩 | 跨条目重复保留相同背景，去重效率低 |
| 合并摘要 | 多段历史合在一起总结 | 去重较好，但不知道下一步目标，易误压关键线索 |
| **定向摘要（推荐）** | 传入当前目标与已有进展，只留支撑证据、已改对象与缺口 | 最高压缩比下保住续跑所需的关键细节 |

以 **Claude Code** 为代表的客户端路线，全量压缩后能让 Agent 无缝续跑的关键不是一段孤立总结，而是产出带明确**压缩边界标记**的结构化摘要（固定涵盖原始需求与意图、核心技术概念、涉及文件与代码段、报错与修复、待办与下一步等分节），再**把不同性质的状态拆成四条独立通道重新装配**，避免所有信息都挤进同一段自然语言摘要里一起衰减：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 330" role="img" aria-labelledby="cmp-t-resume cmp-d-resume">
			<title id="cmp-t-resume">全量压缩后的四路分通道续跑装配</title>
			<desc id="cmp-d-resume">左侧为逼近上限的旧会话长轨迹，经中间压缩边界切开后，按前缀缓存从稳定到动态的顺序通过四条独立通道装配进右侧清爽的新上下文窗口：通道一从磁盘直接重读最新系统规则文件而不经摘要转述；通道二将旧轨迹先在 analysis 草稿块梳理再剥离草稿、仅把结构化 summary 与原需求和日志路径注入；通道三按固定预算重挂近期活跃文件与已激活技能开头硬约束；通道四由运行时注入运行中子 Agent 与后台任务状态附件，防止压缩后失忆重复派发。</desc>
			<defs>
				<marker id="cmp-ah-r-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="cmp-ah-r-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="28">OLD WINDOW · 满载旧轨迹</text>
			<text class="t-kicker t-model" x="224" y="28">FOUR PARALLEL CHANNELS · 按前缀顺序四路重装</text>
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
			<text class="t-xs t-bd t-sb" x="96" y="212" text-anchor="middle">触达摘要线</text>
			<text class="t-xs t-m" x="96" y="274" text-anchor="middle">全文落盘留档</text>
			<path class="r-ctx" d="M234 52H256L264 60V94H234Z"/>
			<path class="ln-soft" d="M256 52V60H264"/>
			<path class="ln" d="M270 73H384" marker-end="url(#cmp-ah-r-m)"/>
			<rect class="r-ctx" x="390" y="48" width="246" height="50" rx="7"/>
			<text class="t-xs t-b t-ink" x="513" y="69" text-anchor="middle">① 系统提示与根规则（磁盘直读）</text>
			<text class="t-xs t-m" x="513" y="87" text-anchor="middle">绝不经摘要转述 · 硬约束跨压缩不走样</text>
			<path class="ln-model" d="M168 139H228" marker-end="url(#cmp-ah-r-mod)"/>
			<rect class="tok-muted dash" x="234" y="116" width="112" height="46" rx="6"/>
			<text class="t-xs t-mono t-m" x="290" y="136" text-anchor="middle">&lt;analysis&gt;</text>
			<text class="t-xs t-m" x="290" y="152" text-anchor="middle">草稿梳理后剥离</text>
			<path class="ln-model" d="M350 139H384" marker-end="url(#cmp-ah-r-mod)"/>
			<rect class="r-model" x="390" y="112" width="246" height="54" rx="7"/>
			<text class="t-xs t-b t-model" x="513" y="134" text-anchor="middle">② 结构化 &lt;summary&gt; 本体</text>
			<text class="t-xs t-m" x="513" y="153" text-anchor="middle">原需求逐字保留 · 改动/报错 · 日志路径</text>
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
			<path class="ln" d="M642 73C672 73 676 112 704 112" marker-end="url(#cmp-ah-r-m)"/>
			<path class="ln-model" d="M642 139C672 139 676 142 704 142" marker-end="url(#cmp-ah-r-mod)"/>
			<path class="ln" d="M642 205C672 205 676 172 704 172" marker-end="url(#cmp-ah-r-m)"/>
			<path class="ln" d="M642 269C676 269 678 202 704 202" marker-end="url(#cmp-ah-r-m)"/>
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
	<figcaption>示意：按前缀缓存从稳定到动态的顺序拆离重装规则、摘要、活跃文件与子任务状态，既保住稳定前缀命中，也防止多轮压缩后约束走样或重复派活。</figcaption>
</figure>

四条通道各自解决一类靠纯摘要兜不住的失真：

| 通道 | 重装做法 | 解决的失真 |
| --- | --- | --- |
| **① 系统规则与指令** | 排在最前保持前缀稳定，每次从磁盘原文直读 `CLAUDE.md` / `AGENTS.md`、自动记忆与安全红线，绝不经模型转述 | 防止两三轮压缩后核心约束被越写越淡 |
| **② 定向摘要本体** | 先在临时 `<analysis>` 块按时间线梳理需求、改动与报错，落盘前剥离草稿，只注入结构化 `<summary>`、用户原话逐字引文与日志路径 | 兼顾高召回率，不让草稿浪费后续窗口 |
| **③ 活跃文件与技能** | 按固定预算重读正在编辑的核心文件片段，并重挂已激活技能（通常只保留头部预算，关键边界须写在技能开头） | 避免刚压缩完就重复翻找或丢掉技能红线 |
| **④ 子 Agent 与后台任务** | 由运行时直接拼出运行中与待验收异步任务的最新状态附件挂入新窗口 | 不指望摘要记牢异步进度，防止压缩后重复派发 |

压缩清空旧历史后，模型本身并不知道刚才发生过压缩，只看得到 Harness 拼出来送入新窗口的第一条**续跑消息**。一条稳妥的自动续跑消息通常包含首尾三处约束：

```text
本会话承接自上一轮因上下文受限压缩后的任务，以下为前半段摘要：
<summary> ...（目标、已改文件、报错与当前进度）... </summary>
如需压缩前的精确代码行号或报错原文，可按路径读取完整记录：./sessions/123.jsonl
无需向用户确认或反问，请直接从上述中断处继续执行。
```

- **开头明示承接关系**：第一句点明这是压缩后的续跑，防止模型把摘要当成新贴的背景资料而礼貌反问需求。
- **末尾附完整日志路径**：附上磁盘原始记录路径，摘要压掉精确行号或报错堆栈时可随时按路径回查，不必凭记忆猜测。
- **自动模式禁止反问**：手动 `/compact` 可停下来等用户指示，但自动静默压缩发生在无人值守中途，必须在末尾要求直接续做，防止确认问句把长任务卡停。

除客户端明文摘要外，**Codex** 走了另一条**服务端原生压缩**路线，两条路线的核心差异如下 [4][7]：

| 对比维度 | 客户端明文摘要（Claude Code） | 服务端原生压缩（Codex） |
| --- | --- | --- |
| **产出与状态保真** | 可读的结构化 Markdown / XML 摘要；仅压缩可见文本，无法保留模型内部推理状态 | 通过独立接口或内联阈值触发，连同旧历史、工具轨迹与隐藏推理状态一起打包成不透明加密块（`encrypted_content`）；客户端保留逐字原话与初始规则、末尾传回该块即可丢弃更早消息，天然兼容零数据留存（`store=false`） |
| **多轮压缩表现** | 靠 Prompt 软约束重写，多轮后容易逐渐变胖并出现转述失真 | 再次压缩时将旧加密块与新轨迹送回专门训练过的服务端模型重新编码，多轮后体积几乎恒定 |
| **透明性与适用边界** | 可人工审阅、定点修正，跨模型通用，便于打通本地磁盘记忆 | 加密块完全不透明、无法审阅或手工修正，且强绑定特定平台接口；切到非原生支持模型时须回退到本地明文摘要 |

### 压缩退化边界与分阶段交接

即便四路恢复做齐，有损压缩依然受五条现实边界与工程坑约束：

| 边界与坑点 | 根因与后果 | 应对做法 |
| --- | --- | --- |
| **摘要换用弱模型** [1][6] | 为省摘要费切去弱模型易漏掉边界条件，且换模型无法复用原前缀缓存，综合成本往往不降反升 | 重要长任务坚持用同档主模型生成摘要 |
| **层叠摘要掉分辨率** | 每多压缩一轮，文本里「转述的转述」就多一层，早期细节持续模糊 | 摘要内区分**只追加的已确认事实区**与**可原地改写的当前进展块**，二次压缩优先增量修订、不动用户原话与已核验结论；最终交付必须回到 `git diff`、单测输出或真实磁盘核对 |
| **慎用强压的三类场景** | 同时对照多份原文逐字核对、跨轮维持大量精确数值或配置项、大量调用服务端工具致客户端 Token 估算失准，频繁强压易引发反复重读或静默丢数 | 将精确数据落盘或交由独立子窗口承载，减少主窗口强压 |
| **计费口径漏算** | 全量摘要本身是一次额外模型采样，部分平台顶层返回的 Token 用量不包含服务端压缩迭代 | 成本审计必须按迭代明细汇总，不能只看顶层汇总字段 |
| **自定义提示词全量覆写** | 自定义压缩提示词通常是全量替换而非追加，易把「逐字留原话、禁止调工具、按分节输出」等默认护栏一并冲掉 | 覆写默认模板时必须显式补回上述全部护栏 |

当一条长任务清晰地跨越自然阶段（例如排查定案完毕、转入另一模块施工）时，**带着磁盘上的结构化交接笔记重开一个干净窗口**，往往比背着两三层层叠摘要继续硬撑更稳妥 [2]——前者用外部工件保住确定性，后者只负责延续同一阶段内尚未收尾的连续推理。同时，新一代模型的长程稳定性持续提升、临近上限的焦虑倾向也在减弱，升级模型后应定期复审早期写死的强制重置规则，把不再必要的硬切逻辑精简掉 [2]。

---

## 参考文献

- [1] [Anthropic：Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)：工具结果清理、可恢复压缩、结构化笔记与阶段摘要实践。
- [2] [Anthropic：Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)：长程任务中的 Context Anxiety、跨窗口状态交接与随模型演进精简 Harness 的经验。
- [3] [Anthropic：Context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing)：服务端工具结果清理、保留最近条数、最小清理量门槛与思考块清理机制。
- [4] [OpenAI：Conversations and compaction](https://developers.openai.com/api/docs/guides/conversation-state)：长会话状态管理、自动压缩触发与结构化续跑实践。
- [5] [Anthropic：Building with extended thinking](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)：多轮工具循环中的思考块加密签名、前缀校验与保留规则。
- [6] [Anthropic：Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)：前缀严格匹配规则、断点位置与修改历史导致的缓存重算代价。
- [7] [OpenAI：Compaction](https://developers.openai.com/api/docs/guides/compaction)：OpenAI Responses API 独立压缩接口 `/responses/compact`、服务端自动压缩 `context_management` 与不透明加密压缩块机制。
