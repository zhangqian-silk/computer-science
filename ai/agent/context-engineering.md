---
pageClass: cs-article
---

# 上下文工程

大语言模型（LLM）本身不保存跨轮任务状态：当次请求没送进去的历史记录、文件内容和工具输出，模型一概看不到。上下文工程（Context Engineering）解决的正是这样一个持续筛选与动态组装问题：**当任务状态留在模型之外的存储里，每一轮推理前究竟该把哪组最小、高信息密度的 Token 送进有限窗口，执行完工具后又该把哪些新事实写回外部状态。**

把模型第 $k$ 轮实际看到的上下文记作 $C_k$，它由窗口外的全量状态 $\mathcal{S}_k$、当前目标 $g$ 与本轮新事件 $e_k$ 按需筛选组装而成：

$$C_k = \Pi\!\left(\mathcal{S}_k,\, g,\, e_k\right), \qquad \lvert C_k \rvert + T_{\text{gen}} \le W$$

其中 $W$ 是模型的上下文窗口上限，$T_{\text{gen}}$ 是为本轮推理与回复预留的输出预算。注意「最小高信息密度集合」不等于「越短越好」：该给的依据一点不能少，该砍的噪音一点不能留 [1]。上下文工程与 Prompt 工程是包含与演进关系：单轮问答里写好系统提示几乎就是全部，多轮 Agent 循环里系统提示往往只占很小比例，真正的重心是随步数膨胀的动态知识与累积轨迹。

---

## 窗口硬约束

把单次请求送进模型的全部内容拆开，按在窗口中的排布位置与跨轮变化规律，归为**静态指令、动态知识与技能、动态累积轨迹**三类共八个组成部分（其中 Skill 的目录清单常驻静态前缀，命中后的正文按需追加进动态区）：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 392" role="img" aria-labelledby="ce-t-anatomy ce-d-anatomy">
			<title id="ce-t-anatomy">上下文窗口八大组成部分与跨轮变化特征</title>
			<desc id="ce-d-anatomy">上方以一条从左到右延伸至窗口上限 W 的上下文窗口水平剖面条展示真实位置分布：最左侧静态前缀区依次排布系统提示、工具与 MCP 定义、Skill 目录清单与少样本示例，跨轮固定以命中 KV Cache；中段动态按需区按轮注入命中的 Skill 正文、检索知识与记忆；右侧动态累积区包含随步数膨胀的消息历史与最易顶满窗口的工具返回值，紧邻输出预留 T_gen 与窗口上限 W。下方三栏与上方三段精准对位，分别列出八个部分的核心管理方式，并标出动态累积区为线上事故高发区。</desc>
			<defs>
				<marker id="ce-ah-an-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="28" y="26">01 · 静态前缀（跨轮固定 · 命中缓存）</text>
			<text class="t-kicker t-obs" x="336" y="26">02 · 动态按需（规模受控）</text>
			<text class="t-kicker t-bd" x="596" y="26">03 · 动态累积（随步膨胀）</text>
			<path class="ln-ctx" d="M28 46V38H320V46"/>
			<path class="ln-obs" d="M332 46V38H580V46"/>
			<path class="ln-exec" d="M592 46V38H808V46"/>
			<line class="ln-soft dash" x1="896" y1="32" x2="896" y2="114"/>
			<text class="t-xs t-m" x="896" y="24" text-anchor="end">上限 W</text>
			<rect class="r-ctx-hi" x="28" y="54" width="70" height="44" rx="6"/>
			<text class="t-xs t-b t-ink" x="63" y="74" text-anchor="middle">系统提示</text>
			<text class="t-xs t-mono t-ctx" x="63" y="90" text-anchor="middle">Prompt</text>
			<rect class="r-ctx" x="102" y="54" width="72" height="44" rx="6"/>
			<text class="t-xs t-b t-ink" x="138" y="74" text-anchor="middle">工具定义</text>
			<text class="t-xs t-mono t-m" x="138" y="90" text-anchor="middle">Tools/MCP</text>
			<rect class="r-ctx" x="178" y="54" width="72" height="44" rx="6"/>
			<text class="t-xs t-b t-ink" x="214" y="74" text-anchor="middle">Skill 目录</text>
			<text class="t-xs t-mono t-ctx" x="214" y="90" text-anchor="middle">L1 清单</text>
			<rect class="r-ctx" x="254" y="54" width="66" height="44" rx="6"/>
			<text class="t-xs t-b t-ink" x="287" y="74" text-anchor="middle">少样本</text>
			<text class="t-xs t-mono t-m" x="287" y="90" text-anchor="middle">Few-Shot</text>
			<rect class="r-obs" x="332" y="54" width="84" height="44" rx="6"/>
			<text class="t-xs t-b t-ink" x="374" y="74" text-anchor="middle">Skill 正文</text>
			<text class="t-xs t-mono t-obs" x="374" y="90" text-anchor="middle">L2/L3 按需</text>
			<rect class="r-obs" x="420" y="54" width="84" height="44" rx="6"/>
			<text class="t-xs t-b t-ink" x="462" y="74" text-anchor="middle">检索知识</text>
			<text class="t-xs t-mono t-m" x="462" y="90" text-anchor="middle">Knowledge</text>
			<rect class="r-obs" x="508" y="54" width="72" height="44" rx="6"/>
			<text class="t-xs t-b t-ink" x="544" y="74" text-anchor="middle">记忆</text>
			<text class="t-xs t-mono t-m" x="544" y="90" text-anchor="middle">Memory</text>
			<rect class="r-exec" x="592" y="54" width="88" height="44" rx="6"/>
			<text class="t-xs t-b t-ink" x="636" y="74" text-anchor="middle">消息历史</text>
			<text class="t-xs t-mono t-m" x="636" y="90" text-anchor="middle">Messages</text>
			<rect class="r-bd" x="684" y="54" width="124" height="44" rx="6"/>
			<text class="t-xs t-b t-bd" x="746" y="74" text-anchor="middle">工具返回值 ⚠</text>
			<text class="t-xs t-mono t-m" x="746" y="90" text-anchor="middle">Observations</text>
			<path class="ln-bd" d="M810 76H828" marker-end="url(#ce-ah-an-bd)"/>
			<rect class="tok dash" x="832" y="54" width="58" height="44" rx="6"/>
			<text class="t-xs t-m" x="861" y="73" text-anchor="middle">输出预留</text>
			<text class="t-xs t-mono t-m" x="861" y="89" text-anchor="middle">T_gen</text>
			<text class="t-xs t-ok t-sb" x="174" y="116" text-anchor="middle">稳定前缀 · 跨轮命中 KV Cache ✓</text>
			<text class="t-xs t-obs" x="456" y="116" text-anchor="middle">每轮筛选或命中后注入</text>
			<text class="t-xs t-bd t-sb" x="700" y="116" text-anchor="middle">单调膨胀 · 挤压窗口上限</text>
			<rect class="zone-subtle" x="24" y="140" width="280" height="232" rx="10"/>
			<circle class="f-in" cx="42" cy="166" r="4"/>
			<text class="t-xs t-b t-ink" x="54" y="170">系统提示（System Prompt）</text>
			<text class="t-xs t-m" x="54" y="187">结构化分节，写到恰当抽象层级</text>
			<circle class="f-in" cx="42" cy="218" r="4"/>
			<text class="t-xs t-b t-ink" x="54" y="222">工具定义（Tools / MCP）</text>
			<text class="t-xs t-m" x="54" y="239">裁出最小可用集，多工具按需加载</text>
			<circle class="f-in" cx="42" cy="270" r="4"/>
			<text class="t-xs t-b t-ink" x="54" y="274">Skill 目录清单（L1）</text>
			<text class="t-xs t-m" x="54" y="291">只常驻极简元数据，控在 15–30 个</text>
			<circle class="f-in" cx="42" cy="322" r="4"/>
			<text class="t-xs t-b t-ink" x="54" y="326">少样本示例（Few-Shot）</text>
			<text class="t-xs t-m" x="54" y="343">选典型多样范例，不堆砌边界清单</text>
			<rect class="zone-subtle" x="330" y="140" width="256" height="232" rx="10"/>
			<circle class="f-obs" cx="348" cy="166" r="4"/>
			<text class="t-xs t-b t-ink" x="360" y="170">Skill 正文与参考（L2 / L3）</text>
			<text class="t-xs t-m" x="360" y="187">命中后按需展开，不改写静态前缀</text>
			<text class="t-xs t-m" x="360" y="204">附带脚本沙箱直跑，源码零占窗</text>
			<circle class="f-obs" cx="348" cy="240" r="4"/>
			<text class="t-xs t-b t-ink" x="360" y="244">检索到的知识（Knowledge）</text>
			<text class="t-xs t-m" x="360" y="261">高频预装与按需检索结合</text>
			<text class="t-xs t-m" x="360" y="278">进窗前先过权限过滤与重排</text>
			<circle class="f-obs" cx="348" cy="314" r="4"/>
			<text class="t-xs t-b t-ink" x="360" y="318">记忆（Memory）</text>
			<text class="t-xs t-m" x="360" y="335">常驻高频画像，长尾按主体召回</text>
			<text class="t-xs t-m" x="360" y="352">控制规模，避免陈旧偏好污染</text>
			<rect class="zone-subtle" x="614" y="140" width="282" height="232" rx="10"/>
			<circle class="f-exec" cx="632" cy="166" r="4"/>
			<text class="t-xs t-b t-ink" x="644" y="170">消息历史（Messages）</text>
			<text class="t-xs t-m" x="644" y="187">随轮次单调膨胀，易稀释中段注意力</text>
			<text class="t-xs t-m" x="644" y="204">管理：阶段摘要、裁剪与目标复述</text>
			<circle class="f-bd" cx="632" cy="242" r="4"/>
			<text class="t-xs t-b t-bd" x="644" y="246">工具返回值（Observations）</text>
			<text class="t-xs t-m" x="644" y="263">最易失控：单份日志或网页即可顶满</text>
			<text class="t-xs t-m" x="644" y="280">管理：源头分页、清旧结果、大产物落盘</text>
			<rect class="r-bd-soft" x="630" y="308" width="250" height="46" rx="7"/>
			<text class="t-xs t-b t-bd" x="755" y="327" text-anchor="middle">线上绝大多数上下文事故出在这里</text>
			<text class="t-xs t-m" x="755" y="344" text-anchor="middle">窗口再大也挡不住日志灌满与轨迹污染</text>
		</svg>
	</div>
	<figcaption>示意：上下文窗口按位置与跨轮变化分为静态前缀、动态按需与动态累积三区，Skill 跨越前缀清单与按需正文两处，右侧累积区是失控高发带。</figcaption>
</figure>

面对不断膨胀的累积区，常有人问：「窗口都已经扩到百万 Token 了，还有必要折腾上下文工程吗？」答案是绕不开**模型质量、系统成本、状态信噪比**三道硬边界：

1. **模型质量边界（注意力稀释与召回退化）**：自注意力让 $n$ 个 Token 两两交互，产生 $O(n^2)$ 对关系；序列越长注意力越分散，且长序列训练样本更稀缺，导致模型提取中段细节的能力随长度下滑（Context Rot / Lost in the Middle）[2]。资料塞进窗口，不等于模型能真正用上。
2. **系统成本边界（输入算力与首字延迟）**：多步长任务每轮都在尾部追加新轨迹，在长程编码或调研类 Agent 实测中，输入输出比可达 $100:1$ 量级，账单与延迟几乎全卡在 Prefill 阶段；前缀缓存命中与否，单价可差一个数量级 [3]。
3. **状态信噪比边界（信息污染与口径冲突）**：多轮试错中错误推测、过期规则、重复日志与互相矛盾的口径会一起沉积下来。**窗口变大只能容纳更多内容，却解决不了内部信息彼此冲突。**

---

## 外部状态边界

单轮问答不需要复杂状态管理；一旦 Agent 需要查文件、跑测试、等反馈并连续推进多步，就会形成持续循环：从外部状态组装本轮上下文，交由模型推理决策，由运行时执行工具并回写观察，再重新组装下一轮输入。

### 四类持久源

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 336" role="img" aria-labelledby="ce-t-loop ce-d-loop">
			<title id="ce-t-loop">外部持久状态与本轮上下文组装闭环</title>
			<desc id="ce-d-loop">左侧以雾蓝文档、青绿圆柱库、暖橙事件磁带与文件夹区分窗口外四类持久源（静态指令与技能库、记忆与领域知识库、完整消息与执行轨迹、落盘大产物与工具日志），与上图的静态前缀、动态按需、动态累积三色语义一一呼应；经四条等距平滑曲线汇入中间的权限、时效与预算筛选漏斗，组装为本轮上下文 C_k（含 01 静态前缀、02 动态按需、03 动态累积与本轮新事件）送入右侧推理与执行引擎，执行新观测沿底部虚线写回外部状态进入下一轮。</desc>
			<defs>
				<marker id="ce-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ce-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ce-ah-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ce-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="28">EXTERNAL STATE · 窗口外全量状态 Sₖ</text>
			<text class="t-kicker t-ctx" x="531" y="28" text-anchor="middle">ACTIVE CONTEXT · 本轮上下文 Cₖ</text>
			<text class="t-kicker" x="884" y="28" text-anchor="end">MODEL &amp; RUNTIME</text>
			<line class="ln-soft dash" x1="232" y1="44" x2="232" y2="264"/>
			<line class="ln-soft dash" x1="676" y1="44" x2="676" y2="264"/>
			<path class="ln-ctx" d="M244 74C278 74 282 118 316 118" marker-end="url(#ce-ah-ctx)"/>
			<path class="ln-obs" d="M244 132C278 132 282 138 316 138" marker-end="url(#ce-ah-obs)"/>
			<path class="ln-exec" d="M244 190C278 190 282 158 316 158" marker-end="url(#ce-ah-exec)"/>
			<path class="ln dash" d="M244 244C280 244 282 178 316 178" marker-end="url(#ce-ah-m)"/>
			<path class="ln-ctx" d="M376 148H410" marker-end="url(#ce-ah-ctx)"/>
			<path class="ln-ctx" d="M648 148H704" marker-end="url(#ce-ah-ctx)"/>
			<path class="ln" d="M796 116V86" marker-end="url(#ce-ah-m)"/>
			<path class="ln-exec" d="M796 180V206" marker-end="url(#ce-ah-exec)"/>
			<path class="ln dash" d="M796 258V296Q796 306 786 306H650"/>
			<path class="ln dash" d="M314 306H134Q124 306 124 296V270" marker-end="url(#ce-ah-m)"/>
			<path class="r-ctx" d="M26 54H48L56 62V92H26Z"/>
			<path class="ln-soft" d="M48 54V62H56"/>
			<text class="t-s t-b" x="68" y="71">静态指令与技能库</text>
			<text class="t-xs t-m" x="68" y="88">Prompt · Tools · Skills</text>
			<path class="r-obs" d="M24 120V142C24 145.5 32 148 41 148C50 148 58 145.5 58 142V120Z"/>
			<ellipse class="r-obs" cx="41" cy="120" rx="17" ry="5.2"/>
			<text class="t-s t-b" x="68" y="129">记忆与领域知识库</text>
			<text class="t-xs t-m" x="68" y="146">Memory · 版本化知识</text>
			<rect class="r-exec" x="22" y="176" width="12" height="22" rx="2"/>
			<rect class="r-exec" x="36" y="176" width="12" height="22" rx="2"/>
			<rect class="r-exec" x="50" y="176" width="12" height="22" rx="2"/>
			<text class="t-s t-b" x="68" y="187">完整消息与执行轨迹</text>
			<text class="t-xs t-m" x="68" y="204">Messages · 只追加日志</text>
			<g transform="translate(28 226)">
				<path class="ico ico-exec" d="M2 5.5A1.5 1.5 0 0 1 3.5 4H9.5L11.5 6.5H22A1.5 1.5 0 0 1 23.5 8V17A1.5 1.5 0 0 1 22 18.5H3.5A1.5 1.5 0 0 1 2 17Z"/>
			</g>
			<text class="t-s t-b" x="68" y="239">落盘大产物与工具日志</text>
			<text class="t-xs t-m" x="68" y="256">Observations · 按路径读</text>
			<path class="r-obs" d="M320 100L376 120V176L320 196Z"/>
			<text class="t-s t-b t-ink" x="347" y="144" text-anchor="middle">筛选</text>
			<text class="t-xs t-math t-obs" x="347" y="162" text-anchor="middle">Π</text>
			<text class="t-xs t-m" x="348" y="222" text-anchor="middle">权限 · 时效 · 预算</text>
			<rect class="zone" x="414" y="60" width="234" height="176" rx="10"/>
			<text class="t-xs t-ctx t-sb" x="531" y="82" text-anchor="middle">受限窗口内的本轮输入</text>
			<rect class="tok-hi" x="426" y="94" width="210" height="26" rx="4"/>
			<text class="t-xs t-ink" x="531" y="111" text-anchor="middle">01 静态前缀：规则 · 工具 · Skill 目录</text>
			<rect class="r-obs" x="426" y="126" width="210" height="26" rx="4"/>
			<text class="t-xs t-ink" x="531" y="143" text-anchor="middle">02 动态按需：Skill 正文 · 知识 · 记忆</text>
			<rect class="tok-exec" x="426" y="158" width="210" height="26" rx="4"/>
			<text class="t-xs t-ink" x="531" y="175" text-anchor="middle">03 动态累积：裁剪历史 · 工具摘要</text>
			<rect class="r-user" x="426" y="190" width="210" height="26" rx="4"/>
			<text class="t-xs t-ink t-sb" x="531" y="207" text-anchor="middle">本轮新事件与最新观测 eₖ</text>
			<rect class="r-ok" x="728" y="46" width="136" height="36" rx="18"/>
			<text class="t-s t-b t-ok" x="796" y="69" text-anchor="middle">直接回复交付</text>
			<rect class="r-model" x="708" y="116" width="176" height="64" rx="10"/>
			<text class="t-s t-b t-ink" x="796" y="144" text-anchor="middle">LLM 条件推理</text>
			<text class="t-xs t-m" x="796" y="164" text-anchor="middle">仅看见当轮组装结果 Cₖ</text>
			<rect class="r-exec" x="708" y="210" width="176" height="48" rx="7"/>
			<line class="r-exec-line" x1="708" y1="222" x2="884" y2="222"/>
			<circle class="f-bd" cx="717" cy="216" r="1.7"/>
			<circle class="f-wn" cx="723.5" cy="216" r="1.7"/>
			<circle class="f-ok" cx="730" cy="216" r="1.7"/>
			<text class="t-xs t-sb t-ink" x="796" y="242" text-anchor="middle">校验并执行工具 → 观测 oₖ</text>
			<text class="t-xs t-m" x="482" y="310" text-anchor="middle">新观测写回完整日志并更新外部状态 → 下一轮重新组装</text>
		</svg>
	</div>
	<figcaption>示意：四类窗口外持久源与上图三区一一对应，每轮经权限、时效与预算筛选后组装为本轮上下文送入推理，再将新观测回写外部状态。</figcaption>
</figure>

**保存完整记录和拼装本轮输入是两件完全不同的事。** 外部状态按归属与更新责任分为四类：

- **轨迹与业务状态**：绑定单次任务，以只追加事件日志保存完整过程与当前进度。
- **记忆**：绑定用户或团队主体，跨会话沉淀长期偏好与高频画像。
- **领域知识库**：随源文档版本同步维护，供检索按权限与时效调用。
- **实时工具观察**：由外部系统现场返回，大产物落盘留路径、避免直接顶满窗口。

### 装配原则

每一轮将外部状态组装进窗口时，需从**分层供给、前置过滤、位置排布与信任隔离**四个维度守住底线：

| 装配维度 | 核心做法 | 避坑要点 |
| --- | --- | --- |
| **分层供给** | 静态规则与最小工具集从简起步、按实测失败补齐 [1]；高频小约定预装，长尾文件与日志只留路径指针按需读取 | 避免一开始堆满特例清单，或将长尾全文塞进默认窗口 |
| **前置过滤** | 进窗前由代码依次执行**权限校验、过期版本剔除与分类配额截断** | 防止越权泄漏、新旧口径冲突或单条大返回撑爆窗口 |
| **位置排布** | 借清晰目录与文件命名传递低成本语义线索 [1]；核心规则放最开头，本轮目标与最新证据放最末尾 [2] | 规避中段信息易被忽略（Lost in the Middle） |
| **信任隔离** | 明确区分指令、不可信外部数据、真实回执与模型推测；批量模板引入轻微变化打破惯性 [3] | 防止间接提示注入，以及长循环里机械照抄旧套路 |

---

## 前缀缓存

因果注意力决定第 $t$ 个 Token 依赖前序全部位置，因此前缀缓存有一条铁律：**从头起逐 Token 严格一致，任一改动之后全段重算** [4][5][6]。生产环境稳住命中率需要**请求构造侧保证字节一致**与**服务端命中侧保证断点与路由亲和**两端配合 [3]：

| 命中层面 | 正确做法 | 常见击穿原因 |
| --- | --- | --- |
| 构造侧 · 静前动后 | 静态指令与工具放最前，时间、检索与状态放尾部 | 开头混入精确到秒的时间戳，每轮首块全失效 |
| 构造侧 · 追加与确定序列化 | 已发消息只追加不回改；工具表与 JSON 按固定键序序列化 | 中途改写旧消息，或无序 Map 序列化造成字符抖动 |
| 服务端 · 缓存断点 | 自动缓存型（OpenAI）保前缀一致；手动型（Claude）在静态尾标 `cache_control` [4][5] | 漏打缓存断点，或断点标在高频变动块之后 |
| 服务端 · 路由亲和 | 自托管开启 vLLM 等自动前缀缓存 [6]，并按会话 ID 固定路由 | 轮询把同会话连续请求打到不同 GPU 节点，显存缓存不共享 |

围绕「静前动后、只增不改」这条铁律，多轮 Agent 里最容易意外击穿缓存的是两个高频动态场景：**工具集切换**与**动态状态注入**。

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
	<figcaption>示意：控制工具可用集合绝不回头修改头部声明。中等数量靠解码层按前缀屏蔽，超大规模靠 tool_search 查出后追加到对话尾部。</figcaption>
</figure>

中等规模且支持受限解码的环境（如自托管推理），适合用统一前缀命名（`browser_`、`shell_`）配合解码层屏蔽 [3]；面对数百个工具的大规模工具库，则交给延迟加载（`defer_loading`）与按需检索，在需要时把定义追加到末尾 [7]。

### 动态状态注入

在几十轮的复杂任务里，原始轨迹记录的是「发生过什么」，而运行时还需要向窗口注入一份**当前状态快照**，涵盖当前目标、已验证事实、时间与工作目录、工具累计次数和剩余预算。一线 Agent 里常见做法包括 Claude Code 的 `<system-reminder>` 和 Codex CLI 的 `<environment_context>`，目的都是让模型扫一眼就能拿到最新环境与约束，而不必每轮重翻整段历史去推断或心算。

<div class="cs-spec">
	<div class="cs-spec__row"><span class="cs-spec__tag">当前目标</span><p class="cs-spec__body">修复订单接口失败测试（记录 #18），同商家拨号上限 3/3 已触顶</p></div>
	<div class="cs-spec__row"><span class="cs-spec__tag">已验证事实</span><p class="cs-spec__body">测试 A 已通过（回执 #17）；测试 B 复测仍失败（回执 #18）</p></div>
	<div class="cs-spec__row"><span class="cs-spec__tag">时间与环境</span><p class="cs-spec__body">当前时间 2026-12-09 10:30；工作目录 /workspace/app；距上次调用 4 分钟</p></div>
	<div class="cs-spec__row"><span class="cs-spec__tag">剩余预算</span><p class="cs-spec__body">已用工具调用 4 / 8 次；剩余时限 90 秒</p></div>
</div>

**这类运行时状态与计数必须由代码增量维护，不能让模型每轮自己数。** 原始记录里「找某条记录」和「汇总全部记录计数」是两回事：前者一次定位就行，后者让模型每次重扫全历史既消耗 Token 又容易漏记重算；更关键的是，计数和限额一旦算错就会直接误导下一步动作，最终拦截也仍须由运行时代码执行。

配合状态注入的另一项低成本技巧是**目标复述（Recitation）**，例如每完成一步就把更新后的 `todo.md` 写回上下文尾部。把全局计划持续推到最近注意力区域，能有效缓解长任务中的目标漂移和中段信息忽略问题 [2][3]。

由于状态快照随步数持续更新，**落位方式同样受前缀缓存铁律制约**：是删掉旧快照原地替换，还是保留旧快照仅在末尾持久追加，两者成本差距极大：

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

设单条状态长度为 $S$、替换击穿的缓存后缀平均长度为 $R$、共注入 $N$ 次、缓存读价倍率为 $\alpha \approx 0.1$ [4]，两种策略的增量成本分别为：

$$C_{\text{替换}} \approx (N-1)(1-\alpha)R, \qquad C_{\text{追加}} \approx \frac{1}{2}\alpha S N(N-1)$$

以 $S=100$、$N=10$、$R=1000$ 为例，持久追加仅多付折合 450 Token，而每轮替换的重算代价高达 8100 Token；只有当旧状态本就在最末尾（$R=0$）时，替换才更省。

> [!NOTE] 前沿延伸：可编辑与可组合的 KV Cache
> 近期研究尝试通过调整旋转位置编码（RoPE），让不同技能或更正片段的 KV Cache 提前算好并像积木一样拼入上下文以绕开全局重算；在通用推理引擎全面普及前，「静前动后、只增不改」仍是工程底线。

---

## 长任务治理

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

---

## 常见失效

当长任务越跑越偏时，第一步永远是**拉出完整轨迹，统计各组成部分的 Token 占比**，再按窗口内信息的「真假、长度、相关性、一致性」四个维度归入对应失效模式，而不是盲改提示词 [9]：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 368" role="img" aria-labelledby="ce-t-fail ce-d-fail">
			<title id="ce-t-fail">四种长上下文失效模式的核心差异对比</title>
			<desc id="ce-d-fail">2×2 对照矩阵用同构微缩窗口对比四种上下文失效的本质差异：01 上下文中毒展示单条假前提沿推理链一路传染带偏后续结论；02 上下文干扰展示全为真实内容但试错日志堆积过厚，将左端原目标挤出视野且注意力在尾部原地打转；03 上下文混淆展示窗口内仅有一块当前所需内容却混入多块无关工具与文档，模型误抓噪音；04 上下文冲突展示两条互相否定的硬规则迎面对撞，导致输出摇摆乱拼。</desc>
			<defs>
				<marker id="ce-ah-f-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ce-ah-f-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ce-ah-f-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ce-ah-f-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="434" height="160" rx="10"/>
			<text class="t-kicker t-bd" x="34" y="38">01</text>
			<text class="t-s t-b" x="56" y="39">上下文中毒（Poisoning）</text>
			<text class="t-xs t-bd t-sb" x="434" y="38" text-anchor="end">混入假事实</text>
			<rect class="r-ok" x="34" y="70" width="64" height="36" rx="5"/>
			<text class="t-xs t-ok" x="66" y="92" text-anchor="middle">真实步骤</text>
			<path class="ln" d="M100 88H118" marker-end="url(#ce-ah-f-m)"/>
			<rect class="r-bd" x="122" y="64" width="82" height="48" rx="6"/>
			<text class="t-xs t-b t-bd" x="163" y="84" text-anchor="middle">假前提 ✕</text>
			<text class="t-xs t-m" x="163" y="101" text-anchor="middle">误记旧配置</text>
			<path class="ln-bd" d="M206 88H226" marker-end="url(#ce-ah-f-bd)"/>
			<rect class="r-bd-soft" x="230" y="70" width="76" height="36" rx="5"/>
			<text class="t-xs t-bd" x="268" y="92" text-anchor="middle">后续引用</text>
			<path class="ln-bd" d="M308 88H328" marker-end="url(#ce-ah-f-bd)"/>
			<rect class="r-bd" x="332" y="70" width="100" height="36" rx="5"/>
			<text class="t-xs t-b t-bd" x="382" y="92" text-anchor="middle">结论一路走偏</text>
			<text class="t-xs t-bd" x="163" y="130" text-anchor="middle">源头污染点</text>
			<text class="t-xs t-m" x="34" y="160">单条错误被当作已知前提，沿推理链持续放大</text>
			<rect class="zone" x="470" y="16" width="434" height="160" rx="10"/>
			<text class="t-kicker t-exec" x="488" y="38">02</text>
			<text class="t-s t-b" x="510" y="39">上下文干扰（Distraction）</text>
			<text class="t-xs t-exec t-sb" x="888" y="38" text-anchor="end">全真但太长</text>
			<rect class="r-ok" x="488" y="70" width="54" height="36" rx="5" opacity="0.45"/>
			<text class="t-xs t-ok" x="515" y="92" text-anchor="middle" opacity="0.7">原目标</text>
			<text class="t-xs t-m" x="515" y="126" text-anchor="middle">失焦</text>
			<rect class="r-ctx" x="550" y="70" width="48" height="36" rx="4"/>
			<text class="t-xs t-m" x="574" y="92" text-anchor="middle">试错 1</text>
			<rect class="r-ctx" x="602" y="70" width="46" height="36" rx="4"/>
			<text class="t-xs t-m" x="625" y="92" text-anchor="middle">日志…</text>
			<rect class="r-ctx" x="652" y="70" width="48" height="36" rx="4"/>
			<text class="t-xs t-m" x="676" y="92" text-anchor="middle">试错 9</text>
			<rect class="r-ctx" x="704" y="70" width="52" height="36" rx="4"/>
			<text class="t-xs t-m" x="730" y="92" text-anchor="middle">报错屏</text>
			<path class="ln-exec" d="M758 88H774" marker-end="url(#ce-ah-f-exec)"/>
			<rect class="r-exec" x="778" y="66" width="110" height="44" rx="6"/>
			<text class="t-xs t-b t-exec" x="833" y="85" text-anchor="middle">陷入旧套路</text>
			<text class="t-xs t-m" x="833" y="101" text-anchor="middle">原地重复改参</text>
			<path class="ln-exec dash" d="M833 112V128H730V112" marker-end="url(#ce-ah-f-exec)"/>
			<text class="t-xs t-m" x="632" y="126" text-anchor="middle">全真相关 · 堆积过厚</text>
			<text class="t-xs t-m" x="488" y="160">历史滚厚淹没早期目标，注意力被旧轨迹吸走</text>
			<rect class="zone" x="16" y="192" width="434" height="160" rx="10"/>
			<text class="t-kicker t-ctx" x="34" y="214">03</text>
			<text class="t-s t-b" x="56" y="215">上下文混淆（Confusion）</text>
			<text class="t-xs t-ctx t-sb" x="434" y="214" text-anchor="end">全真但无关</text>
			<rect class="zone-subtle" x="34" y="232" width="212" height="84" rx="7"/>
			<rect class="r-ok" x="44" y="242" width="90" height="28" rx="4"/>
			<text class="t-xs t-b t-ok" x="89" y="260" text-anchor="middle">前端样式 ✓</text>
			<rect class="tok-muted" x="142" y="242" width="94" height="28" rx="4"/>
			<text class="t-xs t-m" x="189" y="260" text-anchor="middle">运维工具 ×50</text>
			<rect class="tok-muted" x="44" y="278" width="90" height="28" rx="4"/>
			<text class="t-xs t-m" x="89" y="296" text-anchor="middle">数据库 API</text>
			<rect class="r-bd-soft" x="142" y="278" width="94" height="28" rx="4"/>
			<text class="t-xs t-bd t-sb" x="189" y="296" text-anchor="middle">后端同名文档</text>
			<path class="ln-bd" d="M238 292C272 292 278 278 308 278" marker-end="url(#ce-ah-f-bd)"/>
			<text class="t-xs t-bd" x="276" y="270" text-anchor="middle">错抓</text>
			<rect class="r-model" x="312" y="244" width="120" height="60" rx="7"/>
			<text class="t-xs t-b t-ink" x="372" y="270" text-anchor="middle">LLM 错用噪音</text>
			<text class="t-xs t-m" x="372" y="288" text-anchor="middle">套错字段 · 调错工具</text>
			<text class="t-xs t-m" x="34" y="336">无关工具与旁支文档混入窗口，诱导模型抓串台</text>
			<rect class="zone" x="470" y="192" width="434" height="160" rx="10"/>
			<text class="t-kicker t-model" x="488" y="214">04</text>
			<text class="t-s t-b" x="510" y="215">上下文冲突（Clash）</text>
			<text class="t-xs t-model t-sb" x="888" y="214" text-anchor="end">两条互打架</text>
			<rect class="r-ctx-hi" x="488" y="232" width="166" height="30" rx="5"/>
			<text class="t-xs t-b t-ctx" x="571" y="251" text-anchor="middle">规则 A：报错一律降级</text>
			<text class="t-xs t-b t-bd" x="571" y="278" text-anchor="middle">⇄ 互相矛盾</text>
			<rect class="r-bd" x="488" y="286" width="166" height="30" rx="5"/>
			<text class="t-xs t-b t-bd" x="571" y="305" text-anchor="middle">规则 B：鉴权必须抛错</text>
			<path class="ln-ctx" d="M656 247C692 247 700 266 734 266" marker-end="url(#ce-ah-f-ctx)"/>
			<path class="ln-bd" d="M656 301C692 301 700 282 734 282" marker-end="url(#ce-ah-f-bd)"/>
			<rect class="r-exec" x="738" y="244" width="150" height="60" rx="7"/>
			<text class="t-xs t-b t-exec" x="813" y="270" text-anchor="middle">输出摇摆 · 乱拼</text>
			<text class="t-xs t-m" x="813" y="288" text-anchor="middle">时而抛错 · 时而吞错</text>
			<text class="t-xs t-m" x="488" y="336">同一窗口并存互斥指令或新旧规范，模型左右为难</text>
		</svg>
	</div>
	<figcaption>示意：四种上下文失效的本质区别在于窗口内容的真假（中毒）、长度（干扰）、相关性（混淆）与一致性（冲突）。</figcaption>
</figure>

| 失效模式 | 典型研发例子 | 针对性修法 |
| --- | --- | --- |
| **上下文中毒**（混入假事实） | 第 3 轮误把测试环境旧配置记为线上配置，后面十步全沿着错线索排查 | 剔除被证伪的错误结论，并在结构上严格隔离实测回执与模型推测 |
| **上下文干扰**（全真但太长） | 连贴多屏单测报错后，反复微调同一参数却忘了修上游解析逻辑 | 清理过期工具正文、压缩或外置早期轨迹，并把未完成目标复述到上下文末尾 |
| **上下文混淆**（全真但无关） | 改前端样式却挂了几十个运维工具并召回同名后端文档，导致套错字段或调错工具 | 裁出最小可用工具集，收紧检索召回条数与阈值，并在工具与技能描述中写清排除边界 |
| **上下文冲突**（两条互打架） | 开头要求报错一律降级、中途改口鉴权必须抛错，或同时召回 v1 与 v2 两版规范 | 需求尽量一次给全；口径变更时显式声明覆盖关系并剔除过期文档，历史彻底纠缠时直接新开会话 |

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
