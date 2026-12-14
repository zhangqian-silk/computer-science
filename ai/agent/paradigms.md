---
pageClass: cs-article
---

# Agent 执行范式

从计算形式看，大语言模型（LLM）是一个自回归的条件概率生成接口：给定输入序列 $x$，模型依据训练得到的参数分布 $P_\theta(y \mid x)$ 逐步采样出输出序列 $y$。

将其纳入软件工程后，不同任务对状态连续性、外部世界交互、流程确定性与并行规模的要求各异。围绕这一基础调用，工程实践逐渐形成了单次生成、多轮对话、工具调用、预定义工作流、自主 Agent 与多 Agent 协作等执行范式。

---

## 单次生成

单次生成直接对应一次完整的条件映射 $x \mapsto y$。程序将任务指令、待处理材料与格式约束组织为当次输入，模型依据自回归链式分解逐词采样出长度为 $m$ 的输出序列 $y = (y_1, \dots, y_m)$：

$$
P_\theta(y \mid x) = \prod_{t=1}^{m} P_\theta(y_t \mid x, y_{<t})
$$

其中 $y_{<t}$ 表示前 $t - 1$ 个已生成 Token；响应经程序校验后随即交付。这一逐词展开形式也直接决定了生成耗时随输出长度 $m$ 线性累积，且触发长度上限时可能停在任意 Token 位置。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 220" role="img" aria-labelledby="pd-t-single pd-d-single">
			<title id="pd-t-single">单次生成执行流程与条件采样示意</title>
			<desc id="pd-d-single">程序将指令、待处理材料与格式约束组织为完整输入序列 x；大语言模型执行一次条件概率分布采样 P(y|x) 生成输出序列 y，经响应解析与截断校验后直接交付。</desc>
			<defs>
				<marker id="pd-ah-s-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="pd-ah-s-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="r-ctx" x="18" y="32" width="184" height="128" rx="8"/>
			<text class="t-kicker t-ctx" x="34" y="52">INPUT</text>
			<text class="t-b t-ink" x="34" y="72">构造输入</text>
			<text class="t-math t-b t-ctx" x="98" y="72">x</text>
			<rect class="tok" x="34" y="86" width="46" height="26" rx="4"/>
			<text class="t-xs t-m" x="57" y="103" text-anchor="middle">指令</text>
			<rect class="tok" x="86" y="86" width="46" height="26" rx="4"/>
			<text class="t-xs t-m" x="109" y="103" text-anchor="middle">材料</text>
			<rect class="tok" x="138" y="86" width="48" height="26" rx="4"/>
			<text class="t-xs t-m" x="162" y="103" text-anchor="middle">约束</text>
			<text class="t-xs t-m" x="34" y="138">全部决策依据在请求前完备</text>
			<path class="ln-model" d="M202 96L242 96" marker-end="url(#pd-ah-s-mod)"/>
			<circle class="r-model" cx="220" cy="76" r="9.5"/>
			<text class="step-num t-model" x="220" y="80" text-anchor="middle">1</text>
			<rect class="r-model" x="246" y="20" width="248" height="152" rx="10"/>
			<text class="t-kicker t-model" x="264" y="40">MODEL · FORWARD PASS</text>
			<text class="t-b t-ink" x="264" y="60">LLM 自回归采样</text>
			<text class="t-math t-s" x="264" y="86">y ~ P<tspan class="t-m" dy="3" font-size="9.5">θ</tspan><tspan dy="-3">(y | x)</tspan></text>
			<rect class="tok" x="264" y="100" width="26" height="24" rx="4"/>
			<text class="t-xs t-math t-model" x="277" y="116" text-anchor="middle">y₁</text>
			<rect class="tok" x="294" y="100" width="26" height="24" rx="4"/>
			<text class="t-xs t-math t-model" x="307" y="116" text-anchor="middle">y₂</text>
			<rect class="tok" x="324" y="100" width="26" height="24" rx="4"/>
			<text class="t-xs t-math t-model" x="337" y="116" text-anchor="middle">y₃</text>
			<text class="t-s t-m" x="361" y="116" text-anchor="middle">…</text>
			<rect class="card" x="384" y="56" width="94" height="82" rx="6"/>
			<line class="ln-soft" x1="394" y1="118" x2="468" y2="118"/>
			<rect class="bar-p" x="396" y="104" width="9" height="14" rx="1.5"/>
			<rect class="bar-p" x="409" y="94" width="9" height="24" rx="1.5"/>
			<rect class="f-model" x="422" y="70" width="9" height="48" rx="1.5"/>
			<circle class="f-model" cx="426.5" cy="64" r="2.2"/>
			<rect class="bar-p" x="435" y="88" width="9" height="30" rx="1.5"/>
			<rect class="bar-p" x="448" y="100" width="9" height="18" rx="1.5"/>
			<rect class="bar-p" x="461" y="109" width="7" height="9" rx="1.5"/>
			<text class="t-xs t-m" x="431" y="132" text-anchor="middle">条件概率分布</text>
			<text class="t-xs t-m" x="264" y="158">单次条件生成 · 服务本身无状态</text>
			<path class="ln" d="M494 96L532 96" marker-end="url(#pd-ah-s-m)"/>
			<circle class="step-ring" cx="512" cy="76" r="9.5"/>
			<text class="step-num" x="512" y="80" text-anchor="middle">2</text>
			<rect class="r-obs" x="536" y="32" width="142" height="128" rx="8"/>
			<text class="t-kicker t-obs" x="552" y="52">VERIFY</text>
			<text class="t-b t-ink" x="552" y="72">响应校验</text>
			<rect class="tok" x="552" y="86" width="110" height="24" rx="4"/>
			<text class="t-xs t-m" x="607" y="102" text-anchor="middle">结构化 / 文本解析</text>
			<rect class="tok" x="552" y="116" width="110" height="24" rx="4"/>
			<text class="t-xs t-m" x="607" y="132" text-anchor="middle">长度截断检查</text>
			<path class="ln" d="M678 96L712 96" marker-end="url(#pd-ah-s-m)"/>
			<circle class="step-ring" cx="694" cy="76" r="9.5"/>
			<text class="step-num" x="694" y="80" text-anchor="middle">3</text>
			<rect class="r-ok" x="716" y="46" width="86" height="100" rx="8"/>
			<text class="t-kicker t-ok" x="759" y="68" text-anchor="middle">OUTPUT</text>
			<text class="t-b t-ink" x="759" y="96" text-anchor="middle">交付结果</text>
			<text class="t-math t-s t-ok" x="759" y="122" text-anchor="middle">y</text>
			<text class="t-xs t-m" x="410" y="202" text-anchor="middle">一次前向计算即告结束 · 延迟与 Token 开销可直接预估</text>
		</svg>
	</div>
	<figcaption>示意：单次生成。程序将完备输入 x 送入模型完成一次条件概率采样，经响应解析与完整性校验后直接交付结果 y。</figcaption>
</figure>

由于全部决策依据都已包含在 $x$ 中，这一形态在文本分类、摘要、翻译、改写与结构化字段抽取等闭卷任务上表现最为稳定。其工程关注点集中在输入组织与响应校验，例如检查生成是否因输出长度上限被截断、结构化字段能否正确反序列化；同时，一次请求即可完成全部计算，延迟与 Token 开销也最容易预估。

---

## 多轮对话

很多任务无法在一次请求中说清全部需求，需要通过连续追问、补充约束或逐步澄清来推进。

**大语言模型的推理服务本身无状态，多轮对话的连贯性完全由应用侧维护会话轨迹来实现**：第 $k$ 轮请求时，程序将先前的历史序列 $(x_1, y_1, \dots, x_{k-1}, y_{k-1})$ 与当前输入 $x_k$ 拼接为新的条件上下文，再交由模型生成 $y_k$。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 336" role="img" aria-labelledby="pd-t-multi pd-d-multi">
			<title id="pd-t-multi">多轮对话的历史保存与跨轮上下文拼接</title>
			<desc id="pd-d-multi">模型接口本身无状态。第 1 轮仅送入当前输入 x1 并把回复 y1 持久化到应用侧会话存储；到第 k 轮时，程序从存储中经滑窗裁剪或摘要取出历史序列，与新输入 xk 拼接为拉长的条件上下文序列送入模型，再将新回复 yk 追加写回。</desc>
			<defs>
				<marker id="pd-ah-m-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="pd-ah-m-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="802" y="26" text-anchor="end">STATELESS API · 模型接口不保存跨轮记忆</text>
			<text class="t-xs t-b t-m" x="20" y="84">第 1 轮</text>
			<rect class="card" x="82" y="52" width="124" height="56" rx="8"/>
			<rect class="r-user" x="100" y="62" width="88" height="22" rx="4"/>
			<text class="t-xs t-math t-sb t-user" x="144" y="77" text-anchor="middle">x₁</text>
			<text class="t-xs t-m" x="144" y="100" text-anchor="middle">首轮输入</text>
			<path class="ln-model" d="M206 80L258 80" marker-end="url(#pd-ah-m-mod)"/>
			<circle class="r-model" cx="231" cy="63" r="9"/>
			<text class="step-num t-model" x="231" y="67" text-anchor="middle">1</text>
			<rect class="r-model" x="262" y="50" width="144" height="60" rx="8"/>
			<text class="t-b t-ink" x="334" y="76" text-anchor="middle">LLM 推理</text>
			<text class="t-xs t-m" x="334" y="96" text-anchor="middle">条件输入短 · 延迟低</text>
			<path class="ln" d="M406 80L456 80" marker-end="url(#pd-ah-m-m)"/>
			<circle class="step-ring" cx="430" cy="63" r="9"/>
			<text class="step-num" x="430" y="67" text-anchor="middle">2</text>
			<rect class="card" x="460" y="52" width="112" height="56" rx="8"/>
			<rect class="r-ok" x="478" y="62" width="76" height="22" rx="4"/>
			<text class="t-xs t-math t-sb t-ok" x="516" y="77" text-anchor="middle">y₁</text>
			<text class="t-xs t-m" x="516" y="100" text-anchor="middle">模型回复</text>
			<path class="ln dash" d="M572 80Q628 80 628 122Q628 160 582 160" marker-end="url(#pd-ah-m-m)"/>
			<text class="t-xs t-m" x="638" y="114">写入 (x₁, y₁)</text>
			<rect class="r-ctx" x="196" y="132" width="380" height="56" rx="8"/>
			<g transform="translate(214 144)">
				<ellipse class="ico ico-ctx" cx="11" cy="5.5" rx="8.5" ry="3.5"/>
				<path class="ico ico-ctx" d="M2.5 5.5V22.5C2.5 24.4 6.3 26 11 26C15.7 26 19.5 24.4 19.5 22.5V5.5"/>
				<path class="ico ico-ctx" d="M2.5 14C2.5 15.9 6.3 17.5 11 17.5C15.7 17.5 19.5 15.9 19.5 14"/>
			</g>
			<text class="t-b t-ink" x="248" y="156">应用侧会话历史存储</text>
			<text class="t-xs t-m" x="248" y="175">持久化完整原始轨迹 · 与当轮送入上下文解耦</text>
			<text class="t-xs t-b t-m" x="20" y="262">第 k 轮</text>
			<rect class="card" x="82" y="230" width="84" height="56" rx="8"/>
			<rect class="r-user" x="96" y="240" width="56" height="22" rx="4"/>
			<text class="t-xs t-math t-sb t-user" x="124" y="255" text-anchor="middle">xₖ</text>
			<text class="t-xs t-m" x="124" y="278" text-anchor="middle">新输入</text>
			<path class="ln" d="M166 258L192 258" marker-end="url(#pd-ah-m-m)"/>
			<path class="ln dash" d="M326 188L326 222" marker-end="url(#pd-ah-m-m)"/>
			<text class="t-xs t-m" x="336" y="210">按窗口预算：滑窗裁剪 / 阶段摘要</text>
			<rect class="r-ctx" x="196" y="224" width="298" height="68" rx="8"/>
			<text class="t-xs t-sb t-ctx" x="210" y="243">拼接条件上下文（随轮次线性拉长）</text>
			<rect class="tok" x="210" y="252" width="38" height="26" rx="4"/>
			<text class="t-xs t-math t-m" x="229" y="269" text-anchor="middle">x₁</text>
			<rect class="tok" x="252" y="252" width="38" height="26" rx="4"/>
			<text class="t-xs t-math t-m" x="271" y="269" text-anchor="middle">y₁</text>
			<rect class="tok" x="294" y="252" width="38" height="26" rx="4"/>
			<text class="t-xs t-math t-m" x="313" y="269" text-anchor="middle">x₂</text>
			<rect class="tok" x="336" y="252" width="38" height="26" rx="4"/>
			<text class="t-xs t-math t-m" x="355" y="269" text-anchor="middle">y₂</text>
			<rect class="tok" x="378" y="252" width="46" height="26" rx="4"/>
			<text class="t-xs t-m" x="401" y="269" text-anchor="middle">…</text>
			<rect class="r-user" x="428" y="252" width="52" height="26" rx="4"/>
			<text class="t-xs t-math t-b t-user" x="454" y="269" text-anchor="middle">xₖ</text>
			<path class="ln-model" d="M494 258L536 258" marker-end="url(#pd-ah-m-mod)"/>
			<circle class="r-model" cx="514" cy="241" r="9"/>
			<text class="step-num t-model" x="514" y="245" text-anchor="middle">3</text>
			<rect class="r-model" x="540" y="228" width="126" height="60" rx="8"/>
			<text class="t-b t-ink" x="603" y="254" text-anchor="middle">LLM 推理</text>
			<text class="t-xs t-m" x="603" y="274" text-anchor="middle">重算整段上下文</text>
			<path class="ln" d="M666 258L700 258" marker-end="url(#pd-ah-m-m)"/>
			<circle class="step-ring" cx="682" cy="241" r="9"/>
			<text class="step-num" x="682" y="245" text-anchor="middle">4</text>
			<rect class="card" x="704" y="230" width="98" height="56" rx="8"/>
			<rect class="r-ok" x="718" y="240" width="70" height="22" rx="4"/>
			<text class="t-xs t-math t-sb t-ok" x="753" y="255" text-anchor="middle">yₖ</text>
			<text class="t-xs t-m" x="753" y="278" text-anchor="middle">模型回复</text>
			<path class="ln dash" d="M753 230Q753 160 582 160" marker-end="url(#pd-ah-m-m)"/>
			<text class="t-xs t-m" x="720" y="206" text-anchor="end">追加 (xₖ, yₖ)</text>
			<text class="t-xs t-m" x="410" y="320" text-anchor="middle">跨轮语义连续性由应用侧轨迹拼接建立 · 每一轮均由用户新输入触发</text>
		</svg>
	</div>
	<figcaption>示意：多轮对话。模型接口本身无状态，应用侧持久化完整轨迹，并在每轮将历史与新输入拼接为逐轮拉长的条件上下文送入模型。</figcaption>
</figure>

这一机制带来两个直接的工程约束：

- **存储与送入上下文解耦**：完整保存的会话历史与当轮实际送入模型的上下文相互分离，程序可按窗口容量执行滑窗裁剪或阶段摘要。
- **单轮线性膨胀、跨轮累计呈二次增长**：假设初始系统指令长为 $L_0$、每轮新增交互平均长为 $\Delta L$，第 $k$ 轮送入的上下文长度 $L_k \approx L_0 + (k - 1)\Delta L$ 随轮次线性增长；但整个 $K$ 轮对话累计送入模型的总输入 Token 数为：

  $$
  T_{\text{cum}}(K) = \sum_{k=1}^{K} L_k \approx K L_0 + \frac{K(K - 1)}{2}\,\Delta L = O(K^2)
  $$

  若不做滑窗裁剪且未命中前缀缓存，长会话的计算量与输入费用会按轮次平方级攀升，同时早期指令在超长序列中的注意力权重也会被持续稀释。

---

## 工具调用

模型参数在训练截止后即告固定，仅凭参数记忆与对话文本既无法获取数据库状态、最新文档、业务接口返回值等实时信息，也无法在外部系统中执行确定性操作。

工具调用在输出空间引入结构化的动作协议，将语言模型接入外部世界：**模型只负责依据工具定义发出结构化的调用请求，参数校验、权限检查与真实执行全部留在宿主程序一侧。**

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 292" role="img" aria-labelledby="pd-t-tool pd-d-tool">
			<title id="pd-t-tool">工具调用的协议与宿主安全边界</title>
			<desc id="pd-d-tool">左侧模型推理域读取用户消息与工具定义后，只发出结构化的调用请求；跨过安全边界后，由右侧宿主程序完成参数校验、权限检查并分派外部工具执行，结果可直接返回或回填模型整理答复。</desc>
			<defs>
				<marker id="pd-ah-t-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="pd-ah-t-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="320" height="236" rx="10"/>
			<text class="t-kicker t-model" x="32" y="38">MODEL DOMAIN · 仅发出调用请求</text>
			<rect class="r-ctx" x="30" y="56" width="122" height="72" rx="8"/>
			<text class="t-s t-b t-ink" x="91" y="78" text-anchor="middle">请求输入</text>
			<rect class="tok" x="40" y="90" width="46" height="24" rx="4"/>
			<text class="t-xs t-m" x="63" y="106" text-anchor="middle">消息</text>
			<rect class="tok" x="92" y="90" width="50" height="24" rx="4"/>
			<text class="t-xs t-m" x="117" y="106" text-anchor="middle">工具</text>
			<path class="ln" d="M152 92L192 92" marker-end="url(#pd-ah-t-m)"/>
			<circle class="step-ring" cx="172" cy="76" r="9"/>
			<text class="step-num" x="172" y="80" text-anchor="middle">1</text>
			<rect class="r-model" x="196" y="56" width="126" height="72" rx="8"/>
			<text class="t-b t-ink" x="259" y="84" text-anchor="middle">LLM 推理</text>
			<text class="t-xs t-m" x="259" y="106" text-anchor="middle">选定工具与填参</text>
			<path class="ln-exec" d="M259 128L259 158" marker-end="url(#pd-ah-t-exec)"/>
			<rect class="r-exec" x="30" y="162" width="292" height="74" rx="8"/>
			<text class="t-kicker t-exec" x="44" y="182">TOOL CALL REQUEST</text>
			<text class="t-xs t-mono t-ink" x="44" y="202">tool: query_order   args: { id: "ORD-804" }</text>
			<text class="t-xs t-m" x="44" y="222">结构化调用请求 · 本身不触发任何外部副作用</text>
			<path class="ln-exec" d="M322 198C354 198 348 112 386 112" marker-end="url(#pd-ah-t-exec)"/>
			<circle class="r-exec" cx="352" cy="154" r="9.5"/>
			<text class="step-num t-exec" x="352" y="158" text-anchor="middle">2</text>
			<rect class="zone-subtle dash" x="368" y="16" width="436" height="236" rx="10"/>
			<text class="t-kicker t-ok" x="384" y="38">HOST RUNTIME · 校验、授权与真实执行边界</text>
			<rect class="r-ok" x="390" y="64" width="132" height="96" rx="8"/>
			<g transform="translate(445 76)">
				<path class="ico ico-ok" d="M11 2L19 5.5V11C19 15.8 15.5 19.2 11 20.5C6.5 19.2 3 15.8 3 11V5.5L11 2Z"/>
				<path class="ico ico-ok" d="M7.5 11.5L10 14L14.8 9.2"/>
			</g>
			<text class="t-b t-ink" x="456" y="118" text-anchor="middle">校验与授权</text>
			<rect class="tok" x="402" y="128" width="50" height="20" rx="4"/>
			<text class="t-xs t-m" x="427" y="142" text-anchor="middle">参数</text>
			<rect class="tok" x="460" y="128" width="50" height="20" rx="4"/>
			<text class="t-xs t-m" x="485" y="142" text-anchor="middle">权限</text>
			<path class="ln" d="M522 98C548 98 548 78 576 78" marker-end="url(#pd-ah-t-m)"/>
			<path class="ln" d="M522 126C548 126 548 146 576 146" marker-end="url(#pd-ah-t-m)"/>
			<rect class="r-exec" x="580" y="56" width="110" height="44" rx="8"/>
			<g transform="translate(592 69)">
				<ellipse class="ico ico-exec" cx="7.5" cy="3.8" rx="5.5" ry="2.4"/>
				<path class="ico ico-exec" d="M2 3.8V13.5C2 14.8 4.5 15.8 7.5 15.8C10.5 15.8 13 14.8 13 13.5V3.8"/>
			</g>
			<text class="t-s t-b t-ink" x="614" y="83">工具 A</text>
			<rect class="r-exec" x="580" y="124" width="110" height="44" rx="8"/>
			<g transform="translate(592 137)">
				<rect class="ico ico-exec" x="1.5" y="1.5" width="13.5" height="13.5" rx="2.5"/>
				<path class="ico ico-exec" d="M5.2 6.2L8 9L5.2 11.8M9.5 11.8H12"/>
			</g>
			<text class="t-s t-b t-ink" x="614" y="151">工具 B</text>
			<path class="ln" d="M690 78C706 78 706 112 718 112" marker-end="url(#pd-ah-t-m)"/>
			<path class="ln" d="M690 146C706 146 706 112 718 112" marker-end="url(#pd-ah-t-m)"/>
			<rect class="r-obs" x="722" y="82" width="68" height="60" rx="8"/>
			<text class="t-s t-b t-ink" x="756" y="108" text-anchor="middle">执行</text>
			<text class="t-s t-b t-ink" x="756" y="127" text-anchor="middle">结果</text>
			<path class="ln dash" d="M756 142L756 212Q756 224 744 224L392 224" marker-end="url(#pd-ah-t-m)"/>
			<circle class="step-ring" cx="756" cy="180" r="9"/>
			<text class="step-num" x="756" y="184" text-anchor="middle">3</text>
			<rect class="lbl-chip" x="432" y="212" width="280" height="24" rx="6"/>
			<text class="t-xs t-m" x="572" y="228" text-anchor="middle">结果可直接交付，或送回模型组织自然语言答复</text>
			<text class="t-xs t-m" x="410" y="276" text-anchor="middle">语言理解与填参由模型完成 · 外部读取与副作用执行由宿主程序把控</text>
		</svg>
	</div>
	<figcaption>示意：工具调用。模型只发出包含工具名与参数的调用请求，校验、授权与真实执行均发生在宿主程序边界内。</figcaption>
</figure>

按一次调用的时间顺序，完整的工具调用依次经过四个环节：

1. **声明工具定义**：宿主程序在请求中附带各工具的名称、语义描述与参数模式。
2. **生成调用请求**：模型结合当前任务选定目标工具，按参数模式填充结构化参数。
3. **校验与授权**：宿主程序验证参数合法性、调用者权限与副作用等级，决定放行或拒绝。
4. **执行与结果处理**：程序调用外部接口或本地函数；拿到返回值后可直接交付，或将其送回模型整理为自然语言答复。

这一分工确立了语言模型连接外部系统的安全边界。实践中，工具命名是否清晰、职责是否单一、参数描述是否准确，直接决定模型选对工具与填对参数的命中率。[1]

---

## 预定义工作流

复杂业务往往包含多个相对固定的处理阶段——先判别请求类型，再并行检索多源资料、按规则校验中间结果，最后生成结构化交付物。把全部步骤压进单次推理，模型的注意力容易分散，关键业务规则也难以稳定落实。

预定义工作流将任务建模为确定性的有向图，把流程控制与语言能力明确分开：[1]

- **代码负责编排与约束**：显式规定步骤顺序、条件分支、并行汇聚与校验门禁。
- **模型负责局部语义**：只在图中的特定节点承担语言理解、分类或生成。

按有向图的基本控制结构（串行、分支、并行与有界反馈），工程实践中常见的工作流可归纳为四种基础拓扑：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 404" role="img" aria-labelledby="pd-t-wf pd-d-wf">
			<title id="pd-t-wf">预定义工作流的四种基础编排拓扑</title>
			<desc id="pd-d-wf">四个分区分别展示顺序链、路由分发、并行聚合与评估优化四种由代码规定路径的工作流拓扑。</desc>
			<defs>
				<marker id="pd-ah-w-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="pd-ah-w-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="386" height="178" rx="10"/>
			<text class="t-kicker t-model" x="34" y="40">01</text>
			<text class="t-b" x="56" y="41">顺序链（Chaining）</text>
			<text class="t-xs t-m" x="386" y="40" text-anchor="end">串联 + 门禁</text>
			<rect class="r-model" x="34" y="78" width="76" height="44" rx="7"/>
			<text class="t-s t-b t-ink" x="72" y="105" text-anchor="middle">LLM 1</text>
			<path class="ln" d="M110 100L136 100" marker-end="url(#pd-ah-w-m)"/>
			<rect class="r-obs" x="140" y="78" width="82" height="44" rx="7"/>
			<text class="t-s t-sb t-ink" x="181" y="105" text-anchor="middle">代码校验</text>
			<path class="ln" d="M222 100L248 100" marker-end="url(#pd-ah-w-m)"/>
			<rect class="r-model" x="252" y="78" width="76" height="44" rx="7"/>
			<text class="t-s t-b t-ink" x="290" y="105" text-anchor="middle">LLM 2</text>
			<path class="ln" d="M328 100L348 100" marker-end="url(#pd-ah-w-m)"/>
			<rect class="r-ok" x="352" y="82" width="36" height="36" rx="7"/>
			<text class="t-xs t-sb t-ok" x="370" y="104" text-anchor="middle">出</text>
			<text class="t-xs t-m" x="34" y="168">每步产出先经程序门禁校验，不合规即拦截或降级</text>
			<rect class="zone" x="418" y="16" width="386" height="178" rx="10"/>
			<text class="t-kicker t-ctx" x="436" y="40">02</text>
			<text class="t-b" x="458" y="41">路由分发（Routing）</text>
			<text class="t-xs t-m" x="788" y="40" text-anchor="end">分类 → 专用路</text>
			<rect class="r-model" x="436" y="78" width="88" height="44" rx="7"/>
			<text class="t-s t-b t-ink" x="480" y="105" text-anchor="middle">分类节点</text>
			<path class="ln" d="M524 94C562 94 562 76 604 76" marker-end="url(#pd-ah-w-m)"/>
			<path class="ln" d="M524 106C562 106 562 128 604 128" marker-end="url(#pd-ah-w-m)"/>
			<rect class="r-ctx" x="608" y="58" width="178" height="36" rx="7"/>
			<text class="t-xs t-sb t-ink" x="697" y="80" text-anchor="middle">路径 A（规则 / 轻模型）</text>
			<rect class="r-exec" x="608" y="110" width="178" height="36" rx="7"/>
			<text class="t-xs t-sb t-ink" x="697" y="132" text-anchor="middle">路径 B（专用提示 / 工具）</text>
			<text class="t-xs t-m" x="436" y="168">按请求类型隔离提示词、模型档位与工具权限</text>
			<rect class="zone" x="16" y="210" width="386" height="178" rx="10"/>
			<text class="t-kicker t-obs" x="34" y="234">03</text>
			<text class="t-b" x="56" y="235">并行聚合（Parallelization）</text>
			<text class="t-xs t-m" x="386" y="234" text-anchor="end">分片 / 投票</text>
			<rect class="r-user" x="34" y="280" width="56" height="40" rx="7"/>
			<text class="t-s t-sb t-ink" x="62" y="305" text-anchor="middle">输入</text>
			<path class="ln" d="M90 294C116 294 116 266 144 266" marker-end="url(#pd-ah-w-m)"/>
			<path class="ln" d="M90 300L144 300" marker-end="url(#pd-ah-w-m)"/>
			<path class="ln" d="M90 306C116 306 116 334 144 334" marker-end="url(#pd-ah-w-m)"/>
			<rect class="r-model" x="148" y="252" width="96" height="28" rx="6"/>
			<text class="t-xs t-sb t-ink" x="196" y="270" text-anchor="middle">子任务 A</text>
			<rect class="r-model" x="148" y="286" width="96" height="28" rx="6"/>
			<text class="t-xs t-sb t-ink" x="196" y="304" text-anchor="middle">子任务 B</text>
			<rect class="r-model" x="148" y="320" width="96" height="28" rx="6"/>
			<text class="t-xs t-sb t-ink" x="196" y="338" text-anchor="middle">子任务 C</text>
			<path class="ln" d="M244 266C268 266 268 294 294 294" marker-end="url(#pd-ah-w-m)"/>
			<path class="ln" d="M244 300L294 300" marker-end="url(#pd-ah-w-m)"/>
			<path class="ln" d="M244 334C268 334 268 306 294 306" marker-end="url(#pd-ah-w-m)"/>
			<rect class="r-ok" x="298" y="280" width="88" height="40" rx="7"/>
			<text class="t-s t-sb t-ok" x="342" y="305" text-anchor="middle">汇总程序</text>
			<text class="t-xs t-m" x="34" y="370">降低端到端延迟，或经多路独立评审提高置信度</text>
			<rect class="zone" x="418" y="210" width="386" height="178" rx="10"/>
			<text class="t-kicker t-exec" x="436" y="234">04</text>
			<text class="t-b" x="458" y="235">评估-优化（Evaluator-Optimizer）</text>
			<text class="t-xs t-m" x="788" y="234" text-anchor="end">有界修订</text>
			<rect class="r-model" x="436" y="260" width="94" height="42" rx="7"/>
			<text class="t-s t-b t-ink" x="483" y="286" text-anchor="middle">生成器</text>
			<path class="ln" d="M530 281L568 281" marker-end="url(#pd-ah-w-m)"/>
			<rect class="r-obs" x="572" y="260" width="96" height="42" rx="7"/>
			<text class="t-s t-sb t-ink" x="620" y="286" text-anchor="middle">评估器</text>
			<path class="ln" d="M668 281L706 281" marker-end="url(#pd-ah-w-m)"/>
			<rect class="r-ok" x="710" y="260" width="76" height="42" rx="7"/>
			<text class="t-s t-sb t-ok" x="748" y="286" text-anchor="middle">输出</text>
			<path class="ln-exec" d="M620 302L620 322Q620 330 612 330L491 330Q483 330 483 322L483 306" marker-end="url(#pd-ah-w-exec)"/>
			<text class="t-xs t-exec" x="551" y="348" text-anchor="middle">未通过且未达上限：回传修改意见</text>
			<text class="t-xs t-m" x="436" y="370">回路拓扑固定，由代码严格限定最大重试轮数</text>
		</svg>
	</div>
	<figcaption>示意：预定义工作流的四种基础拓扑。节点内部可执行模型调用或确定性函数，节点间的流转路径与上限均由代码规定。</figcaption>
</figure>

| 工作流拓扑 | 适用场景 | 主要代价 |
| --- | --- | --- |
| 顺序链（Chaining） | 可拆解为固定前后阶段、中间产出需经格式或规则校验的任务 | 端到端延迟随阶段数线性累加；上游误差会向后传递 |
| 路由分发（Routing） | 输入类别差异显著，需按类型匹配专用提示、工具集或不同价位模型 | 路由误判会将请求送入错误路径，需设默认分支 |
| 并行聚合（Parallelization） | 子问题彼此独立（分片处理），或需多视角独立评审与投票 | 聚合阶段需处理去重与冲突；多路采样会倍增推理开销 |
| 评估-优化（Evaluator-Optimizer） | 存在明确评价标准、生成器可依据具体意见迭代修订的任务 | 评价标准含糊时回路难以收敛，仅增加延迟与 Token 消耗 |

预定义工作流的优势在于强可控性与可测性：权限检查、金额阈值与状态流转等硬约束直接落于代码，每个节点只接触完成本步所需的最小上下文与工具，链路也易于分节点回归验证。

这一范式的前提在于执行路径能够预先枚举；当业务例外不断增加时，维护静态分支规则的复杂度也会随之攀升。

---

## 自主 Agent

故障排查、代码修复、跨源深度调研等开放任务在执行前难以穷举有效路径，下一步该做什么，高度依赖上一步从外部世界拿到的实际反馈。

自主 Agent 借鉴控制论与强化学习中的“环境（Environment）—观测（Observation）—动作（Action）”闭环，**将步骤选择权交给模型，由外层运行时（常称为 Harness）把控执行与安全边界**：在第 $t$ 步，模型策略 $\pi_\theta$ 依据任务目标 $g$ 与既有轨迹 $h_{t-1}$ 提出动作 $a_t$，经运行时校验后在环境状态 $s_t$ 上执行得到新观测 $o_t$，并写回轨迹驱动下一轮决策，直至通过完成验收或触达预算上限：[1][2][3]

$$
a_t \sim \pi_\theta(\cdot \mid g, h_{t-1}), \qquad
o_t = \operatorname{Env}(s_t, a_t), \qquad
h_t = h_{t-1} \cup \{(a_t, o_t)\}
$$

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 356" role="img" aria-labelledby="pd-t-loop pd-d-loop">
			<title id="pd-t-loop">自主 Agent 的观测—动作闭环与运行时围栏</title>
			<desc id="pd-d-loop">外层虚线围栏为程序运行时（Harness），施加预算上限、权限分级与外部验收。每轮由程序组装目标与历史观测送入模型决策核心；若输出动作请求，则经校验授权后在环境中执行，新观测沿主闭环写回状态驱动下一轮；若输出最终答复，则经外部状态验收通过后返回，未通过则回填失败依据继续循环。</desc>
			<defs>
				<marker id="pd-ah-l-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="pd-ah-l-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="pd-ah-l-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="pd-ah-l-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone-subtle dash" x="16" y="14" width="788" height="328" rx="12"/>
			<text class="t-kicker" x="34" y="38">HARNESS RUNTIME BOUNDARY · 程序运行时围栏</text>
			<text class="t-xs t-m" x="786" y="38" text-anchor="end">预算上限 · 权限分级 · 可审计轨迹</text>
			<rect class="r-ctx" x="34" y="68" width="154" height="72" rx="8"/>
			<text class="t-s t-b t-ink" x="111" y="90" text-anchor="middle">构建上下文状态</text>
			<rect class="tok" x="46" y="102" width="38" height="24" rx="4"/>
			<text class="t-xs t-m" x="65" y="118" text-anchor="middle">目标</text>
			<rect class="tok" x="88" y="102" width="32" height="24" rx="4"/>
			<text class="t-xs t-math t-m" x="104" y="118" text-anchor="middle">o₁</text>
			<rect class="r-obs" x="124" y="102" width="32" height="24" rx="4"/>
			<text class="t-xs t-math t-obs" x="140" y="118" text-anchor="middle">o₂</text>
			<text class="t-xs t-m" x="170" y="118" text-anchor="middle">…</text>
			<path class="ln-model" d="M188 104L226 104" marker-end="url(#pd-ah-l-mod)"/>
			<circle class="r-model" cx="206" cy="86" r="9"/>
			<text class="step-num t-model" x="206" y="90" text-anchor="middle">1</text>
			<rect class="r-model" x="230" y="60" width="146" height="88" rx="10"/>
			<text class="t-kicker t-model" x="303" y="80" text-anchor="middle">POLICY</text>
			<text class="t-b t-ink" x="303" y="101" text-anchor="middle">LLM 决策核心</text>
			<text class="t-xs t-m" x="303" y="124" text-anchor="middle">依据观测动态选择动作</text>
			<path class="ln" d="M376 104L412 104" marker-end="url(#pd-ah-l-m)"/>
			<path class="card" d="M454 68L496 104L454 140L412 104Z"/>
			<text class="t-xs t-sb" x="454" y="101" text-anchor="middle">响应</text>
			<text class="t-xs t-sb" x="454" y="116" text-anchor="middle">分流</text>
			<path class="ln-ok" d="M496 104L546 104" marker-end="url(#pd-ah-l-ok)"/>
			<text class="t-xs t-ok" x="521" y="95" text-anchor="middle">答复</text>
			<rect class="r-obs" x="550" y="68" width="122" height="72" rx="8"/>
			<g transform="translate(564 79)">
				<path class="ico ico-obs" d="M8 2L14 4.8V9.2C14 13 11.4 15.6 8 16.6C4.6 15.6 2 13 2 9.2V4.8L8 2Z"/>
				<path class="ico ico-obs" d="M5.5 9.5L7.3 11.3L11 7.6"/>
			</g>
			<text class="t-s t-b t-ink" x="586" y="92">完成验收</text>
			<text class="t-xs t-m" x="611" y="120" text-anchor="middle">对照测试 / 外部状态</text>
			<path class="ln-ok" d="M672 104L706 104" marker-end="url(#pd-ah-l-ok)"/>
			<rect class="r-ok" x="710" y="76" width="74" height="56" rx="8"/>
			<text class="t-b t-ok" x="747" y="109" text-anchor="middle">交付</text>
			<path class="ln dash" d="M611 140L611 172Q611 180 603 180L152 180Q144 180 144 172L144 144" marker-end="url(#pd-ah-l-m)"/>
			<rect class="lbl-chip" x="206" y="168" width="212" height="24" rx="6"/>
			<text class="t-xs t-m" x="312" y="184" text-anchor="middle">验收未通过：失败依据写回状态</text>
			<path class="ln-exec" d="M454 140L454 238Q454 248 464 248L492 248" marker-end="url(#pd-ah-l-exec)"/>
			<rect class="r-exec" x="414" y="196" width="80" height="22" rx="6"/>
			<text class="t-xs t-sb t-exec" x="454" y="211" text-anchor="middle">动作请求</text>
			<rect class="r-wn" x="496" y="212" width="124" height="72" rx="8"/>
			<g transform="translate(510 223)">
				<path class="ico ico-wn" d="M8 2L14 4.8V9.2C14 13 11.4 15.6 8 16.6C4.6 15.6 2 13 2 9.2V4.8L8 2Z"/>
			</g>
			<text class="t-s t-b t-ink" x="532" y="236">校验与授权</text>
			<text class="t-xs t-m" x="558" y="264" text-anchor="middle">参数 · 权限 · 确认</text>
			<path class="ln" d="M620 248L652 248" marker-end="url(#pd-ah-l-m)"/>
			<circle class="step-ring" cx="636" cy="231" r="9"/>
			<text class="step-num" x="636" y="235" text-anchor="middle">2</text>
			<rect class="r-exec" x="656" y="212" width="128" height="72" rx="8"/>
			<g transform="translate(670 223)">
				<rect class="ico ico-exec" x="1" y="2" width="14" height="13" rx="2.5"/>
				<path class="ico ico-exec" d="M4.5 6.5L7 9L4.5 11.5M8.8 11.5H11.5"/>
			</g>
			<text class="t-s t-b t-ink" x="694" y="236">环境执行</text>
			<text class="t-xs t-m" x="714" y="264" text-anchor="middle">产生新观测</text>
			<text class="t-xs t-math t-b t-exec" x="756" y="264">oₜ</text>
			<path class="ln-exec" d="M720 284L720 308Q720 318 710 318L96 318Q86 318 86 308L86 144" marker-end="url(#pd-ah-l-exec)"/>
			<rect class="r-obs" x="206" y="305" width="408" height="26" rx="6"/>
			<circle class="card" cx="222" cy="318" r="8.5"/>
			<text class="step-num t-obs" x="222" y="322" text-anchor="middle">3</text>
			<text class="t-xs t-sb t-obs" x="422" y="322" text-anchor="middle">观测反馈回路 · 返回值、报错或拒绝原因写回状态驱动下一轮</text>
		</svg>
	</div>
	<figcaption>示意：自主 Agent 闭环。外层运行时（Harness）把控预算、授权与外部验收，动作产生的新观测沿主闭环持续写回上下文并驱动下一步决策。</figcaption>
</figure>

若缺少中间纠偏，单步正确率为 $r$ 的模型在纯开环下连续推进 $n$ 步，端到端成功率会按 $r^n$ 指数衰减（例如 $r = 0.95$ 连跑 20 步，无纠偏成功率便降至 $0.95^{20} \approx 35.8\%$）。把步骤选择权交给模型后，外层运行时必须围绕闭环可控性同时回答四个正交问题——何时停机止损、哪些动作可放行、如何判定完成、出事如何回溯：

- **预算与显式终止**：为最大步数、Token 用量、总耗时与费用设置硬上限，触顶或收到取消信号时显式返回未完成状态，防止在错误路径上持续重试。
- **权限与副作用分级**：区分只读查询与不可逆写操作；删除数据、对外发送或资金变动在校验与授权阶段经由确定性策略或人工确认放行，拒绝原因写回观测供模型改选方案。
- **基于外部状态的验收**：模型停止发起工具调用仅代表当次生成结束；交付前应尽量对照测试结果、交易回执或文件状态核验任务是否真正完成。
- **可审计轨迹**：记录每轮决策、动作参数、环境观测与状态变更，为故障回溯与离线评估提供依据。

### 闭环推进策略

围绕这一基本闭环，学术界与工程界演化出若干典型的推进策略：

| 推进策略 | 核心机理 | 特点与局限 |
| --- | --- | --- |
| ReAct（Reasoning + Acting）[4] | 纯思维链推理在多步事实推理任务中易受参数幻觉与错误传播影响；Yao 等人将推理轨迹与外部动作交错，用实时观测锚定并修正后续推理 | 对未知环境适应性强，遇错可即时纠偏；步数增多后上下文持续拉长，易陷入局部重复 |
| Plan-and-Execute [5] | 先由规划阶段显式分解子目标与步骤依赖，再由执行器逐项落实并在阶段节点按需重规划；例如 ReWOO（Reasoning WithOut Observation）将规划与外部观测解耦以降低重复推理开销 | 宏观方向更稳定，适合长程多阶段任务；前期信息不足时初始计划易失效 |
| Reflexion 与独立审核 [6] | Shinn 等人提出不更新参数，将执行报错或评估信号转写为自然语言反思存入上下文记忆以指导下一轮尝试；工程中亦常引入独立上下文的审核者交叉核验 | 可显著提升复杂任务的通过率；增加调用轮次与费用，且模型自审容易沿用既有错误假设 |

生产实现中常将三者互补组合：外层维护显式计划把控阶段进度，单个子步骤内按 ReAct 动态探索，交付前接入确定性测试或独立审核者核验。

---

## 多 Agent 协作

超长任务、多领域并行调研与严格权限分域有一个共同瓶颈：单一上下文窗口很快会被大量检索原文、日志与试错记录填满，也难以对不同子环节施加差异化的权限隔离。

多 Agent 协作通过拆分执行边界解开这一局限：**协调者将任务派发给多个拥有独立上下文窗口与局部循环的子 Agent，各自在局部窗口内消化冗长的探索过程，只把精炼结论与关键证据回传汇总。**[7]

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 338" role="img" aria-labelledby="pd-t-ma pd-d-ma">
			<title id="pd-t-ma">单 Agent 并行调工具与多 Agent 独立上下文对比</title>
			<desc id="pd-d-ma">左侧展示单个 Agent 在同一主上下文内并行调用两个工具，大量原始文档与日志全部挤占主窗口；右侧展示协调者保持精炼的主上下文，将子任务分发给两个独立沙箱的子 Agent，各自在局部循环内消化探索过程并仅回传结论与证据。</desc>
			<defs>
				<marker id="pd-ah-ma-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="pd-ah-ma-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="370" height="306" rx="10"/>
			<text class="t-b" x="34" y="42">单 Agent 并行调工具</text>
			<text class="t-xs t-m" x="368" y="41" text-anchor="end">共享单一窗口</text>
			<rect class="r-bd-soft" x="34" y="60" width="334" height="84" rx="8"/>
			<text class="t-xs t-sb t-bd" x="48" y="80">单一主上下文（原始返回全部挤入）</text>
			<rect class="tok" x="48" y="92" width="44" height="26" rx="4"/>
			<text class="t-xs t-m" x="70" y="109" text-anchor="middle">目标</text>
			<rect class="r-bd" x="96" y="92" width="96" height="26" rx="4"/>
			<text class="t-xs t-ink" x="144" y="109" text-anchor="middle">原始文档全文 A</text>
			<rect class="r-bd" x="196" y="92" width="92" height="26" rx="4"/>
			<text class="t-xs t-ink" x="242" y="109" text-anchor="middle">原始日志 B</text>
			<rect class="tok-muted" x="292" y="92" width="64" height="26" rx="4"/>
			<text class="t-xs t-m" x="324" y="109" text-anchor="middle">试错…</text>
			<text class="t-xs t-m" x="201" y="135" text-anchor="middle">窗口迅速被中间过程细节填满</text>
			<path class="ln" d="M136 144C136 174 114 176 114 202" marker-end="url(#pd-ah-ma-m)"/>
			<path class="ln dash" d="M132 204C132 178 154 176 154 148" marker-end="url(#pd-ah-ma-m)"/>
			<path class="ln" d="M266 144C266 174 288 176 288 202" marker-end="url(#pd-ah-ma-m)"/>
			<path class="ln dash" d="M270 204C270 178 248 176 248 148" marker-end="url(#pd-ah-ma-m)"/>
			<rect class="r-exec" x="48" y="206" width="128" height="46" rx="8"/>
			<text class="t-s t-b t-ink" x="112" y="227" text-anchor="middle">工具 A</text>
			<text class="t-xs t-m" x="112" y="244" text-anchor="middle">原文直写主窗</text>
			<rect class="r-exec" x="226" y="206" width="128" height="46" rx="8"/>
			<text class="t-s t-b t-ink" x="290" y="227" text-anchor="middle">工具 B</text>
			<text class="t-xs t-m" x="290" y="244" text-anchor="middle">原文直写主窗</text>
			<text class="t-xs t-m" x="34" y="284">适合返回体较小、无须独立多步探索的并行只读查询；</text>
			<text class="t-xs t-m" x="34" y="302">无额外交接与状态同步开销。</text>
			<rect class="zone" x="404" y="16" width="400" height="306" rx="10"/>
			<text class="t-b" x="422" y="42">多 Agent 协作</text>
			<text class="t-xs t-ok t-sb" x="786" y="41" text-anchor="end">上下文与循环隔离</text>
			<rect class="r-model" x="438" y="60" width="332" height="72" rx="8"/>
			<text class="t-xs t-sb t-model" x="454" y="80">协调者主上下文（保持清爽精炼）</text>
			<rect class="tok" x="454" y="92" width="54" height="26" rx="4"/>
			<text class="t-xs t-m" x="481" y="109" text-anchor="middle">总目标</text>
			<rect class="r-ok" x="514" y="92" width="66" height="26" rx="4"/>
			<text class="t-xs t-ok" x="547" y="109" text-anchor="middle">结论 1</text>
			<rect class="r-ok" x="586" y="92" width="66" height="26" rx="4"/>
			<text class="t-xs t-ok" x="619" y="109" text-anchor="middle">结论 2</text>
			<rect class="tok dash" x="658" y="92" width="96" height="26" rx="4"/>
			<text class="t-xs t-m" x="706" y="109" text-anchor="middle">充足窗口余量</text>
			<path class="ln" d="M510 132C498 152 486 158 482 178" marker-end="url(#pd-ah-ma-m)"/>
			<path class="ln-ok" d="M506 180C510 160 522 154 534 136" marker-end="url(#pd-ah-ma-ok)"/>
			<path class="ln" d="M698 132C710 152 722 158 726 178" marker-end="url(#pd-ah-ma-m)"/>
			<path class="ln-ok" d="M702 180C698 160 686 154 674 136" marker-end="url(#pd-ah-ma-ok)"/>
			<text class="t-xs t-ok t-sb" x="604" y="156" text-anchor="middle">仅回传结论与证据</text>
			<rect class="r-ctx" x="420" y="184" width="174" height="78" rx="8"/>
			<text class="t-s t-b t-ink" x="434" y="205">子 Agent 1</text>
			<text class="t-xs t-ctx" x="580" y="204" text-anchor="end">独立窗口</text>
			<rect class="tok" x="434" y="216" width="146" height="22" rx="4"/>
			<text class="t-xs t-m" x="507" y="231" text-anchor="middle">局部循环 · 消化检索与试错</text>
			<text class="t-xs t-m" x="507" y="253" text-anchor="middle">专属只读 / 分域工具权限</text>
			<rect class="r-ctx" x="614" y="184" width="174" height="78" rx="8"/>
			<text class="t-s t-b t-ink" x="628" y="205">子 Agent 2</text>
			<text class="t-xs t-ctx" x="774" y="204" text-anchor="end">独立窗口</text>
			<rect class="tok" x="628" y="216" width="146" height="22" rx="4"/>
			<text class="t-xs t-m" x="701" y="231" text-anchor="middle">局部循环 · 消化检索与试错</text>
			<text class="t-xs t-m" x="701" y="253" text-anchor="middle">专属只读 / 分域工具权限</text>
			<text class="t-xs t-m" x="422" y="284">适合中间探索冗长需隔离处理、权限分域或并行调研；</text>
			<text class="t-xs t-m" x="422" y="302">代价是总 Token 消耗倍增与交接信息损耗。</text>
		</svg>
	</div>
	<figcaption>示意：单 Agent 并行调工具与多 Agent 协作在上下文边界上的差异。多 Agent 借助独立窗口消化冗长探索过程并隔离工具权限。</figcaption>
</figure>

按协调方式，多 Agent 协作主要分为两类：

- **确定性编排协调**：任务拆分、并行调度与汇总规则由代码固定，各执行节点内部运行独立的局部 Agent 循环，适用于职责稳定的多阶段流水线。
- **主 Agent 动态分派**：由主 Agent 依据当前进展动态决定派生子 Agent 的数量与目标，再综合验证各路返回结果。

多 Agent 带来的能力提升伴随着显著的计算成本。协调者—工作者架构通过并行探索与独立上下文提高复杂任务的完成质量，但每个子 Agent 各自维护独立循环与前缀上下文，总 Token 消耗也随之成倍增长；若子任务之间强耦合或交接约定含糊，上下文割裂反而会造成信息损耗与结论冲突。[7]

---

## 选型对照

上述六种范式在真实系统中很少孤立存在；按外层由谁掌控主控制流，常见的混合组合包括：[1][2]

- **多轮对话按需触发工具与闭环**：顶层以多轮对话维系交互；常规问答直接单次生成，实时查数触发单步工具调用，复杂排错或代码修改则在当轮内部启动自主 Agent 循环，结束后将结论交回对话流。
- **工作流嵌套 Agent 节点**：鉴权、落库、审批与通知由确定性工作流固定执行，仅在路径开放的局部环节（如异常根因调查、跨文档核证）接入受预算约束的自主 Agent 节点。
- **Agent 调用工作流工具**：顶层由自主 Agent 面向开放目标规划步骤，同时将高频、严苛且步骤稳定的子流程（如标准化发布流水线、带幂等与对账逻辑的退款流程）封装为单个确定性工具供其调用。
- **单 Agent 局部派生子 Agent**：常态下维持单一上下文循环以控制开销，仅当某一调研分支会产生大量中间材料时，临时派生隔离上下文的子 Agent 归整证据并回传结论。

下表汇总了六种执行范式的核心机制、适用场景与主要代价：

| 执行范式 | 核心机制 | 适用场景 | 主要工程代价 |
| --- | --- | --- | --- |
| 单次生成 | 单次条件映射与响应校验 | 资料齐备的分类、摘要、翻译、抽取与改写 | 延迟与费用基准，行为最为稳定 |
| 多轮对话 | 应用侧轨迹持久化与跨轮上下文拼接 | 连续追问、逐步澄清与多轮协商交互 | 需维护会话状态与长历史裁剪策略 |
| 工具调用 | 工具定义声明、结构化调用请求与宿主校验执行 | 读取外部实时数据或触发确定性外部动作 | 引入参数校验、权限控制与外部接口容错 |
| 预定义工作流 | 代码级有向图编排（串联、路由、并行、修订） | 步骤与分支可枚举的多阶段流程与强合规链路 | 节点编排维护成本与多步延迟累加 |
| 自主 Agent | 观测—动作动态闭环与运行时围栏（预算、授权、验收） | 路径开放、依赖执行反馈动态纠偏的任务 | 步数与费用波动、错误传播、需完备验收与风控 |
| 多 Agent 协作 | 独立上下文窗口、局部循环与协调汇总 | 冗长探索过程隔离、权限分域或并行独立调研 | Token 消耗成倍增长、上下文割裂与交接归并复杂 |

在设计具体系统时，通常从满足需求的最小形态起步：将鉴权、阈值与状态流转等硬约束保留在确定性代码中，把语义理解与开放探索交由模型处理，并在真实评估暴露出瓶颈时按环节引入更高阶的结构。[1][2]

---

## 参考文献

- [1] [Anthropic：Building effective agents](https://www.anthropic.com/research/building-effective-agents)：工作流四种基础拓扑、Workflow 与自主 Agent 的边界、工具接口（ACI）清晰度与从简单形态起步的原则。
- [2] [OpenAI：A practical guide to building agents](https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf)：单 Agent 闭环、工具副作用分级与护栏（guardrails）、人工确认及单/多 Agent 演进时机。
- [3] [Anthropic：Effective harnesses for long-running agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents)：外层运行时（Harness）的边界管理与基于外部测试及状态的完成验收。
- [4] [Yao 等：ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)：将推理轨迹与外部动作、环境观测交错结合以缓解闭卷推理幻觉的闭环范式（ICLR 2023）。
- [5] [Xu 等：ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models](https://arxiv.org/abs/2305.18323)：将规划阶段与工具观测执行解耦的代表架构（2023）。
- [6] [Shinn 等：Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366)：不更新模型权重、利用自然语言反思与上下文记忆驱动跨轮纠偏的机制（NeurIPS 2023）。
- [7] [Anthropic：How we built our multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system)：协调者—工作者多 Agent 架构的并行探索收益、上下文隔离与 Token 成本分析。
