---
pageClass: cs-article
---

# 语言模型评估

语言模型评估首先检验模型如何给未见文本分配概率质量，再将其与下游生成行为区分开来。平均负对数似然（NLL，Negative Log-Likelihood）和困惑度（PPL，Perplexity）衡量的是概率分布的拟合程度，而非任务正确率或置信度校准水平；分词器、上下文截断与滑窗计分规则共同构成指标定义本身，缺一不可。

---

## 困惑度与似然

设测试文本经分词后得到长度为 $T$ 的离散词元（Token）序列 $w_{1:T}$，参数为 $\theta$ 的自回归语言模型在位置 $t$ 给出条件概率 $P_\theta(w_t \mid w_{<t})$，其中 $w_{<t}$ 表示 $w_t$ 之前的左侧上下文。以自然对数 $\log$ 计，序列的平均负对数似然定义为：

$$
\operatorname{NLL}(w_{1:T}) = -\frac{1}{T} \sum_{t=1}^{T} \log P_\theta(w_t \mid w_{<t})
$$

困惑度是平均负对数似然的指数形式 [1]：

$$
\operatorname{PPL}(w_{1:T}) = \exp\!\left(\operatorname{NLL}(w_{1:T})\right) = \left(\prod_{t=1}^{T} P_\theta(w_t \mid w_{<t})\right)^{-1/T}
$$

**NLL 越小，真实目标词元概率的几何平均越高，PPL 则是这一几何平均的倒数。** 如果每一步模型都在固定的 $k$ 个候选词元上均匀分配概率且目标恒在其中，那么 $\operatorname{PPL} = k$，这就是「有效分支因子」直觉的来源。但在真实长尾分布下，高概率高频词与低概率罕见词混在一起，困惑度数值只反映几何平均水平，并不意味着模型每步恰好保留了这么多等概率候选。

假设某段测试序列包含 4 个计分位置，模型对真实下一词元给出的条件概率依次为 $0.8, 0.5, 0.25, 1.0$：

$$
\operatorname{NLL} = -\frac{1}{4}\log(0.8 \times 0.5 \times 0.25 \times 1.0) = -\frac{1}{4}\log 0.1 \approx 0.5756
$$

$$
\operatorname{PPL} = \exp(0.5756) \approx 1.778
$$

评测整个测试集时，**绝不能先分别算出每条样本的 PPL 再求算术平均**。因为指数函数严格凸且不同样本长度不等，逐样本平均会过度放大短样本与极端高困惑度样本的权重。正确做法是先累加整个测试集所有有效位置的负对数概率总和，再除以总有效词元数，最后做一次指数运算：

$$
\operatorname{PPL}_{\mathcal{D}} = \exp\!\left(\frac{\sum_{x \in \mathcal{D}} \sum_{t=1}^{|x|} -\log P_\theta(w_t \mid w_{<t})}{\sum_{x \in \mathcal{D}} |x|}\right)
$$

其中 $\mathcal{D}$ 为测试语料，$|x|$ 为单条样本参与计分的有效词元数，填充符 `<PAD>` 与被遮蔽的前缀位置均不计入分子与分母。

---

## 跨分词器可比性

困惑度按词元平均，因此**不同词表或不同分词器（Tokenizer）产出的 PPL 数值无法直接比较**。字节对编码（BPE，Byte Pair Encoding）等子词算法随词表大小与训练语料变化，会把同一段原始文本切成截然不同的预测步数 [2]。

### 词表粒度失真

设想同一段 UTF-8 长度为 $32\text{ B}$ 的原文，两个语言模型赋予整段文本的联合概率完全相同，即总负对数似然均为 $\sum -\log P = 12.0\text{ nats}$。模型 A 使用大词表，将原文切为 $6$ 个词元；模型 B 使用细粒度词表，将同一原文切为 $10$ 个词元：

$$
\operatorname{PPL}_A = \exp\!\left(\frac{12.0}{6}\right) = e^{2.0} \approx 7.39,\qquad
\operatorname{PPL}_B = \exp\!\left(\frac{12.0}{10}\right) = e^{1.2} \approx 3.32
$$

两个模型对原文的压缩能力完全一致，细粒度分词却凭空把 PPL 拉低了一半以上。原因在于更细的分词把一个难预测的整词拆成多个子词：首子词承担主要不确定性，后续子词条件概率接近 $1$，从而把每步平均负对数似然摊薄。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 316" role="img" aria-labelledby="lm-t-bpb lm-d-bpb">
			<title id="lm-t-bpb">同一原文在不同词表粒度下的 PPL 失真与 BPB 统一口径对照</title>
			<desc id="lm-d-bpb">上下对齐两条词元磁带展示同一段 32 字节原文在总负对数似然同为 12.0 nats 时的表现：上轨大词表切成 6 个词元，单步均值偏高导致 PPL 为 7.39；下轨细粒度词表切成 10 个词元，把不确定性摊薄到更多子词，PPL 降至 3.32；右侧经 UTF-8 字节数统一换算后，两者比特每字节 BPB 严格收敛到同一数值 0.541。</desc>
			<defs>
				<marker id="lm-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="lm-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="28">SAME RAW TEXT · 32 BYTES · TOTAL NLL = 12.0 NATS（联合概率完全一致）</text>
			<text class="t-xs t-b t-ctx" x="24" y="64">大词表分词（T = 6）</text>
			<rect class="r-ctx" x="24" y="76" width="76" height="36" rx="5"/><text class="t-xs t-mono t-ink" x="62" y="98" text-anchor="middle">w₁</text>
			<rect class="r-ctx" x="104" y="76" width="76" height="36" rx="5"/><text class="t-xs t-mono t-ink" x="142" y="98" text-anchor="middle">w₂</text>
			<rect class="r-ctx" x="184" y="76" width="76" height="36" rx="5"/><text class="t-xs t-mono t-ink" x="222" y="98" text-anchor="middle">w₃</text>
			<rect class="r-ctx" x="264" y="76" width="76" height="36" rx="5"/><text class="t-xs t-mono t-ink" x="302" y="98" text-anchor="middle">w₄</text>
			<rect class="r-ctx" x="344" y="76" width="76" height="36" rx="5"/><text class="t-xs t-mono t-ink" x="382" y="98" text-anchor="middle">w₅</text>
			<rect class="r-ctx" x="424" y="76" width="76" height="36" rx="5"/><text class="t-xs t-mono t-ink" x="462" y="98" text-anchor="middle">w₆</text>
			<path class="ln" d="M504 94H544" marker-end="url(#lm-ah-m)"/>
			<rect class="r-bd-soft" x="548" y="72" width="132" height="44" rx="7"/>
			<text class="t-xs t-mono t-b t-bd" x="614" y="91" text-anchor="middle">PPL = 7.39</text>
			<text class="t-xs t-m" x="614" y="108" text-anchor="middle">12.0 / 6 = 2.00</text>
			<text class="t-xs t-b t-exec" x="24" y="156">细粒度分词（T = 10，后缀子词条件概率高）</text>
			<rect class="r-exec" x="24" y="168" width="44" height="36" rx="5"/><text class="t-xs t-mono t-ink" x="46" y="190" text-anchor="middle">t₁</text>
			<rect class="tok-muted" x="72" y="168" width="44" height="36" rx="5"/><text class="t-xs t-mono t-m" x="94" y="190" text-anchor="middle">t₂</text>
			<rect class="r-exec" x="120" y="168" width="44" height="36" rx="5"/><text class="t-xs t-mono t-ink" x="142" y="190" text-anchor="middle">t₃</text>
			<rect class="tok-muted" x="168" y="168" width="44" height="36" rx="5"/><text class="t-xs t-mono t-m" x="190" y="190" text-anchor="middle">t₄</text>
			<rect class="r-exec" x="216" y="168" width="44" height="36" rx="5"/><text class="t-xs t-mono t-ink" x="238" y="190" text-anchor="middle">t₅</text>
			<rect class="tok-muted" x="264" y="168" width="44" height="36" rx="5"/><text class="t-xs t-mono t-m" x="286" y="190" text-anchor="middle">t₆</text>
			<rect class="r-exec" x="312" y="168" width="44" height="36" rx="5"/><text class="t-xs t-mono t-ink" x="334" y="190" text-anchor="middle">t₇</text>
			<rect class="tok-muted" x="360" y="168" width="44" height="36" rx="5"/><text class="t-xs t-mono t-m" x="382" y="190" text-anchor="middle">t₈</text>
			<rect class="r-exec" x="408" y="168" width="44" height="36" rx="5"/><text class="t-xs t-mono t-ink" x="430" y="190" text-anchor="middle">t₉</text>
			<rect class="tok-muted" x="456" y="168" width="44" height="36" rx="5"/><text class="t-xs t-mono t-m" x="478" y="190" text-anchor="middle">t₁₀</text>
			<path class="ln" d="M504 186H544" marker-end="url(#lm-ah-m)"/>
			<rect class="r-wn" x="548" y="164" width="132" height="44" rx="7"/>
			<text class="t-xs t-mono t-b t-wn" x="614" y="183" text-anchor="middle">PPL = 3.32</text>
			<text class="t-xs t-m" x="614" y="200" text-anchor="middle">12.0 / 10 = 1.20</text>
			<path class="ln-ok" d="M684 94C706 94 708 134 726 134" marker-end="url(#lm-ah-ok)"/>
			<path class="ln-ok" d="M684 186C706 186 708 150 726 150" marker-end="url(#lm-ah-ok)"/>
			<rect class="r-ok" x="730" y="102" width="128" height="80" rx="10"/>
			<text class="t-kicker t-ok" x="794" y="124" text-anchor="middle">BYTE NORM</text>
			<text class="t-s t-mono t-b t-ok" x="794" y="148" text-anchor="middle">BPB = 0.541</text>
			<text class="t-xs t-m" x="794" y="168" text-anchor="middle">统一除以 32 B</text>
			<rect class="card-soft" x="24" y="232" width="834" height="62" rx="8"/>
			<text class="t-xs t-b t-ink" x="40" y="255">跨分词器比较前提：原始字节串与解码结果必须保持可逆对应</text>
			<text class="t-xs t-m" x="40" y="277">若分词器在预处理阶段丢弃大小写、空白或将生僻字折成 &lt;UNK&gt;，即便除以原始字节数也会高估真实压缩率。</text>
		</svg>
	</div>
	<figcaption>示意：总负对数似然相同时，更细粒度的分词会拉低按词元计算的 PPL；按原始 UTF-8 字节数归一化为 BPB 后，两种词表回到同一压缩率标尺。</figcaption>
</figure>

直接比较两个模型的 PPL 时，必须同时冻结五项前提：原始测试文本与清洗方式、分词器与词表、起止符（`<BOS>` 与 `<EOS>`）添加规则、上下文截断与滑窗策略，以及首词元与文档边界的计分口径。

### 字节归一化与掩码

跨分词器比较时，应将总负对数似然改按原始文本的字节数或字符数归一化，并以 $2$ 为底换算为信息论比特单位，得到**比特每字节**（BPB，Bits-per-Byte）或**比特每字符**（BPC，Bits-per-Character）[1][3]：

$$
\operatorname{BPB}(x) = \frac{1}{L_{\text{byte}}(x)\,\log 2} \sum_{t=1}^{T} -\log P_\theta(w_t \mid w_{<t})
$$

其中 $L_{\text{byte}}(x)$ 为原文编码后的 UTF-8 字节数，$\log 2 \approx 0.6931$ 将自然对数单位（nat）换算为比特（bit）。沿用前例，$12.0\text{ nats}$ 除以 $32\text{ B} \times \log 2$，无论词元数 $T$ 是 $6$ 还是 $10$，均得到 $\operatorname{BPB} \approx 0.541\text{ bits/byte}$。BPB 依赖一条前提：分词器对原文的编码须近似无损；若预处理把不同大小写、标点或生僻字符折叠为 `<UNK>` 或相同序列，模型预测的只是简化后的映射字符串，换算出的 BPB 不能直接等同于原始字节串的概率密度。

另一类常见混淆来自掩码语言模型（MLM，Masked Language Model）。MLM 每次在双向遮蔽输入上恢复单个被盖住的位置，逐位置累加得到的**伪对数似然**（PLL，Pseudo-Log-Likelihood）定义为 [4]：

$$
\operatorname{PLL}(w_{1:T}) = \sum_{t=1}^{T} \log P_\theta\!\left(w_t \mid w_{\setminus t}\right)
$$

其中 $w_{\setminus t}$ 表示除位置 $t$ 外其余全部词元。由于条件里同时利用了左右两侧上下文，各项乘积之和并不构成归一化为 $1$ 的合法序列联合分布，由 PLL 换算出的伪困惑度（PPPL）与自回归模型的 PPL 属于不同数学对象，报告时须显式区分。

---

## 滑动窗口评测

当测试文档长度远超模型最大上下文窗口 $W$ 时，必须明确切分与计分协议 [5]。三种常见处理方式的偏差截然不同：

- **非重叠硬切分**：把长文档切成互不重叠的长度 $W$ 片段。每个新片段开头的词元都会失去本可利用的左侧历史，造成周期性的冷启动惩罚，人为抬高 PPL。
- **朴素重叠全计分**：按步长 $S < W$ 滑动窗口并对每个窗口内的全部词元计分。中间位置的词元被重复计入多次，而头尾词元计分次数较少，破坏了样本权重均衡。
- **带步长滑动窗口**（Strided Sliding Window）：窗口每次右移固定步长 $S$，左侧 $W - S$ 个旧词元仅作为条件上下文传入而不计入损失，**仅对右侧新露出的 $S$ 个词元计分**。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 300" role="img" aria-labelledby="lm-t-stride lm-d-stride">
			<title id="lm-t-stride">长序列评测中的三种窗口切分与带步长滑窗计分机理</title>
			<desc id="lm-d-stride">三条左对齐的长序列词元磁带对比三种切分方案：顶轨非重叠硬切分在每个窗口起点出现无历史上下文的冷启动高误差块；中轨朴素重叠全计分导致中间区段被两个窗口重复累加；底轨带步长滑窗让每个后续窗口保留左侧灰色历史上下文仅作条件输入，只对新右移出的步长区段计分一次，兼顾上下文完整与单次无重复计分。</desc>
			<text class="t-kicker" x="24" y="28">WINDOW SIZE W = 4 · 对比三种长文档计分方式（每格代表一个词元块）</text>
			<text class="t-xs t-b t-bd" x="24" y="64">01 · 非重叠硬切分（块首失语）</text>
			<rect class="r-ctx" x="230" y="46" width="66" height="32" rx="4"/><text class="t-xs t-ink" x="263" y="66" text-anchor="middle">B₁ 计分</text>
			<rect class="r-ctx" x="300" y="46" width="66" height="32" rx="4"/><text class="t-xs t-ink" x="333" y="66" text-anchor="middle">B₂ 计分</text>
			<rect class="r-ctx" x="370" y="46" width="66" height="32" rx="4"/><text class="t-xs t-ink" x="403" y="66" text-anchor="middle">B₃ 计分</text>
			<rect class="r-ctx" x="440" y="46" width="66" height="32" rx="4"/><text class="t-xs t-ink" x="473" y="66" text-anchor="middle">B₄ 计分</text>
			<line class="ln-bd" x1="511" y1="40" x2="511" y2="86"/>
			<rect class="r-bd" x="516" y="46" width="66" height="32" rx="4"/><text class="t-xs t-b t-bd" x="549" y="66" text-anchor="middle">B₅ 失历史</text>
			<rect class="r-ctx" x="586" y="46" width="66" height="32" rx="4"/><text class="t-xs t-ink" x="619" y="66" text-anchor="middle">B₆ 计分</text>
			<text class="t-xs t-bd" x="668" y="66">切缝处左侧清零，PPL 偏高</text>
			<line class="ln-soft dash" x1="24" y1="98" x2="856" y2="98"/>
			<text class="t-xs t-b t-wn" x="24" y="134">02 · 朴素重叠全计分（重复计权）</text>
			<rect class="r-ctx" x="230" y="114" width="66" height="28" rx="4"/><text class="t-xs t-ink" x="263" y="132" text-anchor="middle">B₁ ×1</text>
			<rect class="r-ctx" x="300" y="114" width="66" height="28" rx="4"/><text class="t-xs t-ink" x="333" y="132" text-anchor="middle">B₂ ×1</text>
			<rect class="r-wn" x="370" y="114" width="66" height="28" rx="4"/><text class="t-xs t-b t-wn" x="403" y="132" text-anchor="middle">B₃ ×2</text>
			<rect class="r-wn" x="440" y="114" width="66" height="28" rx="4"/><text class="t-xs t-b t-wn" x="473" y="132" text-anchor="middle">B₄ ×2</text>
			<rect class="r-ctx" x="516" y="114" width="66" height="28" rx="4"/><text class="t-xs t-ink" x="549" y="132" text-anchor="middle">B₅ ×1</text>
			<rect class="r-ctx" x="586" y="114" width="66" height="28" rx="4"/><text class="t-xs t-ink" x="619" y="132" text-anchor="middle">B₆ ×1</text>
			<text class="t-xs t-wn" x="668" y="132">重叠段重复计分，破坏均匀性</text>
			<line class="ln-soft dash" x1="24" y1="158" x2="856" y2="158"/>
			<text class="t-xs t-b t-ok" x="24" y="196">03 · 带步长滑窗（推荐，S = 2）</text>
			<text class="t-xs t-m" x="24" y="214">窗口 1：覆盖 B₁..B₄，全部计分</text>
			<text class="t-xs t-m" x="24" y="256">窗口 2：左留 B₃..B₄，仅新段计分</text>
			<rect class="r-ok" x="230" y="182" width="66" height="32" rx="4"/><text class="t-xs t-ok t-sb" x="263" y="202" text-anchor="middle">B₁ 计分</text>
			<rect class="r-ok" x="300" y="182" width="66" height="32" rx="4"/><text class="t-xs t-ok t-sb" x="333" y="202" text-anchor="middle">B₂ 计分</text>
			<rect class="r-ok" x="370" y="182" width="66" height="32" rx="4"/><text class="t-xs t-ok t-sb" x="403" y="202" text-anchor="middle">B₃ 计分</text>
			<rect class="r-ok" x="440" y="182" width="66" height="32" rx="4"/><text class="t-xs t-ok t-sb" x="473" y="202" text-anchor="middle">B₄ 计分</text>
			<rect class="tok-muted dash" x="370" y="226" width="66" height="32" rx="4"/><text class="t-xs t-m" x="403" y="246" text-anchor="middle">B₃ 仅语境</text>
			<rect class="tok-muted dash" x="440" y="226" width="66" height="32" rx="4"/><text class="t-xs t-m" x="473" y="246" text-anchor="middle">B₄ 仅语境</text>
			<rect class="r-ok" x="516" y="226" width="66" height="32" rx="4"/><text class="t-xs t-ok t-b" x="549" y="246" text-anchor="middle">B₅ 计分</text>
			<rect class="r-ok" x="586" y="226" width="66" height="32" rx="4"/><text class="t-xs t-ok t-b" x="619" y="246" text-anchor="middle">B₆ 计分</text>
			<text class="t-xs t-ok t-sb" x="668" y="210">每词元恰好计分 1 次 ✓</text>
			<text class="t-xs t-m" x="668" y="232">S 越小左侧语境越足</text>
			<text class="t-xs t-m" x="668" y="250">前向次数按 T/S 增长</text>
		</svg>
	</div>
	<figcaption>示意：带步长滑窗将旧窗口后半段作为仅提供条件信息的左侧上下文，只对新移入的步长片段计分，避免硬切冷启动与重复计权。</figcaption>
</figure>

在带步长滑窗下，第 $k$ 个窗口（起于 $a_k$、止于 $b_k = \min(a_k + W, T)$）仅将目标区间 $[b_{k-1}+1, b_k]$ 纳入损失。步长 $S$ 越小，每个词元可见的左侧历史越接近最大窗口 $W$，测得的 PPL 越低，但所需前向传播次数按 $\lceil (T - W)/S \rceil + 1$ 线性增加。因此报告长文本困惑度时，窗口宽度 $W$ 与步长 $S$ 必须成对披露。

文档边界处理同样会显著改变分数。将多篇独立文档用 `<EOS>` 串联拼满整个窗口（Packing）会允许注意力跨越文档边界获取主题先验，而逐文档重置上下文则更贴近独立请求场景；两种协议都合理，但不能跨协议对比分数。

---

## 泛化与报告口径

传统 $n$-gram 模型受限于离散计数表，评测时必须报告未登录词（OOV，Out-of-Vocabulary）比例、未见 $n$-gram 比例与平滑方法（如 Kneser-Ney 平滑）[6]，否则零概率事件会使对数似然发散。神经语言模型通过连续表示与子词分词消除了硬零概率，但在低频实体、跨领域迁移与长距依赖上依然会出现显著退化。

为区分模型是掌握了可迁移规律还是仅记住了训练语料的局部串，评测可结合四类受控切片：

- **实体替换**：保持句法结构不变，替换人名、地名或编号，检验条件概率是否稳健；
- **时间与领域切分**：严格使用训练截点之后发布的新文档或未见专业领域文本，排除数据泄漏带来的虚假低困惑度；
- **词频分层**：分别汇总高频功能词与低频实词的平均负对数似然，防止高频词掩盖长尾知识缺口；
- **最差样本归因**：检查 NLL 最高的极端位置，定位分词异常、格式噪声或逻辑断层。

**低困惑度不自动等价于高质量生成。** 困惑度仅在给定真实前缀（Teacher Forcing）下评估单步概率分配，无法直接衡量自由解码后的指令遵循度、事实正确性、证据忠实性、输出多样性或工具调用成功率。同时，同一文档内部相邻词元的误差高度相关，比较两个模型的 NLL 或 BPB 差异时，应以文档或独立样本为单位执行配对重采样（Paired Bootstrap），不能把数百万个词元当作彼此独立的样本去计算置信区间，否则会严重低估统计不确定性。

一次可复核的语言模型评测报告至少需要固定并公开以下项目：

| 报告维度 | 必含细节 | 失真风险 |
| --- | --- | --- |
| **模型与分词** | 权重版本、分词器版本、词表大小与特殊符规则 | 换词表直接改变词元总数与 PPL 标尺 |
| **语料与切分** | 测试集来源、发布时间截点、清洗去重口径与有效词元数 | 跨时间污染或重复文档拉低测试损失 |
| **窗口与边界** | 最大上下文长度 $W$、滑窗步长 $S$、文档拼接或重置方式 | 硬切冷启动或跨文档偷看改变条件信息 |
| **指标与检验** | 归一化单位（PPL / BPB / BPC）、文档级配对置信区间 | 逐样本平均 PPL 或按词元算显著性均会失真 |

---

## 参考文献

- [1] [Brown et al. (1992)：An Estimate of an Upper Bound for the Entropy of English](https://aclanthology.org/J92-1002/)：语言模型交叉熵上界、困惑度与按字符比特率评估的经典定义。
- [2] [Sennrich et al. (2016)：Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/)：BPE 子词切分机制及其对词表粒度与序列长度的影响。
- [3] [Gao et al. (2020)：The Pile: An 800GB Dataset of Diverse Text for Language Modeling](https://arxiv.org/abs/2101.00027)：提出以 Bits-per-Byte（BPB）作为跨分词器可比的语言模型核心评估口径。
- [4] [Salazar et al. (2020)：Masked Language Model Scoring](https://aclanthology.org/2020.acl-main.240/)：定义掩码语言模型的伪对数似然（PLL）与伪困惑度，厘清其与因果语言模型似然的边界。
- [5] [Hugging Face：Perplexity of fixed-length models](https://huggingface.co/docs/transformers/perplexity)：定长上下文模型使用带步长滑动窗口计算无重复困惑度的标准工程实现。
- [6] [Chen & Goodman (1996)：An Empirical Study of Smoothing Techniques for Language Modeling](https://aclanthology.org/P96-1041/)：离散 $n$-gram 模型中零频事件、平滑方法与困惑度表现的系统实证研究。
