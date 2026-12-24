---
pageClass: cs-article
---

# 指令微调

经过数万亿词元预训练得到的基座模型（Base Model），本质上是一个无条件文本续写器：给定一段提示，它只会顺着互联网语料的统计分布往下续写，面对一个问题时可能接着列出第二个问题，而不是直接给出回答。**指令微调**（SFT，Supervised Fine-Tuning）用高质量的「指令—回复」示范样本对基座进行有监督训练，将其输出分布从开放续写塑形为遵循用户意图的条件对话 [1][2]。

---

## 从续写到指令遵循

预训练阶段学习的是整段文本的联合概率 $P_\theta(w_{1:T})$，语料中所有位置的词元都平等贡献交叉熵损失。进入指令微调后，每条样本由输入上下文 $x$（包含系统指令、用户提问或历史轮次）与期望助手回复 $y$ 构成，训练目标转为最大化条件对数似然 $P_\theta(y \mid x)$。

若将整段多轮对话拼接为长度为 $T$ 的统一词元序列 $w_{1:T}$，引入逐位置二进制掩码 $m_t \in \{0, 1\}$ 标出属于助手回复的区间，则单条样本的指令微调损失定义为：

$$
\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{\sum_{t=1}^{T} m_t} \sum_{t=1}^{T} m_t \log P_\theta(w_t \mid w_{<t})
$$

其中 $w_{<t}$ 表示第 $t$ 个位置之前的全部前文词元（包含完整的系统提示与用户输入），分母 $\sum_{t=1}^{T} m_t$ 为当前样本中有效助手词元的总数，确保长短不同的回复按单词元平均交叉熵计权，不因回复过长而主导整个批次梯度。

举一个具体数值算例：假设一段代码审阅请求包含 $500$ 个输入词元（系统规范与待审代码）和 $50$ 个助手回复词元。如果对全序列求平均损失，超过 $90\%$ 的梯度都在逼模型背诵用户的提问与代码原文；加上仅助手掩码（Assistant-only Loss Mask）后，这 $500$ 个输入词元仅参与前向注意力计算以提供条件上下文，反向传播的损失全额集中在 $50$ 个回复词元上，使单位步长的有效学习信号提升一个数量级。

---

## 对话模板与掩码

### 角色标记与掩码边界

自回归模型本身只能看见一条一维词元流，区分「谁在说话、何时轮到助手作答、何时应当停笔」完全依赖**对话模板**（Chat Template）。模板通过词表中预留的特殊控制词元（如 `<|im_start|>`、`<|im_end|>` 或 `<EOS>`）把结构化消息数组展开为确定性序列，使模型在推理期只要看到助手角色前缀，就能立即切换至回复分布。

在构造逐位置标签时，掩码边界有两条容易出错的硬细节：

- **必须把回复末尾的结束符纳入掩码**（$m_t = 1$）：如果只对回复正文计算损失而把 `<|im_end|>` 或 `<EOS>` 置零，模型就永远学不到「答完应当停止」，推理期会不停往下生成多余废话，甚至自行伪造下一轮用户输入。
- **多轮对话逐轮叠加掩码**：对于包含 $K$ 轮交互的长对话，只需一次前向传播即可同时监督全部 $K$ 段助手回复——每一轮助手词元在因果掩码下天然以此前所有轮次为条件，无需把 $K$ 轮对话拆成 $K$ 条独立样本重复计算前缀。

在极少数「指令极长、回复仅几个词（如多项选择分类）」的场景下，有研究指出对指令部分保留小权重辅助损失有时能缓解过拟合 [3]；但在通用多轮对话训练中，坚持仅助手掩码仍是主流标准，因为拟合用户输入会污染模型语言风格，并诱发角色越界。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 338" role="img" aria-labelledby="sft-t-mask sft-d-mask">
			<title id="sft-t-mask">多轮对话序列化、仅助手损失掩码与打包块对角注意力隔离</title>
			<desc id="sft-d-mask">上方水平磁带展示经 Chat Template 展开后的两轮对话词元序列（含角色起始符、正文与结束符），正下方严格对齐二进制掩码轨 m_t：System 与 User 片段置 0 且仅提供前文条件，Assistant 回复正文与末尾结束符置 1 并回传梯度。底部展示两条独立对话拼入同一长序列时的块对角因果注意力矩阵，通过屏蔽跨对话区域防止上下文串味。</desc>
			<defs>
				<marker id="sft-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sft-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="24" y="28">01 · CHAT TEMPLATE &amp; LOSS MASK · 序列化词元带与逐位置掩码严格对齐</text>
			<rect class="r-ctx" x="24" y="44" width="112" height="44" rx="5"/>
			<text class="t-xs t-b t-ink" x="80" y="63" text-anchor="middle">System</text>
			<text class="t-xs t-mono t-m" x="80" y="79" text-anchor="middle">&lt;sys&gt; 规则</text>
			<rect class="r-user" x="142" y="44" width="136" height="44" rx="5"/>
			<text class="t-xs t-b t-user" x="210" y="63" text-anchor="middle">User 1</text>
			<text class="t-xs t-m" x="210" y="79" text-anchor="middle">首轮提问 + 结束符</text>
			<rect class="r-model" x="284" y="44" width="176" height="44" rx="5"/>
			<text class="t-xs t-b t-model" x="372" y="63" text-anchor="middle">Assistant 1 正文</text>
			<text class="t-xs t-m" x="372" y="79" text-anchor="middle">逐步自回归预测</text>
			<rect class="r-ok" x="464" y="44" width="54" height="44" rx="5"/>
			<text class="t-xs t-mono t-b t-ok" x="491" y="70" text-anchor="middle">EOS</text>
			<rect class="r-user" x="524" y="44" width="130" height="44" rx="5"/>
			<text class="t-xs t-b t-user" x="589" y="63" text-anchor="middle">User 2</text>
			<text class="t-xs t-m" x="589" y="79" text-anchor="middle">追问上下文</text>
			<rect class="r-model" x="660" y="44" width="180" height="44" rx="5"/>
			<text class="t-xs t-b t-model" x="750" y="63" text-anchor="middle">Assistant 2 正文</text>
			<text class="t-xs t-m" x="750" y="79" text-anchor="middle">以全部前文为条件</text>
			<rect class="r-ok" x="844" y="44" width="54" height="44" rx="5"/>
			<text class="t-xs t-mono t-b t-ok" x="871" y="70" text-anchor="middle">EOS</text>
			<rect class="tok-muted" x="24" y="106" width="254" height="32" rx="5"/>
			<text class="t-xs t-mono t-m" x="151" y="126" text-anchor="middle">m_t = 0（忽略损失 · 仅提供条件）</text>
			<rect class="r-ok" x="284" y="106" width="234" height="32" rx="5"/>
			<text class="t-xs t-mono t-b t-ok" x="401" y="126" text-anchor="middle">m_t = 1（计算损失含 EOS）</text>
			<rect class="tok-muted" x="524" y="106" width="130" height="32" rx="5"/>
			<text class="t-xs t-mono t-m" x="589" y="126" text-anchor="middle">m_t = 0（忽略）</text>
			<rect class="r-ok" x="660" y="106" width="238" height="32" rx="5"/>
			<text class="t-xs t-mono t-b t-ok" x="779" y="126" text-anchor="middle">m_t = 1（计算损失含 EOS）</text>
			<path class="ln-ok" d="M401 138 V162" marker-end="url(#sft-ah-ok)"/>
			<path class="ln-ok" d="M779 138 V162" marker-end="url(#sft-ah-ok)"/>
			<text class="t-xs t-ok t-sb" x="412" y="156">回传梯度更新权重</text>
			<text class="t-xs t-ok t-sb" x="790" y="156">学习何时收尾</text>
			<line class="ln-soft dash" x1="24" y1="184" x2="896" y2="184"/>
			<text class="t-kicker t-exec" x="24" y="208">02 · SEQUENCE PACKING · 序列打包与块对角注意力隔离（杜绝跨样本串味）</text>
			<rect class="r-ctx" x="24" y="228" width="220" height="34" rx="5"/>
			<text class="t-xs t-b t-ink" x="134" y="249" text-anchor="middle">样本 A（位置 0 → L_A − 1）</text>
			<rect class="r-exec" x="248" y="228" width="220" height="34" rx="5"/>
			<text class="t-xs t-b t-exec" x="358" y="249" text-anchor="middle">样本 B（位置重置 0 → L_B − 1）</text>
			<text class="t-xs t-m" x="24" y="286">拼入单条定长序列省去大量 PAD 填充，</text>
			<text class="t-xs t-m" x="24" y="304">须同步重置 RoPE 位置编号并切断跨边界注意力</text>
			<path class="ln" d="M474 245 H534" marker-end="url(#sft-ah)"/>
			<rect class="zone" x="544" y="218" width="112" height="104" rx="6"/>
			<polygon class="r-ctx-hi" points="552,226 552,266 596,266"/>
			<rect class="r-bd-soft dash" x="552" y="272" width="44" height="42" rx="3"/>
			<text class="t-xs t-b t-bd" x="574" y="297" text-anchor="middle">-∞</text>
			<polygon class="r-exec" points="602,272 602,314 648,314"/>
			<text class="t-xs t-m" x="625" y="252" text-anchor="middle">-∞</text>
			<text class="t-xs t-b t-ink" x="676" y="242">块对角因果掩码</text>
			<text class="t-xs t-m" x="676" y="262">左下跨样本区强置 -∞，样本 B 看不见样本 A</text>
			<text class="t-xs t-m" x="676" y="282">若不隔离：B 的前向注意力会被 A 历史污染</text>
			<text class="t-xs t-ok t-sb" x="676" y="304">吞吐提升 2–4×，数学等价于独立训练</text>
		</svg>
	</div>
	<figcaption>示意：上轨通过二进制掩码把梯度聚焦在每轮助手回复及其结束符上；下轨在多条短对话打包训练时，通过重置位置编号与块对角掩码消除跨样本注意力串味。</figcaption>
</figure>

### 多轮打包与防串味

真实指令数据的长度分布极度偏斜：大量问答只有几百个词元，少数长文档摘要或代码任务长达数万词元。如果直接按批次内最长样本补齐 `<PAD>`，有效词元占比往往跌破 $30\%$。

工程上普遍采用**序列打包**（Sequence Packing）[4]，将多条独立对话首尾拼接成接近上限的定长序列。打包训练必须同步开启两项隔离约束，否则等价性会被破坏：

1. **块对角因果注意力掩码**：样本 B 的词元只能看到样本 B 内部此前的位置，左下角指向样本 A 的注意力分数全部置为 $-\infty$，杜绝无关历史污染语义。
2. **位置编号重置**：每条新样本的起始位置重新从 $0$ 计数，防止旋转位置编码（RoPE）把样本 B 的开头误判为长文末尾，导致推理期短输入分布失配。

---

## 数据规律与能力边界

### 表面对齐假说

长期以来，工程界习惯通过堆砌数百万条自动抓取的问答来提升指令效果。然而 **LIMA**（Less Is More for Alignment，2023） 提出了一项影响深远的判断——**表面对齐假说**（Superficial Alignment Hypothesis）：模型绝大部分世界知识与推理能力在预训练阶段就已经习得，指令微调只需极少量高质量、高多样性的示范样本，便足以教会模型以何种格式、语气和交互协议把既有能力表现出来 [5]。在实验中，LIMA 仅用 $1\,000$ 条人工精筛的多样化问答微调 $65\text{B}$ 基座，就在人工盲测中接近甚至匹敌经过更大规模后训练的同期模型 [5]。

这一假说并非意味着「数据越少越好」，而是把 SFT 数据的杠杆从**数量**拉回到了**多样性与信噪比**。早在 FLAN 与 Flan-T5 的大规模任务微调研究中就已证实，扩展**任务类型覆盖度**（从数十类扩展到上千类）和指令表述多样性，是提升未见任务零样本泛化的关键因素 [2][6]。重复一千遍同一种模板的问答，远不如覆盖代码调试、结构化抽取、拒答边界、多步推理与长文总结的少量精编样本。

### 知识注入的局限

表面对齐假说同时划清了 SFT 的能力天花板。当训练目标从「激活基座已有能力」越界到「强行灌输基座未见过的新事实」时，SFT 的副作用会迅速暴露：

| SFT 作用区间 | 核心机制 | 所需数据特征 | 典型风险 |
| --- | --- | --- | --- |
| **格式与协议激活** | 将基座已有能力映射到对话、工具调用或 JSON 输出协议 | 数千至数万条高信噪比、高多样性示范 | 模板过于单一会导致回答腔调僵化 |
| **垂直技能强化** | 强化代码、数学、推理等基座已有基础但不够稳定的输出模式 | 数十万条经校验的高质量解题轨迹 | 分布过于窄化会挤压通用对话能力 |
| **陌生事实强行灌输** | 试图靠少量监督样本让模型记住预训练未覆盖的新实体或私有知识 | 即使反复多轮训练仍极难建立完整关联 | 诱发模型学会「编造看似合理的确定回答」，显著拉高幻觉率 |

**SFT 擅长改变模型「怎么说」，但不擅长低成本改变模型「知道什么」。** 面对预训练未曾见过的冷门事实，强行用交叉熵把标准答案压给模型，往往让模型习得「不管是否确知都要自信作答」的捷径策略，最终在分布外提问上产出更难察觉的流畅幻觉。需要更新时效知识或注入大规模私有语料时，继续预训练或检索增强远比硬塞 SFT 样本稳妥。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 286" role="img" aria-labelledby="sft-t-dist sft-d-dist">
			<title id="sft-t-dist">指令微调的分布塑形机理与能力边界示意</title>
			<desc id="sft-d-dist">左侧对比预训练基座的宽谱无条件续写分布（同时包含继续提问、论坛灌水、代码碎片与直接解答）与 SFT 聚焦后的指令响应子空间，展示质量高、多样性足的样本如何把概率质量收束至合规回答区。右侧展示两个操作边界：在基座已有知识圈内微调属于安全激活区，而越过基座覆盖范围强行灌输陌生事实或过度训练则落入幻觉与遗忘风险区。</desc>
			<defs>
				<marker id="sft-d-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="sft-d-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="504" height="254" rx="10"/>
			<text class="t-kicker t-model" x="34" y="38">01 · DISTRIBUTION SHAPING · 从宽谱续写到指令子空间</text>
			<text class="t-xs t-b t-ink" x="128" y="64" text-anchor="middle">基座续写分布 P(w | x)</text>
			<line class="ln-soft" x1="40" y1="224" x2="220" y2="224"/>
			<rect class="bar-p" x="52" y="138" width="28" height="86" rx="3"/>
			<text class="t-xs t-m" x="66" y="242" text-anchor="middle">续问</text>
			<rect class="bar-p" x="92" y="116" width="28" height="108" rx="3"/>
			<text class="t-xs t-m" x="106" y="242" text-anchor="middle">灌水</text>
			<rect class="bar-p" x="132" y="158" width="28" height="66" rx="3"/>
			<text class="t-xs t-m" x="146" y="242" text-anchor="middle">碎片</text>
			<rect class="bar-p-hi" x="172" y="148" width="28" height="76" rx="3"/>
			<text class="t-xs t-b t-model" x="186" y="242" text-anchor="middle">解答</text>
			<path class="ln-ok" d="M236 146 H300" marker-end="url(#sft-d-ah-ok)"/>
			<text class="t-xs t-ok t-b" x="268" y="136" text-anchor="middle">SFT 塑形</text>
			<text class="t-xs t-m" x="268" y="164" text-anchor="middle">少量精编示范</text>
			<text class="t-xs t-b t-ok" x="406" y="64" text-anchor="middle">微调后分布 P_SFT(y | x)</text>
			<line class="ln-soft" x1="318" y1="224" x2="498" y2="224"/>
			<rect class="tok-muted" x="330" y="212" width="28" height="12" rx="2"/>
			<text class="t-xs t-m" x="344" y="242" text-anchor="middle">续问</text>
			<rect class="tok-muted" x="370" y="216" width="28" height="8" rx="2"/>
			<text class="t-xs t-m" x="384" y="242" text-anchor="middle">灌水</text>
			<rect class="tok-muted" x="410" y="210" width="28" height="14" rx="2"/>
			<text class="t-xs t-m" x="424" y="242" text-anchor="middle">碎片</text>
			<rect class="r-ok" x="450" y="84" width="28" height="140" rx="3"/>
			<text class="t-xs t-b t-ok" x="464" y="242" text-anchor="middle">解答</text>
			<rect class="zone-subtle" x="536" y="16" width="348" height="254" rx="10"/>
			<text class="t-kicker t-bd" x="554" y="38">02 · CAPABILITY BOUNDARY · 能力边界判据</text>
			<rect class="r-ok" x="556" y="58" width="308" height="90" rx="8"/>
			<text class="t-xs t-b t-ok" x="572" y="80">基座能力激活区（高收益）</text>
			<text class="t-xs t-m" x="572" y="100">• 预训练已具备底层知识与代码逻辑</text>
			<text class="t-xs t-m" x="572" y="118">• SFT 负责对齐回复格式、边界与语气</text>
			<text class="t-xs t-m" x="572" y="136">• 步数克制，通用基准几乎不掉点</text>
			<rect class="r-bd-soft" x="556" y="164" width="308" height="90" rx="8"/>
			<text class="t-xs t-b t-bd" x="572" y="186">强行背诵与过拟合区（高风险）</text>
			<text class="t-xs t-m" x="572" y="206">• 硬塞陌生私有事实 → 诱发自信幻觉</text>
			<text class="t-xs t-m" x="572" y="224">• 单一窄领域多轮猛训 → 灾难性遗忘</text>
			<text class="t-xs t-m" x="572" y="242">• 需改走继续预训练、检索或重放混配</text>
		</svg>
	</div>
	<figcaption>示意：SFT 本质上是把基座原有的宽谱续写概率集中到指令回复子空间；一旦试图用少量监督样本硬背陌生知识，反而容易触发幻觉与遗忘。</figcaption>
</figure>

---

## 退火与灾难性遗忘

指令微调通常直接在完整预训练权重上执行梯度更新。由于 SFT 数据量往往比预训练小三到五个数量级，且分布高度集中在对话格式上，如果优化步幅过大或迭代轮次过多，模型会在拟合训练集表面风格的同时冲刷掉预训练建立的通用表征，引发**灾难性遗忘**（Catastrophic Forgetting），即对齐文献中常提到的对齐税（Alignment Tax）[1]。

控制遗忘并让模型平滑收敛，实践上围绕四条护栏展开：

1. **克制学习率与轮次**：SFT 峰值学习率通常仅为预训练峰值的 $1/10$ 到 $1/50$（如 $5 \times 10^{-6} \sim 2 \times 10^{-5}$），配合短预热与余弦退火降至零；多数高质量数据集只需训练 $1 \sim 3$ 个轮次（Epoch）。
2. **区分验证损失与生成质量**：在 SFT 中常见一种反直觉现象——第 2 轮以后验证集交叉熵损失已开始抬头，但人工评估的格式完整度与可读性反而略升。这源于模型对高频句式和客套话过度自信，压低了其他等价表述的概率，导致负对数似然上升。因此不能单凭验证损失选点，必须结合下游基准与生成多样性联合评估。
3. **通用数据重放**（Data Replay）：在进行垂直领域（如医疗、金融或特定编程语言）SFT 时，在训练集中按 $10\% \sim 30\%$ 的比例混入通用指令样本或少量高质量预训练语料，相当于在梯度空间施加锚点约束，可大幅减轻通用推理与指令遵循能力的回退。
4. **控制合成数据同质化**：使用强模型批量蒸馏合成指令数据时，若缺乏主题分层与语义去重，模型会迅速塌缩到单一模板腔调并放大教师模型的固有偏好；在进入 SFT 前执行语义聚类采样与客观校验，比盲目扩大合成规模更有效。

---

## 参考文献

- [1] [Ouyang et al. (2022)：Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)：InstructGPT 论文，系统确立从预训练基座经 SFT 到偏好对齐的三阶段范式并定量分析对齐税。
- [2] [Wei et al. (2021)：Finetuned Language Models Are Zero-Shot Learners](https://arxiv.org/abs/2109.01652)：FLAN 论文，证明跨多样化任务模板的指令微调可显著激活大语言模型的零样本泛化能力。
- [3] [Shi et al. (2024)：Instruction Tuning With Loss Over Instructions](https://arxiv.org/abs/2405.14394)：系统对比仅助手掩码与保留指令损失在不同长度比任务上的泛化差异。
- [4] [Krell et al. (2021)：Efficient Sequence Packing without Cross-contamination: Accelerating Large Language Models without Impacting Performance](https://arxiv.org/abs/2107.02027)：系统给出序列打包与块对角注意力隔离、位置重置的无串味等价实现。
- [5] [Zhou et al. (2023)：LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206)：提出表面对齐假说，实证表明少量高质量、高多样性样本即可释放基座对话能力。
- [6] [Chung et al. (2022)：Scaling Instruction-Finetuned Language Models](https://arxiv.org/abs/2210.11416)：Flan-T5 论文，系统研究任务数量、模型规模与思维链样本对指令微调泛化的共同作用。
