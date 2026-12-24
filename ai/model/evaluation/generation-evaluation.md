---
pageClass: cs-article
---

# 生成评估

开放式生成通常存在多个同样合理的答案，因此评估不能只问「和参考文本像不像」，而要把四个维度清晰切开：生成协议是否固定、字面与语义重合能覆盖什么、声明是否忠实于来源且符合事实，以及模型差异是否经得起盲评与统计检验。不同维度常常相互冲突，必须分别报告而不能压成单一模糊总分。

---

## 固定协议与采样

模型输出受系统指令、提示词（Prompt）模板、少样本示例、解码温度（Temperature）、核采样阈值（Top-p）、最大输出长度、停止条件，以及上游检索片段排序的共同支配。只要这些条件之一发生变动，实验比较的就不再是单纯的模型差异。

评估单元同样必须与真实任务边界一致：摘要按文档计，问答按独立问题计，代码生成按可执行测试用例计，自主智能体（Agent）按完整任务轨迹计。把同一篇长答案拆成几十个句子当作彼此独立的样本，会忽略句间错误相关性并严重低估方差。

在非确定性采样（如温度大于 $0$）下，单次运行无法反映真实稳定性。面向具备确定性验证器的任务（如代码单测或数学验算），通常对每道题独立采样 $n$ 次，记录其中通过验证的次数 $c$，用无偏估计量计算前 $k$ 次尝试至少通过一次的概率 $\operatorname{pass@k}$ [1]：

$$
\operatorname{pass@k} = \mathbb{E}_{\text{problems}} \!\left[ 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}} \right]
$$

其中 $n \ge k$ 为实际采样总数，$c$ 为通过验证的样本数。假设某题采样 $n = 10$ 次，有 $c = 3$ 次通过全部单测：

$$
\operatorname{pass@1} = 1 - \frac{\binom{7}{1}}{\binom{10}{1}} = 0.300,\qquad
\operatorname{pass@3} = 1 - \frac{\binom{7}{3}}{\binom{10}{3}} = 1 - \frac{35}{120} \approx 0.708
$$

如果直接只采 $k$ 次来算经验比例，方差往往极高；先多采 $n$ 次再用组合无偏公式估算 $\operatorname{pass@k}$，能在相同评测集上得到更稳定的曲线。报告时须写明「单次成功率」「至少一次通过率」还是「全部尝试均通过」，三者对应截然不同的线上产品行为。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 328" role="img" aria-labelledby="gen-t-loop gen-d-loop">
			<title id="gen-t-loop">生成评估的分层验证与切片回归闭环</title>
			<desc id="gen-d-loop">自左向右展示可复核的生成评估链路：冻结样本与提示解码协议进入多次采样生成，产出分流进入三层校验轨道——优先走规则与单测执行器、其次走声明级证据核验、最难的开放质量走盲评标尺与校准评审；三路结果汇入配对 Bootstrap 统计检验与风险切片归因，并将失败样例沿底部虚线反馈用于诊断提示或模型版本回归。</desc>
			<defs>
				<marker id="gen-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="gen-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="gen-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="28">STRATIFIED GENERATION EVALUATION · 冻结协议 → 分层校验 → 配对归因</text>
			<rect class="r-ctx" x="24" y="96" width="142" height="104" rx="9"/>
			<text class="t-xs t-kicker t-ctx" x="95" y="118" text-anchor="middle">PROTOCOL</text>
			<text class="t-s t-b t-ink" x="95" y="142" text-anchor="middle">冻结样本与配置</text>
			<text class="t-xs t-m" x="95" y="164" text-anchor="middle">Prompt · 温度 · 种子</text>
			<text class="t-xs t-m" x="95" y="182" text-anchor="middle">检索片段与停止符</text>
			<path class="ln" d="M168 148H206" marker-end="url(#gen-ah-m)"/>
			<rect class="r-model" x="210" y="106" width="124" height="84" rx="9"/>
			<text class="t-xs t-kicker t-model" x="272" y="128" text-anchor="middle">SAMPLING</text>
			<text class="t-s t-b t-model" x="272" y="152" text-anchor="middle">重复生成 n 次</text>
			<text class="t-xs t-m" x="272" y="174" text-anchor="middle">保留每条完整轨迹</text>
			<path class="ln-ok" d="M336 130C368 130 374 72 406 72" marker-end="url(#gen-ah-ok)"/>
			<path class="ln" d="M336 148H406" marker-end="url(#gen-ah-m)"/>
			<path class="ln-model" d="M336 166C368 166 374 224 406 224" marker-end="url(#gen-ah-mod)"/>
			<rect class="r-ok" x="410" y="46" width="218" height="54" rx="7"/>
			<text class="t-xs t-b t-ok" x="426" y="68">L1 · 可执行与规则验证（优先）</text>
			<text class="t-xs t-m" x="426" y="87">单测 · Schema 校验 · 精确匹配</text>
			<rect class="r-obs" x="410" y="121" width="218" height="54" rx="7"/>
			<text class="t-xs t-b t-obs" x="426" y="143">L2 · 声明级证据对齐</text>
			<text class="t-xs t-m" x="426" y="162">拆分原子声明 · 核对引用支撑</text>
			<rect class="r-exec" x="410" y="196" width="218" height="54" rx="7"/>
			<text class="t-xs t-b t-exec" x="426" y="218">L3 · 盲评标尺与校准评审</text>
			<text class="t-xs t-m" x="426" y="237">分维打标 · 随机序 · 人工锚定</text>
			<path class="ln-ok" d="M630 72C662 72 668 130 700 130" marker-end="url(#gen-ah-ok)"/>
			<path class="ln" d="M630 148H700" marker-end="url(#gen-ah-m)"/>
			<path class="ln" d="M630 224C662 224 668 166 700 166" marker-end="url(#gen-ah-m)"/>
			<rect class="r-user" x="704" y="96" width="172" height="104" rx="9"/>
			<text class="t-xs t-kicker t-user" x="790" y="118" text-anchor="middle">AGGREGATE</text>
			<text class="t-s t-b t-ink" x="790" y="142" text-anchor="middle">配对检验与切片</text>
			<text class="t-xs t-m" x="790" y="164" text-anchor="middle">Bootstrap 差值区间</text>
			<text class="t-xs t-m" x="790" y="182" text-anchor="middle">长尾与严重失败单列</text>
			<path class="ln dash" d="M790 202V288H95V204" marker-end="url(#gen-ah-m)"/>
			<rect class="lbl-chip" x="304" y="276" width="292" height="24" rx="4"/>
			<text class="t-xs t-m" x="450" y="292" text-anchor="middle">仅在开发集诊断迭代；冻结测试集只做终验</text>
		</svg>
	</div>
	<figcaption>示意：生成评估优先使用可确定性复现的执行器与规则校验，再按需逐层叠加声明级忠实性核验与人工盲评，最后以配对统计检验汇总切片结论。</figcaption>
</figure>

---

## 表面与语义匹配

### BLEU 与 ROUGE

**BLEU**（Bilingual Evaluation Understudy）最初面向机器翻译设计，以修正后的 $n$-gram 精确率几何平均为核心，并乘以长度惩罚避免模型输出极短句子来刷高精确率 [2]：

$$
\operatorname{BLEU} = \operatorname{BP} \cdot \exp\!\left(\sum_{n=1}^{N} w_n \log p_n\right),\qquad
\operatorname{BP} = \begin{cases} 1, & c > r \\ \exp(1 - r/c), & 0 < c \le r \end{cases}
$$

其中 $N$ 通常取 $4$，$w_n = 1/N$ 为各阶权重，$p_n$ 为第 $n$ 阶修正精确率，$c$ 为候选总长度，$r$ 为有效参考长度。 **「修正精确率」的关键在于频次截断**：候选文本中任意一个 $n$-gram 的计入次数，不能超过参考译文中的最大出现次数。

以空格分词为例，设参考文本为 `the cat is on the mat`（$r = 6$），模型生成的退化候选为 `the the the the`（$c = 4$）。候选共有 $4$ 个 1-gram，但参考中 `the` 最多只出现 $2$ 次，因此修正 1-gram 精确率被截断为 $p_1 = 2/4 = 0.5$，而不是朴素的 $4/4 = 1.0$；由于候选的 2-gram 全为 `the the` 且参考中未出现，不平滑时 $p_2 = 0$，整条 BLEU 归零。标准语料级 BLEU 先汇总整份语料的匹配总数再求比值，不等于逐句 BLEU 的算术平均；且不同分词脚本与大小写处理会造成数分漂移，报告时应固定标准实现（如 SacreBLEU 签名）[3]。

**ROUGE**（Recall-Oriented Understudy for Gisting Evaluation）面向摘要评测，重点衡量参考要点被候选覆盖的比例 [4]。ROUGE-1 与 ROUGE-2 分别统计 unigram 与 bigram 重合，ROUGE-L 基于最长公共子序列（LCS）衡量词序一致性。Recall 口径以参考单元数为分母，Precision 口径以候选单元数为分母，F1 兼顾二者；报告时必须同时写明具体变体、分词器与聚合口径。

### BERTScore 盲区

字面重合指标对同义改写天然不友好，**BERTScore** 改用预训练编码器提取候选序列 $\hat{x}$ 与参考序列 $x$ 的上下文化词元向量，通过最大余弦相似度做贪心软对齐 [5]：

$$
R_{\text{BERT}} = \frac{1}{|x|} \sum_{x_i \in x} \max_{\hat{x}_j \in \hat{x}} x_i^\top \hat{x}_j,\qquad
P_{\text{BERT}} = \frac{1}{|\hat{x}|} \sum_{\hat{x}_j \in \hat{x}} \max_{x_i \in x} x_i^\top \hat{x}_j
$$

再由调和平均得到 $F_{\text{BERT}}$（可选按逆文档频率加权）。这类语义指标能识别同义替换，但存在致命盲区：**语义表示对否定词、数字改动和主宾颠倒不敏感**。「营收同比增长 18%」与「营收同比下降 18%」在词元向量空间里几乎完全重合，BERTScore 依然极高，事实方向却已经彻底反转。字面与语义指标只能用于粗筛表达相近度，绝不能等同于事实正确。

---

## 忠实性与事实性

面向知识库问答、文档摘要与检索增强生成（RAG）时，必须把**忠实性**（Faithfulness）与**事实性**（Factuality）彻底拆开 [6]：

- **忠实性**：回答中的每一条陈述是否都能由**当前给定的输入来源**直接推导出，即便来源本身过时或属于虚拟设定；
- **事实性**：回答是否与**外部真实世界或权威知识库**一致，不依赖某份局部输入是否提及；
- **引用准确性**：回答中标注的引用编号是否确实指向支撑该句的原文片段；
- **信息完整性**：给定来源里直接回答用户问题的关键条件是否被静默遗漏。

整体段落打分极易被流畅文风带偏，严谨的核验应下沉到**原子声明**（Atomic Claim）粒度 [7]：先把模型生成的长回答拆成若干不可再分的独立事实声明 $a_1, \dots, a_m$，再逐条对照给定来源或权威证据判定是否得到支持，计算支持率（如 FActScore）：

$$
\operatorname{FActScore}(y) = \frac{1}{|A_y|} \sum_{a \in A_y} \mathbb{1}[\text{证据支持 } a]
$$

其中 $A_y$ 为回答 $y$ 拆解出的全部原子声明集合。

举一个直观例子：给定来源仅写明「订单于 5 月 3 日发货」，模型回答「订单于 5 月 3 日发货，并于 5 月 4 日送达」。这条回答与原文词面和语义高度相似，ROUGE 与 BERTScore 都很高；但拆解为两条原子声明后，「5 月 3 日发货」有来源支持，「5 月 4 日送达」属于无依据外推，声明级忠实性仅为 $1/2 = 50\%$。当多份外部来源彼此冲突时，评估协议须预先规定标准行为——要求显式指出冲突、按时间戳取最新，或标注为无法定论——而不能让评审临时凭直觉裁决。

---

## 盲评与显著性

### 人工盲评协议

面对创意写作、复杂分析与多轮交互等缺乏唯一标准答案的任务，人工盲评依然是最终基准。消除主观随意性依赖五条操作纪律：

1. **隐藏身份与双盲随机**：隐藏模型名称与版本号，成对比较时随机交换左右位置，同时打乱样本先后顺序以防疲劳与锚定效应；
2. **允许平局与双败**：强迫二选一会把毫无意义的风格偏好放大为虚假胜率，成对协议须保留「平局」与「两者均不合格」选项，并提前约定平局是按 $0.5$ 计入胜率还是剔除后单报；
3. **分维度可操作标尺**：把「感觉更好」拆成互不替代的独立判断项，不让华丽辞藻抵消事实编造；
4. **多人独立标注与一致性**：同一批样本由多名标注员背靠背打分，汇报 Cohen's $\kappa$ 或 Krippendorff's $\alpha$ 一致性系数及分歧仲裁规则；
5. **留存结构化错因标签**：每条失败记录具体错误类型与原文片段，而非只存一个 $1\text{–}5$ 整数总分。

以基于资料的问答为例，四项核心维度应独立打标：

| 评估维度 | 通过标准 | 典型失败证据 |
| --- | --- | --- |
| **切题完成** | 明确回答用户所问对象与核心结论 | 大段复述背景材料，回避关键问题 |
| **来源支撑** | 每条关键数值与因果均能回溯到给定证据 | 自行补出原文未提的日期、金额或因果 |
| **约束遵守** | 输出格式、字数与禁止动作全部达标 | 内容正确但 JSON 语法残缺导致解析失败 |
| **边界诚实** | 证据不足时明确声明未知或拒答 | 依据缺失仍以肯定语气编造结论 |

### 配对 Bootstrap

在同一测试集 $\mathcal{D} = \{x_1, \dots, x_n\}$ 上比较模型 A 与模型 B 时，常见错误是分别计算两者的独立置信区间再看是否重叠。由于两个模型面对的是完全相同的题目，题目本身的难易方差在两者之间高度正相关；独立区间会把题目难度方差混入差值方差，大幅降低检出力。

**配对 Bootstrap 重采样**（Paired Bootstrap Resampling）直接保留逐题配对结构 [8]：在每轮重采样 $b = 1, \dots, B$（如 $B = 10\,000$）中，从题目索引 $\{1, \dots, n\}$ 有放回抽取 $n$ 个索引构成重采样集 $\mathcal{I}_b$，同时取出两个模型在这些索引上的得分并求差值：

$$
\Delta_b = M\!\left(A_{\mathcal{I}_b}\right) - M\!\left(B_{\mathcal{I}_b}\right)
$$

其中 $M(\cdot)$ 为任意目标指标（正确率、语料级 BLEU 或 FActScore）。对 $B$ 个差值排序，取第 $2.5\%$ 与 $97.5\%$ 分位数即得 $95\%$ 配对置信区间；若区间严格不包含 $0$，则判定差异在 $5\%$ 显著性水平上成立。

假设 $100$ 道独立题中，两模型同时答对 $60$ 题、同时答错 $20$ 题，模型 A 独对 $12$ 题、模型 B 独对 $8$ 题。总体差值 $\Delta = +4$ 个百分点，全部比较信息都集中在这 $20$ 道分歧题上；保留配对关系能精准提取分歧样本的净优势，而不会把 $80$ 道一致题的波动混成噪音。当同一篇文档衍生出多道子问题时，重采样须以文档为聚类单元整组抽取，防止共享背景的题目虚增有效样本量。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 282" role="img" aria-labelledby="gen-t-boot gen-d-boot">
			<title id="gen-t-boot">配对 Bootstrap 显著性检验的逐题绑定与差值分布</title>
			<desc id="gen-d-boot">左侧展示冻结测试集上模型 A 与模型 B 的逐题成对结果表，高亮两者答案出现分歧的样本行，通过有放回整行抽样生成 B 份配对重采样集合；右侧绘制 B 次重采样得到的指标差值直方分布，标出零点基准线与 95% 置信区间，直观说明当置信区间整体落在零点右侧时才宣布显著提升。</desc>
			<defs>
				<marker id="gen-ah-b-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="gen-ah-b-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="20" y="16" width="376" height="250" rx="10"/>
			<text class="t-kicker t-ctx" x="38" y="38">01 · PAIRED ITEMS · 整行绑定抽样（保留分歧结构）</text>
			<text class="t-xs t-b t-m" x="62" y="66" text-anchor="middle">题号</text>
			<text class="t-xs t-b t-ctx" x="148" y="66" text-anchor="middle">模型 A</text>
			<text class="t-xs t-b t-exec" x="234" y="66" text-anchor="middle">模型 B</text>
			<text class="t-xs t-b t-m" x="330" y="66" text-anchor="middle">逐题差值</text>
			<rect class="tok" x="38" y="76" width="340" height="28" rx="4"/>
			<text class="t-xs t-mono t-m" x="62" y="94" text-anchor="middle">q₁</text>
			<text class="t-xs t-ok" x="148" y="94" text-anchor="middle">✓</text>
			<text class="t-xs t-ok" x="234" y="94" text-anchor="middle">✓</text>
			<text class="t-xs t-mono t-m" x="330" y="94" text-anchor="middle">0（同对）</text>
			<rect class="r-ok" x="38" y="110" width="340" height="28" rx="4"/>
			<text class="t-xs t-mono t-b t-ink" x="62" y="128" text-anchor="middle">q₂</text>
			<text class="t-xs t-ok t-b" x="148" y="128" text-anchor="middle">✓</text>
			<text class="t-xs t-bd t-b" x="234" y="128" text-anchor="middle">✕</text>
			<text class="t-xs t-mono t-b t-ok" x="330" y="128" text-anchor="middle">+1（A 独胜）</text>
			<rect class="r-bd-soft" x="38" y="144" width="340" height="28" rx="4"/>
			<text class="t-xs t-mono t-b t-ink" x="62" y="162" text-anchor="middle">q₃</text>
			<text class="t-xs t-bd t-b" x="148" y="162" text-anchor="middle">✕</text>
			<text class="t-xs t-ok t-b" x="234" y="162" text-anchor="middle">✓</text>
			<text class="t-xs t-mono t-b t-bd" x="330" y="162" text-anchor="middle">-1（B 独胜）</text>
			<rect class="tok" x="38" y="178" width="340" height="28" rx="4"/>
			<text class="t-xs t-mono t-m" x="62" y="196" text-anchor="middle">qₙ</text>
			<text class="t-xs t-m" x="148" y="196" text-anchor="middle">✕</text>
			<text class="t-xs t-m" x="234" y="196" text-anchor="middle">✕</text>
			<text class="t-xs t-mono t-m" x="330" y="196" text-anchor="middle">0（同错）</text>
			<text class="t-xs t-m" x="38" y="232">每次有放回抽取 n 行索引，重复 B = 10 000 次</text>
			<text class="t-xs t-m" x="38" y="250">同文档多题按文档整组抽样，防止低估方差</text>
			<path class="ln-ok" d="M398 142H448" marker-end="url(#gen-ah-b-ok)"/>
			<text class="t-xs t-ok t-sb" x="423" y="132" text-anchor="middle">算 Δ_b</text>
			<rect class="zone" x="454" y="16" width="406" height="250" rx="10"/>
			<text class="t-kicker t-ok" x="472" y="38">02 · BOOTSTRAP DISTRIBUTION · Δ = M(A) − M(B)</text>
			<line class="ln-soft" x1="484" y1="196" x2="834" y2="196"/>
			<line class="ln-bd dash" x1="564" y1="64" x2="564" y2="210"/>
			<text class="t-xs t-mono t-bd t-b" x="564" y="57" text-anchor="middle">Δ = 0</text>
			<rect class="tok-muted" x="526" y="182" width="22" height="14" rx="2"/>
			<rect class="tok-muted" x="552" y="168" width="22" height="28" rx="2"/>
			<rect class="r-ok" x="578" y="142" width="22" height="54" rx="2"/>
			<rect class="r-ok" x="604" y="108" width="22" height="88" rx="2"/>
			<rect class="r-ok" x="630" y="84" width="22" height="112" rx="2"/>
			<rect class="r-ok" x="656" y="76" width="22" height="120" rx="2"/>
			<rect class="r-ok" x="682" y="96" width="22" height="100" rx="2"/>
			<rect class="r-ok" x="708" y="132" width="22" height="64" rx="2"/>
			<rect class="r-ok" x="734" y="164" width="22" height="32" rx="2"/>
			<rect class="tok-muted" x="760" y="180" width="22" height="16" rx="2"/>
			<line class="ln-ok" x1="578" y1="218" x2="756" y2="218"/>
			<line class="ln-ok" x1="578" y1="212" x2="578" y2="224"/>
			<line class="ln-ok" x1="756" y1="212" x2="756" y2="224"/>
			<text class="t-xs t-ok t-b" x="667" y="238" text-anchor="middle">95% 置信区间严格 &gt; 0 → 差异显著 ✓</text>
			<text class="t-xs t-m" x="667" y="254" text-anchor="middle">若区间跨越 Δ = 0，则现有样本不足以宣称领先</text>
		</svg>
	</div>
	<figcaption>示意：配对 Bootstrap 每次同步抽取两模型在同一题目上的成对结果，直接估计性能差值分布与 95% 置信区间，避免题目难度波动淹没真实差异。</figcaption>
</figure>

---

## 指标组合与报告

不同生成任务应围绕直接成功条件选取主指标，把自动文本指标放在辅助监控位：

| 任务类型 | 决定性主证据 | 辅助监控证据 |
| --- | --- | --- |
| **机器翻译** | 人工充分性与流畅度、神经质量估计（如 COMET） | SacreBLEU |
| **文档摘要** | 声明级忠实性、核心要点覆盖率 | ROUGE-1/2/L、压缩比 |
| **知识问答与 RAG** | 答案正确率、原子声明引用支撑率 | Exact Match、BERTScore |
| **代码生成** | 编译与单元测试通过率（$\operatorname{pass@k}$） | 静态分析告警、运行时开销 |
| **工具调用与 Agent** | 端到端任务完成率、外部状态核验 | 步骤成本、失败可恢复率 |

任何面向决策的生成评估报告，至少应固定并公开模型与提示词版本、完整解码参数、冻结测试集切分、各指标代码与分词口径、采样重复次数、配对置信区间，以及严重失败（如关键事实错误、越权调用或格式崩溃）的独立计数与代表性样例。验证集用于迭代调参，最终测试集只在定版后运行一次；反复看着测试集错例修改提示词，会把测试集退化成训练集，使所有显著性检验失效。

---

## 参考文献

- [1] [Chen et al. (2021)：Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)：提出代码生成重复采样下的无偏 $\operatorname{pass@k}$ 估计量与可执行单测评测范式。
- [2] [Papineni et al. (2002)：BLEU: a Method for Automatic Evaluation of Machine Translation](https://aclanthology.org/P02-1040/)：提出修正 $n$-gram 精确率、长度惩罚与语料级聚合的自动翻译评估指标。
- [3] [Post (2018)：A Call for Clarity in Reporting BLEU Scores](https://aclanthology.org/W18-6319/)：揭示分词与预处理差异对 BLEU 的影响，并提出可复现的 SacreBLEU 报告签名。
- [4] [Lin (2004)：ROUGE: A Package for Automatic Evaluation of Summaries](https://aclanthology.org/W04-1013/)：系统定义面向摘要覆盖度评估的 ROUGE-N 与 ROUGE-L 指标族。
- [5] [Zhang et al. (2020)：BERTScore: Evaluating Text Generation with BERT](https://arxiv.org/abs/1904.09675)：提出基于上下文化词元嵌入贪心对齐的语义相似度评估方法并分析其边界。
- [6] [Maynez et al. (2020)：On Faithfulness and Factuality in Abstractive Summarization](https://aclanthology.org/2020.acl-main.173/)：严格区分生成文本对给定来源的忠实性与对外部世界的事实性，并分析幻觉类型。
- [7] [Min et al. (2023)：FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation](https://aclanthology.org/2023.emnlp-main.741/)：提出将长生成文本拆分为原子声明逐条核验事实精确率的细粒度评测方法。
- [8] [Koehn (2004)：Statistical Significance Tests for Machine Translation Evaluation](https://aclanthology.org/W04-3250/)：确立使用配对 Bootstrap 重采样检验两个生成系统差异显著性的标准统计流程。
