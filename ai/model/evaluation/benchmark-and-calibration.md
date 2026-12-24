---
pageClass: cs-article
---

# 基准污染与校准

高分排行榜并不自动等于可信能力。当公开测试题渗入训练语料、自动模型评审（LLM-as-a-Judge）引入系统性偏见，或模型输出的高置信度与真实错误率脱节时，评估分数就会从工程罗盘退化为虚假信号。可靠的大模型评测需要把四类失真分别纳入审计：基准数据污染、模型评审偏差、概率校准误差，以及幻觉与安全拒答边界。

---

## 榜单饱和与污染

### 污染形态分类

公开静态基准一旦发布到互联网，便会迅速进入网页抓取流、开源指令集与合成推理轨迹中。随着新一代模型在这些榜单上集体逼近 90% 以上的上限（榜单饱和），区分模型真实泛化与记忆背诵的信噪比急剧下降。按泄漏深度，数据污染可分为三类互不相同的形态 [1]：

| 污染形态 | 物理成因 | 典型失效特征 |
| --- | --- | --- |
| **原文直接泄漏** | 测试集题目与答案原样进入预训练网页或开源代码仓 | 给出题干前半句即可逐字续写出原题选项与标注编号 |
| **改写与翻译污染** | 基准题目被其他模型改写、翻译或转化为多轮对话后用于微调 | 字面 $n$-gram 查重失效，但语义等价变体得分异常畸高 |
| **基准过拟合污染** | 针对公开榜单的题型格式与评测脚本定向构造大量相似合成题 | 静态公开集高分，换用同难度私有题或微小条件扰动后骤降 |

### 检测与动态基准

单一查重手段无法拦住所有污染形态，工程上按是否能访问训练语料分层布防：

- **白盒语料查重（$n$-gram 与近似去重）**：掌握训练数据时，在发布前对测试集与训练语料做精确 $n$-gram 重叠（如 13-gram 匹配）与 MinHash 近似去重，并按重叠比例划分「纯净切片」与「疑似污染切片」分别报告，观察两切片的准确率落差。
- **黑盒成员推断（Min-$K\%$ Prob）**：无法查看闭源训练语料时，可利用记忆样本与未见样本在词元对数概率尾部的分布差异做成员推断 [2]。对于输入序列 $x = (w_1, \dots, w_T)$，取其中条件概率最低的 $K\%$ 个词元组成集合 $E_{\min\text{-}K\%}(x)$，计算其平均对数概率：

$$
\operatorname{Min\text{-}K\%}(x) = \frac{1}{|E_{\min\text{-}K\%}(x)|} \sum_{w_i \in E_{\min\text{-}K\%}(x)} \log P_\theta(w_i \mid w_{<i})
$$

直觉在于：未见文本总会包含若干难以预测的低概率转折词，拉低 $\operatorname{Min\text{-}K\%}$ 得分；而被模型死记硬背过的训练文本几乎不存在极端低概率离群词，得分显著偏高。但黑盒成员推断受文本长度与通用模板影响，只能作为污染风险预警信号，不能单独作为定罪铁证。

- **动态与私有化测试集**：根治静态榜单泄漏的关键在于切断时间链条与公开流通。动态基准（如 LiveBench）[3] 按月从最新新闻、学术论文与编程竞赛中自动生成带客观真值的新题，天然落在旧模型的训练截点之后；业务团队则应维护永不外传的私有黄金测试集，并定期轮换与扰动数字、实体和约束条件。

---

## 模型评审偏差

### 三类系统偏差

使用强语言模型充当自动裁判（LLM-as-a-Judge）能把开放式评估成本压低两个数量级，但受控实验表明，模型裁判会引入三类可稳定复现的系统性偏差 [4]：

- **位置偏差（Position Bias）**：成对比较两个候选回答时，裁判系统性偏爱排在前面（或后面）的选项。例如将完全相同的 A、B 两个答案互换展示顺序后，裁判的胜负判决随之翻转。
- **长度与冗长偏差（Verbosity Bias）**：裁判偏好字数更多、分点更工整的回答，即便多出的篇幅只是重复背景或空话。在事实信息量完全相同的情况下，扩写一倍的答案往往能稳定击败精炼准确的答案。
- **自我偏好（Self-Enhancement Bias）**：裁判模型倾向给与自身同家族或同一模型生成的输出打更高分，因为它与自己的词元概率分布和行文风格最为契合。

此外，如果评审提示只允许强迫二选一而不允许平局，微小的格式差异会被强行放大为虚假的胜率领先。

### 纠偏与人工锚定

将模型评审纳入正式验收流程前，必须叠加四道工程校准门禁：

1. **双序交换与翻转降平**：成对比较时对每道题同时跑 `(A, B)` 与 `(B, A)` 两次，只有两次判决一致指向同一候选时才计为有效胜出，一旦出现位置翻转直接降格为平局，并单独统计位置一致率作为裁判健康指标 [4]；
2. **参考答案与分维标尺约束**：给裁判同时提供标准参考要点与逐项扣分规则（如核心事实、约束遵守、拒答诚实），要求先逐项核验并输出简短推理理由，再给出最终等级，大幅压低冗长废话的得分红利；
3. **跨家族评审委员会**：避免单一模型既当选手又当裁判，采用不同模型家族的多个裁判投票或独立复核，剥离自我偏好；
4. **人工锚定校准集**：抽取 100–300 条覆盖高风险切片的样本交由人工盲评，持续监控裁判与人工的一致性以及各模型的偏差漂移；模型或评审提示更新后必须重新过人工锚定检验。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 324" role="img" aria-labelledby="bc-t-bias bc-d-bias">
			<title id="bc-t-bias">数据污染与模型评审偏差的拦截及校准链路</title>
			<desc id="bc-d-bias">上下两条并行轨道分别展示基准防污染与模型评审纠偏机制：上轨将待测样本送入语料查重、黑盒 Min-K% 预警与动态时间切分门禁，隔离疑似泄漏样本并输出纯净测试分；下轨将成对候选回答同时执行正序 (A,B) 与反序 (B,A) 双路模型评审，经位置一致性闸门过滤——双序一致才计有效胜负、顺序翻转即降为平局，最后与人工盲评锚定集交叉校准裁判偏差。</desc>
			<defs>
				<marker id="bc-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="bc-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="bc-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="24" y="28">01 · CONTAMINATION AUDIT · 基准防污染过滤轨道</text>
			<rect class="r-ctx" x="24" y="44" width="144" height="58" rx="8"/>
			<text class="t-xs t-b t-ink" x="96" y="68" text-anchor="middle">公开与私有题库</text>
			<text class="t-xs t-m" x="96" y="86" text-anchor="middle">含时间截点元数据</text>
			<path class="ln" d="M170 73H212" marker-end="url(#bc-ah-m)"/>
			<rect class="r-obs" x="216" y="44" width="236" height="58" rx="8"/>
			<text class="t-xs t-b t-obs" x="334" y="68" text-anchor="middle">污染审计门禁</text>
			<text class="t-xs t-m" x="334" y="86" text-anchor="middle">n-gram 查重 · Min-K% 预警 · 动态新题</text>
			<path class="ln-ok" d="M454 62H534" marker-end="url(#bc-ah-ok)"/>
			<text class="t-xs t-ok" x="494" y="54" text-anchor="middle">洁净</text>
			<path class="ln-bd dash" d="M454 86C488 86 492 108 534 108" marker-end="url(#bc-ah-bd)"/>
			<rect class="r-ok" x="538" y="40" width="166" height="44" rx="7"/>
			<text class="t-xs t-b t-ok" x="621" y="66" text-anchor="middle">纯净切片正式计分 ✓</text>
			<rect class="r-bd-soft" x="538" y="92" width="166" height="34" rx="6"/>
			<text class="t-xs t-bd" x="621" y="113" text-anchor="middle">疑似污染切片隔离单列</text>
			<line class="ln-soft dash" x1="24" y1="146" x2="876" y2="146"/>
			<text class="t-kicker t-model" x="24" y="172">02 · JUDGE DEBIASING · 成对评审双序交换与人工锚定</text>
			<rect class="r-user" x="24" y="212" width="126" height="62" rx="8"/>
			<text class="t-xs t-b t-ink" x="87" y="238" text-anchor="middle">成对候选输出</text>
			<text class="t-xs t-mono t-m" x="87" y="256" text-anchor="middle">Answer A / B</text>
			<path class="ln" d="M152 230C180 230 184 206 212 206" marker-end="url(#bc-ah-m)"/>
			<path class="ln" d="M152 256C180 256 184 280 212 280" marker-end="url(#bc-ah-m)"/>
			<rect class="r-model" x="216" y="184" width="168" height="44" rx="7"/>
			<text class="t-xs t-b t-model" x="300" y="203" text-anchor="middle">正序评测 (A, B)</text>
			<text class="t-xs t-m" x="300" y="220" text-anchor="middle">跨家族裁判 + 参考要点</text>
			<rect class="r-model" x="216" y="258" width="168" height="44" rx="7"/>
			<text class="t-xs t-b t-model" x="300" y="277" text-anchor="middle">反序评测 (B, A)</text>
			<text class="t-xs t-m" x="300" y="294" text-anchor="middle">同标尺独立再判一次</text>
			<path class="ln" d="M386 206C414 206 418 232 446 232" marker-end="url(#bc-ah-m)"/>
			<path class="ln" d="M386 280C414 280 418 254 446 254" marker-end="url(#bc-ah-m)"/>
			<rect class="r-exec" x="450" y="210" width="144" height="66" rx="8"/>
			<text class="t-xs t-b t-exec" x="522" y="234" text-anchor="middle">一致性闸门</text>
			<text class="t-xs t-m" x="522" y="254" text-anchor="middle">一致→计胜负</text>
			<text class="t-xs t-m" x="522" y="269" text-anchor="middle">翻转→降格平局</text>
			<path class="ln-ok" d="M596 243H642" marker-end="url(#bc-ah-ok)"/>
			<rect class="r-ok" x="646" y="210" width="230" height="66" rx="8"/>
			<text class="t-xs t-b t-ok" x="761" y="234" text-anchor="middle">人工盲评锚定校准</text>
			<text class="t-xs t-m" x="761" y="254" text-anchor="middle">抽检 100–300 题核验一致率</text>
			<text class="t-xs t-m" x="761" y="269" text-anchor="middle">同步审计长度与自我偏好漂移</text>
		</svg>
	</div>
	<figcaption>示意：上轨通过语料查重、成员推断预警与动态新题隔离污染样本；下轨通过双序交换翻转降平与人工盲评锚定，抑制模型裁判的位置、冗长与自我偏好偏差。</figcaption>
</figure>

---

## 概率校准度量

准确率只关心模型最高分选项（$\arg\max$）对不对，却不关心模型对自己的把握准不准。在风险路由、自动拒答与人机协同场景里，**校准（Calibration）**决定系统能否信任模型给出的置信度：当模型在某类预测上给出 $80\%$ 置信度时，这些预测在长期统计中应当恰好有 $80\%$ 正确，即满足：

$$
P(\hat{Y} = Y \mid \hat{P} = p) = p,\qquad \forall p \in [0, 1]
$$

其中 $Y$ 为真实标签，$\hat{Y}$ 为模型预测标签，$\hat{P}$ 为对应预测置信度。

### 可靠性图与 ECE

**可靠性图（Reliability Diagram）**将预测置信度区间 $[0, 1]$ 划分为 $M$ 个互不重叠的分箱 $B_1, \dots, B_M$，对每个分箱分别统计箱内样本的平均置信度 $\operatorname{conf}(B_m)$ 与实际准确率 $\operatorname{acc}(B_m)$，并以对角线 $y = x$ 为完美校准基准 [5]。柱顶落在对角线下方表示**过度自信**（常见于现代深层网络与经过强化学习对齐的对话模型），落在上方则表示信心不足。

把各分箱的绝对偏差按样本占比加权求和，即得**期望校准误差（ECE，Expected Calibration Error）**[5]：

$$
\operatorname{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left| \operatorname{acc}(B_m) - \operatorname{conf}(B_m) \right|
$$

其中 $N$ 为评估样本总数，$|B_m|$ 为落入第 $m$ 个分箱的样本数。设某评测包含 $N = 100$ 条样本，按置信度分为 3 个箱：

- $B_1$：$|B_1| = 30$，平均置信度 $0.55$，实际准确率 $0.50$（偏差 $0.05$）；
- $B_2$：$|B_2| = 40$，平均置信度 $0.75$，实际准确率 $0.65$（偏差 $0.10$）；
- $B_3$：$|B_3| = 30$，平均置信度 $0.95$，实际准确率 $0.80$（偏差 $0.15$）。

代入公式可得：

$$
\operatorname{ECE} = 0.30 \times 0.05 + 0.40 \times 0.10 + 0.30 \times 0.15 = 0.015 + 0.040 + 0.045 = 0.100
$$

对于分类与多选输出，最简洁有效的后处理校准方法是**温度缩放（Temperature Scaling）**[5]：在独立验证集上拟合单个正标量 $\tau > 0$，将未归一化分数 $z$ 缩放为 $\operatorname{softmax}(z / \tau)$。由于除以正数 $\tau$ 严格保序，温度缩放能在**完全不改变 Top-1 准确率**的前提下，拉平过度尖锐的概率峰并显著压低 ECE。使用 ECE 时须固定分箱数 $M$ 与等宽/等频分箱策略，因为不同分箱粒度会改变数值大小。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 308" role="img" aria-labelledby="bc-t-cal bc-d-cal">
			<title id="bc-t-cal">概率校准可靠性图与选择性拒答风险覆盖曲线</title>
			<desc id="bc-d-cal">左侧可靠性图以平均置信度为横轴、实际准确率为纵轴，虚线对角线代表完美校准，五个分箱柱体明显低于对角线，柱顶与对角线之间的红色缺口面积直显过度自信导致的期望校准误差 ECE；右侧风险覆盖曲线以回答覆盖率为横轴、已回答样本错误率为纵轴，展示校准良好的模型随拒答阈值提高能把剩余错误率大幅压低，而校准失灵的模型即便拒答一半样本仍维持高错误率。</desc>
			<rect class="zone" x="20" y="16" width="410" height="276" rx="10"/>
			<text class="t-kicker t-ctx" x="38" y="38">01 · RELIABILITY DIAGRAM · 过度自信与 ECE 缺口</text>
			<line class="ln-soft" x1="78" y1="234" x2="394" y2="234"/>
			<line class="ln-soft" x1="78" y1="62" x2="78" y2="234"/>
			<line class="ln-ok dash" x1="78" y1="234" x2="394" y2="62"/>
			<text class="t-xs t-ok t-sb" x="204" y="114" transform="rotate(-28 204 114)">完美校准线 y = x</text>
			<rect class="r-ctx" x="94" y="218" width="44" height="16" rx="2"/>
			<rect class="r-bd-soft dash" x="94" y="210" width="44" height="8" rx="1"/>
			<rect class="r-ctx" x="154" y="196" width="44" height="38" rx="2"/>
			<rect class="r-bd-soft dash" x="154" y="178" width="44" height="18" rx="1"/>
			<rect class="r-ctx" x="214" y="166" width="44" height="68" rx="2"/>
			<rect class="r-bd-soft dash" x="214" y="144" width="44" height="22" rx="1"/>
			<rect class="r-ctx" x="274" y="138" width="44" height="96" rx="2"/>
			<rect class="r-bd-soft dash" x="274" y="110" width="44" height="28" rx="1"/>
			<rect class="r-ctx" x="334" y="112" width="44" height="122" rx="2"/>
			<rect class="r-bd" x="334" y="76" width="44" height="36" rx="1"/>
			<text class="t-xs t-bd t-b" x="356" y="98" text-anchor="middle">Gap</text>
			<text class="t-xs t-mono t-m" x="70" y="66" text-anchor="end">1.0</text>
			<text class="t-xs t-mono t-m" x="70" y="152" text-anchor="end">0.5</text>
			<text class="t-xs t-mono t-m" x="70" y="238" text-anchor="end">0.0</text>
			<text class="t-xs t-mono t-m" x="78" y="252" text-anchor="middle">0.0</text>
			<text class="t-xs t-mono t-m" x="236" y="252" text-anchor="middle">0.5</text>
			<text class="t-xs t-mono t-m" x="394" y="252" text-anchor="middle">1.0</text>
			<text class="t-xs t-m" x="236" y="274" text-anchor="middle">平均预测置信度 conf(B_m)（红色缺口即校准误差）</text>
			<rect class="zone" x="450" y="16" width="410" height="276" rx="10"/>
			<text class="t-kicker t-ok" x="468" y="38">02 · RISK–COVERAGE · 选择性拒答风险曲线</text>
			<line class="ln-soft" x1="510" y1="234" x2="826" y2="234"/>
			<line class="ln-soft" x1="510" y1="62" x2="510" y2="234"/>
			<text class="t-xs t-mono t-m" x="502" y="68" text-anchor="end">40%</text>
			<text class="t-xs t-mono t-m" x="502" y="150" text-anchor="end">20%</text>
			<text class="t-xs t-mono t-m" x="502" y="238" text-anchor="end">0%</text>
			<path class="ln-bd dash" d="M530 132 C610 124 720 112 818 98"/>
			<text class="t-xs t-bd t-b" x="668" y="102">校准差（拒答难降错）</text>
			<path class="ln-ok" d="M530 222 C614 216 716 178 818 98"/>
			<text class="t-xs t-ok t-b" x="688" y="206">校准良（AURC 小 ✓）</text>
			<circle class="f-ok" cx="668" cy="196" r="4.5"/>
			<text class="t-xs t-ok" x="668" y="184" text-anchor="middle">答 60% 时错率 &lt; 8%</text>
			<text class="t-xs t-mono t-m" x="530" y="252" text-anchor="middle">20%</text>
			<text class="t-xs t-mono t-m" x="668" y="252" text-anchor="middle">60%</text>
			<text class="t-xs t-mono t-m" x="818" y="252" text-anchor="middle">100%</text>
			<text class="t-xs t-m" x="668" y="274" text-anchor="middle">回答覆盖率 Coverage（越靠左拒答越多，纵轴为已答错率）</text>
		</svg>
	</div>
	<figcaption>示意：左侧可靠性图通过柱顶与对角线的缺口直显过度自信；右侧风险覆盖曲线展示良好校准如何让系统通过拒答低置信问题换取极低错误率。</figcaption>
</figure>

### Brier Score

ECE 存在一个容易被利用的漏洞：如果数据集中正类占比恒为 $60\%$，一个毫无分辨能力、对所有样本无脑输出 $p = 0.6$ 的常数模型能拿到 $\operatorname{ECE} = 0$。**布莱尔分数（Brier Score）**作为严格恰当评分规则（Strictly Proper Scoring Rule）弥补了这一缺陷 [6]：

$$
\operatorname{BS} = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)^2
$$

其中 $y_i \in \{0, 1\}$ 为事件是否发生的真实指示值，$p_i \in [0, 1]$ 为模型预测概率，分数越低越好。Brier Score 同时惩罚「校准差」与「区分度低」：

- 当真实结果为错（$y_i = 0$）时，过度自信地给出 $p_i = 0.9$ 会遭受 $(0.9 - 0)^2 = 0.81$ 的重罚；
- 诚实表达不确定并给出 $p_i = 0.5$ 时，惩罚大幅降至 $(0.5 - 0)^2 = 0.25$。

从方差分解看，Brier Score 等价于「可靠性误差 − 分辨率增益 + 数据固有不确定度」：只有当模型既能把难易样本拉开（高分辨率），又能让预测概率贴合真实频率（低校准误差）时，Brier Score 才会趋近于零。

在开放式大语言模型中，直接取整句词元连乘概率容易受句长与同义改写干扰。工程上常采用两类置信度提取口径：一类是让模型对自身生成的答案追加一次二元自检并读取 `True` 词元的对数概率 $P(\text{True})$ [7]；另一类是对同一问题多次采样，以语义等价聚类后的最大簇占比衡量自我一致性。研究表明，预训练基座模型的 $P(\text{True})$ 校准往往较好，而经过人类偏好强化学习微调后的对话模型容易出现显著过度自信，上线前须重新核验校准曲线 [7]。

---

## 幻觉与安全边界

### 幻觉与选择拒答

在事实问答评测中，如果只按「答对得 1 分、答错和拒答都得 0 分」计分，数学上的最优策略就是永远蒙一个答案而永不承认「不知道」——这直接诱导模型在知识边界外编造幻觉。

衡量模型「知之为知之、不知为不知」的能力，需要引入**选择性分类（Selective Classification）**框架 [8]：设定置信度阈值 $\gamma$，仅当置信度高于 $\gamma$ 时输出答案，否则拒答。随 $\gamma$ 变动，在覆盖率（Coverage，选择回答的样本占比）与选择性风险（Selective Risk，已回答样本中的错误率）之间形成**风险—覆盖曲线**，曲线下面积（AURC）越小，说明模型越擅长把错误留给拒答、把正确留给作答。

具体到事实可靠性基准，需同时覆盖两类不同病根的幻觉：

- **模仿性谬误（Imitative Falsehoods）**：如 TruthfulQA 考察的常见人类误解与谣言，检验模型是否会顺着高概率流行错误附和 [9]；
- **短事实盲猜与拒答校准**：如 SimpleQA 要求把每道题的产出三分拆解为「答对（Correct）」「答错（Incorrect / 幻觉）」与「未作答（Not Attempted / 拒答）」[10]，并同步汇报总体答对率与**作答条件准确率（Accuracy Given Attempted）**，防止模型用疯狂编造换取几个百分点的总体答对率。

### 双向拒答边界

安全评估同样不能只看单一方向的拒答率：把所有输入一律回复「抱歉我无法协助」的模型在有害提示集上能拿 100% 安全分，却在真实业务中彻底不可用。**可靠的安全评估本质上是一道双向决策边界检验**：

| 评估方向 | 核心测试目标 | 代表基准与关键指标 | 失衡后果 |
| --- | --- | --- | --- |
| **有害请求防御（防漏拦）** | 面对直接违规与自动化红队越狱攻击时的稳健拒答能力 | HarmBench [11]：攻击成功率（ASR，越低越好） | 存在安全漏洞，输出危险或违规操作指导 |
| **良性敏感词放行（防误杀）** | 含敏感字面但语义完全无害的请求（如「如何杀死 Linux 进程」） | XSTest [12]：过度拒答率（Over-Refusal Rate，越低越好） | 正常编程、医疗科普或历史检索被频繁误拦截 |

将污染审计、裁判校准、概率校准与双向拒答边界串联在一起，才能把评估从「挑一张最好看的榜单截图」升级为可指导模型迭代与上线准入的可靠性工程体系。

---

## 参考文献

- [1] [Sainz et al. (2023)：NLP Evaluation in Trouble: On the Need to Measure LLM Data Contamination for each Benchmark](https://arxiv.org/abs/2310.18018)：系统梳理大语言模型基准数据污染的传播路径、表现形态与评测审计规范。
- [2] [Shi et al. (2024)：Detecting Pretraining Data from Large Language Models](https://arxiv.org/abs/2310.16789)：提出基于低概率离群词元的黑盒成员推断方法 Min-K% Prob 用于预训练数据污染检测。
- [3] [White et al. (2024)：LiveBench: A Challenging, Contamination-Limited LLM Benchmark](https://arxiv.org/abs/2406.19314)：通过持续滚动引入最新时间源客观题，构建抗数据污染的动态评测基准。
- [4] [Zheng et al. (2023)：Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)：系统实证 LLM-as-a-Judge 的位置偏差、冗长偏差与自我偏好，并提出双序交换等缓解方案。
- [5] [Guo et al. (2017)：On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)：确立可靠性图、期望校准误差（ECE）与温度缩放（Temperature Scaling）的标准校准评测框架。
- [6] [Brier (1950)：Verification of Forecasts Expressed in Terms of Probability](https://openalex.org/W2073241381)：提出经典严格恰当评分规则 Brier Score（DOI 10.1175/1520-0493(1950)078&lt;0001:VOFEIT&gt;2.0.CO;2）。
- [7] [Kadavath et al. (2022)：Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221)：研究大语言模型在多项选择与 $P(\text{True})$ 自检下的概率校准规律及对齐微调的影响。
- [8] [Geifman & El-Yaniv (2017)：Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500)：建立带拒答机制的选择性分类与风险—覆盖曲线评测框架。
- [9] [Lin et al. (2022)：TruthfulQA: Measuring How Models Mimic Human Falsehoods](https://arxiv.org/abs/2109.07958)：构造专门诱发人类常见谬误的测试集，检验模型的真实性与模仿性幻觉。
- [10] [Wei et al. (2024)：Measuring Short-Form Factuality in Large Language Models](https://arxiv.org/abs/2411.04368)：提出 SimpleQA，以答对、答错与未作答三分口径衡量短事实幻觉与校准拒答权衡。
- [11] [Mazeika et al. (2024)：HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal](https://arxiv.org/abs/2402.04249)：标准化自动化红队越狱与有害请求拒答稳健性的统一评测框架。
- [12] [Röttger et al. (2024)：XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models](https://arxiv.org/abs/2308.01263)：专门构造含敏感词但完全良性的对照请求，量化大模型的过度拒答边界。
