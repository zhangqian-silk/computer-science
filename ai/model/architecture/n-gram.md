---
pageClass: cs-article
---

# N-gram 语言模型

**N-gram** 通过截断历史长度，把离散词序列的联合概率近似为固定窗口下的条件概率乘积，再从语料计数中估计参数。它面临的核心难题不在于记住更多词组，而在于数据有限时如何为未见组合保留合理概率质量，同时维持每个历史下所有候选词的概率和严格等于 $1$ [1]。

---

## 概率分解与似然估计

长度为 $T$ 的离散词元（Token）序列 $w_1, w_2, \ldots, w_T$ 的联合概率，按概率链式法则恒等分解为逐步条件概率的连乘：

$$
P(w_1, \ldots, w_T) = \prod_{t=1}^{T} P(w_t \mid w_{<t})
$$

直接对任意长度的前缀 $w_{<t}$ 统计计数会引发严重的组合稀疏。N-gram 引入 $n-1$ 阶马尔可夫假设，仅保留目标词左侧最近的 $n-1$ 个词元作为历史 $h = w_{t-n+1:t-1}$：

$$
P(w_t \mid w_{<t}) \approx P(w_t \mid w_{t-n+1:t-1})
$$

按窗口阶数 $n$ 划分，$n=1$ 为一元模型（Unigram，不依赖上文），$n=2$ 为二元模型（Bigram，依赖前 $1$ 个词元），$n=3$ 为三元模型（Trigram，依赖前 $2$ 个词元）。句首补入 $n-1$ 个起始符 `<BOS>`、句尾补入结束符 `<EOS>`，使句首预测与句子终止都成为标准条件事件。

设固定词表为 $\mathcal{V}$，$C(h, w)$ 表示序列 $(h, w)$ 在语料中的出现次数，$C(h) = \sum_{w' \in \mathcal{V}} C(h, w')$ 表示历史 $h$ 的总次数。最大似然估计（MLE，Maximum Likelihood Estimation）直接取相对频率：

$$
P_{\mathrm{MLE}}(w \mid h) = \frac{C(h, w)}{C(h)}
$$

以包含三条句子的极小语料为例：「`<BOS>` 我 爱 学习 `<EOS>`」「`<BOS>` 我 爱 编程 `<EOS>`」「`<BOS>` 你 爱 学习 `<EOS>`」。历史「爱」共出现 $3$ 次，后继「学习」出现 $2$ 次、「编程」出现 $1$ 次、「数学」出现 $0$ 次，则 $P_{\mathrm{MLE}}(\text{学习}\mid\text{爱}) = 2/3$，$P_{\mathrm{MLE}}(\text{编程}\mid\text{爱}) = 1/3$，$P_{\mathrm{MLE}}(\text{数学}\mid\text{爱}) = 0$。

**只要测试句中出现一个未见 N-gram，连乘就会把整句概率打成零，负对数似然随之发散为无穷大。** 需要注意未见组合与未登录词的边界：前者指词表内已知词的新搭配，靠平滑解决；后者指词表外的新词，需先通过固定词表、子词切分或 `<UNK>` 映射纳入 $\mathcal{V}$。当历史 $h$ 本身计数 $C(h)=0$ 时，MLE 分母为零而无定义，同样必须依赖平滑或低阶回退。

---

## 平滑与回退机制

平滑并非随意给零概率事件补一个小常数，而是**从已见事件中按规则扣出部分概率质量，再把释放出的总量分配给低频和未见事件**，严格保证对任意历史 $h$ 满足 $P(w \mid h) \ge 0$ 且 $\sum_{w \in \mathcal{V}} P(w \mid h) = 1$ [1]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 340" role="img" aria-labelledby="ng-t-smooth ng-d-smooth">
			<title id="ng-t-smooth">N-gram 折扣平滑与低阶回退的概率质量守恒重分配</title>
			<desc id="ng-d-smooth">三栏并列展示同一历史下四个候选词的概率分布柱演变：左栏 MLE 将全部概率集中在已见词水与茶上，未见词咖啡与牛奶高度为零；中栏对已见词柱顶施加绝对折扣，切出的概率质量汇入底部释放池；右栏依据低阶续接概率将释放池按比例注入未见词柱，四柱总高度保持严格为 1。</desc>
			<defs>
				<marker id="ng-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ng-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ng-ah-ex" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="248" height="308" rx="10"/>
			<rect class="zone" x="316" y="16" width="248" height="308" rx="10"/>
			<rect class="zone" x="616" y="16" width="248" height="308" rx="10"/>
			<text class="t-kicker t-ctx" x="32" y="38">01 · MLE 原始计数</text>
			<text class="t-xs t-m" x="32" y="56">C(h)=4，未见词概率坍缩为 0</text>
			<line class="ln-soft" x1="36" y1="244" x2="244" y2="244"/>
			<rect class="r-ctx-hi" x="48" y="94" width="36" height="150" rx="4"/>
			<text class="t-xs t-b t-ctx" x="66" y="86" text-anchor="middle">0.75</text>
			<text class="t-xs t-ink" x="66" y="264" text-anchor="middle">水</text>
			<rect class="r-ctx" x="100" y="194" width="36" height="50" rx="4"/>
			<text class="t-xs t-sb t-ctx" x="118" y="186" text-anchor="middle">0.25</text>
			<text class="t-xs t-ink" x="118" y="264" text-anchor="middle">茶</text>
			<rect class="r-bd" x="152" y="240" width="36" height="4" rx="2"/>
			<text class="t-xs t-b t-bd" x="170" y="232" text-anchor="middle">0 ✕</text>
			<text class="t-xs t-m" x="170" y="264" text-anchor="middle">咖啡</text>
			<rect class="r-bd" x="204" y="240" width="36" height="4" rx="2"/>
			<text class="t-xs t-b t-bd" x="222" y="232" text-anchor="middle">0 ✕</text>
			<text class="t-xs t-m" x="222" y="264" text-anchor="middle">牛奶</text>
			<text class="t-xs t-m" x="140" y="300" text-anchor="middle">总和 = 1.00（测试遇未见即断链）</text>
			<path class="ln" d="M268 164H310" marker-end="url(#ng-ah-m)"/>
			<text class="t-xs t-m" x="289" y="154" text-anchor="middle">折扣 D</text>
			<text class="t-kicker t-exec" x="332" y="38">02 · 绝对折扣切帽（D=0.5）</text>
			<text class="t-xs t-m" x="332" y="56">从已见词顶部各扣 D/C(h)=0.125</text>
			<line class="ln-soft" x1="336" y1="244" x2="544" y2="244"/>
			<rect class="r-ctx-hi" x="352" y="119" width="38" height="125" rx="4"/>
			<rect class="r-exec dash" x="352" y="94" width="38" height="25" rx="3"/>
			<text class="t-xs t-b t-exec" x="371" y="86" text-anchor="middle">-0.125</text>
			<text class="t-xs t-ink" x="371" y="264" text-anchor="middle">水 0.625</text>
			<rect class="r-ctx" x="414" y="219" width="38" height="25" rx="4"/>
			<rect class="r-exec dash" x="414" y="194" width="38" height="25" rx="3"/>
			<text class="t-xs t-b t-exec" x="433" y="186" text-anchor="middle">-0.125</text>
			<text class="t-xs t-ink" x="433" y="264" text-anchor="middle">茶 0.125</text>
			<path class="ln-exec" d="M394 106C438 106 472 130 492 156" marker-end="url(#ng-ah-ex)"/>
			<path class="ln-exec" d="M456 206C474 206 484 198 492 188" marker-end="url(#ng-ah-ex)"/>
			<rect class="r-wn" x="470" y="160" width="84" height="54" rx="8"/>
			<text class="t-xs t-b t-wn" x="512" y="182" text-anchor="middle">释放质量池</text>
			<text class="t-xs t-mono t-wn" x="512" y="200" text-anchor="middle">λ(h) = 0.25</text>
			<text class="t-xs t-m" x="440" y="300" text-anchor="middle">已见留 0.75 + 释放 0.25 = 1.00</text>
			<path class="ln-ok" d="M568 164H610" marker-end="url(#ng-ah-ok)"/>
			<text class="t-xs t-ok" x="589" y="154" text-anchor="middle">回退</text>
			<text class="t-kicker t-ok" x="632" y="38">03 · 按低阶分布归一化再分配</text>
			<text class="t-xs t-m" x="632" y="56">将 0.25 按 0.20 : 0.15 注入未见词</text>
			<line class="ln-soft" x1="636" y1="244" x2="844" y2="244"/>
			<rect class="r-ctx-hi" x="648" y="119" width="36" height="125" rx="4"/>
			<text class="t-xs t-sb t-ctx" x="666" y="111" text-anchor="middle">0.625</text>
			<text class="t-xs t-ink" x="666" y="264" text-anchor="middle">水</text>
			<rect class="r-ctx" x="700" y="219" width="36" height="25" rx="4"/>
			<text class="t-xs t-sb t-ctx" x="718" y="211" text-anchor="middle">0.125</text>
			<text class="t-xs t-ink" x="718" y="264" text-anchor="middle">茶</text>
			<rect class="r-ok" x="752" y="215" width="36" height="29" rx="4"/>
			<text class="t-xs t-b t-ok" x="770" y="207" text-anchor="middle">0.143</text>
			<text class="t-xs t-ok" x="770" y="264" text-anchor="middle">咖啡</text>
			<rect class="r-ok" x="804" y="223" width="36" height="21" rx="4"/>
			<text class="t-xs t-b t-ok" x="822" y="215" text-anchor="middle">0.107</text>
			<text class="t-xs t-ok" x="822" y="264" text-anchor="middle">牛奶</text>
			<text class="t-xs t-ok t-sb" x="740" y="300" text-anchor="middle">总和 = 1.00（所有候选均获正质量 ✓）</text>
		</svg>
	</div>
	<figcaption>示意：折扣回退从已见词柱顶切出固定质量进入释放池，再按低阶概率比例注入未见候选词，全过程保持条件分布总和严格为 1。</figcaption>
</figure>

### 加法与 Good–Turing

**加 $k$ 平滑**为词表中每个候选后继加上相同的伪计数 $k > 0$（$k=1$ 即 Laplace 平滑）：

$$
P_{\text{add-}k}(w \mid h) = \frac{C(h, w) + k}{C(h) + k|\mathcal{V}|}
$$

当词表很大而历史计数较小时，加法平滑会严重过平滑。例如 $|\mathcal{V}| = 100\,000$、$C(h)=10$、$k=1$ 时，即便某个词出现过 $10$ 次，其平滑概率也只有 $11 / 100\,010 \approx 1.10 \times 10^{-4}$，仅比从未见过的词（$1.00 \times 10^{-5}$）高约 $11$ 倍，大量未见词夺走了绝大部分质量，且所有未见词被当成同等合理 [1]。

**Good–Turing 估计**不再用固定常数，而是依据频次的频次 $N_c$（恰好出现 $c$ 次的不同 N-gram 种类数）来调整计数 [2]。其核心直觉是用「只出现一次的事件数量 $N_1$」估算未见事件的总概率质量，并对出现 $c$ 次的事件计算折算计数 $c^*$：

$$
c^* = (c + 1)\frac{N_{c+1}}{N_c}
$$

对于计数 $c=0$ 的未见事件，全部未见事件共享的总概率质量约为 $N_1 / N$（$N$ 为语料总 N-gram 出现次数）。由于高计数段 $N_c$ 稀疏易出现 $N_{c+1}=0$，工程上通常只对低于阈值的低频事件做 Good–Turing 折扣，高频事件直接保留原始计数，如 Katz Backoff 的做法 [1]。

### 回退与线性插值

利用较短历史有两种经典组合策略：**回退**（Backoff）只在当前高阶事件计数为零时退回低阶；**插值**（Interpolation）无论高阶是否出现，始终混合各阶分布 [1]。

折扣回退定义为：

$$
P_{\mathrm{bo}}(w \mid h) =
\begin{cases}
P_{\mathrm{disc}}(w \mid h), & C(h, w) > 0 \\
\alpha(h)\, P_{\mathrm{bo}}(w \mid h'), & C(h, w) = 0
\end{cases}
$$

其中 $h'$ 是截掉最左侧词元后的较短历史，归一化系数 $\alpha(h)$ 必须将高阶释放的质量按低阶分布在未见集合上的占比重新分配。沿用上图例子：候选词为「水、茶、咖啡、牛奶」，高阶计数 $C(h,\cdot)=(3,1,0,0)$、绝对折扣 $D=0.5$，已见词得到 $P_{\mathrm{disc}}(\text{水}\mid h)=0.625$、$P_{\mathrm{disc}}(\text{茶}\mid h)=0.125$，释放质量为 $0.25$。若低阶分布为 $(0.45, 0.20, 0.20, 0.15)$，未见词在低阶中的质量和为 $0.20 + 0.15 = 0.35$，则「咖啡」分得 $0.25 \times 0.20 / 0.35 \approx 0.143$，「牛奶」分得 $0.25 \times 0.15 / 0.35 \approx 0.107$，四项之和恰好为 $1$。

线性插值则始终对各阶概率做凸组合：

$$
P_{\mathrm{interp}}(w_t \mid w_{t-2}, w_{t-1}) = \lambda_3 P_3(w_t \mid w_{t-2}, w_{t-1}) + \lambda_2 P_2(w_t \mid w_{t-1}) + \lambda_1 P_1(w_t)
$$

其中 $\lambda_i \ge 0$ 且 $\sum_i \lambda_i = 1$，权重在验证集上估计。在相同高阶分布 $(0.75, 0.25, 0, 0)$ 与低阶分布 $(0.45, 0.20, 0.20, 0.15)$ 下，取 $\lambda_{\text{high}}=0.7, \lambda_{\text{low}}=0.3$，已见词「水」变为 $0.7\times 0.75 + 0.3\times 0.45 = 0.660$，「茶」为 $0.235$，未见词「咖啡」与「牛奶」分别为 $0.060$ 与 $0.045$。

### Kneser–Ney 平滑

普通回退和插值在低阶沿用词频 $C(w)$，这会产生明显的搭配偏差：某些高频词只绑定在单一固定词组里（例如「金山」出现 $1\,000$ 次，几乎全跟在「旧」后面），在陌生上下文中其实极少出现；相反，「苹果」总频次较低，却能接在「吃、买、红、切」等多种词之后 [3][4]。

**Kneser–Ney 平滑把低阶分布重新定义为词的续接多样性（Continuation Probability），而非总词频** [1][3]。定义 $N_{1+}(\ast, w) = |\{v : C(v, w) > 0\}|$ 为语料中出现在 $w$ 之前的不同前缀种类数，$N_{1+}(\ast, \ast) = |\{(v, w) : C(v, w) > 0\}|$ 为所有不同 Bigram 的种类总数，续接概率为：

$$
P_{\mathrm{cont}}(w) = \frac{N_{1+}(\ast, w)}{N_{1+}(\ast, \ast)}
$$

在二元插值式 Kneser–Ney 中，对 $C(h) > 0$ 且 $0 < D < 1$：

$$
P_{\mathrm{KN}}(w \mid h) = \frac{\max(C(h, w) - D, 0)}{C(h)} + \lambda(h)\, P_{\mathrm{cont}}(w)
$$

设 $N_{1+}(h, \ast) = |\{w : C(h, w) > 0\}|$ 为历史 $h$ 已见的不同后继数，由归一化条件推出释放质量权重：

$$
\lambda(h) = \frac{D\, N_{1+}(h, \ast)}{C(h)}
$$

设语料共有 $20$ 种不同 Bigram，「金山」只接在 $1$ 种前缀后（$P_{\mathrm{cont}} = 0.05$），「苹果」接在 $4$ 种前缀后（$P_{\mathrm{cont}} = 0.20$）；对某个 $C(h)=10$、$N_{1+}(h,\ast)=2$、$D=0.75$ 的历史，释放权重 $\lambda(h) = 0.75 \times 2 / 10 = 0.15$。面对未见后继，「苹果」获得 $0.15 \times 0.20 = 0.030$，显著高于「金山」的 $0.0075$。高阶递归时，每一低阶同样使用高一阶诱导出的续接计数；工程上广泛使用的 **Modified Kneser–Ney** 会为计数 $1$、$2$ 和 $\ge 3$ 的事件分别设置三个折扣参数，以更贴合长尾频率分布 [1][5]。

| 平滑方法 | 已见事件处理 | 未见事件依据 | 核心特征与局限 |
| --- | --- | --- | --- |
| MLE | 保留原始频率 | 概率为 $0$ | 遇未见组合整句概率坍缩为零 |
| 加 $k$ / Laplace | 全体加伪计数 $k$ | 均匀先验 | 大词表下严重过平滑 |
| Good–Turing / Katz | 按 $N_{c+1}/N_c$ 折扣低频项 | 较低阶频率分布 | 需处理高频段 $N_{c+1}=0$ 稀疏问题 |
| 线性插值 | 各阶分布加权混合 | 各阶共同提供 | 已见事件也吸收低阶平滑信息 |
| Kneser–Ney | 绝对折扣 $D$ | 前缀多样性续接概率 | 在稀疏高阶场景下泛化最稳健 [1][5] |

---

## 训练与困惑度评估

N-gram 训练不涉及梯度下降，核心步骤是单遍统计各阶滑窗计数、在验证集上估计折扣参数，并构建压缩概率与回退表（如 KenLM 的大规模排序归并实现 [5]）：

```python
from collections import Counter

def train_ngram_counts(corpus: list[list[str]], order: int) -> list[Counter]:
    counts = [Counter() for _ in range(order + 1)]
    prefix = ["<BOS>"] * (order - 1)
    for sentence in corpus:
        tokens = prefix + sentence + ["<EOS>"]
        for t in range(order - 1, len(tokens)):
            for k in range(1, order + 1):
                ngram = tuple(tokens[t - k + 1 : t + 1])
                counts[k][ngram] += 1
    return counts
```

循环起始位置 `order - 1` 保证虚拟 `<BOS>` 只充当历史前缀、不作为预测目标，同时使所有阶数共享同一组目标词位置。自回归生成时，截取最近 $n-1$ 个词元查表获取条件分布，若当前历史未命中则逐级缩短历史回退，采样或取最大概率后继，直到产生 `<EOS>`。

模型质量按测试集平均负对数似然与困惑度（PPL，Perplexity）衡量：

$$
\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \log P(w_t \mid w_{t-n+1:t-1}), \qquad \operatorname{PPL} = \exp(\mathcal{L})
$$

由于分词规则与词表大小直接决定样本总长度 $T$ 和概率空间，不同分词器或词表上的 PPL 不能直接横向比较；折扣参数和插值权重必须在独立验证集上选择。

---

## 工程边界与局限

N-gram 训练和查表极快、概率归因完全透明，至今仍在输入法候选排序、拼写纠错、语音识别浅层融合以及神经语言模型对照基线中发挥作用。但其离散计数本质决定了四条难以跨越的边界：

- **维数灾难**：阶数 $n$ 增大时，潜在词组空间按 $|\mathcal{V}|^n$ 指数爆炸，绝大多数高阶组合在有限语料中计数为零。
- **缺乏语义共享**：词元被视为离散符号，「猫在睡觉」与「狗在睡觉」无法共享任何统计强度。
- **硬窗口截断**：超出最近 $n-1$ 步的远距离主谓一致、指代或主题约束被直接丢弃。
- **平滑无法凭空创造知识**：无论折扣与回退多精巧，都只能在已有计数之间重新分配概率质量，无法从分布共现中习得连续语义特征。

---

## 参考文献

- [1] [Chen & Goodman (1999) · An Empirical Study of Smoothing Techniques for Language Modeling](https://doi.org/10.1006/csla.1999.0128)：系统推导并实证对比加法平滑、Good–Turing、Katz 回退、线性插值、Kneser–Ney 与 Modified Kneser–Ney。
- [2] [Good (1953) · The Population Frequencies of Species and the Estimation of Population Parameters](https://www.jstor.org/stable/2333344)：提出 Good–Turing 频次折算估计的原始统计论文。
- [3] [Ney, Essen & Kneser (1994) · On Structuring Probabilistic Dependences in Stochastic Language Modelling](https://doi.org/10.1006/csla.1994.1001)：建立绝对折扣与低阶分布构造的理论框架，奠定 Kneser–Ney 平滑基础。
- [4] [Chen & Goodman (1996) · An Empirical Study of Smoothing Techniques for Language Modeling (ACL)](https://aclanthology.org/P96-1041/)：平滑方法对比研究的 ACL 首发版本。
- [5] [Heafield et al. (2013) · Scalable Modified Kneser-Ney Language Model Estimation](https://aclanthology.org/P13-2121/)：阐述流式磁盘归并构建大规模 Modified Kneser–Ney 语言模型的工程实现。
