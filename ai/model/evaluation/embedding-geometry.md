---
pageClass: cs-article
---

# 向量表示分析

向量几何分析是理解模型内部结构的诊断手段，不能替代下游任务验收。近邻检索、超球面分布、降维投影与线性探针能够揭示某些语义或句法属性是否可被读出，却不能单独证明模型在推理时依赖了这些方向；分析任何几何现象前，必须先固定表示层来源、池化方式、归一化策略与距离度量。

---

## 近邻与枢纽效应

衡量两个表示向量 $u, v \in \mathbb{R}^d$ 的方向一致性时，最常用余弦相似度：

$$
\operatorname{cos}(u, v) = \frac{u^\top v}{\|u\|_2 \|v\|_2}
$$

其中 $\|u\|_2$ 为欧氏 $L_2$ 范数。余弦相似度完全忽略模长差异。以二维向量 $u = [1, 0]$、$v = [1, 1]$、$w = [10, 0]$ 为例：

$$
\operatorname{cos}(u, v) = \frac{1}{\sqrt{2}} \approx 0.707,\qquad \operatorname{cos}(u, w) = 1.0,\qquad \|u - w\|_2 = 9
$$

$w$ 与 $u$ 方向完全重合，但欧氏距离高达 $9$。如果训练阶段采用余弦对比损失，而线上索引误用未归一化的欧氏距离或原始内积，模长最大的词元会主导检索排序，导致线下与线上近邻截然不同。

检验同一表示在不同随机种子或相邻检查点下的局部稳定性，可统计同一查询的前 $K$ 个近邻集合 $\mathcal{A}, \mathcal{B}$ 的 Jaccard 重合度：

$$
J(\mathcal{A}, \mathcal{B}) = \frac{|\mathcal{A} \cap \mathcal{B}|}{|\mathcal{A} \cup \mathcal{B}|}
$$

高维局部邻域还存在一项容易误判的几何现象——**枢纽效应**（Hubness）[1]。随着维度升高，样本点到空间均值的距离分布变窄，靠近分布中心的少数向量会异常频繁地出现在大量查询的 Top-K 近邻列表中，成为通用「枢纽点」。诊断近邻质量时，不能只看几条挑选出的正面样例，还应统计每个向量的反向近邻出现频次（$k$-occurrence 偏度）以及高频词与低频词各自的近邻稳定性。

---

## 各向异性与坍缩

仅看单个正样本对的余弦得分高达 $0.85$ 很容易产生错觉：如果整个向量空间被压成狭窄圆锥，任意两个毫无关系的随机句子余弦相似度可能也高达 $0.80$。

### 狭锥退化机理

**各向异性**（Anisotropy）指向量分布高度集中在少数方向上，随机样本对的平均余弦相似度远大于零 [2]；**表示坍缩**（Representation Collapse）则是更极端的退化形态，分为所有样本缩为一点的完全坍缩，以及仅占满少数主方向、其余维度方差趋近于零的维度坍缩。出现各向异性时，狭锥内部仍可能保留局部相对序，但它会剧烈压缩正负样本间的相似度间隔，削弱基于阈值或内积的检索区分度。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 344" role="img" aria-labelledby="emb-t-cone emb-d-cone">
			<title id="emb-t-cone">各向同性超球面分布与各向异性狭锥退化对比</title>
			<desc id="emb-d-cone">左右并列展示两个单位超球面截面及其下方对应的正负样本余弦分布直方条：左侧健康表示中同义正样本紧密对齐、不同类别均匀铺满整个球面，正样本与随机负样本的余弦分布明显分离；右侧各向异性表示中所有向量被挤压进右上角狭窄圆锥，随机负样本余弦整体右移至高位，与正样本分布大面积重叠导致检索阈值失效。</desc>
			<rect class="zone" x="20" y="16" width="404" height="312" rx="10"/>
			<text class="t-kicker t-ok" x="38" y="38">01 · ISOTROPIC HYPERSPHERE · 对齐且均匀</text>
			<circle class="r-ctx" cx="152" cy="148" r="80"/>
			<line class="ln-soft dash" x1="72" y1="148" x2="232" y2="148"/>
			<line class="ln-soft dash" x1="152" y1="68" x2="152" y2="228"/>
			<circle class="f-ok" cx="102" cy="86" r="5"/>
			<circle class="f-ok" cx="114" cy="79" r="5"/>
			<circle class="f-in" cx="222" cy="112" r="5"/>
			<circle class="f-in" cx="227" cy="126" r="5"/>
			<circle class="f-model" cx="198" cy="214" r="5"/>
			<circle class="f-model" cx="185" cy="222" r="5"/>
			<circle class="f-exec" cx="84" cy="188" r="5"/>
			<circle class="f-exec" cx="94" cy="200" r="5"/>
			<text class="t-xs t-ok t-b" x="258" y="100">正样本紧密对齐</text>
			<text class="t-xs t-m" x="258" y="118">类内夹角小</text>
			<text class="t-xs t-ctx t-b" x="258" y="156">整体铺满超球面</text>
			<text class="t-xs t-m" x="258" y="174">随机对余弦 ≈ 0</text>
			<text class="t-xs t-m" x="38" y="254">余弦相似度分布（间隔宽 · 易区分）</text>
			<line class="ln-soft" x1="38" y1="306" x2="404" y2="306"/>
			<rect class="r-ctx" x="152" y="274" width="68" height="32" rx="3"/>
			<text class="t-xs t-ctx" x="186" y="294" text-anchor="middle">随机对</text>
			<rect class="r-ok" x="312" y="264" width="68" height="42" rx="3"/>
			<text class="t-xs t-ok t-b" x="346" y="289" text-anchor="middle">正样本</text>
			<text class="t-xs t-mono t-m" x="38" y="320">-1</text>
			<text class="t-xs t-mono t-m" x="186" y="320">0.0</text>
			<text class="t-xs t-mono t-m" x="394" y="320" text-anchor="end">1.0</text>
			<rect class="zone" x="456" y="16" width="404" height="312" rx="10"/>
			<text class="t-kicker t-bd" x="474" y="38">02 · ANISOTROPIC CONE · 狭锥挤压</text>
			<circle class="tok-muted" cx="588" cy="148" r="80"/>
			<path class="r-bd-soft" d="M588 148L624 76A80 80 0 0 1 666 128Z"/>
			<line class="ln-bd dash" x1="588" y1="148" x2="624" y2="76"/>
			<line class="ln-bd dash" x1="588" y1="148" x2="666" y2="128"/>
			<circle class="f-ok" cx="634" cy="88" r="5"/>
			<circle class="f-ok" cx="642" cy="95" r="5"/>
			<circle class="f-in" cx="646" cy="104" r="5"/>
			<circle class="f-in" cx="652" cy="112" r="5"/>
			<circle class="f-model" cx="655" cy="120" r="5"/>
			<circle class="f-exec" cx="638" cy="108" r="5"/>
			<text class="t-xs t-bd t-b" x="694" y="100">全部挤入狭锥</text>
			<text class="t-xs t-m" x="694" y="118">共享强均值方向</text>
			<text class="t-xs t-wn t-b" x="694" y="156">随机对余弦 ≈ 0.8</text>
			<text class="t-xs t-m" x="694" y="174">高分失去辨识度</text>
			<text class="t-xs t-m" x="474" y="254">余弦相似度分布（大幅右移 · 重叠严重）</text>
			<line class="ln-soft" x1="474" y1="306" x2="840" y2="306"/>
			<rect class="r-wn" x="706" y="272" width="76" height="34" rx="3"/>
			<text class="t-xs t-wn" x="744" y="293" text-anchor="middle">随机对</text>
			<rect class="r-bd" x="752" y="264" width="68" height="42" rx="3" opacity="0.82"/>
			<text class="t-xs t-bd t-b" x="786" y="289" text-anchor="middle">正样本</text>
			<text class="t-xs t-mono t-m" x="474" y="320">-1</text>
			<text class="t-xs t-mono t-m" x="622" y="320">0.0</text>
			<text class="t-xs t-mono t-m" x="830" y="320" text-anchor="end">1.0</text>
		</svg>
	</div>
	<figcaption>示意：健康表示在超球面上同时具备类内对齐与全局均匀性，正负余弦区间清晰分离；各向异性空间把向量压入狭锥，随机对余弦整体右移并吞没区分间隔。</figcaption>
</figure>

工程排查空间退化时，最有效的基线是抽样统计不相关样本对的余弦均值与分位数，同时检查协方差矩阵的特征值谱（前几个主成分解释了多少方差）以及向量均值偏移。All-but-the-Top [3] 提出减去全局均值并剔除前若干主成分方向的后处理，能迅速降低随机对余弦；但公共主方向有时也编码了词频、领域或句法信号，后处理必须放回独立下游任务中检验是否带来真实增益，不能只看几何指标变漂亮就定案。

### 对齐性与均匀性

对比表示学习把向量归一化到单位超球面 $\mathbb{S}^{d-1}$ 后，其质量可分解为两个正交的几何量：**对齐性**（Alignment）衡量语义等价正样本对 $(x, x^+)$ 的平均距离，**均匀性**（Uniformity）衡量全体样本在超球面上的分散程度 [4]：

$$
\mathcal{L}_{\text{align}}(f; \alpha) = \mathbb{E}_{(x, x^+) \sim p_{\text{pos}}} \!\left[ \| f(x) - f(x^+) \|_2^{\alpha} \right]
$$

$$
\mathcal{L}_{\text{uniform}}(f; t) = \log \mathbb{E}_{x, y \stackrel{\text{i.i.d.}}{\sim} p_{\text{data}}} \!\left[ \exp\!\left(-t \| f(x) - f(y) \|_2^2\right) \right]
$$

其中 $f(x) \in \mathbb{S}^{d-1}$ 为 $L_2$ 归一化后的表示向量，常用超参数取 $\alpha = 2, t = 2$。两项指标均为越小越好，且形成天然制衡：

- **只压低对齐损失会导致完全坍缩**：把所有样本都映射到同一常数向量 $c$ 时，$\mathcal{L}_{\text{align}} = 0$，但此时所有样本对距离全为零，均匀损失触顶为 $\mathcal{L}_{\text{uniform}} = \log e^0 = 0$（最大可能值）。
- **只压低均匀损失会打散语义簇**：把样本均匀撒满球面却不约束正样本距离时，同义文本可能彼此相距甚远，检索召回随之崩塌。

以单位圆上 4 个样本（两组正样本对）取 $\alpha = 2, t = 2$ 为例。若四点坍缩到同一点 $[1, 0]$，则 $\mathcal{L}_{\text{align}} = 0$ 且 $\mathcal{L}_{\text{uniform}} = 0$；若两组正样本分别落在相对两端 $[1, 0]$ 与 $[-1, 0]$（对内距离 $0$，组间欧氏距离平方为 $4$），则依然保持 $\mathcal{L}_{\text{align}} = 0$，而均匀性从 $0$ 大幅改善为：

$$
\mathcal{L}_{\text{uniform}} = \log\!\left(\frac{1}{2} e^{0} + \frac{1}{2} e^{-2 \times 4}\right) \approx \log(0.5002) \approx -0.693
$$

在监控嵌入模型训练或微调时，同时追踪 $\mathcal{L}_{\text{align}}$ 与 $\mathcal{L}_{\text{uniform}}$ 的二维轨迹，比单看验证集损失更容易及早发现狭锥退化或过度分散。

---

## 降维与线性探针

### 降维解释边界

高维表示常被投影到二维平面做直观检查，但不同降维算法保留的几何量完全不同，且对超参数与随机种子高度敏感：

| 方法 | 保留的核心结构 | 常见误读风险 |
| --- | --- | --- |
| **PCA** | 全局最大线性方差方向 | 头部主成分常反映词频、文本长度或数据来源，而非目标语义 |
| **t-SNE** | 极局部近邻概率分布 | 屏幕上两簇相距很远或簇大小不同，不代表原空间真实距离与方差 |
| **UMAP** | 局部流形连通与部分全局拓扑 | 邻域数 `n_neighbors` 与最小间距改动即可重塑簇形与聚散外观 |

严谨的几何比较应先在原始高维空间里计算簇内与簇间距离、轮廓系数或监督聚类指标（如 ARI、NMI），再固定采样方式、预处理与随机种子绘制二维图作为辅助说明，避免只挑出边界最整齐的少数类别做展示性投影。

### 探针与控制任务

早期词向量常用向量算术类比检验关系线性度，例如 [5]：

$$
v_{\text{king}} - v_{\text{man}} + v_{\text{woman}} \approx v_{\text{queen}}
$$

这类算术成立只说明部分高频语义关系在局部近似对应一致偏移方向，受词表覆盖、候选排除规则与词频影响显著，无法外推为「所有语义关系均线性可分」。

在深层表示分析中，更通用的手段是冻结主干参数、在隐藏层之上训练一个轻量分类器——**线性探针**（Linear Probe）——去预测词性、依存树深度或实体类别等属性。但单看探针准确率存在结构性漏洞：**容量过大的探针会直接记住词形与标签的映射，而不是读取表示中原本编码的语言结构** [6]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 286" role="img" aria-labelledby="emb-t-probe emb-d-probe">
			<title id="emb-t-probe">线性探针与高容量探针在真实任务与随机控制任务上的选择性对比</title>
			<desc id="emb-d-probe">左右对照展示同一冻结表示层接入两类探针的评测结果：左侧受限线性探针在真实语言任务上得分高、在随机打乱标签的控制任务上得分低，两者之差即选择性大，说明表示本身携带线性可读结构；右侧高容量多层探针虽然在真实任务上得分略高，但在随机控制任务上同样靠记忆拿到高分，选择性极低，暴露出是探针在背诵而非表示在编码。</desc>
			<rect class="zone" x="20" y="16" width="404" height="252" rx="10"/>
			<text class="t-kicker t-ok" x="38" y="38">01 · 受限线性探针（高选择性 · 诊断有效）</text>
			<rect class="r-ctx" x="38" y="54" width="124" height="44" rx="6"/>
			<text class="t-xs t-b t-ink" x="100" y="73" text-anchor="middle">冻结表示 h</text>
			<text class="t-xs t-m" x="100" y="90" text-anchor="middle">同一特征输入</text>
			<rect class="r-model" x="196" y="54" width="208" height="44" rx="6"/>
			<text class="t-xs t-b t-model" x="300" y="73" text-anchor="middle">线性层 W·h + b（强正则）</text>
			<text class="t-xs t-m" x="300" y="90" text-anchor="middle">低容量 · 难以死记硬背</text>
			<text class="t-xs t-ink" x="38" y="138">真实语言任务</text>
			<rect class="r-ok" x="148" y="122" width="210" height="24" rx="4"/>
			<text class="t-xs t-mono t-b t-ok" x="366" y="138">88%</text>
			<text class="t-xs t-m" x="38" y="176">随机控制任务</text>
			<rect class="tok-muted" x="148" y="160" width="96" height="24" rx="4"/>
			<text class="t-xs t-mono t-m" x="252" y="176">40%</text>
			<line class="ln-ok" x1="244" y1="198" x2="358" y2="198"/>
			<line class="ln-ok" x1="244" y1="192" x2="244" y2="204"/>
			<line class="ln-ok" x1="358" y1="192" x2="358" y2="204"/>
			<text class="t-xs t-b t-ok" x="301" y="220" text-anchor="middle">选择性 = +48% ✓</text>
			<text class="t-xs t-m" x="38" y="250">结论：属性信息确实以线性结构保存在表示中</text>
			<rect class="zone" x="456" y="16" width="404" height="252" rx="10"/>
			<text class="t-kicker t-bd" x="474" y="38">02 · 高容量 MLP 探针（低选择性 · 记忆假象）</text>
			<rect class="r-ctx" x="474" y="54" width="124" height="44" rx="6"/>
			<text class="t-xs t-b t-ink" x="536" y="73" text-anchor="middle">冻结表示 h</text>
			<text class="t-xs t-m" x="536" y="90" text-anchor="middle">同一特征输入</text>
			<rect class="r-exec" x="632" y="54" width="208" height="44" rx="6"/>
			<text class="t-xs t-b t-exec" x="736" y="73" text-anchor="middle">多层非线性 MLP（无约束）</text>
			<text class="t-xs t-m" x="736" y="90" text-anchor="middle">高容量 · 可自行拟合任意标签</text>
			<text class="t-xs t-ink" x="474" y="138">真实语言任务</text>
			<rect class="r-ctx-hi" x="584" y="122" width="220" height="24" rx="4"/>
			<text class="t-xs t-mono t-b t-ctx" x="812" y="138">92%</text>
			<text class="t-xs t-bd" x="474" y="176">随机控制任务</text>
			<rect class="r-bd" x="584" y="160" width="202" height="24" rx="4"/>
			<text class="t-xs t-mono t-b t-bd" x="794" y="176">85%</text>
			<line class="ln-bd" x1="786" y1="198" x2="804" y2="198"/>
			<text class="t-xs t-b t-bd" x="740" y="220" text-anchor="middle">选择性仅 +7% ✕（几乎全靠背诵）</text>
			<text class="t-xs t-m" x="474" y="250">结论：高准确率来自探针记忆容量，不能归功于表示</text>
		</svg>
	</div>
	<figcaption>示意：控制任务将词型映射到固定随机标签以测量探针记忆能力；只有真实任务与控制任务之差（选择性）足够大时，探针结果才反映表示本身的结构。</figcaption>
</figure>

**选择性**（Selectivity）定义为探针在真实语言任务上的准确率减去其在随机标签控制任务上的准确率 [6]。即便线性探针获得了高选择性，也只证明属性「可被提取」，仍不能断言原模型在生成或推理时因果地使用了该属性；验证因果作用需要配合干预实验（如方向消融或激活修补）。

---

## 几何与任务验收

不同应用场景对表示空间的诉求各不相同，几何指标只负责定位结构短板，最终取舍仍须回到多任务下游基准（如 MTEB 涵盖的检索、聚类、重排、分类与语义相似七大任务族）[7]：

| 应用场景 | 核心几何诊断 | 决定性任务证据 |
| --- | --- | --- |
| **语义检索** | 正负余弦间隔、枢纽点偏度、模长分布 | Recall@K、nDCG@K 与跨领域迁移分 |
| **文档聚类** | 均匀性、簇内与簇间距离比、多维特征谱 | 聚类稳定性、ARI / NMI |
| **属性分类** | 线性探针选择性、与随机表示基线差值 | 独立测试集宏平均 F1 |
| **跨域迁移** | 源域与目标域均值漂移、主子空间夹角 | 目标域零样本任务指标 |

比较两个不同训练得到的表示空间时，神经网络权重存在天然的旋转与置换对称性，逐坐标数值差异没有物理意义。真正可比的，是跨样本的相似度矩阵结构、受控探针的选择性，以及冻结评测集上的下游任务表现。

---

## 参考文献

- [1] [Radovanović et al. (2010)：Hubs in Space: Popular Nearest Neighbors in High-Dimensional Data](https://jmlr.org/papers/v11/radovanovic10a.html)：系统刻画高维空间中枢纽点（Hubness）的数学成因及其对最近邻检索的干扰。
- [2] [Ethayarajh (2019)：How Contextual are Contextualized Word Representations?](https://aclanthology.org/D19-1006/)：实证揭示 BERT、ELMo 与 GPT-2 各层表示的各向异性狭锥现象与随机对高余弦基线。
- [3] [Mu et al. (2018)：All-but-the-Top: Simple and Effective Postprocessing for Word Representations](https://arxiv.org/abs/1702.01417)：提出去均值与移除头部主成分方向的各向同性后处理方法及实验分析。
- [4] [Wang & Isola (2020)：Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere](https://arxiv.org/abs/2005.10242)：提出单位超球面上的对齐性与均匀性双指标框架以诊断对比学习表示质量。
- [5] [Mikolov et al. (2013)：Linguistic Regularities in Continuous Space Word Representations](https://aclanthology.org/N13-1090/)：提出连续词向量空间中的线性偏移类比评测范式。
- [6] [Hewitt & Liang (2019)：Designing and Interpreting Probes with Control Tasks](https://aclanthology.org/D19-1275/)：引入控制任务与选择性指标，区分表示本身编码的信息与探针记忆能力。
- [7] [Muennighoff et al. (2023)：MTEB: Massive Text Embedding Benchmark](https://arxiv.org/abs/2210.07316)：覆盖检索、聚类、分类与语义匹配等多任务族的文本嵌入统一评测基准。
