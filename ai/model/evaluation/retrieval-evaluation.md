---
pageClass: cs-article
---

# 检索评估

检索系统的质量由四个彼此独立的层面决定：相关性标注是否完整、候选召回是否漏掉证据、排序位置是否把高相关结果推到最前，以及达到该质量所需的延迟与资源成本。找到任意一条答案、找全多份证据与把最权威文档排在首位对应不同业务目标，Recall@K、MRR、MAP 与 nDCG 不可混用。

---

## 相关性与池偏差

对单个查询 $q \in \mathcal{Q}$，设其已知相关单元集合为 $\mathcal{R}_q$，系统返回的前 $K$ 条有序结果为 $\operatorname{TopK}(q)$。动用任何公式前，先要锁定四项基础口径：

- **判断单元与去重规则**：同一篇长文档切成多个重叠片段（Chunk）时，把每个片段都当作独立正例会人为虚增召回分子；要求文档覆盖就按文档 ID 聚合，要求证据定位就按片段起止范围标注。
- **相关性粒度**：二元相关（$0/1$）适合召回校验，分级相关（如 $0, 1, 2, 3$）才能区分「完全回答」与「勉强提及」。
- **单证据与多证据**：导航或单点事实查询只需命中一条即可，综述与多跳问答则要求同时找回多份互补文档。
- **无相关文档查询**：协议中必须明确将 $\mathcal{R}_q = \emptyset$ 的查询剔除、计零，还是单列为「无答案拒检切片」评估。

大规模语料不可能对每个查询穷举标注全部文档，经典评测采用**评估池（Pooling）**方法：只汇总若干基线系统返回的前 $d$ 条结果交由人工标注，池外未标注文档一律视作不相关。**这一假设一旦应用于未参与建池的新模型，就会产生严重的评估池偏差（Pooling Bias）**[1]——新检索器（尤其是与传统词法系统风格迥异的稠密向量模型）找回的真实相关文档若恰好不在旧池内，会被当成错误结果压低分数。

面对不完整标注，不能只凭传统 MAP 或 Precision 下定论，应同步报告已标注覆盖率（前 $K$ 条中池内文档占比），或采用对未标注文档更稳健的 **bpref**（仅比较已知相关文档与已知不相关文档的相对先后顺序）[1]；跨领域选型则应在异构零样本基准（如 BEIR）[2] 上验证稀疏、稠密与混合通道的泛化落差，而不是只在单一训练同域集合上调参。

---

## 召回与排序指标

### 召回与精确率

召回率衡量相关集合有多大比例进入了前 $K$ 候选池，精确率衡量返回的前 $K$ 条中有多少比例真正相关：

$$
\operatorname{Recall@K}(q) = \frac{|\mathcal{R}_q \cap \operatorname{TopK}(q)|}{|\mathcal{R}_q|},\qquad
\operatorname{Precision@K}(q) = \frac{|\mathcal{R}_q \cap \operatorname{TopK}(q)|}{K}
$$

此处 $\operatorname{Precision@K}$ 固定以 $K$ 为分母，返回不足 $K$ 条时空槽按非相关计；若改用实际返回数作分母须单独声明。Recall@K 是粗排与近似最近邻（ANN，Approximate Nearest Neighbor）检索的核心验收指标：一旦相关文档在召回层漏掉，后续重排器与生成模型都无从恢复。

设查询 $q$ 的相关文档为 $\mathcal{R}_q = \{d_2, d_5\}$，系统返回前 3 条为 $(d_1, d_2, d_3)$：

$$
\operatorname{Recall@3}(q) = \frac{|\{d_2\}|}{2} = 0.50,\qquad
\operatorname{Precision@3}(q) = \frac{1}{3} \approx 0.333
$$

若任务只要前 $K$ 条中出现至少一条可用证据就算成功，则使用二值指标 $\operatorname{Hit@K}(q) = \mathbb{1}[|\mathcal{R}_q \cap \operatorname{TopK}(q)| \ge 1]$。上例中 $\operatorname{Hit@3} = 1$ 而 $\operatorname{Recall@3} = 0.50$，两者不可混称。调大 $K$ 单调提升召回率，却会摊薄精确率并把更多噪声与计算开销转嫁给下游重排和生成阶段。

### MRR 与 MAP

当用户或下游模块高度依赖靠前位次时，需要引入位置敏感的排序指标。设 $\operatorname{rank}_q$ 为首个相关结果在返回列表中的排名（若截断位次 $K$ 内无相关结果则倒数排名记 $0$），**平均倒数排名（MRR，Mean Reciprocal Rank）**定义为 [3]：

$$
\operatorname{RR}(q) = \frac{1}{\operatorname{rank}_q},\qquad
\operatorname{MRR} = \frac{1}{|\mathcal{Q}|} \sum_{q \in \mathcal{Q}} \operatorname{RR}(q)
$$

MRR 只看第一条命中的位置，完全忽略第 2 条及以后相关文档的排布。**平均精确率均值（MAP，Mean Average Precision）**则对每一条相关文档命中时的截断精确率求平均，覆盖完整排序列表：

$$
\operatorname{AP}(q) = \frac{1}{|\mathcal{R}_q|} \sum_{i=1}^{K} \operatorname{Precision@i}(q) \cdot \mathbb{1}[d_i \in \mathcal{R}_q],\qquad
\operatorname{MAP} = \frac{1}{|\mathcal{Q}|} \sum_{q \in \mathcal{Q}} \operatorname{AP}(q)
$$

仍取 $\mathcal{R}_q = \{d_2, d_5\}$，比较两条前 4 排序结果：列表 A 为 $(d_2, d_1, d_3, d_5)$，列表 B 为 $(d_2, d_5, d_1, d_3)$。两者首位均为相关文档，因此 $\operatorname{RR}_A = \operatorname{RR}_B = 1.0$，MRR 看不出任何差别；而按 AP 计算：

$$
\operatorname{AP}_A = \frac{1}{2}\!\left(\frac{1}{1} + \frac{2}{4}\right) = 0.75,\qquad
\operatorname{AP}_B = \frac{1}{2}\!\left(\frac{1}{1} + \frac{2}{2}\right) = 1.00
$$

这一对照说明：**单答案问答或导航搜索看 MRR，多证据召回排序看 MAP**；当相关性进一步细分为多级分数时，则需要转向 nDCG。

### nDCG 位次折损

**归一化折损累积增益（nDCG，Normalized Discounted Cumulative Gain）**同时刻画相关性等级差异与位次衰减 [4][5]。设第 $i$ 位结果的相关等级为 $\operatorname{rel}_i \ge 0$，截断于 $K$ 的折损累积增益与归一化形式分别为：

$$
\operatorname{DCG@K} = \sum_{i=1}^{K} \frac{2^{\operatorname{rel}_i} - 1}{\log_2(i + 1)},\qquad
\operatorname{nDCG@K} = \frac{\operatorname{DCG@K}}{\operatorname{IDCG@K}}
$$

分子 $2^{\operatorname{rel}_i} - 1$ 呈指数放大高相关文档的贡献，分母 $\log_2(i + 1)$ 则模拟用户逐位向下浏览的衰减权重。**理想折损累积增益 $\operatorname{IDCG@K}$ 必须基于该查询全部已标注候选的理想前 $K$ 排序计算，绝不能只把系统已返回的 $K$ 条结果重排来算分母**——否则一个漏掉全部高相关文档的系统反而会拿到虚假的满分 $1.0$。

假设某查询的完整理想前 3 等级序列为 $(2, 1, 0)$，系统实际返回的前 3 等级序列为 $(2, 0, 1)$：

$$
\operatorname{DCG@3} = \frac{2^2 - 1}{\log_2 2} + 0 + \frac{2^1 - 1}{\log_2 4} = 3 + 0 + 0.5 = 3.500
$$

$$
\operatorname{IDCG@3} = \frac{2^2 - 1}{\log_2 2} + \frac{2^1 - 1}{\log_2 3} + 0 \approx 3 + 0.631 = 3.631,\qquad
\operatorname{nDCG@3} \approx \frac{3.500}{3.631} \approx 0.964
$$

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 316" role="img" aria-labelledby="ret-t-ndcg ret-d-ndcg">
			<title id="ret-t-ndcg">nDCG 位次对数折损曲线与实际排序增益对比</title>
			<desc id="ret-d-ndcg">左侧折线图展示 nDCG 折损权重 1 除以 log2(i+1) 随排名位次从第 1 位到第 10 位的衰减轨迹，前三位权重从 1.00 急剧落至 0.50，后段衰减趋缓；右侧柱状对照将实际排序 (2, 0, 1) 与理想排序 (2, 1, 0) 逐位对齐，直观呈现第 2 位错位导致等级 1 文档的折损增益从 0.631 掉至 0.500。</desc>
			<rect class="zone" x="20" y="16" width="464" height="284" rx="10"/>
			<text class="t-kicker t-model" x="38" y="38">01 · DISCOUNT CURVE · 1 / log₂(i + 1) 位次权重衰减</text>
			<line class="ln-soft" x1="68" y1="244" x2="462" y2="244"/>
			<line class="ln-soft" x1="68" y1="64" x2="68" y2="244"/>
			<line class="ln-soft dash" x1="68" y1="154" x2="462" y2="154"/>
			<text class="t-xs t-mono t-m" x="60" y="68" text-anchor="end">1.0</text>
			<text class="t-xs t-mono t-m" x="60" y="158" text-anchor="end">0.5</text>
			<text class="t-xs t-mono t-m" x="60" y="248" text-anchor="end">0.0</text>
			<rect class="r-model" x="68" y="64" width="108" height="180" rx="0" opacity="0.28"/>
			<text class="t-xs t-model t-sb" x="122" y="228" text-anchor="middle">Top-3 陡降区</text>
			<path class="ln-model" d="M84 64 L124 130 L164 154 L204 166 L244 174 L284 180 L324 184 L364 187 L404 190 L444 192"/>
			<circle class="f-model" cx="84" cy="64" r="4"/>
			<circle class="f-model" cx="124" cy="130" r="4"/>
			<circle class="f-model" cx="164" cy="154" r="4"/>
			<circle class="f-model" cx="244" cy="174" r="3.5"/>
			<circle class="f-model" cx="444" cy="192" r="3.5"/>
			<text class="t-xs t-mono t-b t-model" x="88" y="57">1.00</text>
			<text class="t-xs t-mono t-model" x="132" y="126">0.63</text>
			<text class="t-xs t-mono t-model" x="172" y="149">0.50</text>
			<text class="t-xs t-mono t-m" x="438" y="182" text-anchor="end">0.29</text>
			<text class="t-xs t-mono t-m" x="84" y="262" text-anchor="middle">1</text>
			<text class="t-xs t-mono t-m" x="124" y="262" text-anchor="middle">2</text>
			<text class="t-xs t-mono t-m" x="164" y="262" text-anchor="middle">3</text>
			<text class="t-xs t-mono t-m" x="244" y="262" text-anchor="middle">5</text>
			<text class="t-xs t-mono t-m" x="444" y="262" text-anchor="middle">10</text>
			<text class="t-xs t-m" x="265" y="284" text-anchor="middle">排序位次 i（前 3 名权重落差大于第 4 至第 10 名总和）</text>
			<rect class="zone" x="504" y="16" width="356" height="284" rx="10"/>
			<text class="t-kicker t-ok" x="522" y="38">02 · GAIN PER SLOT · 实际 vs 理想增益</text>
			<text class="t-xs t-b t-ink" x="522" y="72">位次 1（权重 1.00）</text>
			<rect class="r-ok" x="522" y="80" width="220" height="24" rx="4"/>
			<text class="t-xs t-ok t-b" x="632" y="96" text-anchor="middle">rel=2 → 增益 3.00（匹配理想）</text>
			<text class="t-xs t-b t-ink" x="522" y="132">位次 2（权重 0.63）</text>
			<rect class="r-bd-soft dash" x="522" y="140" width="96" height="24" rx="4"/>
			<text class="t-xs t-bd" x="570" y="156" text-anchor="middle">实际 rel=0 → 0</text>
			<rect class="r-ctx" x="626" y="140" width="116" height="24" rx="4"/>
			<text class="t-xs t-ctx" x="684" y="156" text-anchor="middle">理想 rel=1 → 0.63</text>
			<text class="t-xs t-b t-ink" x="522" y="192">位次 3（权重 0.50）</text>
			<rect class="r-wn" x="522" y="200" width="116" height="24" rx="4"/>
			<text class="t-xs t-wn t-sb" x="580" y="216" text-anchor="middle">实际 rel=1 → 0.50</text>
			<rect class="tok-muted" x="646" y="200" width="96" height="24" rx="4"/>
			<text class="t-xs t-m" x="694" y="216" text-anchor="middle">理想 rel=0 → 0</text>
			<rect class="card-soft" x="522" y="242" width="320" height="42" rx="6"/>
			<text class="t-xs t-mono t-b t-ink" x="682" y="267" text-anchor="middle">nDCG@3 = 3.500 / 3.631 ≈ 0.964</text>
		</svg>
	</div>
	<figcaption>示意：对数折损函数在前 3 位衰减最陡，因而将高相关文档从第 2 位推迟到第 3 位造成的增益损失，远大于在尾部交换两名位置。</figcaption>
</figure>

---

## 多阶段归因与成本

### 漏斗与 Oracle 对照

生产检索管线通常由粗排召回、多路融合、精排重排与下游消费串联组成。终端问答效果上升并不能证明向量模型变强，可能是重排器、提示词或生成模型的变化掩盖了召回退步。定位真实瓶颈需要按阶段记录候选流转，并配合 **Oracle 注入对照**：把人工确认的标准相关文档直接送入重排器或生成器，如果终端依旧答错，瓶颈落在下游而非召回层；只有注入 Oracle 文档后准确率显著跃升，才说明优先优化召回与重排具备直接收益。

| 流水线阶段 | 核心监控指标 | 典型失效信号 |
| --- | --- | --- |
| **粗排召回** | Recall@K、ANN 近似召回率 | 相关文档未进入前 $K$ 候选池 |
| **多路融合** | 各通道独有覆盖率、重叠率 | 词法与向量分数尺度失配，一方淹没另一方 |
| **精排重排** | MRR、MAP、nDCG@10 | 候选已进入池中，但高相关项跌出前 $5$ |
| **下游消费** | Oracle 对照增益、引用命中率 | 证据已送达窗口，但生成模型未采纳 |

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 306" role="img" aria-labelledby="ret-t-funnel ret-d-funnel">
			<title id="ret-t-funnel">多阶段检索归因漏斗与 ANN 召回延迟帕累托边界</title>
			<desc id="ret-d-funnel">左侧展示千万级文档库经粗排召回、多路融合、精排重排逐级缩减至前 5 条进入生成的漏斗，各关口标明对应监控指标，上方虚线表示绕过检索直接注入标准证据的 Oracle 对照路径；右侧二维坐标图绘制两套索引参数扫描形成的 Recall@10 与 P95 延迟帕累托前沿曲线，左上区域为高质量低延迟的帕累托最优前沿，右下方阴影区代表被支配的劣质配置。</desc>
			<defs>
				<marker id="ret-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ret-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="18" y="16" width="474" height="274" rx="10"/>
			<text class="t-kicker t-ctx" x="36" y="38">01 · MULTI-STAGE FUNNEL · 分层归因与 ORACLE 对照</text>
			<path class="ln-ok dash" d="M74 128V74H424V124" marker-end="url(#ret-ah-ok)"/>
			<rect class="lbl-chip" x="174" y="62" width="164" height="22" rx="4"/>
			<text class="t-xs t-ok t-sb" x="256" y="77" text-anchor="middle">Oracle 注入（隔离下游）</text>
			<path class="r-ctx" d="M40 142V194C40 199 55 203 74 203C93 203 108 199 108 194V142Z"/>
			<ellipse class="r-ctx-hi" cx="74" cy="142" rx="34" ry="8"/>
			<text class="t-xs t-b t-ink" x="74" y="170" text-anchor="middle">全量库</text>
			<text class="t-xs t-mono t-m" x="74" y="188" text-anchor="middle">10⁷ 文档</text>
			<path class="ln" d="M110 172H138" marker-end="url(#ret-ah-m)"/>
			<rect class="r-obs" x="142" y="132" width="102" height="80" rx="7"/>
			<text class="t-xs t-b t-ink" x="193" y="156" text-anchor="middle">粗排 + 融合</text>
			<text class="t-xs t-mono t-obs t-sb" x="193" y="176" text-anchor="middle">Top 200</text>
			<text class="t-xs t-m" x="193" y="196" text-anchor="middle">测 Recall@K</text>
			<path class="ln" d="M246 172H274" marker-end="url(#ret-ah-m)"/>
			<rect class="r-model" x="278" y="142" width="94" height="60" rx="7"/>
			<text class="t-xs t-b t-model" x="325" y="166" text-anchor="middle">精排重排</text>
			<text class="t-xs t-mono t-m" x="325" y="186" text-anchor="middle">Top 10</text>
			<path class="ln" d="M374 172H398" marker-end="url(#ret-ah-m)"/>
			<rect class="r-exec" x="402" y="150" width="74" height="44" rx="7"/>
			<text class="t-xs t-b t-exec" x="439" y="170" text-anchor="middle">Top 5</text>
			<text class="t-xs t-m" x="439" y="186" text-anchor="middle">进生成</text>
			<text class="t-xs t-m" x="36" y="246">分层验收：粗排盯 Recall@200 · 精排盯 nDCG@10 与 MRR</text>
			<text class="t-xs t-m" x="36" y="268">若 Oracle 注入仍答错，先修生成与提示，不盲目换嵌入</text>
			<rect class="zone" x="512" y="16" width="370" height="274" rx="10"/>
			<text class="t-kicker t-ok" x="530" y="38">02 · RECALL–LATENCY · 帕累托边界示意</text>
			<line class="ln" x1="564" y1="236" x2="854" y2="236" marker-end="url(#ret-ah-m)"/>
			<line class="ln" x1="564" y1="236" x2="564" y2="58" marker-end="url(#ret-ah-m)"/>
			<text class="t-xs t-m" x="556" y="68" text-anchor="end">1.0</text>
			<text class="t-xs t-m" x="556" y="150" text-anchor="end">0.8</text>
			<text class="t-xs t-m" x="556" y="236" text-anchor="end">0.5</text>
			<text class="t-xs t-m" x="556" y="52" text-anchor="start">Recall@10</text>
			<text class="t-xs t-m" x="854" y="256" text-anchor="end">查询 P95 延迟（ms）→</text>
			<path class="r-ok" d="M584 196 Q618 110 688 88 T836 74 L836 236 L584 236 Z" opacity="0.18"/>
			<path class="ln-ok" d="M584 196 Q618 110 688 88 T836 74"/>
			<circle class="f-ok" cx="614" cy="142" r="4"/>
			<circle class="f-ok" cx="678" cy="92" r="4.5"/>
			<circle class="f-ok" cx="764" cy="78" r="4"/>
			<text class="t-xs t-ok t-b" x="688" y="80">帕累托前沿（调 efSearch）</text>
			<circle class="f-bd" cx="754" cy="146" r="4.5"/>
			<text class="t-xs t-bd" x="764" y="150">被支配配置</text>
			<text class="t-xs t-m" x="764" y="166">更慢且召回更低</text>
			<line class="ln-wn dash" x1="712" y1="62" x2="712" y2="236"/>
			<text class="t-xs t-wn t-sb" x="716" y="224">SLO 延迟红线</text>
		</svg>
	</div>
	<figcaption>示意：左侧通过多阶段漏斗与 Oracle 注入将召回、重排与下游错误解耦；右侧按 P95 延迟与 Recall@10 画出帕累托前沿，只在延迟红线内比较最优包络。</figcaption>
</figure>

### 延迟帕累托边界

近似最近邻索引（如 HNSW [6]）通过搜索宽度 `efSearch` 或倒排探针数 `nprobe` 在召回率与查询延迟之间连续权衡。**脱离延迟预算单独报一个最高召回率没有工程意义**；标准基准做法是扫描关键检索参数，绘制 Recall@K 与 QPS 或 P95 延迟的帕累托前沿（Pareto Frontier）[7]，在同一延迟红线下比较不同算法与量化方案的包络高度。

完整上线验收还须把离线质量与系统成本、细粒度切片捆绑汇报：

- **系统与新鲜度指标**：查询编码耗时、P50/P95/P99 检索延迟、常驻内存与磁盘占用、全量建索引时间，以及增量写入与删除后的可见延迟；
- **过滤与长尾切片**：带元数据权限过滤后的候选不足率，以及精确编号查询、罕见专有名词、否定条件、多语言与时间敏感切片的独立指标；
- **查询级统计检验**：对同一冻结查询集比较两套系统时，以独立查询（去重掉同模板近重复查询）为单位做配对 Bootstrap，报告 Recall@K 与 nDCG@K 差值的 95% 置信区间。平均分微涨但关键切片显著回退时，仍应判定为不通过。

---

## 参考文献

- [1] [Buckley & Voorhees (2004)：Retrieval Evaluation with Incomplete Information](https://www.nist.gov/publications/retrieval-evaluation-incomplete-information)：分析不完整标注导致的评估池偏差，并提出对未标注文档更稳健的 bpref 指标。
- [2] [Thakur et al. (2021)：BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663)：跨 18 个异构检索任务的零样本评测框架，揭示稠密与词法检索的跨域泛化权衡。
- [3] [Voorhees (1999)：The TREC-8 Question Answering Track Report](https://trec.nist.gov/pubs/trec8/papers/qa_report.pdf)：正式将平均倒数排名（MRR）确立为单答案问答检索评测指标。
- [4] [Järvelin & Kekäläinen (2002)：Cumulated Gain-Based Evaluation of IR Techniques](https://openalex.org/W2069870183)：ACM TOIS 经典论文（DOI 10.1145/582415.582418），系统定义分级相关下的 CG、DCG 与 nDCG 折损累积增益体系。
- [5] [Wang et al. (2013)：A Theoretical Analysis of NDCG Type Ranking Measures](https://arxiv.org/abs/1304.6480)：从理论一致性角度证明对数折损函数在排序区分度上的收敛性质。
- [6] [Malkov & Yashunin (2018)：Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs](https://arxiv.org/abs/1603.09320)：提出 HNSW 图索引及通过 `efSearch` 调节召回率与延迟权衡的机理。
- [7] [Aumüller et al. (2020)：ANN-Benchmarks: A Benchmarking Tool for Approximate Nearest Neighbor Algorithms](https://arxiv.org/abs/1807.05614)：确立以 Recall–Throughput/Latency 帕累托前沿评测近似最近邻算法的标准范式。
