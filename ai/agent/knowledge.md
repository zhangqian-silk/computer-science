---
pageClass: cs-article
---

# 领域知识库

领域知识库（Knowledge）保存独立于个人和单次会话的共享资料——产品文档、规章制度、内部 Wiki、API 规范与代码仓库。它不随单次对话在线改写，而是从权威源头持续同步；衡量它对不对，只有一个标准：**是否忠实于权威来源的当前版本**。

检索增强生成（RAG）是让模型消费知识库的经典链路 [1]。从系统视角看，知识库是一条**带版本和权限边界的单向派生链**：

$$D(v_s) \xrightarrow{\text{解析 · 切分}} \{c_j\} \xrightarrow{\text{编码 · 建索引}(v_i)} \left(\mathcal{I}_{\text{sparse}},\, \mathcal{I}_{\text{dense}}\right) \xrightarrow{\text{授权查询}(q,\, u)} E(q, u)$$

但动手建索引前，先看清两个靠「单纯调大 Top-K」永远解决不了的盲区：

- **全量统计偏差**：100 个笼子里有 90 只黑猫、10 只白猫，按相关性召回前 20 条算出的比例并不能代表全库分布——频繁用到的全局统计必须前移到建库阶段预计算并标明口径。
- **相似案例 ≠ 正式条款**：历史工单里医生拿到了优惠、教师没拿到，护士来问能不能享受时，召回再多相似工单也给不出完整适用边界，必须整理出带适用人群、例外与生效期的规则卡，工单只作佐证。

---

## 知识接入与文档切分

接入任何一份知识来源之前，先确认它能否稳定提供三样东西：**全局唯一标识、变更版本依据、访问控制权限**。整条系统拆成离线入库与在线检索两条解耦链路：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 264" role="img" aria-labelledby="kb-t-pipe kb-d-pipe">
			<title id="kb-t-pipe">知识库离线构建与在线检索双链路</title>
			<desc id="kb-d-pipe">上半部分展示离线构建链：权威来源经采集同步、解析保结构、按边界切分、编码建索引并校验后原子发布新版本。下半部分展示在线检索链：用户查询经权限下推的混合召回、融合去冗、重排与预算截断，最终打包带引用的证据集注入模型上下文。</desc>
			<defs>
				<marker id="kb-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="14" width="788" height="108" rx="10"/>
			<text class="t-kicker" x="32" y="36">OFFLINE INGESTION · 离线构建（源版本 vₛ → 索引版本 vᵢ）</text>
			<rect class="zone" x="16" y="138" width="788" height="112" rx="10"/>
			<text class="t-kicker t-br" x="32" y="160">ONLINE QUERY · 在线检索（全程携带身份 u 与版本过滤）</text>
			<path class="ln" d="M168 78L192 78" marker-end="url(#kb-ah-m)"/>
			<path class="ln" d="M320 78L344 78" marker-end="url(#kb-ah-m)"/>
			<path class="ln" d="M472 78L496 78" marker-end="url(#kb-ah-m)"/>
			<path class="ln-br" d="M624 78L648 78" marker-end="url(#kb-ah-br)"/>
			<path class="ln-br" d="M168 202L192 202" marker-end="url(#kb-ah-br)"/>
			<path class="ln-br" d="M348 202L372 202" marker-end="url(#kb-ah-br)"/>
			<path class="ln" d="M500 202L524 202" marker-end="url(#kb-ah-m)"/>
			<path class="ln-br" d="M652 202L676 202" marker-end="url(#kb-ah-br)"/>
			<rect class="card" x="32" y="52" width="136" height="52" rx="6"/>
			<text class="t-xs t-b" x="100" y="74" text-anchor="middle">① 采集与哈希对账</text>
			<text class="t-xs t-m" x="100" y="92" text-anchor="middle">全量兜底 + 增量</text>
			<rect class="card" x="196" y="52" width="124" height="52" rx="6"/>
			<text class="t-xs t-b" x="258" y="74" text-anchor="middle">② 解析与清洗</text>
			<text class="t-xs t-m" x="258" y="92" text-anchor="middle">保留表格与标题树</text>
			<rect class="card" x="348" y="52" width="124" height="52" rx="6"/>
			<text class="t-xs t-b" x="410" y="74" text-anchor="middle">③ 结构切分</text>
			<text class="t-xs t-m" x="410" y="92" text-anchor="middle">绑定路径与行页码</text>
			<rect class="card" x="500" y="52" width="124" height="52" rx="6"/>
			<text class="t-xs t-b" x="562" y="74" text-anchor="middle">④ 稀疏/稠密索引</text>
			<text class="t-xs t-m" x="562" y="92" text-anchor="middle">BM25 + 向量编码</text>
			<rect class="card-accent" x="652" y="52" width="136" height="52" rx="6"/>
			<text class="t-xs t-b t-br" x="720" y="74" text-anchor="middle">⑤ 校验原子发布</text>
			<text class="t-xs t-m" x="720" y="92" text-anchor="middle">半成品绝不入线上</text>
			<rect class="card" x="32" y="176" width="136" height="52" rx="6"/>
			<text class="t-xs t-b" x="100" y="198" text-anchor="middle">① 查询与权限上下文</text>
			<text class="t-xs t-m" x="100" y="216" text-anchor="middle">租户 · ACL · 过滤</text>
			<rect class="card-accent" x="196" y="176" width="152" height="52" rx="6"/>
			<text class="t-xs t-b t-br" x="272" y="198" text-anchor="middle">② 权限下推混合召回</text>
			<text class="t-xs t-m" x="272" y="216" text-anchor="middle">稀疏 + 稠密并行搜索</text>
			<rect class="card" x="376" y="176" width="124" height="52" rx="6"/>
			<text class="t-xs t-b" x="438" y="198" text-anchor="middle">③ 融合与去冗</text>
			<text class="t-xs t-m" x="438" y="216" text-anchor="middle">RRF + 文档折叠</text>
			<rect class="card" x="528" y="176" width="124" height="52" rx="6"/>
			<text class="t-xs t-b" x="590" y="198" text-anchor="middle">④ 精排与截断</text>
			<text class="t-xs t-m" x="590" y="216" text-anchor="middle">重排 + 预算打包</text>
			<rect class="card-soft" x="680" y="176" width="108" height="52" rx="6"/>
			<text class="t-xs t-b" x="734" y="198" text-anchor="middle">⑤ 引用注入</text>
			<text class="t-xs t-m" x="734" y="216" text-anchor="middle">复核权限后进窗</text>
		</svg>
	</div>
	<figcaption>示意：离线链保证索引版本完整发布，在线链保证每一步都在授权空间内精炼证据。</figcaption>
</figure>

### 切分策略与权限下推

切分（Chunking）首先是**语义边界决策**，其次才是长度控制（通常从 256–1024 Token、10%–20% 重叠起步）。按固定字数硬切容易把表格列头与数据行拆散、把函数签名和函数体劈开；结构化文档应优先沿标题树、表格、条款或语法树边界递归切分，并随片段绑定溯源元数据（路径、页码/行号、版本）与 ACL 权限标记。

面对孤立片段丢失指代的顽疾（例如某段只写「该公司收入增长 3%」，既没写公司名也没写季度），最有效的两种解法是：**Parent / Child 双层切分**（用小块精准召回，命中后带回所属大段补全语境），以及 **Contextual Retrieval**（带语境前缀的检索增强）——建索引前利用文档级前缀缓存，低成本为每个片段生成一句标明文档来源、主体、时间与章节的背景前缀，再把「前缀 + 原文」一起送入稀疏和稠密双索引，实测可把 Top-20 检索失败率显著压低一半以上 [2]。

**权限必须下推到召回层，绝不能先全局查出 Top-K 再过滤。** 后过滤既可能把有权限的候选挤掉，又会让未授权文本进入重排、日志和缓存；高敏场景在最终打包进上下文前还需回源复核权限，堵住异步同步窗口。

---

## 混合检索与融合精排

纯稠密向量擅长语义改写，但常漏掉错误码、型号和精确接口名；纯字面检索（BM25）刚好精准命中词项，却接不住同义改写。生产知识库普遍采用两路并行召回：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 248" role="img" aria-labelledby="kb-t-hyb kb-d-hyb">
			<title id="kb-t-hyb">权限下推的混合检索与多阶段精炼</title>
			<desc id="kb-d-hyb">用户查询与权限过滤共同下推到稠密向量和稀疏 BM25 两条并行召回通道；两路候选经倒数排名融合与文档级去冗，再送入交叉编码器精排与预算内截断，最终形成带引用的证据集。</desc>
			<defs>
				<marker id="kb-ah-h-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-h-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="788" height="216" rx="10"/>
			<text class="t-kicker" x="32" y="38">HYBRID RETRIEVAL &amp; REFINEMENT · 权限下推 + 双路互补 + 逐层精炼</text>
			<path class="ln-br" d="M168 122C190 122 190 88 214 88" marker-end="url(#kb-ah-h-br)"/>
			<path class="ln-br" d="M168 134C190 134 190 168 214 168" marker-end="url(#kb-ah-h-br)"/>
			<path class="ln" d="M398 88C418 88 418 122 440 122" marker-end="url(#kb-ah-h-m)"/>
			<path class="ln" d="M398 168C418 168 418 134 440 134" marker-end="url(#kb-ah-h-m)"/>
			<path class="ln-br" d="M584 128L614 128" marker-end="url(#kb-ah-h-br)"/>
			<rect class="card" x="32" y="88" width="136" height="80" rx="8"/>
			<text class="t-s t-b" x="100" y="114" text-anchor="middle">Query + 身份 u</text>
			<text class="t-xs t-m" x="100" y="134" text-anchor="middle">租户 · ACL · 版本</text>
			<text class="t-xs t-m" x="100" y="152" text-anchor="middle">下推约束搜索空间</text>
			<rect class="card" x="218" y="60" width="180" height="56" rx="6"/>
			<text class="t-s t-b" x="308" y="83" text-anchor="middle">稠密向量召回（ANN）</text>
			<text class="t-xs t-m" x="308" y="101" text-anchor="middle">擅长语义改写与意图匹配</text>
			<rect class="card" x="218" y="140" width="180" height="56" rx="6"/>
			<text class="t-s t-b" x="308" y="163" text-anchor="middle">稀疏字面召回（BM25）</text>
			<text class="t-xs t-m" x="308" y="181" text-anchor="middle">兜底错误码、API 与专名</text>
			<rect class="card-accent" x="444" y="88" width="140" height="80" rx="8"/>
			<text class="t-s t-b t-br" x="514" y="114" text-anchor="middle">RRF 融合 + 去冗</text>
			<text class="t-xs t-m" x="514" y="134" text-anchor="middle">消弭两路打分尺度</text>
			<text class="t-xs t-m" x="514" y="152" text-anchor="middle">同文档重叠块折叠</text>
			<rect class="card" x="618" y="88" width="168" height="80" rx="8"/>
			<text class="t-s t-b" x="702" y="114" text-anchor="middle">精排 + 预算截断</text>
			<text class="t-xs t-m" x="702" y="134" text-anchor="middle">Cross-Encoder 联合打分</text>
			<text class="t-xs t-m" x="702" y="152" text-anchor="middle">打包带引用证据集</text>
			<text class="t-xs t-m" x="410" y="218" text-anchor="middle">近似最近邻（ANN）检索误差与编码器语义误差需分开测量；重排无法救回召回层已漏掉的证据</text>
		</svg>
	</div>
	<figcaption>示意：稀疏与稠密两路在授权空间内并行召回，再经融合、去冗与精排压缩进上下文预算。</figcaption>
</figure>

### BM25、ANN 与 RRF 融合

稀疏侧的 **BM25** 用词频饱和（$k_1$）和文档长度归一化（$b$）克服了朴素词频偏爱长文档的毛病，并配合平滑逆文档频率（IDF）放大罕见专有名词的权重：[3]

$$\operatorname{Score}_{\text{BM25}}(Q, D) = \sum_{i} \ln\!\frac{N - \operatorname{DF}(q_i) + 0.5}{\operatorname{DF}(q_i) + 0.5} \cdot \frac{\operatorname{TF}(q_i, D)\,(k_1 + 1)}{\operatorname{TF}(q_i, D) + k_1\!\left(1 - b + b\,\frac{\lvert D \rvert}{\operatorname{avgdl}}\right)}$$

稠密侧的**近似最近邻**（ANN）索引应按知识更新方式来选：定期批量发布、多进程通过内存映射共享的只读语料适合随机投影树类静态索引（如 ANNOY）；持续增删改的动态语料则优先用 **HNSW**（Hierarchical Navigable Small World）多层邻近图索引，支持在线增量插入并在高召回下保持对数级检索延迟 [4]。

两路打分尺度不同，免调参合并通常采用**倒数排名融合（RRF）**（平滑常数 $k$ 常取 60）：[5]

$$\operatorname{RRF}(d) = \sum_{r \in \mathcal{R}} \frac{1}{k + \operatorname{rank}_r(d)}$$

融合去重后，再视延迟预算决定是否接一层 Cross-Encoder 重排器细排前几十条候选。注意重排并非稳赚不赔——如果两路融合已把正确文档排进前几名，跨语言或领域不匹配的小型重排器反而可能增加延迟甚至把正确答案往后推，必须用离线指标验证收益 [2]。

---

## 结构化索引与代码检索

面对跨章节综合、多跳关系查询或大型代码仓，扁平分块很快触及上限。工程上有三条互补的组织路线：[6][7]

| 组织范式 | 核心结构 | 解决的痛点 | 适用场景与代价 |
| --- | --- | --- | --- |
| 层次摘要树（RAPTOR） | 对片段逐层聚类并递归摘要成树 [6] | 细节题命中叶节点，全篇概览题命中高层摘要 | 长手册、年报与跨章节归纳；建库摘要成本高 |
| 实体关系图（GraphRAG） | 抽取实体—关系三元组与社区摘要 [7] | 沿关系链做多跳推理、跨文档全局主题汇总 | 法律、金融与复杂依赖网络；实体消歧与维护复杂 |
| 文件系统分层范式 | 目录树 + L0 简短摘要 / L1 目录概览 / L2 正文 + 交叉链接 | 像百科一样先看目录概览再按需钻取原文，人机共读可版本控制 | 团队规范、文档库与小中型知识空间；需持续维护索引链接 |

### 代码库检索与多轮召回

另外必须区分**文档库（Doc RAG）与代码库（Code RAG）的本质差异**：文档靠语义与词项找段落，代码靠**语法树解析**（Tree-sitter）与**静态符号调用链图**（CodeGraph）找定义、引用和跨文件影响面。检索代码库时，通常以「符号调用图扩展为主、BM25 与向量检索定位入口种子、按需直接读源码核实」三者配合，远比把源码当纯文本切块靠谱。

当简单一次检索拿不全证据（例如涉及多个条件或需要先查产品系列再查对应时期的换货条款），可把检索封装成工具升级为 **Agentic RAG**（由 Agent 自主规划多轮检索）——让 Agent 根据上一轮线索主动改写查询、做多轮补查，并在预算上限内收口。同时切记，检索回来的外部文档属于**不可信数据**，必须带来源标签入窗，防止间接提示注入或知识库投毒借工具触发越权动作。

---

## 版本治理与效果评估

运维层面必须拆开两个版本号：**内容版本（`source_version`）** 标识单篇文档的哪一版，变更时走增量重算与原子切换；**索引版本（`index_version`）** 标识切分策略或向量模型的整体发布，换向量模型必须新建索引版本走全量重建与灰度切流，绝不能新旧向量混查。删文档或收回权限时，必须沿原文、片段、倒排/向量索引、图边和检索答案缓存全链级联失效，且缓存键必须带上租户、权限指纹与版本号。

### PR 式更新与分层评估

对于人机共同维护的知识库，最稳妥的演进模式是**把知识库当成代码库、每次知识变更当成一个 PR（Pull Request）**：底层分为「原始证据层 → 可修订知识层（Markdown / 规则卡）→ 派生索引服务层」。增量更新由提议者 Agent 给出变更与证据出处、独立审核者 Agent 对照原文复核一致性和例外条件、通过自动检查后合并重建受影响索引；同时配合**周期性全库整理**回查原始材料，避免「摘要叠摘要」引发事实逐轮退化。

排查 RAG 效果问题，必须沿链路分层度量归因，切忌只看最终回答：[8]

| 评估层级 | 核心指标 | 回答的问题 |
| --- | --- | --- |
| 召回层 | Recall@K、Hit@K（分别监控稀疏与稠密两路） | 正确证据有没有进候选池？上游漏召，换再强生成模型也没用 |
| 排序层 | MRR、nDCG@K（衡量关键证据的靠前程度） | 关键证据有没有排进前列？ |
| 注入层 | 上下文相关性（Context Relevance） | 截断进窗的片段里，有效信息占比多高？ |
| 生成与边界层 | 忠实度（Faithfulness）、引用准确率、拒答双向指标 | 结论是否真有引用支撑？缺证据时能否老实拒答且有证据时不误拒？ |

最后回到最朴素的选型边界：语料小、目录清晰且要求零同步延迟时，直接让 Agent 用搜索与读文件工具读源往往更准；问「制度怎么规定」走知识库，问「系统现在什么状态」走实时业务工具。

---

## 参考文献

- [1] [Lewis 等：Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)：检索增强生成（RAG）的原始框架与端到端范式。
- [2] [Anthropic：Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)：结合语境摘要切分、BM25 与稠密向量的混合检索及重排实践。
- [3] [Robertson & Zaragoza：The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)：BM25 词频饱和、文档长度归一化与平滑 IDF 的原始理论综述。
- [4] [Malkov & Yashunin：Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs](https://arxiv.org/abs/1603.09320)：HNSW 多层邻近图索引的在线插入与对数级近似最近邻检索算法。
- [5] [Cormack 等：Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)：倒数排名融合（RRF）公式及其对多通道排序合并的鲁棒性。
- [6] [Sarthi 等：RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059)：通过聚类与递归摘要构建树状层次检索索引的方法。
- [7] [Microsoft：GraphRAG Documentation](https://microsoft.github.io/graphrag/)：基于实体关系抽取与社区摘要的局部检索与全局综合框架。
- [8] [Es 等：RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217)：面向忠实度、答案相关性与上下文相关性的 RAG 分层评估框架。
