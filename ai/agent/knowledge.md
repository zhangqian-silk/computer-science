---
pageClass: cs-article
---

# 领域知识库

领域知识库（Knowledge）保存独立于个人和单次会话的共享资料——产品文档、规章制度、内部 Wiki、API 规范与代码仓库。它不随单次对话在线改写，而是从权威源头持续同步；衡量它对不对，只有一个标准：**是否忠实于权威来源的当前版本**。

检索增强生成（RAG）是让模型消费知识库的经典链路 [1]。从系统视角看，知识库是一条**带版本和权限边界的单向派生链**：

$$D(v_s) \xrightarrow{\text{解析 · 切分}} \{c_j\} \xrightarrow{\text{编码 · 建索引}(v_i)} \left(\mathcal{I}_{\text{sparse}},\, \mathcal{I}_{\text{dense}}\right) \xrightarrow{\text{授权查询}(q,\, u)} E(q, u)$$

但动手建索引前，先看清 RAG 的一道根本边界——它本质上是**局部 Top-K 语义相似检索**，既承担不了需要遍历全库的全局聚合，也不能从零散案例里推导出完备规则。以下两类盲区，单纯调大 Top-K 永远解决不了：

- **全量统计偏差**：100 个笼子里有 90 只黑猫、10 只白猫，按相关性召回前 20 条算出的比例并不能代表全库分布——频繁用到的全局统计必须前移到建库阶段预计算并标明口径。
- **相似案例 ≠ 正式条款**：历史工单里医生拿到了优惠、教师没拿到，护士来问能不能享受时，召回再多相似工单也给不出完整适用边界，必须整理出带适用人群、例外与生效期的规则卡，工单只作佐证。

---

## 入库与切分

接入任何一份知识来源之前，先确认它能否稳定提供三样东西：**全局唯一标识、变更版本依据、访问控制权限**。整条系统拆成离线入库与在线检索两条解耦链路：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 332" role="img" aria-labelledby="kb-t-pipe kb-d-pipe">
			<title id="kb-t-pipe">知识库离线构建与在线检索双链路架构</title>
			<desc id="kb-d-pipe">上半部分展示离线构建链：源文档页按标题与表格边界切分为带前缀和 ACL 的片段块，写入中央 BM25 倒排索引与 HNSW 向量索引两个 3D 圆柱库，经校验后原子切换线上版本；下半部分展示在线检索链：携带身份 u 的查询先将权限下推至双索引库，再经融合去冗与精排漏斗收窄为带引用角标的证据包注入上下文。</desc>
			<defs>
				<marker id="kb-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="28">OFFLINE INGESTION · 离线构建（source_v → index_v）</text>
			<text class="t-kicker t-ok" x="24" y="200">ONLINE QUERY · 在线检索（全程携带身份 u 与权限下推）</text>
			<line class="ln-soft dash" x1="24" y1="172" x2="896" y2="172"/>
			<path class="ln" d="M126 86H196" marker-end="url(#kb-ah-m)"/>
			<path class="ln" d="M376 86H448" marker-end="url(#kb-ah-m)"/>
			<path class="ln-ok" d="M622 86H716" marker-end="url(#kb-ah-ok)"/>
			<path class="ln-ok" d="M124 256H246" marker-end="url(#kb-ah-ok)"/>
			<path class="ln-obs" d="M440 256H524" marker-end="url(#kb-ah-obs)"/>
			<path class="ln-ok" d="M652 256H734" marker-end="url(#kb-ah-ok)"/>
			<path class="ln dash" d="M532 134V218" marker-end="url(#kb-ah-m)"/>
			<path class="r-ctx" d="M36 56H62L72 66V110H36Z"/>
			<path class="ln-soft" d="M62 56V66H72"/>
			<path class="r-ctx-hi" d="M50 64H76L86 74V118H50Z"/>
			<path class="ln-soft" d="M76 64V74H86"/>
			<line class="ln-soft" x1="58" y1="84" x2="78" y2="84"/>
			<line class="ln-soft" x1="58" y1="94" x2="78" y2="94"/>
			<text class="t-xs t-sb" x="78" y="138" text-anchor="middle">权威源文档</text>
			<text class="t-xs t-m" x="78" y="154" text-anchor="middle">哈希增量对账</text>
			<rect class="r-ctx" x="202" y="54" width="50" height="40" rx="5"/>
			<rect class="r-ctx-hi" x="260" y="54" width="50" height="40" rx="5"/>
			<rect class="r-ctx" x="318" y="54" width="50" height="40" rx="5"/>
			<text class="t-xs t-mono" x="227" y="78" text-anchor="middle">c₁</text>
			<text class="t-xs t-mono t-ctx t-b" x="285" y="78" text-anchor="middle">c₂</text>
			<text class="t-xs t-mono" x="343" y="78" text-anchor="middle">c₃</text>
			<text class="t-xs t-m" x="285" y="114" text-anchor="middle">+ 语境前缀 &amp; ACL</text>
			<text class="t-xs t-sb" x="285" y="138" text-anchor="middle">结构边界切分</text>
			<text class="t-xs t-m" x="285" y="154" text-anchor="middle">保留表格 / 标题树</text>
			<path class="r-ctx" d="M454 68V104C454 108 468 112 486 112C504 112 518 108 518 104V68Z"/>
			<ellipse class="r-ctx-hi" cx="486" cy="68" rx="32" ry="8"/>
			<text class="t-xs t-mono t-b t-ink" x="486" y="96" text-anchor="middle">BM25</text>
			<path class="r-model" d="M550 68V104C550 108 564 112 582 112C600 112 614 108 614 104V68Z"/>
			<ellipse class="r-model" cx="582" cy="68" rx="32" ry="8"/>
			<text class="t-xs t-mono t-model t-b" x="582" y="96" text-anchor="middle">HNSW</text>
			<text class="t-xs t-sb" x="534" y="132" text-anchor="middle">稀疏 + 稠密双索引</text>
			<rect class="r-ok" x="722" y="58" width="164" height="56" rx="28"/>
			<text class="t-s t-b t-ok" x="804" y="83" text-anchor="middle">校验并原子切流</text>
			<text class="t-xs t-m" x="804" y="101" text-anchor="middle">半成品绝不入线上</text>
			<circle class="r-user" cx="62" cy="256" r="22"/>
			<g transform="translate(54 248)">
				<circle class="ico ico-user" cx="8" cy="5" r="3.2"/>
				<path class="ico ico-user" d="M2.5 14.5C3.2 11.4 5.3 9.8 8 9.8C10.7 9.8 12.8 11.4 13.5 14.5"/>
			</g>
			<text class="t-xs t-sb" x="62" y="296" text-anchor="middle">Query + 身份 u</text>
			<text class="t-xs t-m" x="62" y="312" text-anchor="middle">租户 · ACL · 版本</text>
			<path class="r-ok" d="M252 228L276 237V254C276 268 266 278 252 283C238 278 228 268 228 254V237Z"/>
			<path class="ico ico-ok" d="M244.5 256L249.5 261L260 250"/>
			<rect class="r-ctx" x="292" y="228" width="146" height="56" rx="8"/>
			<text class="t-s t-b t-ink" x="365" y="253" text-anchor="middle">权限下推双路召回</text>
			<text class="t-xs t-m" x="365" y="271" text-anchor="middle">仅在授权子集内搜索</text>
			<path class="r-obs" d="M530 220L648 238V274L530 292Z"/>
			<text class="t-xs t-b t-ink" x="584" y="253" text-anchor="middle">RRF + 精排</text>
			<text class="t-xs t-m" x="584" y="269" text-anchor="middle">去冗 · 预算截断</text>
			<rect class="r-ok" x="740" y="226" width="146" height="60" rx="7"/>
			<text class="t-s t-b t-ok" x="813" y="251" text-anchor="middle">证据包 [1][2]</text>
			<text class="t-xs t-m" x="813" y="270" text-anchor="middle">复核权限后注入窗口</text>
		</svg>
	</div>
	<figcaption>示意：离线链将源文档切分并原子发布到 BM25 与 HNSW 双索引；在线链先把身份权限下推到召回层，再逐级精炼为带引用证据包。</figcaption>
</figure>

### 语义切分

切分（Chunking）首先是**语义边界决策**，其次才是长度控制（通常从 256–1024 Token、10%–20% 重叠起步）。按固定字数硬切容易把表格列头与数据行拆散、把函数签名和函数体劈开；结构化文档应优先沿标题树、表格、条款或语法树边界递归切分，并随片段绑定溯源元数据（路径、页码/行号、版本）与 ACL 权限标记。

面对孤立片段丢失指代的顽疾（例如某段只写「该公司收入增长 3%」，既没写公司名也没写季度），最有效的两种解法是 [2]：

- **Parent / Child 双层切分**：用小块做精准召回，命中后带回所属大段补全语境。
- **Contextual Retrieval（带语境前缀的检索增强）**：建索引前利用文档级前缀缓存，低成本为每个片段生成一句标明文档来源、主体、时间与章节的背景前缀，再把「前缀 + 原文」一起送入稀疏和稠密双索引，实测可把 Top-20 检索失败率显著压低一半以上。

### 权限下推

**权限必须下推到召回层，绝不能先全局查出 Top-K 再过滤。** 后过滤既可能把有权限的候选挤掉，又会让未授权文本进入重排、日志和缓存；高敏场景在最终打包进上下文前还需回源复核权限，堵住异步同步窗口。

---

## 混合检索

纯稠密向量擅长语义改写，但常漏掉错误码、型号和精确接口名；纯字面检索（BM25）刚好精准命中词项，却接不住同义改写。生产知识库普遍采用两路并行召回：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 300" role="img" aria-labelledby="kb-t-hyb kb-d-hyb">
			<title id="kb-t-hyb">权限下推的混合检索与候选逐级精炼漏斗</title>
			<desc id="kb-d-hyb">左侧以散点空间展示前置 ACL 权限滤网筛掉无权文档；中间分上下两路并行召回——上路为向量点云近邻空间 ANN，下路为词项精确命中条 BM25；中右经 RRF 排名融合条合并两路结果并折叠同文档重叠块；最右经精排与预算截断输出 3 条带引用编号的精选证据。</desc>
			<defs>
				<marker id="kb-ah-h-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-h-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-h-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ok" x="24" y="28">1. ACL 授权子集</text>
			<text class="t-kicker" x="224" y="28">2. 双路互补召回</text>
			<text class="t-kicker t-obs" x="512" y="28">3. RRF 排名融合</text>
			<text class="t-kicker" x="738" y="28">4. 精排与截断</text>
			<path class="ln-ok" d="M168 134C198 134 198 100 228 100" marker-end="url(#kb-ah-h-ok)"/>
			<path class="ln-ok" d="M168 158C198 158 198 206 228 206" marker-end="url(#kb-ah-h-ok)"/>
			<path class="ln" d="M440 100C474 100 474 134 506 134" marker-end="url(#kb-ah-h-m)"/>
			<path class="ln" d="M440 206C474 206 474 162 506 162" marker-end="url(#kb-ah-h-m)"/>
			<path class="ln-obs" d="M674 148H732" marker-end="url(#kb-ah-h-obs)"/>
			<rect class="zone-subtle dash" x="24" y="68" width="144" height="156" rx="10"/>
			<circle class="f-mut" cx="46" cy="96" r="4"/>
			<circle class="f-mut" cx="72" cy="112" r="4"/>
			<circle class="f-ok" cx="102" cy="94" r="4.5"/>
			<circle class="f-mut" cx="140" cy="108" r="4"/>
			<circle class="f-ok" cx="56" cy="148" r="4.5"/>
			<circle class="f-ok" cx="96" cy="144" r="4.5"/>
			<circle class="f-mut" cx="136" cy="156" r="4"/>
			<circle class="f-ok" cx="76" cy="186" r="4.5"/>
			<circle class="f-mut" cx="122" cy="196" r="4"/>
			<text class="t-xs t-ok t-sb" x="96" y="246" text-anchor="middle">仅保留有权访问点</text>
			<text class="t-xs t-m" x="96" y="264" text-anchor="middle">无权文档不进召回</text>
			<rect class="r-model" x="232" y="54" width="208" height="92" rx="8"/>
			<circle class="r-model-ring dash" cx="272" cy="100" r="24"/>
			<circle class="f-model" cx="272" cy="100" r="3.5"/>
			<circle class="f-model" cx="262" cy="90" r="2.8"/>
			<circle class="f-model" cx="284" cy="94" r="2.8"/>
			<circle class="f-model" cx="276" cy="112" r="2.8"/>
			<circle class="f-mut" cx="246" cy="78" r="2.5"/>
			<circle class="f-mut" cx="298" cy="122" r="2.5"/>
			<text class="t-s t-b t-ink" x="312" y="88">稠密向量 ANN</text>
			<text class="t-xs t-m" x="312" y="106">近邻语义匹配</text>
			<text class="t-xs t-mono t-m" x="312" y="124">Top-50 候选</text>
			<rect class="r-ctx" x="232" y="160" width="208" height="92" rx="8"/>
			<rect class="tok" x="246" y="178" width="54" height="18" rx="3"/>
			<text class="t-xs t-mono" x="273" y="191" text-anchor="middle">ERR_504</text>
			<rect class="r-ctx-hi" x="246" y="202" width="54" height="18" rx="3"/>
			<text class="t-xs t-mono t-ctx" x="273" y="215" text-anchor="middle">POST</text>
			<text class="t-s t-b t-ink" x="312" y="194">稀疏字面 BM25</text>
			<text class="t-xs t-m" x="312" y="212">精确词项 / 错误码</text>
			<text class="t-xs t-mono t-m" x="312" y="230">Top-50 候选</text>
			<rect class="r-obs" x="510" y="76" width="164" height="144" rx="10"/>
			<text class="t-xs t-obs t-b" x="592" y="100" text-anchor="middle">Σ 1 / (k + rank)</text>
			<rect class="f-obs" x="528" y="114" width="124" height="12" rx="3"/>
			<rect class="f-obs" x="528" y="134" width="98" height="12" rx="3" opacity="0.8"/>
			<rect class="bar-p" x="528" y="154" width="76" height="12" rx="3"/>
			<rect class="bar-p" x="528" y="174" width="52" height="12" rx="3"/>
			<text class="t-xs t-m" x="592" y="206" text-anchor="middle">消弭尺度 · 折叠去冗</text>
			<rect class="r-ok" x="738" y="96" width="154" height="30" rx="5"/>
			<text class="t-xs t-ok t-sb" x="750" y="115">[1] 故障排查 · P12</text>
			<rect class="r-ok" x="738" y="134" width="154" height="30" rx="5"/>
			<text class="t-xs t-ok t-sb" x="750" y="153">[2] 网关超时 · L84</text>
			<rect class="r-ctx" x="738" y="172" width="154" height="30" rx="5"/>
			<text class="t-xs t-sb t-ink" x="750" y="191">[3] 重试规范 · P4</text>
			<text class="t-xs t-m" x="815" y="226" text-anchor="middle">Cross-Encoder 精排</text>
			<text class="t-xs t-m" x="815" y="242" text-anchor="middle">预算截断 Top-K 证据</text>
		</svg>
	</div>
	<figcaption>示意：先将身份权限下推收窄搜索空间，再由向量近邻与字面词项两路互补召回、经 RRF 排名融合与精排压缩进上下文预算。</figcaption>
</figure>

稀疏侧的 **BM25** 用词频饱和（$k_1$）和文档长度归一化（$b$）克服了朴素词频偏爱长文档的毛病，并配合平滑逆文档频率（IDF）放大罕见专有名词的权重：[3]

$$\operatorname{Score}_{\text{BM25}}(Q, D) = \sum_{i} \ln\!\frac{N - \operatorname{DF}(q_i) + 0.5}{\operatorname{DF}(q_i) + 0.5} \cdot \frac{\operatorname{TF}(q_i, D)\,(k_1 + 1)}{\operatorname{TF}(q_i, D) + k_1\!\left(1 - b + b\,\frac{\lvert D \rvert}{\operatorname{avgdl}}\right)}$$

稠密侧的**近似最近邻**（ANN）索引应按语料规模、内存预算与更新方式来选：中小规模、持续增删改且内存充裕的动态语料，优先采用 **HNSW**（Hierarchical Navigable Small World）多层邻近图索引，支持在线增量插入并在高召回下保持对数级检索延迟 [4]；当向量规模升至数千万乃至十亿级、纯内存图索引开销过高时，则转向**倒排乘积量化（IVF-PQ）**或**面向 SSD 的磁盘图索引（如 DiskANN）**，以可控的少量召回或 I/O 折损换取内存占用大幅下降。

两路打分尺度不同，免调参合并通常采用**倒数排名融合（RRF）**（平滑常数 $k$ 常取 60）：[5]

$$\operatorname{RRF}(d) = \sum_{r \in \mathcal{R}} \frac{1}{k + \operatorname{rank}_r(d)}$$

融合去重后，再视延迟预算决定是否接一层 Cross-Encoder 重排器细排前几十条候选。注意重排并非稳赚不赔——如果两路融合已把正确文档排进前几名，跨语言或领域不匹配的小型重排器反而可能增加延迟甚至把正确答案往后推，必须用离线指标验证收益 [2]。

---

## 结构化索引

面对跨章节综合、多跳关系查询或大型代码仓，扁平分块很快触及上限。工程上按语料形态演化出四种结构化组织拓扑：[6][7]

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 342" role="img" aria-labelledby="kb-t-struct kb-d-struct">
			<title id="kb-t-struct">四种高级知识组织范式的拓扑结构对照</title>
			<desc id="kb-d-struct">2×2 拓扑矩阵展示超越扁平分块的四种知识组织方式：左上 RAPTOR 将底部分片逐层聚类递归摘要为金字塔树，兼顾细节与全局概览；右上 GraphRAG 抽取实体关系边并按社区聚类，支持多跳推理与跨文档汇总；左下文件系统分层范式以 L0 摘要、L1 目录概览与 L2 正文树实现人机共读；右下代码库检索以语法树解析与符号调用链图扩展影响面，辅以混合检索定位入口。</desc>
			<defs>
				<marker id="kb-ah-st-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-st-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-st-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="434" height="148" rx="10"/>
			<text class="t-kicker t-model" x="34" y="38">01</text>
			<text class="t-s t-b" x="56" y="39">层次摘要树（RAPTOR）</text>
			<text class="t-xs t-m" x="434" y="38" text-anchor="end">长手册 · 跨章节归纳</text>
			<line class="ln-soft" x1="86" y1="116" x2="122" y2="92"/>
			<line class="ln-soft" x1="158" y1="116" x2="122" y2="92"/>
			<line class="ln-soft" x1="230" y1="116" x2="266" y2="92"/>
			<line class="ln-soft" x1="302" y1="116" x2="266" y2="92"/>
			<line class="ln-model" x1="122" y1="80" x2="194" y2="62"/>
			<line class="ln-model" x1="266" y1="80" x2="194" y2="62"/>
			<rect class="r-model" x="150" y="50" width="88" height="22" rx="11"/>
			<text class="t-xs t-model t-b" x="194" y="65" text-anchor="middle">L2 全局摘要</text>
			<rect class="r-ctx" x="86" y="80" width="72" height="22" rx="5"/>
			<text class="t-xs t-sb t-ink" x="122" y="95" text-anchor="middle">章节簇 A</text>
			<rect class="r-ctx" x="230" y="80" width="72" height="22" rx="5"/>
			<text class="t-xs t-sb t-ink" x="266" y="95" text-anchor="middle">章节簇 B</text>
			<rect class="tok" x="62" y="116" width="48" height="20" rx="4"/>
			<rect class="tok" x="134" y="116" width="48" height="20" rx="4"/>
			<rect class="tok" x="206" y="116" width="48" height="20" rx="4"/>
			<rect class="tok" x="278" y="116" width="48" height="20" rx="4"/>
			<text class="t-xs t-m" x="86" y="130" text-anchor="middle">叶 c₁</text>
			<text class="t-xs t-m" x="158" y="130" text-anchor="middle">叶 c₂</text>
			<text class="t-xs t-m" x="230" y="130" text-anchor="middle">叶 c₃</text>
			<text class="t-xs t-m" x="302" y="130" text-anchor="middle">叶 c₄</text>
			<text class="t-xs t-m" x="342" y="84">细节查叶</text>
			<text class="t-xs t-model" x="342" y="102">概览查顶</text>
			<text class="t-xs t-m" x="34" y="152">逐层聚类并递归摘要成树；代价是建库摘要成本偏高</text>
			<rect class="zone" x="470" y="16" width="434" height="148" rx="10"/>
			<text class="t-kicker t-ctx" x="488" y="38">02</text>
			<text class="t-s t-b" x="510" y="39">实体关系图（GraphRAG）</text>
			<text class="t-xs t-m" x="888" y="38" text-anchor="end">多跳推理 · 全局主题</text>
			<ellipse class="r-ctx dash" cx="566" cy="92" rx="64" ry="38"/>
			<ellipse class="r-obs dash" cx="732" cy="92" rx="64" ry="38"/>
			<line class="ln-model" x1="596" y1="88" x2="698" y2="88"/>
			<line class="ln-soft" x1="538" y1="84" x2="596" y2="88"/>
			<line class="ln-soft" x1="538" y1="84" x2="564" y2="112"/>
			<line class="ln-soft" x1="596" y1="88" x2="564" y2="112"/>
			<line class="ln-soft" x1="698" y1="88" x2="758" y2="78"/>
			<line class="ln-soft" x1="698" y1="88" x2="744" y2="112"/>
			<circle class="card" cx="538" cy="84" r="9"/>
			<circle class="r-model" cx="596" cy="88" r="10"/>
			<circle class="card" cx="564" cy="112" r="9"/>
			<circle class="r-model" cx="698" cy="88" r="10"/>
			<circle class="card" cx="758" cy="78" r="9"/>
			<circle class="card" cx="744" cy="112" r="9"/>
			<text class="t-xs t-model t-sb" x="647" y="80" text-anchor="middle">跨社区关系</text>
			<text class="t-xs t-m" x="814" y="86">社区摘要</text>
			<text class="t-xs t-m" x="814" y="104">沿边多跳</text>
			<text class="t-xs t-m" x="488" y="152">适合复杂依赖与法务金融网络；实体消歧与维护成本高</text>
			<rect class="zone" x="16" y="178" width="434" height="148" rx="10"/>
			<text class="t-kicker t-obs" x="34" y="200">03</text>
			<text class="t-s t-b" x="56" y="201">文件系统分层范式</text>
			<text class="t-xs t-m" x="434" y="200" text-anchor="end">人机共读 · Git 版本化</text>
			<rect class="r-obs" x="34" y="220" width="112" height="28" rx="5"/>
			<text class="t-xs t-obs t-sb" x="90" y="238" text-anchor="middle">L0 · index.md</text>
			<path class="ln-obs" d="M146 234H178" marker-end="url(#kb-ah-st-obs)"/>
			<rect class="r-ctx" x="184" y="220" width="112" height="28" rx="5"/>
			<text class="t-xs t-sb t-ink" x="240" y="238" text-anchor="middle">L1 · 章节概览</text>
			<path class="ln" d="M296 234H324" marker-end="url(#kb-ah-st-m)"/>
			<rect class="r-ctx-hi" x="330" y="216" width="102" height="36" rx="5"/>
			<text class="t-xs t-b t-ink" x="381" y="232" text-anchor="middle">L2 · 正文原文</text>
			<text class="t-xs t-m" x="381" y="246" text-anchor="middle">+ 交叉链接</text>
			<text class="t-xs t-m" x="34" y="280">先扫目录概览再按需钻取原文；适合团队规范与文档空间</text>
			<text class="t-xs t-m" x="34" y="310">语料小、目录清晰且要求零同步延迟时，直接读源文件更准</text>
			<rect class="zone" x="470" y="178" width="434" height="148" rx="10"/>
			<text class="t-kicker t-exec" x="488" y="200">04</text>
			<text class="t-s t-b" x="510" y="201">代码库检索（CodeGraph）</text>
			<text class="t-xs t-m" x="888" y="200" text-anchor="end">定义 · 引用 · 影响面</text>
			<rect class="r-ctx" x="488" y="222" width="102" height="32" rx="5"/>
			<text class="t-xs t-mono t-sb t-ink" x="539" y="242" text-anchor="middle">Tree-sitter</text>
			<path class="ln" d="M594 238H624" marker-end="url(#kb-ah-st-m)"/>
			<rect class="r-exec" x="630" y="216" width="112" height="44" rx="6"/>
			<text class="t-xs t-mono t-exec t-b" x="686" y="235" text-anchor="middle">fn pay()</text>
			<text class="t-xs t-m" x="686" y="251" text-anchor="middle">符号调用链</text>
			<path class="ln-exec" d="M746 230L782 220" marker-end="url(#kb-ah-st-exec)"/>
			<path class="ln-exec" d="M746 246L782 256" marker-end="url(#kb-ah-st-exec)"/>
			<rect class="r-ctx" x="786" y="208" width="100" height="22" rx="4"/>
			<text class="t-xs t-mono t-ink" x="836" y="223" text-anchor="middle">caller A</text>
			<rect class="r-ctx" x="786" y="244" width="100" height="22" rx="4"/>
			<text class="t-xs t-mono t-ink" x="836" y="259" text-anchor="middle">callee B</text>
			<text class="t-xs t-m" x="488" y="288">以 AST 与静态调用图扩展为主、混合检索定种子、按需直读源码</text>
			<text class="t-xs t-m" x="488" y="310">切忌把源码当普通散文按固定字数硬切块</text>
		</svg>
	</div>
	<figcaption>示意：文档库与代码库检索机理不同——按语料形态选树、图、分层目录或静态调用图，而非一刀切扁平切块。</figcaption>
</figure>

当单次检索拿不全证据（如多条件或先查产品系列再查换货条款），把检索封装成工具升级为 **Agentic RAG**，让 Agent 按线索在预算上限内自主改写查询并多轮补查。切记检索回来的外部文档均属**不可信数据**，必须带来源标签入窗防间接提示注入。

---

## 版本治理

运维层面必须拆开两个版本号：**内容版本（`source_version`）** 标识单篇文档的哪一版，变更时走增量重算与原子切换；**索引版本（`index_version`）** 标识切分策略或向量模型的整体发布，换向量模型必须新建索引版本走全量重建与灰度切流，绝不能新旧向量混查。删文档或收回权限时，必须沿原文、片段、倒排/向量索引、图边和检索答案缓存全链级联失效，且缓存键必须带上租户、权限指纹与版本号。

对于人机共同维护的知识库，最稳妥的演进模式是**把知识库当成代码库、每次知识变更当成一个 PR（Pull Request）**：底层分为「原始证据层 → 可修订知识层（Markdown / 规则卡）→ 派生索引服务层」。增量更新由起草 Agent 给出变更与证据出处、独立审核 Agent 对照原文复核一致性和例外条件、通过自动检查后合并重建受影响索引；同时配合**周期性全库整理**回查原始材料，避免「摘要叠摘要」引发事实逐轮退化。

---

## 效果评估

排查 RAG 效果问题，必须沿链路分层度量归因，切忌只看最终回答：[8]

| 评估层级 | 核心指标 | 回答的问题 |
| --- | --- | --- |
| 召回层 | Recall@K、Hit@K（分别监控稀疏与稠密两路） | 正确证据有没有进候选池？上游漏召，换再强生成模型也没用 |
| 排序层 | MRR、nDCG@K（衡量关键证据的靠前程度） | 关键证据有没有排进前列？ |
| 注入层 | 上下文相关性（Context Relevance） | 截断进窗的片段里，有效信息占比多高？ |
| 生成与边界层 | 忠实度（Faithfulness）、引用准确率、拒答双向指标 | 结论是否真有引用支撑？缺证据时能否老实拒答且有证据时不误拒？ |

若离线评估显示检索折损与同步维护成本高于收益，应果断回归最朴素的选型边界：语料小、目录清晰且要求零同步延迟时，直接让 Agent 用搜索与读文件工具读源往往更准；问「制度怎么规定」走知识库，问「系统现在什么状态」走实时业务工具。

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
