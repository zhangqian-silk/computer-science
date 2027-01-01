---
pageClass: cs-article
---

# 领域知识库

领域知识库（Knowledge）保存独立于单次会话、随客观事实与权威来源演化的共享资料，涵盖产品文档、规章制度、接口规范、代码仓库，以及从日常消息、邮件与会议记录中沉淀的项目档案。衡量知识库可靠与否，核心标准只有一个：**内容是否忠实于权威来源的当前版本**。

让模型使用知识库最经典的做法是检索增强生成（RAG）[1]：离线将源文档解析、切分并建索引，在线按用户权限召回相关片段送入上下文。引入检索索引前，先明确适用边界：查询实时业务状态（如当前订单状态、账户余额或在线队列堆积）应直接调业务工具，而不走知识库；同时 RAG 本质上是**局部 Top-K 相似检索**，单靠调大 Top-K 解决不了全库聚合与完备规则推导：

- **全量统计偏差**：某故障库有 100 条历史记录，其中 90 条源于上游超时、10 条源于配置错误；按相关性召回前 20 条算出的占比无法代表全库分布，高频聚合指标须在入库阶段预计算并标明统计口径。
- **相似案例不能替代正式条款**：历史工单里团队曾为 A 渠道特批过重试豁免、拒绝过 B 渠道，仅靠召回相似工单推不出 C 渠道是否适用；必须把适用范围、例外条件与生效期沉淀为结构化规则文档，历史工单只作佐证。

---

## 供给范式

不同规模和更新频率的语料，对应的知识供给成本相差悬殊。与其一上来搭建向量数据库，不如先沿语料规模与变动节奏落位：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 318" role="img" aria-labelledby="kb-t-paradigm kb-d-paradigm">
			<title id="kb-t-paradigm">按语料规模演进的知识供给范式剖面</title>
			<desc id="kb-d-paradigm">顶部横贯一条从十万 Token 延伸至海量跨库文档的规模标尺，下方对应三种具象物理形态：左侧以整册折角文档直接塞入静态前缀缓存条，标注零检索折损；中间以目录树与磁盘分段滤网配放大镜图标，展示文件主存加可重建字符过滤索引与按需直读；右侧以 BM25 与 HNSW 双圆柱库配权限盾牌，展示大规模离线混合检索架构。</desc>
			<defs>
				<marker id="kb-ah-pa-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="22">SCALE SPECTRUM · 按语料规模与变动频率选择供给方式</text>
			<line class="ln" x1="36" y1="58" x2="884" y2="58" marker-end="url(#kb-ah-pa-m)"/>
			<circle class="f-ok" cx="156" cy="58" r="5"/>
			<circle class="f-in" cx="460" cy="58" r="5"/>
			<circle class="f-model" cx="764" cy="58" r="5"/>
			<text class="t-xs t-mono t-ok t-b" x="156" y="46" text-anchor="middle">&lt; 100k Token</text>
			<text class="t-xs t-mono t-ctx t-b" x="460" y="46" text-anchor="middle">百 KB – 数百 MB</text>
			<text class="t-xs t-mono t-model t-b" x="764" y="46" text-anchor="middle">百万片段 · 多租户</text>
			<line class="ln-soft dash" x1="308" y1="74" x2="308" y2="294"/>
			<line class="ln-soft dash" x1="612" y1="74" x2="612" y2="294"/>
			<text class="t-s t-b t-ok" x="156" y="88" text-anchor="middle">全量直塞 + 前缀缓存</text>
			<path class="r-ok" d="M84 110H116L126 120V164H84Z"/>
			<path class="ln-soft" d="M116 110V120H126"/>
			<line class="ln-soft" x1="92" y1="132" x2="118" y2="132"/>
			<line class="ln-soft" x1="92" y1="144" x2="118" y2="144"/>
			<path class="ln-ok" d="M134 137H164" marker-end="url(#kb-ah-pa-m)"/>
			<rect class="tok-ok" x="172" y="118" width="60" height="38" rx="5"/>
			<text class="t-xs t-ok t-b" x="202" y="135" text-anchor="middle">KV</text>
			<text class="t-xs t-ok" x="202" y="149" text-anchor="middle">静态前缀</text>
			<text class="t-xs t-sb t-ink" x="156" y="196" text-anchor="middle">整册进窗 · 零切分折损</text>
			<text class="t-xs t-m" x="156" y="218" text-anchor="middle">适用：核心规范、单册手册</text>
			<text class="t-xs t-m" x="156" y="238" text-anchor="middle">代价：超窗或高频修改击穿缓存</text>
			<rect class="tok-ok" x="78" y="260" width="156" height="24" rx="12"/>
			<text class="t-xs t-ok t-sb" x="156" y="276" text-anchor="middle">零同步延迟 · 架构最简</text>
			<text class="t-s t-b t-ctx" x="460" y="88" text-anchor="middle">文件主存 + 轻量滤网直读</text>
			<g transform="translate(364 114)">
				<path class="ico ico-ctx" d="M2 5A1.5 1.5 0 0 1 3.5 3.5H10L12 6H22.5A1.5 1.5 0 0 1 24 7.5V17.5A1.5 1.5 0 0 1 22.5 19H3.5A1.5 1.5 0 0 1 2 17.5Z"/>
			</g>
			<rect class="r-ctx" x="358" y="142" width="42" height="18" rx="3"/>
			<text class="t-xs t-mono t-ctx" x="379" y="155" text-anchor="middle">.md</text>
			<path class="ln" d="M404 138H426" marker-end="url(#kb-ah-pa-m)"/>
			<path class="r-ctx-hi" d="M432 110L496 123V153L432 166Z"/>
			<text class="t-xs t-ctx t-b" x="461" y="135" text-anchor="middle">N-gram</text>
			<text class="t-xs t-m" x="461" y="150" text-anchor="middle">跳文件</text>
			<path class="ln" d="M500 138H522" marker-end="url(#kb-ah-pa-m)"/>
			<circle class="r-obs" cx="542" cy="134" r="14"/>
			<line class="ln-obs" x1="552" y1="144" x2="562" y2="154"/>
			<text class="t-xs t-sb t-ink" x="460" y="196" text-anchor="middle">目录为真相 · Agent 按需钻取</text>
			<text class="t-xs t-m" x="460" y="218" text-anchor="middle">适用：代码仓、团队文档、个人档案</text>
			<text class="t-xs t-m" x="460" y="238" text-anchor="middle">特点：校验 mtime · 索引损坏不漏查</text>
			<rect class="r-ctx-hi" x="382" y="260" width="156" height="24" rx="12"/>
			<text class="t-xs t-ctx t-sb" x="460" y="276" text-anchor="middle">人机共读 · 高性价比</text>
			<text class="t-s t-b t-model" x="764" y="88" text-anchor="middle">离线切分 + 混合检索 RAG</text>
			<path class="r-ok" d="M674 118L690 124V136C690 146 683 153 674 157C665 153 658 146 658 136V124Z"/>
			<path class="ico ico-ok" d="M669 137L672.5 140.5L679.5 133.5"/>
			<path class="ln" d="M696 138H716" marker-end="url(#kb-ah-pa-m)"/>
			<path class="r-ctx" d="M722 122V152C722 156 734 159 748 159C762 159 774 156 774 152V122Z"/>
			<ellipse class="r-ctx-hi" cx="748" cy="122" rx="26" ry="6.5"/>
			<text class="t-xs t-mono t-ink" x="748" y="145" text-anchor="middle">BM25</text>
			<path class="r-model" d="M786 122V152C786 156 798 159 812 159C826 159 838 156 838 152V122Z"/>
			<ellipse class="r-model" cx="812" cy="122" rx="26" ry="6.5"/>
			<text class="t-xs t-mono t-model" x="812" y="145" text-anchor="middle">ANN</text>
			<text class="t-xs t-sb t-ink" x="764" y="196" text-anchor="middle">权限下推 · 双路召回精排</text>
			<text class="t-xs t-m" x="764" y="218" text-anchor="middle">适用：企业全量库、强跨词语义搜索</text>
			<text class="t-xs t-m" x="764" y="238" text-anchor="middle">代价：需运维切分、向量换代与同步</text>
			<rect class="tok-model" x="686" y="260" width="156" height="24" rx="12"/>
			<text class="t-xs t-model t-sb" x="764" y="276" text-anchor="middle">大语料与复杂权限必选</text>
		</svg>
	</div>
	<figcaption>示意：语料体量与更新频率决定架构重心，中小规模动态语料优先文件直读与可重建滤网，海量多租户再投入离线混合索引。</figcaption>
</figure>

**能直读就不必过早建向量库。** 在中小规模动态语料中采用文件主存路线，核心优势在于**将事实源与派生视图彻底拆开**：原始文档、项目档案与专题笔记以可读文件存放在清晰目录中，同时支持人工审校与 Agent 按需直读；磁盘字符索引与列表排序表仅作加速层，损坏或落后随时可从源文件全量重建，绝不造成静默漏召。唯有跨越单机目录、进入海量片段或细粒度多租户权限控制时，再投入完整的离线混合检索链路。

---

## 入库解析

语料跨越单机文件目录进入跨团队、多租户海量文档阶段时，需建立解耦的离线入库与在线检索双链路。接入任何外部知识源前，先确认它能稳定提供全局唯一标识、变更版本依据与访问权限：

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
	<figcaption>示意：离线链将源文档切分并原子发布到双索引；在线链先把身份权限下推到召回层，再逐级压缩为带引用证据包。</figcaption>
</figure>

### 版面解析

检索上限往往在进入切分之前就已决定。多栏 PDF、跨页合并表格、架构图与扫描件一旦粗暴抽成纯文本，阅读顺序和行列对应关系就会损坏。工程上按文档视觉密度选择表示路线：

- **结构化版面转 Markdown**：借助版面分析与 OCR 还原标题树、完整表格和代码块，适合以文字和规整表格为主的文档，后续编辑和人工审校成本最低。
- **视觉页直接表示（如 ColPali）[2]**：跳过文本解析，直接用视觉语言模型将每页编码为多向量图块，在查询时执行晚期交互匹配（Late Interaction），命中后将原页图像交给多模态模型阅读。它在财报图表和复杂版式上召回优势明显，但单页索引存储与计算开销更高。

### 边界切分

切分（Chunking）的核心张力在于**召回精度与语境完整性的对立**：片段越短，向量语义越聚焦，但容易丢掉主语与生效前提；片段越长，语境越全，但多主题混杂会稀释语义表示。

实践上先沿标题树、完整表格、条款或语法树边界递归切分，并绑定路径、页码、版本与访问权限。不同切分策略的典型参数基线与适用场景如下：

| 切分策略 | 建议块大小与重叠 | 解决的问题 | 实践注意事项 |
| --- | --- | --- | --- |
| **结构边界递归切分** | 256–1024 Token，重叠 10%–20% | 避免劈开函数体、表格列头或条款条件 | 优先按标题与语法树切，长度上限只作兜底 |
| **父子双层切分（Parent-Child）** | 子块 200–400 Token，父块 1k–2k Token | 子块保证召回精度，命中后带回父块补全语境 | 同一父块命中多个子块时须去重合并 |
| **语境前缀增强（Contextual Retrieval）[3]** | 原片段前置 40–80 Token 背景句 | 补齐孤立片段缺失的主体、文档名与时间前提 | 借助文档级前缀缓存批量生成前缀，压低入库成本 |

例如规范文档中某段原文只写「超时阈值由 3 秒调整为 5 秒」，脱离章节后极易被误用到其他服务；加上语境前缀「选自支付网关 2026 年第四季度《对账回调重试规范》第 3 节」再同时送入稀疏与稠密索引，召回歧义便会大幅收敛 [3]。权限过滤须下推至召回阶段，仅在当前用户有权访问的子集内检索，防止先全局召回再过滤把有效候选挤出 Top-K。

---

## 混合检索

纯稠密向量擅长语义改写，但容易漏掉错误码、型号与精确接口名；纯字面检索恰好互补。生产检索依次经过前置授权、双路召回、排名融合与精排截断：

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
	<figcaption>示意：先将身份权限下推收窄搜索空间，再由向量近邻与字面词项两路互补召回，经 RRF 融合与精排压缩进上下文预算。</figcaption>
</figure>

### 查询改写

直接把用户原话送去检索，容易受多轮省略、口语表述和复合问题拖累。常见的查询转换按待解问题各司其职：

- **指代消解**：结合近期对话补全省略主语与时间限定（如将「它的超时阈值」还原为支付网关对账回调的超时配置）。
- **子查询拆解**：把多条件或对比类问题拆成独立子查询并行取证，再合并证据。
- **假设文档扩展（HyDE）[4]**：先生成一段假设性答复，再用其向量检索真实文档，适合弥合口语问法与专业术语之间的词汇落差；遇到精确版本号、错误码或专有名词查询时应跳过扩展，避免生成内容引入偏移。

当单次检索拿不全证据，可将检索封装为工具升级为 **Agentic RAG**（或引入检索必要性与支持度自检 [5]），让 Agent 依据中间线索多轮补查。面向工具调用返回档案或长文档时，还应设置**输出预算裁剪**：折叠冗长的列表字段（如大量关联成员或引用清单并附总数），超长正文按完整行尾软截断，同时附带摘要覆盖水位与原文路径，供 Agent 按需精准回读，避免单次取证撑爆上下文窗口。

### 双路召回

稀疏侧的 **BM25** 用词频饱和（$k_1$）和文档长度归一化（$b$）克服朴素词频偏爱长文档的缺陷，配合平滑逆文档频率（IDF）放大罕见专有名词的权重 [6]：

$$\operatorname{Score}_{\text{BM25}}(Q, D) = \sum_{i} \ln\!\frac{N - \operatorname{DF}(q_i) + 0.5}{\operatorname{DF}(q_i) + 0.5} \cdot \frac{\operatorname{TF}(q_i, D)\,(k_1 + 1)}{\operatorname{TF}(q_i, D) + k_1\!\left(1 - b + b\,\frac{\lvert D \rvert}{\operatorname{avgdl}}\right)}$$

稠密侧的**近似最近邻**（ANN）索引按规模与内存预算选型。中小规模且持续增删改的动态语料，优先用 **HNSW**（Hierarchical Navigable Small World）多层邻近图索引，支持在线增量插入并在高召回下保持对数级延迟 [7]；规模升至千万至十亿级时，转向**倒排乘积量化**（IVF-PQ）或**面向 SSD 的磁盘图索引**（如 DiskANN），以少量召回或 I/O 折损换取内存大幅下降。

在文件主存的中小规模知识库中，还可采用**无向量轻量过滤索引**：磁盘上以「不可变分段加追加日志」保存字符 N-gram 索引（英文取三字组、中日韩宽字符取双字组），查询前核对文件修改时间与大小，仅跳过确定不含查询词的文件；凡是改动过、新增或尚未入索引的文件一律回退直读。**索引永远只是加速器，落后或损坏只影响耗时，绝不漏查。**

### 融合精排

稀疏与稠密两路打分尺度不同，免调参合并通常采用**倒数排名融合**（RRF，平滑常数 $k$ 常取 60）[8]：

$$\operatorname{RRF}(d) = \sum_{r \in \mathcal{R}} \frac{1}{k + \operatorname{rank}_r(d)}$$

融合去重后是否接精排，取决于 **Bi-Encoder 与 Cross-Encoder 的算力精度权衡**。Bi-Encoder 将查询与文档分别编码，文档向量可离线预计算、在线仅算内积，速度快但缺少词间细粒度交互；Cross-Encoder 把查询与单条候选拼接后做全注意力交叉打分，排序更准但耗时随候选数线性增长，只宜精排前 20–50 条候选。

精排也须经离线评测验证净收益 [3]，若双路融合已将目标排进前列，领域不匹配的小型重排器反而会拖慢延迟或拉低排序。同时应设**低置信度阈值**，候选整体相关度不足时宁可少注或拒答，不硬凑满 Top-K 塞入噪音。

---

## 知识组织

面对跨章节综合、多跳关联、大型代码仓，或是持续涌入新消息的动态语料，扁平分块很快触及上限。

### 静态索引拓扑

针对静态与半静态语料，工程上按内容形态演化出四种结构化拓扑 [9][10]：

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
	<figcaption>示意：文档库与代码库检索机理不同，按语料形态选树、图、分层目录或静态调用图，而非一刀切扁平切块。</figcaption>
</figure>

在这四种结构之间选型，决定性的权衡轴是**语料变更频率与增量维护代价**：层次摘要树（RAPTOR）[9] 与实体关系图（GraphRAG）[10] 擅长跨章节综合与多跳关联，但底层文档一旦修改就需要重算上层聚类摘要或社区图谱，仅适合变更频率低的静态长文档与复杂依赖网络；高频演化的团队规范与软件代码仓，则更适合沿目录树直接维护（可复用 Git 审校）或随提交增量刷新语法树与符号调用图，避免把算力消耗在反复重建重型衍生结构上。

### 动态知识蒸馏

个人助手与团队协作中，大量高价值信息最初散落在群聊、邮件、会议转写、工单与任务日志里。把这类持续信息流沉淀为结构化活档案，关键是按写入文件互不重叠的原则拆出并行后台泳道：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 352" role="img" aria-labelledby="kb-t-lanes kb-d-lanes">
			<title id="kb-t-lanes">多泳道异步蒸馏与活知识库演化机制</title>
			<desc id="kb-d-lanes">左侧以四条离散事件磁带展示持续流入的对话、会议、工单与任务结论，经竖向事件汇流总线分发至中间四条并行泳道：归档压缩泳道以滚动页落盘原文并增量摘要、实体归并泳道以双节点合并与拆回环路去重、专题蒸馏泳道以增量补丁纸输出 add/update/drop、本地索引泳道以纯磁盘分段零模型调用刷新过滤索引；右侧对应分层文件目录与可重建圆柱索引。</desc>
			<defs>
				<marker id="kb-ah-ln-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-ln-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-ln-model" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-ln-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-user" x="24" y="26">EVENT TAPE · 游标事件流</text>
			<text class="t-kicker" x="250" y="26">ISOLATED LANES · 按写入边界解耦的并行泳道</text>
			<text class="t-kicker t-ok" x="742" y="26">LIVING FILES · 活档案</text>
			<line class="ln" x1="176" y1="88" x2="210" y2="88"/>
			<line class="ln" x1="176" y1="154" x2="210" y2="154"/>
			<line class="ln" x1="176" y1="220" x2="210" y2="220"/>
			<line class="ln" x1="176" y1="286" x2="210" y2="286"/>
			<line class="ln-ctx" x1="210" y1="82" x2="210" y2="298"/>
			<circle class="f-in" cx="210" cy="88" r="3.5"/>
			<circle class="f-in" cx="210" cy="158" r="3.5"/>
			<circle class="f-in" cx="210" cy="228" r="3.5"/>
			<circle class="f-in" cx="210" cy="298" r="3.5"/>
			<path class="ln-ctx" d="M210 88H244" marker-end="url(#kb-ah-ln-ctx)"/>
			<path class="ln-model" d="M210 158H244" marker-end="url(#kb-ah-ln-model)"/>
			<path class="ln-ok" d="M210 228H244" marker-end="url(#kb-ah-ln-ok)"/>
			<path class="ln" d="M210 298H244" marker-end="url(#kb-ah-ln-m)"/>
			<path class="ln-ctx" d="M676 88H734" marker-end="url(#kb-ah-ln-ctx)"/>
			<path class="ln-model" d="M676 158H734" marker-end="url(#kb-ah-ln-model)"/>
			<path class="ln-ok" d="M676 228H734" marker-end="url(#kb-ah-ln-ok)"/>
			<path class="ln" d="M676 298H734" marker-end="url(#kb-ah-ln-m)"/>
			<rect class="r-user" x="24" y="72" width="18" height="32" rx="3"/>
			<rect class="r-user" x="46" y="72" width="18" height="32" rx="3"/>
			<text class="t-xs t-b t-ink" x="74" y="85">对话与邮件</text>
			<text class="t-xs t-m" x="74" y="101">按游标增量</text>
			<rect class="r-user" x="24" y="138" width="18" height="32" rx="3"/>
			<rect class="r-user" x="46" y="138" width="18" height="32" rx="3"/>
			<text class="t-xs t-b t-ink" x="74" y="151">会议与转写</text>
			<text class="t-xs t-m" x="74" y="167">分段纪要</text>
			<rect class="r-user" x="24" y="204" width="18" height="32" rx="3"/>
			<rect class="r-user" x="46" y="204" width="18" height="32" rx="3"/>
			<text class="t-xs t-b t-ink" x="74" y="217">工单与代码</text>
			<text class="t-xs t-m" x="74" y="233">源状态直写</text>
			<rect class="r-user" x="24" y="270" width="18" height="32" rx="3"/>
			<rect class="r-user" x="46" y="270" width="18" height="32" rx="3"/>
			<text class="t-xs t-b t-ink" x="74" y="283">任务结论</text>
			<text class="t-xs t-m" x="74" y="299">验收追记</text>
			<line class="ln-soft dash" x1="250" y1="122" x2="676" y2="122"/>
			<line class="ln-soft dash" x1="250" y1="192" x2="676" y2="192"/>
			<line class="ln-soft dash" x1="250" y1="262" x2="676" y2="262"/>
			<path class="r-ctx" d="M254 66H276L284 74V108H254Z"/>
			<path class="ln-soft" d="M276 66V74H284"/>
			<line class="ln-soft" x1="260" y1="84" x2="278" y2="84"/>
			<line class="ln-soft" x1="260" y1="94" x2="275" y2="94"/>
			<text class="t-s t-ctx t-b" x="298" y="83">归档与滚动压缩</text>
			<text class="t-xs t-m" x="298" y="102">按日落盘原文，满阈值或静默后增量刷新摘要</text>
			<circle class="r-model" cx="261" cy="147" r="8"/>
			<circle class="r-model" cx="261" cy="169" r="8"/>
			<path class="ln-model" d="M269 147C278 147 278 158 286 158"/>
			<path class="ln-model" d="M269 169C278 169 278 158 286 158"/>
			<text class="t-s t-model t-b" x="298" y="153">实体判重与可逆归并</text>
			<text class="t-xs t-m" x="298" y="172">成员重合筛候选，高置信合并并保留拆回清单</text>
			<rect class="r-ok" x="252" y="210" width="32" height="36" rx="4"/>
			<text class="t-xs t-mono t-ok t-b" x="268" y="225" text-anchor="middle">+ ~</text>
			<text class="t-xs t-mono t-bd t-b" x="268" y="239" text-anchor="middle">− Δ</text>
			<text class="t-s t-ok t-b" x="298" y="223">专题知识点增量蒸馏</text>
			<text class="t-xs t-m" x="298" y="242">按游标抽概念、决策与踩坑，仅输出增改删补丁</text>
			<rect class="tok" x="252" y="282" width="14" height="30" rx="2"/>
			<rect class="r-ctx-hi" x="270" y="282" width="14" height="30" rx="2"/>
			<text class="t-s t-ink t-b" x="298" y="293">本地派生索引（零模型）</text>
			<text class="t-xs t-m" x="298" y="312">仅扫描修改文件，增量刷新分段 N-gram 滤网</text>
			<path class="r-ctx-hi" d="M742 66H764L772 74V108H742Z"/>
			<path class="ln-soft" d="M764 66V74H772"/>
			<text class="t-xs t-b t-ink" x="784" y="84">按日原始流水</text>
			<text class="t-xs t-m" x="784" y="101">原文回查与清理</text>
			<path class="r-model" d="M742 136H764L772 144V178H742Z"/>
			<path class="ln-soft" d="M764 136V144H772"/>
			<text class="t-xs t-b t-ink" x="784" y="154">项目与人物档案</text>
			<text class="t-xs t-m" x="784" y="171">画像 + 时间线</text>
			<path class="r-ok" d="M742 206H764L772 214V248H742Z"/>
			<path class="ln-soft" d="M764 206V214H772"/>
			<text class="t-xs t-b t-ok" x="784" y="224">跨项目专题卡</text>
			<text class="t-xs t-m" x="784" y="241">带出处与确认日</text>
			<path class="card-soft" d="M740 284V310C740 314 748 317 758 317C768 317 776 314 776 310V284Z"/>
			<ellipse class="card" cx="758" cy="284" rx="18" ry="5"/>
			<text class="t-xs t-b t-ink" x="784" y="294">可重建派生索引</text>
			<text class="t-xs t-m" x="784" y="311">排序表 + 滤网</text>
		</svg>
	</div>
	<figcaption>示意：多源事件经汇流总线分入写入互不重叠的四条并行泳道，耗时蒸馏不阻塞实时归档与本地索引刷新。</figcaption>
</figure>

搭建动态蒸馏链时，重点把握以下工程取舍：

- **增量补丁替代全量重写**：当专题知识点累积到上百条后，每次让模型重写整份列表既昂贵又容易随机丢失旧条目；应让模型只输出针对既有编号的增、改、删补丁，由确定性代码校验出处与长度限制后合入结构化存储，再统一渲染为可读文档。
- **客观状态由源直写**：工单关闭、文档归档或代码合入往往没有新对话，应由上游连接器直接更新结构化状态字段，不靠摘要模型从聊天记录里猜测。
- **实体合并保守且可逆**：不同群组对同一项目的别名合并须高置信才触发，并完整记录被合并方带入的成员、别名与时间线以便无损拆回；跨渠道识别同一人物时，可将规范化的邮箱或手机号加密钥单向哈希存入对模型不可见的映射表，先留关联线索而不盲目强合。

---

## 人机共治

运维层面须拆开**内容版本**（`source_version`，单篇文档修订号，走哈希增量对账）与**索引版本**（`index_version`，切分或向量模型换代时新建版本全量重建并灰度切流）。删源或撤权时沿原文、片段、倒排、向量、图边与答案缓存全链级联失效。

当人与自动流水线共同维护知识库时，需要用字段归属保护人工修订，用截断水位暴露摘要滞后：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 318" role="img" aria-labelledby="kb-t-gov kb-d-gov">
			<title id="kb-t-gov">人机共治的字段写入优先级与摘要新鲜度水位</title>
			<desc id="kb-d-gov">上半部分左侧以带锁盾牌呈现三层字段写入优先级（用户修订与钉选高于外部扩展高于自动流水线），右侧以节点关联边直观展示局部排除单条误关联而不锁死整张名单；下半部分以水平时间线磁带与垂直截断水位线展示摘要已吸收范围和待复核的未覆盖证据计数。</desc>
			<defs>
				<marker id="kb-ah-gv-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="26">FIELD OWNERSHIP · 写入优先级（防覆盖人工修订）</text>
			<text class="t-kicker t-obs" x="596" y="26">GRANULAR EXCLUSION · 局部排除</text>
			<rect class="r-user" x="24" y="44" width="160" height="74" rx="8"/>
			<g transform="translate(36 53)">
				<rect class="ico ico-user" x="2" y="6" width="9" height="7" rx="1.5"/>
				<path class="ico ico-user" d="M4 6V4.2A2.5 2.5 0 0 1 9 4.2V6"/>
			</g>
			<text class="t-xs t-user t-b" x="56" y="65">用户修订与钉选</text>
			<text class="t-xs t-m" x="104" y="86" text-anchor="middle">写任意字段并自动锁定</text>
			<text class="t-xs t-m" x="104" y="103" text-anchor="middle">钉选事实对模型只读</text>
			<text class="t-lg t-b t-m" x="202" y="87" text-anchor="middle">&gt;</text>
			<rect class="r-model" x="220" y="44" width="160" height="74" rx="8"/>
			<text class="t-xs t-model t-b" x="300" y="65" text-anchor="middle">外部专业扩展</text>
			<text class="t-xs t-m" x="300" y="86" text-anchor="middle">仅写自由或自有字段</text>
			<text class="t-xs t-m" x="300" y="103" text-anchor="middle">遇用户锁则整批拒写</text>
			<text class="t-lg t-b t-m" x="398" y="87" text-anchor="middle">&gt;</text>
			<rect class="r-ctx" x="416" y="44" width="152" height="74" rx="8"/>
			<text class="t-xs t-ctx t-b" x="492" y="65" text-anchor="middle">自动流水线</text>
			<text class="t-xs t-m" x="492" y="86" text-anchor="middle">仅更新未锁定字段</text>
			<text class="t-xs t-m" x="492" y="103" text-anchor="middle">写前重读防并发覆盖</text>
			<line class="ln-soft dash" x1="582" y1="38" x2="582" y2="128"/>
			<rect class="zone-subtle" x="596" y="44" width="300" height="74" rx="8"/>
			<rect class="tok-ok" x="610" y="58" width="60" height="22" rx="4"/>
			<text class="t-xs t-ok" x="640" y="73" text-anchor="middle">成员 A ✓</text>
			<rect class="r-bd-soft dash" x="678" y="58" width="68" height="22" rx="4"/>
			<text class="t-xs t-bd" x="712" y="73" text-anchor="middle">误关联 B ✕</text>
			<rect class="tok-ok" x="754" y="58" width="62" height="22" rx="4"/>
			<text class="t-xs t-ok" x="785" y="73" text-anchor="middle">新成员 C</text>
			<text class="t-xs t-m" x="826" y="73">自动补入</text>
			<text class="t-xs t-m" x="610" y="103">只将 B 记入排除集，不锁死整张名单</text>
			<line class="ln-soft dash" x1="24" y1="146" x2="896" y2="146"/>
			<text class="t-kicker t-ok" x="24" y="172">FRESHNESS CUTOFF · 摘要覆盖水位（量化落后缺口）</text>
			<rect class="r-ok" x="24" y="198" width="96" height="44" rx="5"/>
			<text class="t-xs t-ok" x="72" y="218" text-anchor="middle">时间线 #1–#20</text>
			<text class="t-xs t-m" x="72" y="233" text-anchor="middle">已吸收</text>
			<rect class="r-ok" x="128" y="198" width="96" height="44" rx="5"/>
			<text class="t-xs t-ok" x="176" y="218" text-anchor="middle">时间线 #21–#40</text>
			<text class="t-xs t-m" x="176" y="233" text-anchor="middle">已吸收</text>
			<rect class="r-ok" x="232" y="198" width="108" height="44" rx="5"/>
			<text class="t-xs t-ok" x="286" y="218" text-anchor="middle">关联群摘要 v7</text>
			<text class="t-xs t-m" x="286" y="233" text-anchor="middle">已吸收</text>
			<line class="ln-exec dash" x1="358" y1="184" x2="358" y2="278"/>
			<circle class="f-exec" cx="358" cy="188" r="4"/>
			<text class="t-xs t-exec t-b" x="358" y="296" text-anchor="middle">上次摘要截断水位（cutoff）</text>
			<rect class="r-wn" x="376" y="198" width="112" height="44" rx="5"/>
			<text class="t-xs t-wn t-sb" x="432" y="218" text-anchor="middle">新增时间线 #41</text>
			<text class="t-xs t-m" x="432" y="233" text-anchor="middle">尚未进入摘要</text>
			<rect class="r-wn" x="496" y="198" width="116" height="44" rx="5"/>
			<text class="t-xs t-wn t-sb" x="554" y="218" text-anchor="middle">关联群新消息</text>
			<text class="t-xs t-m" x="554" y="233" text-anchor="middle">待压缩新版本</text>
			<path class="ln-ok" d="M620 220H672" marker-end="url(#kb-ah-gv-ok)"/>
			<rect class="card" x="678" y="192" width="218" height="56" rx="8"/>
			<text class="t-xs t-b t-ink" x="787" y="215" text-anchor="middle">未覆盖证据 = 2 · 标为待复核</text>
			<text class="t-xs t-m" x="787" y="233" text-anchor="middle">向查询与界面暴露维护方与缺口</text>
			<text class="t-xs t-m" x="186" y="268" text-anchor="middle">当前摘要实际覆盖范围</text>
		</svg>
	</div>
	<figcaption>示意：字段归属与局部排除保护人工修订不被自动重写覆盖；截断水位让模型与用户直接看到摘要落后于多少条新证据。</figcaption>
</figure>

除图中的字段锁、局部排除与新鲜度水位外，跨平台共治还需兼顾：当权威资料已托管在外部文档平台时，本地条目可设为**只读引用模式**，仅保留别名与外链用于路由发现，禁止本地派生滞后副本；对于团队共享的核心档案，应把重要修订视作代码变更审核合入，并定期回查原始流水防止多轮摘要叠写后语义逐渐漂移。

---

## 分层评估

排查检索效果问题应沿链路逐层归因，避免只看最终回答盲调提示词 [11]：

| 评估层级 | 核心指标 | 回答的问题 |
| --- | --- | --- |
| 召回层 | Recall@K、Hit@K（分别监控稀疏与稠密两路） | 正确证据有没有进候选池？上游漏召，换更强生成模型也无法弥补 |
| 排序层 | MRR、nDCG@K（衡量关键证据靠前程度） | 关键证据有没有排进前列？重排器是否带来净收益？ |
| 注入层 | 上下文相关性（Context Relevance） | 经过去重与预算截断后，送入窗口的片段里有效信息占比多高？ |
| 生成与边界层 | 忠实度（Faithfulness）、引用准确率、拒答双向指标 | 结论是否真有引用支撑？缺证据时能否诚实拒答且有证据时不误拒？ |

若离线评估显示切分折损与同步运维代价高于收益，应果断回归更轻的供给范式：用清晰目录树、可重建过滤索引与 Agent 工具按需读取原文，往往比强行维护重型向量链路更稳健。

---

## 参考文献

- [1] [Lewis 等：Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)：检索增强生成（RAG）的原始框架与端到端范式。
- [2] [Faysse 等：ColPali: Efficient Document Retrieval with Vision Language Models](https://arxiv.org/abs/2407.01449)：基于视觉语言模型与晚期交互的多模态文档页直接检索方法。
- [3] [Anthropic：Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)：结合语境前缀切分、BM25 与稠密向量的混合检索及重排实证。
- [4] [Gao 等：Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)](https://arxiv.org/abs/2212.10496)：通过假设文档扩展弥合查询与文档表述鸿沟的零样本检索方法。
- [5] [Asai 等：Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511)：按需自适应检索与生成反思验证框架。
- [6] [Robertson & Zaragoza：The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)：BM25 词频饱和、文档长度归一化与平滑 IDF 的经典理论综述。
- [7] [Malkov & Yashunin：Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs](https://arxiv.org/abs/1603.09320)：HNSW 多层邻近图索引的在线插入与对数级近似最近邻检索算法。
- [8] [Cormack 等：Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)：倒数排名融合（RRF）公式及其对多通道排序合并的鲁棒性。
- [9] [Sarthi 等：RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059)：通过聚类与递归摘要构建树状层次检索索引的方法。
- [10] [Microsoft：GraphRAG Documentation](https://microsoft.github.io/graphrag/)：基于实体关系抽取与社区摘要的局部检索与全局综合框架。
- [11] [Es 等：RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217)：面向忠实度、答案相关性与上下文相关性的 RAG 分层评估框架。
