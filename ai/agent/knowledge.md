---
pageClass: cs-article
---

# 领域知识库

**领域知识库**（Knowledge）在模型外部维护独立于单次会话、随客观事实与权威来源演化的共享资料体系，涵盖产品规范、规章制度、接口文档、代码仓库，以及从日常协作信息流中沉淀的项目档案。衡量知识库可靠与否，核心标准在于**内容是否忠实于权威来源的当前版本**。

与其他外部信息源相比，领域知识库具有两项本质特征：

- **权威源驱动与共享一致**：事实以权威文档、代码仓库或业务系统为真相源，对所有有权访问者保持同一口径，区别于绑定特定主体、在对话中自发演化的个人记忆，也不同于单轮向业务系统现场查询即过时的实时工具观察（如订单进度、账户余额或在线队列堆积）。
- **权限约束与版本可追溯**：每份资料都须绑定来源标识、修订版本与访问控制列表（ACL，Access Control List），确保生成的结论可回溯出处、源头删改与撤权可级联同步，且越权片段绝不进入模型上下文。

---

## 供给范式

不同规模和更新频率的语料，对应的知识供给成本相差悬殊。与其一上来搭建向量索引，不如先沿语料规模与变动节奏落位：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 318" role="img" aria-labelledby="kb-t-paradigm kb-d-paradigm">
			<title id="kb-t-paradigm">按语料规模演进的知识供给范式剖面</title>
			<desc id="kb-d-paradigm">顶部横贯一条从十万 Token 延伸至海量多租户文档的规模标尺，下方对应三种具象物理形态：左侧以整册折角文档直接塞入静态前缀缓存条，标注零切分折损；中间以目录树与磁盘字符滤网配放大镜图标，展示文件主存加可重建字符过滤索引与按需直读原文；右侧以权限盾牌配倒排与向量双圆柱库，展示大规模离线混合检索架构。</desc>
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
			<text class="t-xs t-ctx t-b" x="461" y="135" text-anchor="middle">字符滤网</text>
			<text class="t-xs t-m" x="461" y="150" text-anchor="middle">跳文件</text>
			<path class="ln" d="M500 138H522" marker-end="url(#kb-ah-pa-m)"/>
			<circle class="r-obs" cx="542" cy="134" r="14"/>
			<line class="ln-obs" x1="552" y1="144" x2="562" y2="154"/>
			<text class="t-xs t-sb t-ink" x="460" y="196" text-anchor="middle">目录为真相 · 按需直读原文</text>
			<text class="t-xs t-m" x="460" y="218" text-anchor="middle">适用：代码仓、团队文档、个人档案</text>
			<text class="t-xs t-m" x="460" y="238" text-anchor="middle">代价：跨词同义弱、难控细粒度多租户</text>
			<rect class="r-ctx-hi" x="382" y="260" width="156" height="24" rx="12"/>
			<text class="t-xs t-ctx t-sb" x="460" y="276" text-anchor="middle">人机共读 · 索引可重建</text>
			<text class="t-s t-b t-model" x="764" y="88" text-anchor="middle">离线切分 + 混合检索</text>
			<path class="r-ok" d="M674 118L690 124V136C690 146 683 153 674 157C665 153 658 146 658 136V124Z"/>
			<path class="ico ico-ok" d="M669 137L672.5 140.5L679.5 133.5"/>
			<path class="ln" d="M696 138H716" marker-end="url(#kb-ah-pa-m)"/>
			<path class="r-ctx" d="M722 122V152C722 156 734 159 748 159C762 159 774 156 774 152V122Z"/>
			<ellipse class="r-ctx-hi" cx="748" cy="122" rx="26" ry="6.5"/>
			<text class="t-xs t-ink t-b" x="748" y="145" text-anchor="middle">倒排</text>
			<path class="r-model" d="M786 122V152C786 156 798 159 812 159C826 159 838 156 838 152V122Z"/>
			<ellipse class="r-model" cx="812" cy="122" rx="26" ry="6.5"/>
			<text class="t-xs t-model t-b" x="812" y="145" text-anchor="middle">向量</text>
			<text class="t-xs t-sb t-ink" x="764" y="196" text-anchor="middle">权限下推 · 双路召回精排</text>
			<text class="t-xs t-m" x="764" y="218" text-anchor="middle">适用：企业全量库、强跨词语义搜索</text>
			<text class="t-xs t-m" x="764" y="238" text-anchor="middle">代价：需运维切分、向量换代与同步</text>
			<rect class="tok-model" x="686" y="260" width="156" height="24" rx="12"/>
			<text class="t-xs t-model t-sb" x="764" y="276" text-anchor="middle">大语料与复杂权限必选</text>
		</svg>
	</div>
	<figcaption>示意：语料体量与更新频率决定架构重心，中小规模动态语料优先文件直读与可重建滤网，海量多租户再投入离线混合索引。</figcaption>
</figure>

**能直读就不必过早建向量库。** 在中小规模动态语料中采用文件主存路线，核心价值在于将事实源与派生索引彻底拆开：原始文档以可读文件存放在清晰目录中，同时支持人工审校与 Agent 按需直读；磁盘上仅用「不可变分段加追加日志」维护轻量字符切分（N-gram）过滤索引（英文取三字组、中日韩宽字符取双字组），查询前核对文件修改时间与大小，仅跳过确定不含目标词的文件，改动过、新增或未入索引的文件一律回退直读。**索引永远只是加速器，落后或损坏只影响耗时，绝不造成静默漏召。**

语料跨越单机目录、进入海量片段或细粒度多租户权限管控时，再引入**检索增强生成**（RAG，Retrieval-Augmented Generation）[1]：离线将文档解析、切分并建索引，在线按权限召回相关片段送入上下文。引入前需看清 RAG 的本质限制——它属于**局部 Top-K 相似检索**，单靠调大 Top-K 解决不了全库聚合与完备规则推导：

- **全量统计偏差**：某故障库有 100 条历史记录，其中 90 条源于上游超时、10 条源于配置错误；按相关性召回前 20 条算出的占比无法代表全库分布，高频聚合指标须在入库阶段预计算并标明统计口径。
- **相似案例不能替代正式条款**：历史工单里团队曾为 A 渠道特批过重试豁免、拒绝过 B 渠道，仅靠召回相似工单推不出 C 渠道是否适用；必须把适用范围、例外条件与生效期沉淀为结构化规则文档，历史工单只作佐证。

---

## 入库解析

接入离线构建链前，先确认上游数据源能稳定提供全局唯一标识、变更版本依据与访问权限。入库体系由两条节奏解耦的通道组成：慢速的离线解析、切分与原子发布链，以及快速的权限热更新与删源级联失效链。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 356" role="img" aria-labelledby="kb-t-pipe kb-d-pipe">
			<title id="kb-t-pipe">知识库离线入库构建与实时变更同步双轨架构</title>
			<desc id="kb-d-pipe">上半部分展示离线构建与原子切流轨：权威源文档经哈希增量对账后按版面与结构边界切分为带语境前缀和权限标签的片段块，写入影子稀疏倒排与稠密向量双圆柱库，经离线校验后原子切流上线；下半部分展示实时同步快通道：上游修改、删源或撤权事件分流为两条路径，上支路对权限变更走秒级热更新直改权限位图并即刻生效于线上检索，下支路对删源或过期文档沿原文片段、倒排、向量图边与答案缓存全链级联失效。</desc>
			<defs>
				<marker id="kb-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="26">OFFLINE BUILD · 离线构建与原子切流</text>
			<line class="ln-soft dash" x1="24" y1="178" x2="896" y2="178"/>
			<text class="t-kicker t-ok" x="24" y="204">LIVE SYNC · 增量变更与撤权快通道</text>
			<path class="ln" d="M106 88H176" marker-end="url(#kb-ah-m)"/>
			<path class="ln" d="M348 88H418" marker-end="url(#kb-ah-m)"/>
			<path class="ln-ok" d="M602 88H694" marker-end="url(#kb-ah-ok)"/>
			<path class="ln-ok" d="M166 264C202 264 202 238 238 238" marker-end="url(#kb-ah-ok)"/>
			<path class="ln-bd" d="M166 288C202 288 202 314 238 314" marker-end="url(#kb-ah-bd)"/>
			<path class="ln-ok" d="M478 238H532" marker-end="url(#kb-ah-ok)"/>
			<path class="ln-bd" d="M478 314H532" marker-end="url(#kb-ah-bd)"/>
			<path class="r-ctx" d="M36 56H62L72 66V110H36Z"/>
			<path class="ln-soft" d="M62 56V66H72"/>
			<path class="r-ctx-hi" d="M50 64H76L86 74V118H50Z"/>
			<path class="ln-soft" d="M76 64V74H86"/>
			<line class="ln-soft" x1="58" y1="84" x2="78" y2="84"/>
			<line class="ln-soft" x1="58" y1="94" x2="78" y2="94"/>
			<text class="t-xs t-sb t-ink" x="64" y="138" text-anchor="middle">权威源文档</text>
			<text class="t-xs t-m" x="64" y="154" text-anchor="middle">哈希增量对账</text>
			<rect class="r-ctx" x="184" y="58" width="48" height="38" rx="5"/>
			<rect class="r-ctx-hi" x="238" y="58" width="48" height="38" rx="5"/>
			<rect class="r-ctx" x="292" y="58" width="48" height="38" rx="5"/>
			<text class="t-xs t-mono" x="208" y="81" text-anchor="middle">c₁</text>
			<text class="t-xs t-mono t-ctx t-b" x="262" y="81" text-anchor="middle">c₂</text>
			<text class="t-xs t-mono" x="316" y="81" text-anchor="middle">c₃</text>
			<text class="t-xs t-m" x="262" y="114" text-anchor="middle">+ 语境前缀 &amp; ACL</text>
			<text class="t-xs t-sb t-ink" x="262" y="138" text-anchor="middle">版面解析与边界切分</text>
			<text class="t-xs t-m" x="262" y="154" text-anchor="middle">保留表格 / 标题树</text>
			<path class="r-ctx" d="M426 68V106C426 110 441 114 460 114C479 114 494 110 494 106V68Z"/>
			<ellipse class="r-ctx-hi" cx="460" cy="68" rx="34" ry="8"/>
			<text class="t-xs t-b t-ink" x="460" y="96" text-anchor="middle">稀疏倒排</text>
			<path class="r-model" d="M526 68V106C526 110 541 114 560 114C579 114 594 110 594 106V68Z"/>
			<ellipse class="r-model" cx="560" cy="68" rx="34" ry="8"/>
			<text class="t-xs t-model t-b" x="560" y="96" text-anchor="middle">稠密向量</text>
			<text class="t-xs t-sb t-ink" x="510" y="138" text-anchor="middle">影子双索引（新版本）</text>
			<text class="t-xs t-m" x="510" y="154" text-anchor="middle">换代重建与线上隔离</text>
			<rect class="r-ok" x="702" y="58" width="184" height="60" rx="30"/>
			<text class="t-s t-b t-ok" x="794" y="84" text-anchor="middle">校验并原子切流</text>
			<text class="t-xs t-m" x="794" y="102" text-anchor="middle">半成品绝不入线上</text>
			<rect class="r-user" x="24" y="248" width="142" height="56" rx="8"/>
			<text class="t-s t-b t-ink" x="95" y="272" text-anchor="middle">上游变更事件</text>
			<text class="t-xs t-m" x="95" y="290" text-anchor="middle">改文 · 删源 · 撤权</text>
			<rect class="r-ok" x="244" y="218" width="234" height="44" rx="7"/>
			<path class="ico ico-ok" d="M262 230L272 234V242C272 248 267.5 252 262 254C256.5 252 252 248 252 242V234Z"/>
			<text class="t-xs t-ok t-b" x="284" y="237">权限变更 · 秒级热更新</text>
			<text class="t-xs t-m" x="284" y="253">直改元数据位图，不等向量重建</text>
			<rect class="r-ctx" x="540" y="218" width="346" height="44" rx="7"/>
			<text class="t-xs t-sb t-ink" x="713" y="237" text-anchor="middle">在线查询即刻拦截 · 越权文档零暴露</text>
			<text class="t-xs t-m" x="713" y="253" text-anchor="middle">与低频全文重索引彻底解耦</text>
			<rect class="r-bd-soft" x="244" y="292" width="234" height="44" rx="7"/>
			<text class="t-xs t-bd t-b" x="361" y="311" text-anchor="middle">删源与过期 · 全链级联失效</text>
			<text class="t-xs t-m" x="361" y="327" text-anchor="middle">按文档标识同步清理衍生副本</text>
			<rect class="r-bd-soft dash" x="540" y="296" width="80" height="36" rx="5"/>
			<text class="t-xs t-bd t-sb" x="580" y="318" text-anchor="middle">原文片段 ✕</text>
			<rect class="r-bd-soft dash" x="628" y="296" width="80" height="36" rx="5"/>
			<text class="t-xs t-bd t-sb" x="668" y="318" text-anchor="middle">倒排索引 ✕</text>
			<rect class="r-bd-soft dash" x="716" y="296" width="80" height="36" rx="5"/>
			<text class="t-xs t-bd t-sb" x="756" y="318" text-anchor="middle">向量图边 ✕</text>
			<rect class="r-bd-soft dash" x="804" y="296" width="82" height="36" rx="5"/>
			<text class="t-xs t-bd t-sb" x="845" y="318" text-anchor="middle">答案缓存 ✕</text>
		</svg>
	</div>
	<figcaption>示意：离线链完成解析切分与影子索引原子发布，实时快通道确保权限撤回秒级生效、删源全链无残留。</figcaption>
</figure>

### 版面解析

检索质量上限往往在进入切分之前就已锁定。多栏 PDF、跨页合并表格、架构图与扫描件若粗暴抽成纯文本，极易出现三类源头失真：双栏文本被按行横穿打乱阅读顺序、跨页表格丢失列头导致数值失去语义、重复页眉页脚与水印混入正文稀释关键词权重。解析阶段先做版面去噪与区域识别，再按文档视觉密度选择表示路线：

- **结构化版面转 Markdown**：借助版面分析与光学字符识别（OCR，Optical Character Recognition）还原标题树、完整表格（含跨页表头补齐）和代码块，剔除页眉页脚与水印，适合以文字和规整表格为主的文档，后续编辑与人工审校成本最低。
- **视觉页直接表示（如 ColPali）[2]**：跳过文本解析，直接用视觉语言模型将每页编码为多向量图块，在查询时执行晚期交互匹配（Late Interaction），命中后将原页图像交给多模态模型阅读。它在财报图表、电路图与复杂版式上召回优势明显，但单页索引存储与计算开销显著高于纯文本方案。

### 边界切分

切分（Chunking）的核心张力在于**召回精度与语境完整性的对立**：片段越短，向量语义越聚焦，但容易丢掉主语与生效前提；片段越长，语境越全，但多主题混杂会稀释语义表示。

实践上先沿标题树、完整表格、条款或语法树边界递归切分，并绑定路径、页码、修订版本与 ACL 元数据。不同切分策略的典型参数基线与适用场景如下：

| 切分策略 | 建议块大小与重叠 | 解决的问题 | 实践注意事项 |
| --- | --- | --- | --- |
| **结构边界递归切分** | 256–1024 Token，重叠 10%–20% | 避免劈开函数体、表格列头或条款条件 | 优先按标题与语法树切，长度上限只作兜底 |
| **父子双层切分（Parent-Child）** | 子块 200–400 Token，父块 1k–2k Token | 子块保证召回精度，命中后带回父块补全语境 | 同一父块命中多个子块时须去重合并 |
| **语境前缀增强（Contextual Retrieval）[3]** | 原片段前置 40–80 Token 背景句 | 补齐孤立片段缺失的主体、文档名与时间前提 | 离线模型借助文档级前缀缓存批量生成，压低入库成本 |

例如规范文档中某段原文只写「超时阈值由 3 秒调整为 5 秒」，脱离章节后极易被误用到其他服务；由离线模型借助整篇文档的前缀缓存为每个片段补上「选自支付网关 2026 年第四季度《对账回调重试规范》第 3 节」再写入稀疏与稠密索引，召回歧义便会大幅收敛 [3]。

### 版本发布与变更同步

离线索引一旦上线，持续更新的难点不在于全量重跑，而在于拆清三种不同节奏的变更：

- **内容版本与索引版本分离**：单篇文档修订由内容版本（`source_version`）驱动，靠正文哈希做增量对账，只重切重算变动文档；切分策略或向量模型换代则新建索引版本（`index_version`），在影子索引完成全量构建与抽检后再原子切流切换线上别名，禁止把半成品或混代向量暴露给在线查询。
- **权限变更脱离索引重建周期**：员工离职、项目保密升级等权限撤回往往要求秒级生效，不能等待分钟级甚至小时级的离线重建。工程上把文档 ACL 存放在支持实时更新的元数据存储或权限位图服务中，撤权后即刻阻断线上召回。
- **删源全链级联失效**：源文档删除或过期归档时，须按全局文档标识同步清除原文片段、倒排索引、向量记录、图谱关系边与答案缓存，防止删源后旧片段从衍生副本或缓存中幽灵复现。

---

## 混合检索

纯稠密向量擅长语义改写，但容易漏掉错误码、型号与精确接口名；纯字面检索恰好互补。生产检索依次经过查询改写、权限下推双路召回、排名融合与精排截断：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 314" role="img" aria-labelledby="kb-t-hyb kb-d-hyb">
			<title id="kb-t-hyb">查询改写、权限下推与双路混合检索精炼漏斗</title>
			<desc id="kb-d-hyb">最左侧为查询改写路由与前置 ACL 授权子集散点空间，绿色实点表示当前用户有权文档，虚线空心圆表示前置筛除的无权文档；中左分上下两路并行召回——上路为向量点云近邻空间 ANN，下路为词项精确命中条 BM25；中右经 RRF 排名融合条合并两路结果并折叠同文档重叠块；最右经 Cross-Encoder 精排与预算及低置信截断输出带引用编号的精选证据。</desc>
			<defs>
				<marker id="kb-ah-h-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-h-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-h-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ok" x="24" y="26">1. 改写与权限收窄</text>
			<text class="t-kicker" x="236" y="26">2. 双路互补召回</text>
			<text class="t-kicker t-obs" x="512" y="26">3. RRF 排名融合</text>
			<text class="t-kicker" x="738" y="26">4. 精排与截断</text>
			<path class="ln" d="M100 84V104" marker-end="url(#kb-ah-h-m)"/>
			<path class="ln-ok" d="M176 164C204 164 204 106 232 106" marker-end="url(#kb-ah-h-ok)"/>
			<path class="ln-ok" d="M176 200C204 200 204 214 232 214" marker-end="url(#kb-ah-h-ok)"/>
			<path class="ln" d="M450 106C480 106 480 144 508 144" marker-end="url(#kb-ah-h-m)"/>
			<path class="ln" d="M450 214C480 214 480 172 508 172" marker-end="url(#kb-ah-h-m)"/>
			<path class="ln-obs" d="M676 158H732" marker-end="url(#kb-ah-h-obs)"/>
			<rect class="r-user" x="24" y="44" width="152" height="40" rx="6"/>
			<text class="t-xs t-user t-b" x="100" y="61" text-anchor="middle">查询改写路由</text>
			<text class="t-xs t-m" x="100" y="76" text-anchor="middle">消歧 · 拆解 · 按需扩展</text>
			<rect class="zone-subtle dash" x="24" y="108" width="152" height="150" rx="10"/>
			<circle class="card-soft dash" cx="48" cy="134" r="4.5"/>
			<circle class="card-soft dash" cx="76" cy="150" r="4.5"/>
			<circle class="f-ok" cx="108" cy="134" r="4.5"/>
			<circle class="card-soft dash" cx="146" cy="146" r="4.5"/>
			<circle class="f-ok" cx="58" cy="184" r="4.5"/>
			<circle class="f-ok" cx="102" cy="180" r="4.5"/>
			<circle class="card-soft dash" cx="142" cy="192" r="4.5"/>
			<circle class="f-ok" cx="80" cy="224" r="4.5"/>
			<circle class="card-soft dash" cx="128" cy="232" r="4.5"/>
			<text class="t-xs t-ok t-sb" x="100" y="278" text-anchor="middle">仅保留有权访问点</text>
			<text class="t-xs t-m" x="100" y="295" text-anchor="middle">虚圈无权文档前置滤除</text>
			<rect class="r-model" x="236" y="58" width="214" height="96" rx="8"/>
			<circle class="r-model-ring dash" cx="278" cy="106" r="24"/>
			<circle class="f-model" cx="278" cy="106" r="3.5"/>
			<circle class="f-model" cx="268" cy="96" r="2.8"/>
			<circle class="f-model" cx="290" cy="100" r="2.8"/>
			<circle class="f-model" cx="282" cy="118" r="2.8"/>
			<circle class="card-soft dash" cx="252" cy="84" r="2.8"/>
			<circle class="card-soft dash" cx="304" cy="128" r="2.8"/>
			<text class="t-s t-b t-ink" x="322" y="94">稠密向量 ANN</text>
			<text class="t-xs t-m" x="322" y="112">近邻语义匹配</text>
			<text class="t-xs t-mono t-m" x="322" y="130">Top-50 候选</text>
			<rect class="r-ctx" x="236" y="166" width="214" height="96" rx="8"/>
			<rect class="tok" x="248" y="184" width="66" height="20" rx="3"/>
			<text class="t-xs t-mono" x="281" y="198" text-anchor="middle">ERR_504</text>
			<rect class="r-ctx-hi" x="248" y="210" width="66" height="20" rx="3"/>
			<text class="t-xs t-mono t-ctx" x="281" y="224" text-anchor="middle">POST</text>
			<text class="t-s t-b t-ink" x="326" y="200">稀疏字面 BM25</text>
			<text class="t-xs t-m" x="326" y="218">精确词项 / 错误码</text>
			<text class="t-xs t-mono t-m" x="326" y="236">Top-50 候选</text>
			<rect class="r-obs" x="512" y="82" width="164" height="152" rx="10"/>
			<text class="t-xs t-obs t-b" x="594" y="106" text-anchor="middle">Σ 1 / (k + rank)</text>
			<rect class="f-obs" x="530" y="120" width="124" height="12" rx="3"/>
			<rect class="f-obs" x="530" y="140" width="98" height="12" rx="3" opacity="0.8"/>
			<rect class="bar-p" x="530" y="160" width="76" height="12" rx="3"/>
			<rect class="bar-p" x="530" y="180" width="52" height="12" rx="3"/>
			<text class="t-xs t-m" x="594" y="214" text-anchor="middle">消弭尺度 · 折叠去冗</text>
			<rect class="r-ok" x="738" y="102" width="158" height="30" rx="5"/>
			<text class="t-xs t-ok t-sb" x="750" y="121">[1] 故障排查 · P12</text>
			<rect class="r-ok" x="738" y="140" width="158" height="30" rx="5"/>
			<text class="t-xs t-ok t-sb" x="750" y="159">[2] 网关超时 · L84</text>
			<rect class="r-ctx" x="738" y="178" width="158" height="30" rx="5"/>
			<text class="t-xs t-sb t-ink" x="750" y="197">[3] 重试规范 · P4</text>
			<text class="t-xs t-m" x="817" y="232" text-anchor="middle">Cross-Encoder 精排</text>
			<text class="t-xs t-m" x="817" y="248" text-anchor="middle">预算与低置信截断</text>
		</svg>
	</div>
	<figcaption>示意：先按需改写查询并下推 ACL 收窄搜索空间，再由向量近邻与字面词项两路互补召回，经 RRF 融合与精排压入窗口预算。</figcaption>
</figure>

### 查询改写

直接把用户原话送去检索，容易受多轮省略、口语表述和复合问题拖累。工程上先由规则或轻量路由分类器判断是否需要改写，仅在命中指代省略、多条件或口语泛问时调用低延迟小模型改写，避免每轮无条件额外发起一次模型调用拖慢首字延迟（TTFT，Time to First Token）：

- **指代消解**：结合近期对话补全省略主语与时间限定（如将「它的超时阈值」还原为支付网关对账回调的超时配置）。
- **子查询拆解**：把多条件或对比类问题拆成独立子查询并行取证，再合并证据。
- **假设文档扩展（HyDE）[4]**：先由轻量模型生成一段假设性答复，再用其向量检索真实文档，适合弥合口语问法与专业术语之间的词汇落差；遇到精确版本号、错误码或专有名词查询时，规则路由直接跳过扩展，避免生成内容引入偏移。

当单次检索仍无法凑齐证据，可将检索封装为工具升级为 **Agentic RAG**（或引入检索必要性与证据支持度自检 [5]），由主模型依据中间线索自主发起多轮补查，直至拿到决定性依据再作答。

### 权限下推与双路召回

在线召回的第一道硬约束是**权限前置过滤（Pre-filtering）**：必须在倒排与向量召回阶段就把身份与租户 ACL 条件下推到索引层，仅在当前用户有权访问的子集内检索。若先全库召回 Top-K 再过滤无权条目，一旦高频热门文档全部无权访问，有效候选就会被彻底挤出 Top-K。

在工程实现上，倒排索引做前置过滤较为直接，但稠密向量图索引（如 HNSW）面对**高选择性前置过滤**（有权子集只占全库极小比例）时，图游走极易因邻接节点大多不满足权限而断链，导致召回率骤降。生产系统通常组合三种手段兜底：对大租户按租户或空间做物理分片隔离；在图索引内部采用过滤感知的迭代遍历；当过滤后剩余候选低于阈值（如数千条）时，自动退化为对该子集的精确向量扫描。

在授权子集内，稀疏与稠密两路并行互补召回：

- **稀疏侧（BM25）**：利用词频饱和与文档长度归一化克服朴素词频偏爱长文档的缺陷，并借助平滑逆文档频率放大罕见专有名词的权重 [6]：

  $$\operatorname{Score}_{\text{BM25}}(Q, D) = \sum_{i} \ln\!\frac{N - \operatorname{DF}(q_i) + 0.5}{\operatorname{DF}(q_i) + 0.5} \cdot \frac{\operatorname{TF}(q_i, D)\,(k_1 + 1)}{\operatorname{TF}(q_i, D) + k_1\!\left(1 - b + b\,\frac{\lvert D \rvert}{\operatorname{avgdl}}\right)}$$

  其中 $N$ 为文档总数，$\operatorname{DF}(q_i)$ 为包含查询词 $q_i$ 的文档数，$\operatorname{TF}(q_i, D)$ 为词项 $q_i$ 在文档 $D$ 中的词频，$\lvert D \rvert$ 与 $\operatorname{avgdl}$ 分别为当前文档长度和语料平均文档长度；经验默认参数常取词频饱和系数 $k_1 \approx 1.2\text{–}1.5$、长度归一化系数 $b \approx 0.75$。

- **稠密侧（近似最近邻，ANN，Approximate Nearest Neighbor）**：中小规模且持续增删改的动态语料，优先采用 **HNSW**（Hierarchical Navigable Small World）多层邻近图索引，支持在线增量插入并在高召回下保持对数级延迟 [7]；规模升至千万至十亿级时，转向**倒排乘积量化**（IVF-PQ，Inverted File with Product Quantization）或面向固态硬盘的磁盘图索引（如 DiskANN），以少量召回或磁盘读写折损换取内存大幅下降。

### 融合精排与预算截断

稀疏与稠密两路原始打分尺度不同，免调参合并通常采用**倒数排名融合**（RRF，Reciprocal Rank Fusion）[8]：

$$\operatorname{RRF}(d) = \sum_{r \in \mathcal{R}} \frac{1}{k + \operatorname{rank}_r(d)}$$

其中 $\mathcal{R}$ 为参与融合的排序通道集合（此处为 BM25 与 ANN），$\operatorname{rank}_r(d)$ 为文档 $d$ 在通道 $r$ 中的位次（从 1 起算），平滑常数 $k$ 常取 60。设置较大的 $k$ 能压低单路排第 1 与第 5 之间的极端分差，从而稳定抬升在两路同时进入前列的高置信候选。

融合去重后是否接入精排，取决于 **Bi-Encoder 与 Cross-Encoder 的算力精度权衡**。Bi-Encoder 将查询与文档分别编码，文档向量可离线预计算、在线仅算内积，速度快但缺少词间细粒度交互；Cross-Encoder 将查询与单条候选拼接后做全注意力交叉打分，排序更准但耗时随候选数线性增长，只宜精排前 20–50 条候选，且须经离线评测验证净收益 [3]——若双路融合已把目标排进前列，领域不匹配的小型重排器反而会拖慢延迟或拉低排序。

在证据注入上下文前，还需落实两道收敛防线：合并命中同一父文档或相邻重叠区间的片段，超长片段按完整行或段落边界软截断并保留原文位置供 Agent 按需回读；同时设立**低置信度截断阈值**，候选整体相关度不足时宁可少注或拒答，绝不为了凑满 Top-K 塞入无关噪音。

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
			<ellipse class="r-ctx dash" cx="552" cy="92" rx="54" ry="36"/>
			<ellipse class="r-obs dash" cx="740" cy="92" rx="54" ry="36"/>
			<line class="ln-model" x1="582" y1="88" x2="710" y2="88"/>
			<line class="ln-soft" x1="528" y1="84" x2="582" y2="88"/>
			<line class="ln-soft" x1="528" y1="84" x2="552" y2="110"/>
			<line class="ln-soft" x1="582" y1="88" x2="552" y2="110"/>
			<line class="ln-soft" x1="710" y1="88" x2="766" y2="78"/>
			<line class="ln-soft" x1="710" y1="88" x2="752" y2="110"/>
			<circle class="card" cx="528" cy="84" r="9"/>
			<circle class="r-model" cx="582" cy="88" r="10"/>
			<circle class="card" cx="552" cy="110" r="9"/>
			<circle class="r-model" cx="710" cy="88" r="10"/>
			<circle class="card" cx="766" cy="78" r="9"/>
			<circle class="card" cx="752" cy="110" r="9"/>
			<text class="t-xs t-model t-sb" x="646" y="78" text-anchor="middle">跨社区边</text>
			<text class="t-xs t-m" x="810" y="86">社区摘要</text>
			<text class="t-xs t-m" x="810" y="104">沿边多跳</text>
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
			<text class="t-xs t-m" x="488" y="288">以语法树与静态调用图扩展为主、混合检索定种子、按需直读</text>
			<text class="t-xs t-m" x="488" y="310">切忌把源码当普通散文按固定字数硬切块</text>
		</svg>
	</div>
	<figcaption>示意：文档库与代码库检索机理不同，按语料形态选树、图、分层目录或静态调用图，而非一刀切扁平切块。</figcaption>
</figure>

在这四种结构之间选型，取决于**查询跨度**与**语料变更频率**两条正交轴：

- **低频静态长文档与复杂依赖网**：需要回答跨章节综合问题时用层次摘要树（RAPTOR）[9]，需要沿实体关系做多跳排查或全局主题汇总时用实体关系图（GraphRAG）[10]；二者共同代价是底层文档一旦改动便需重算上层聚类摘要或社区图谱，不适合高频改动的活文档。
- **高频演化的团队规范与软件代码仓**：文档型知识直接沿分层目录维护并复用版本控制审校，避免额外同步层；代码仓则先用抽象语法树（AST，Abstract Syntax Tree）提取定义与静态调用关系，检索时用混合检索定位入口符号，再沿调用图扩展上下游影响面并直读源码。

### 动态知识沉淀

团队协作中，大量高价值决策与排查结论最初散落在群聊、邮件、会议纪要、工单与任务日志里。把持续涌入的事件流沉淀为结构化活知识库，关键是按**写入目标互不重叠**的原则拆出并行后台泳道，避免耗时摘要或抽取阻塞实时归档与索引刷新：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 356" role="img" aria-labelledby="kb-t-lanes kb-d-lanes">
			<title id="kb-t-lanes">多泳道异步沉淀与活知识库演化机制</title>
			<desc id="kb-d-lanes">左侧以四条离散事件磁带展示持续流入的对话、会议、工单与任务结论，经竖向事件汇流总线分发至中间四条并行泳道：原文归档泳道由代码按日落盘原文并在满阈值后触发增量摘要；实体归并泳道先由规则筛重合候选，再由模型裁决高置信归并并保留拆回清单；专题知识泳道由模型输出增改删补丁，经代码校验出处后落盘；派生索引泳道纯代码零模型增量刷新过滤索引；右侧对应四类互不抢锁的持久化产物。</desc>
			<defs>
				<marker id="kb-ah-ln-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-ln-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-ln-model" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kb-ah-ln-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-user" x="24" y="26">EVENT STREAM · 游标事件流</text>
			<text class="t-kicker" x="250" y="26">ISOLATED LANES · 写入解耦与规则/模型分工</text>
			<text class="t-kicker t-ok" x="742" y="26">ARTIFACTS · 活档案产物</text>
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
			<text class="t-xs t-b t-ink" x="74" y="151">会议纪要</text>
			<text class="t-xs t-m" x="74" y="167">分段转写</text>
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
			<text class="t-s t-ctx t-b" x="298" y="83">原文归档与滚动摘要</text>
			<text class="t-xs t-m" x="298" y="102">代码按日落盘，满阈值或静默后调模型增量摘要</text>
			<circle class="r-model" cx="261" cy="147" r="8"/>
			<circle class="r-model" cx="261" cy="169" r="8"/>
			<path class="ln-model" d="M269 147C278 147 278 158 286 158"/>
			<path class="ln-model" d="M269 169C278 169 278 158 286 158"/>
			<text class="t-s t-model t-b" x="298" y="153">实体判重与可逆归并</text>
			<text class="t-xs t-m" x="298" y="172">规则筛重合候选，模型裁决合并并保留拆回清单</text>
			<rect class="r-ok" x="252" y="210" width="32" height="36" rx="4"/>
			<text class="t-xs t-mono t-ok t-b" x="268" y="225" text-anchor="middle">+ ~</text>
			<text class="t-xs t-mono t-bd t-b" x="268" y="239" text-anchor="middle">− Δ</text>
			<text class="t-s t-ok t-b" x="298" y="223">专题知识增量补丁</text>
			<text class="t-xs t-m" x="298" y="242">模型只出增改删补丁，代码校验出处后落盘</text>
			<rect class="tok" x="252" y="282" width="14" height="30" rx="2"/>
			<rect class="r-ctx-hi" x="270" y="282" width="14" height="30" rx="2"/>
			<text class="t-s t-ink t-b" x="298" y="293">派生索引刷新（零模型）</text>
			<text class="t-xs t-m" x="298" y="312">仅扫描变更文件，纯代码增量刷新字符滤网</text>
			<path class="r-ctx-hi" d="M742 66H764L772 74V108H742Z"/>
			<path class="ln-soft" d="M764 66V74H772"/>
			<text class="t-xs t-b t-ink" x="784" y="84">按日原文归档</text>
			<text class="t-xs t-m" x="784" y="101">原文回查与清理</text>
			<path class="r-model" d="M742 136H764L772 144V178H742Z"/>
			<path class="ln-soft" d="M764 136V144H772"/>
			<text class="t-xs t-b t-ink" x="784" y="154">实体与项目档案</text>
			<text class="t-xs t-m" x="784" y="171">画像 + 时间线</text>
			<path class="r-ok" d="M742 206H764L772 214V248H742Z"/>
			<path class="ln-soft" d="M764 206V214H772"/>
			<text class="t-xs t-b t-ok" x="784" y="224">专题知识条目</text>
			<text class="t-xs t-m" x="784" y="241">带出处与确认日</text>
			<path class="card-soft" d="M740 284V310C740 314 748 317 758 317C768 317 776 314 776 310V284Z"/>
			<ellipse class="card" cx="758" cy="284" rx="18" ry="5"/>
			<text class="t-xs t-b t-ink" x="784" y="294">可重建派生索引</text>
			<text class="t-xs t-m" x="784" y="311">排序表 + 滤网</text>
		</svg>
	</div>
	<figcaption>示意：多源事件经汇流总线分入写入互不重叠的四条并行泳道，规则代码与模型各司其职，耗时沉淀不阻塞归档与索引。</figcaption>
</figure>

搭建动态沉淀链时，重点守住三项防失真约束：

- **增量补丁替代全量重写**：当专题条目累积到上百条后，每次让模型重写整份列表既昂贵又容易随机丢失旧条目；应让模型只输出针对既有编号的增、改、删补丁，由确定性代码校验出处与格式约束后合入存储，再统一渲染为可读文档。
- **客观状态由源直写**：工单关闭、文档归档或代码合入往往没有新对话，应由上游连接器直接更新结构化状态字段，不靠摘要模型从聊天记录里猜测。
- **实体归并保守可逆与标识脱敏**：不同渠道对同一项目的别名归并须经规则初筛与高置信裁决才触发，并保留被合并方带入的成员与记录清单以便无损拆回；跨渠道关联同一身份时，对规范化的邮箱或手机号做带密钥单向哈希并存入模型不可见的映射表，只暴露关联线索而不把明文隐私送进推理窗口。

---

## 人机共治

由自动流水线持续维护的知识库，一旦允许人工修订与审校，就会面临两类典型冲突：自动重写悄然冲掉人工修订，以及汇总摘要在无声无息中落后于最新原始记录。生产系统通过字段级权属分级与摘要截断水位解决这两类冲突：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 326" role="img" aria-labelledby="kb-t-gov kb-d-gov">
			<title id="kb-t-gov">人机共治的字段写入分级、局部排除与摘要新鲜度水位</title>
			<desc id="kb-d-gov">上半部分左侧以三层权属卡片呈现字段写入优先级（人工修订与钉选高于授权业务连接器高于自动摘要流水线），右侧展示只把误关联项记入局部排除集而不锁死整张名单；下半部分以水平时间线与橙色截断水位线展示摘要已吸收范围和待复核的未覆盖增量计数。</desc>
			<defs>
				<marker id="kb-ah-gv-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker" x="24" y="26">WRITE OWNERSHIP · 字段写入分级（防覆盖人工修订）</text>
			<text class="t-kicker t-obs" x="596" y="26">GRANULAR EXCLUSION · 局部排除</text>
			<rect class="r-user" x="24" y="44" width="160" height="74" rx="8"/>
			<g transform="translate(36 53)">
				<rect class="ico ico-user" x="2" y="6" width="9" height="7" rx="1.5"/>
				<path class="ico ico-user" d="M4 6V4.2A2.5 2.5 0 0 1 9 4.2V6"/>
			</g>
			<text class="t-xs t-user t-b" x="56" y="65">人工修订与钉选</text>
			<text class="t-xs t-m" x="104" y="86" text-anchor="middle">写任意字段并加字段锁</text>
			<text class="t-xs t-m" x="104" y="103" text-anchor="middle">钉选事实对模型只读</text>
			<text class="t-lg t-b t-m" x="202" y="87" text-anchor="middle">&gt;</text>
			<rect class="r-model" x="220" y="44" width="160" height="74" rx="8"/>
			<text class="t-xs t-model t-b" x="300" y="65" text-anchor="middle">授权业务连接器</text>
			<text class="t-xs t-m" x="300" y="86" text-anchor="middle">直写自有结构化字段</text>
			<text class="t-xs t-m" x="300" y="103" text-anchor="middle">不覆盖已锁人工字段</text>
			<text class="t-lg t-b t-m" x="398" y="87" text-anchor="middle">&gt;</text>
			<rect class="r-ctx" x="416" y="44" width="152" height="74" rx="8"/>
			<text class="t-xs t-ctx t-b" x="492" y="65" text-anchor="middle">自动摘要流水线</text>
			<text class="t-xs t-m" x="492" y="86" text-anchor="middle">仅更新未锁定字段</text>
			<text class="t-xs t-m" x="492" y="103" text-anchor="middle">乐观锁校版本防覆盖</text>
			<line class="ln-soft dash" x1="582" y1="38" x2="582" y2="128"/>
			<rect class="zone-subtle" x="596" y="44" width="300" height="74" rx="8"/>
			<rect class="tok-ok" x="610" y="58" width="60" height="22" rx="4"/>
			<text class="t-xs t-ok" x="640" y="73" text-anchor="middle">成员 A ✓</text>
			<rect class="r-bd-soft dash" x="678" y="58" width="68" height="22" rx="4"/>
			<text class="t-xs t-bd" x="712" y="73" text-anchor="middle">误关联 B ✕</text>
			<rect class="tok-ok" x="754" y="58" width="62" height="22" rx="4"/>
			<text class="t-xs t-ok" x="785" y="73" text-anchor="middle">新成员 C</text>
			<text class="t-xs t-m" x="826" y="73">自动补入</text>
			<text class="t-xs t-m" x="610" y="103">仅将误关联项记入排除集，不锁死整张名单</text>
			<line class="ln-soft dash" x1="24" y1="148" x2="896" y2="148"/>
			<text class="t-kicker t-ok" x="24" y="174">FRESHNESS WATERMARK · 摘要截断水位（量化滞后缺口）</text>
			<rect class="r-ok" x="24" y="200" width="96" height="44" rx="5"/>
			<text class="t-xs t-ok" x="72" y="220" text-anchor="middle">记录 #1–#20</text>
			<text class="t-xs t-m" x="72" y="235" text-anchor="middle">已吸收</text>
			<rect class="r-ok" x="128" y="200" width="96" height="44" rx="5"/>
			<text class="t-xs t-ok" x="176" y="220" text-anchor="middle">记录 #21–#40</text>
			<text class="t-xs t-m" x="176" y="235" text-anchor="middle">已吸收</text>
			<rect class="r-ok" x="232" y="200" width="108" height="44" rx="5"/>
			<text class="t-xs t-ok" x="286" y="220" text-anchor="middle">来源摘要 v7</text>
			<text class="t-xs t-m" x="286" y="235" text-anchor="middle">已吸收</text>
			<line class="ln-exec dash" x1="358" y1="186" x2="358" y2="280"/>
			<circle class="f-exec" cx="358" cy="190" r="4"/>
			<text class="t-xs t-exec t-b" x="358" y="298" text-anchor="middle">上次汇总截断水位</text>
			<rect class="r-wn" x="376" y="200" width="112" height="44" rx="5"/>
			<text class="t-xs t-wn t-sb" x="432" y="220" text-anchor="middle">新增记录 #41</text>
			<text class="t-xs t-m" x="432" y="235" text-anchor="middle">尚未进入摘要</text>
			<rect class="r-wn" x="496" y="200" width="116" height="44" rx="5"/>
			<text class="t-xs t-wn t-sb" x="554" y="220" text-anchor="middle">关联来源更新</text>
			<text class="t-xs t-m" x="554" y="235" text-anchor="middle">待纳入新摘要</text>
			<path class="ln-ok" d="M620 222H672" marker-end="url(#kb-ah-gv-ok)"/>
			<rect class="card" x="678" y="194" width="218" height="56" rx="8"/>
			<text class="t-xs t-b t-ink" x="787" y="217" text-anchor="middle">未覆盖增量 = 2 · 标为待复核</text>
			<text class="t-xs t-m" x="787" y="235" text-anchor="middle">向检索与阅读方暴露滞后缺口</text>
			<text class="t-xs t-m" x="186" y="270" text-anchor="middle">当前摘要实际覆盖范围</text>
		</svg>
	</div>
	<figcaption>示意：字段级权属与局部排除保护人工修订不被自动重写覆盖；截断水位向检索与阅读方量化展示摘要滞后了多少条新记录。</figcaption>
</figure>

在图中的字段锁、局部排除与新鲜度水位之外，跨平台共治还需守住三条治理红线：

- **外部权威源走只读引用**：资料已托管在外部文档平台且持续维护时，本地仅保留别名与外链用于路由发现，不派生容易漂移的滞后副本。
- **核心共享档案走评审合入**：面向全团队生效的规范与架构档案，将重要修订视作代码变更审核合入，保证改动留痕且可一键回退。
- **定期回锚原文防语义漂移**：连续多轮增量摘要叠写会逐步丢失前提条件与例外条款，须按周期对照原始记录重新校对或重算摘要。

---

## 分层评估

检索效果退化往往是链路多个环节失真叠加的结果，只盯最终答复盲调提示词难以定位根因 [11]：

| 评估层级 | 核心指标 | 回答的问题 |
| --- | --- | --- |
| 召回层 | Recall@K、命中率（Hit@K，分别监控稀疏与稠密两路） | 正确证据有没有进候选池？上游漏召，换更强生成模型也无法弥补 |
| 排序层 | 平均倒数排名（MRR，Mean Reciprocal Rank）、归一化折损累计增益（nDCG@K） | 关键证据有没有排进前列？引入重排器后是否带来净收益？ |
| 注入层 | 上下文相关性（Context Relevance）与冗余占比 | 经过去重与预算截断后，送入窗口的片段里有效信息占比多高？ |
| 生成层 | 忠实度（Faithfulness）、引用准确率、拒答双向指标 | 结论是否真有引用支撑？缺证据时能否诚实拒答且有证据时不误拒？ |
| 权限与新鲜度防线 | 越权探测零泄漏率、撤权/删源残余召回率、同步延迟 | 撤权或删源后是否秒级隔离？新增修订能否在约定延迟内进入检索？ |

落地评测与线上观测时，重点把握三项实践：

- **分环节独立归因**：固定上游标准证据集单独评测生成层、固定标准查询集单独评测召回与排序层，避免把上游切分失真或漏召误诊为模型幻觉。
- **跟踪线上代理信号**：生产流量难以逐条标注，可持续监控低置信空召回率、引用核验点击率、用户追问纠偏率以及同步队列积压时长，及时捕捉语料分布漂移。
- **净收益不过线果断降级**：若评估表明离线切分折损与同步运维代价持续高于检索收益，应果断回归文件主存与按需直读范式，而非在重型向量链路上层层叠补丁。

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
