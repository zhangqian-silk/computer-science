---
pageClass: cs-article
---

# 向量检索

向量检索解决的是在既定嵌入空间内快速找出与查询最接近的前 $K$ 个候选对象。它不直接生产语义理解，也无法修复编码器本身的语义误判：最终召回质量同时取决于嵌入表示、近似索引误差、元数据过滤策略与后续重排，工程分析与系统调优必须把这几层误差彻底拆开。

---

## 精确检索与度量

给定查询向量 $q \in \mathbb{R}^d$ 与规模为 $N$ 的候选向量库 $\{x_i\}_{i=1}^{N}$，精确最近邻检索（Flat / Brute-force）逐一计算查询与全部候选的相似度得分 $s(q, x_i)$ 并取前 $K$ 项：

$$
\operatorname{TopK}_{\text{exact}}(q) = \operatorname{arg\,topk}_{i \in \{1, \ldots, N\}} s(q, x_i)
$$

单次精确扫描的时间复杂度为 $O(N d)$。当 $N = 10^7$、$d = 768$ 且采用 FP32 存储时，仅原始向量体量就达到约 $30.7\text{ GB}$，每条查询都要完整遍历整片内存带宽，难以满足毫秒级高并发延迟要求。

在引入近似索引之前，必须守住两条前提：

- **度量与训练一致**：点积、余弦相似度与欧氏距离的排序并不天然等价。当且仅当所有向量完成 $L_2$ 归一化（$\|q\|_2 = \|x_i\|_2 = 1$）时，三者满足：

$$
\|q - x_i\|_2^2 = 2 - 2 q^\top x_i = 2\bigl(1 - \operatorname{cos}(q, x_i)\bigr)
$$

此时欧氏距离最小与内积/余弦最大给出严格一致的排序；若模型按未归一化内积训练，索引强行切换为余弦或欧氏距离就会扭曲候选次序。

- **近似误差与业务召回解耦**：衡量索引近似损失须使用精确搜索结果为真值基准：

$$
\operatorname{ANNRecall@K} = \frac{\bigl|\operatorname{TopK}_{\text{ANN}}(q) \cap \operatorname{TopK}_{\text{exact}}(q)\bigr|}{K}
$$

如果精确搜索就已经把正确答案排在 100 名开外，盲目加大索引搜索预算把 $\operatorname{ANNRecall@10}$ 刷到 $0.99$，依然无法把正确答案送进 Top-10——此时该换的是编码器或文档切分策略，而不是索引参数。

---

## 三类近似索引机制

近似最近邻（ANN，Approximate Nearest Neighbor）索引通过牺牲极小比例的 $\operatorname{ANNRecall@K}$，将单次查询的计算量从线性 $O(N d)$ 压到亚线性甚至对数级。主流索引沿三条正交路径切入瓶颈，并且可以按需组合 [1][2][3]：

### 倒排分区 IVF

倒排文件索引（IVF，Inverted File Index）通过离线 $k$-means 聚类将整个向量空间划分为 $n_{\text{list}}$ 个 Voronoi 分区，每条文档向量挂入最近聚类中心对应的倒排列表 [3]。查询到达时，先扫描全部 $n_{\text{list}}$ 个质心，仅挑选最近的 $n_{\text{probe}}$ 个分区展开内部距离计算。

以 $N = 10^7$、$n_{\text{list}} = 4\,096$（约 $\sqrt{N}$ 量级）、$n_{\text{probe}} = 32$ 为例：每次查询只需扫描 $4\,096$ 个质心与约 $10^7 \times (32 / 4\,096) \approx 7.8 \times 10^4$ 条候选向量，计算量压缩至精确扫描的 $0.8\%$。代价是落在分区边界附近的真实近邻可能被分到相邻桶中，需通过调大 $n_{\text{probe}}$ 换回召回率。

### 分层导航图 HNSW

分层可导航小世界图（HNSW，Hierarchical Navigable Small World）借鉴跳表（Skip List）思想，将全部向量构建成多层邻接图 [1]：顶层节点极稀疏，边跨越长距离用于快速大步逼近目标区域；越往下节点越密，最底层（Layer 0）包含全量向量与精细局部邻居。

查询从顶层入口节点出发，在高层沿贪心路径迅速跳至局部最近点，再垂直下潜至下一层继续细化，到 Layer 0 后维护大小为 `efSearch` 的动态候选优先队列完成精查。建图参数 `M`（单节点最大出度）与 `efConstruction` 决定图连通性与内存占用。HNSW 在高召回与低尾延迟上表现突出，且支持增量插入；主要代价是内存占用偏大（需同时常驻原向量与多层邻接表，通常为原向量体积的 $1.3\text{–}2.0\times$）以及高成本的逻辑删除维护。

### 乘积量化 PQ

乘积量化（PQ，Product Quantization）主攻内存与距离计算带宽瓶颈 [2]。它将 $d$ 维向量均分为 $m$ 个互不重叠的 $d/m$ 维子空间，在每个子空间内独立聚类出 $K^*$ 个码字（通常取 $K^* = 256$，恰好用 1 字节无符号整数编码），每条向量因此被压缩为长度仅 $m$ 字节的码本索引序列。

以 $d = 768$ 的 FP32 向量（每条 $3\,072$ 字节）为例，取 $m = 64$、$K^* = 256$ 时，单条向量仅占 $64$ 字节，**压缩比高达 $48\times$**（千万向量从 $30.7\text{ GB}$ 骤降至 $640\text{ MB}$）。查询时采用非对称距离计算（ADC，Asymmetric Distance Computation）：不量化查询向量 $q$，先预算出 $q$ 的 $m$ 个子段到各子空间 $256$ 个码字的查表距离（$m \times 256$ 查表），再对每条候选向量做 $m$ 次查表相加即可近似平方欧氏距离 [2]。生产海量库常将倒排与量化串联为 **IVF-PQ**，并在量化召回后用原向量做轻量重算（Refine）弥补量化误差 [3]。

| 索引类型 | 缩减对象 | 关键调优旋钮 | 内存开销 | 核心取舍 |
| --- | --- | --- | --- | --- |
| **Flat** | 无（全量精确扫描） | 无 | $1\times$ 原向量 | 召回 100%，规模受内存带宽与延迟封顶 |
| **IVF** [3] | 缩减候选扫描区域 | 簇数 $n_{\text{list}}$、探测数 $n_{\text{probe}}$ | 低（额外质心与桶索引） | 建库快、内存省，边界近邻依赖调大 $n_{\text{probe}}$ |
| **HNSW** [1] | 沿多层图跳跃缩减路径 | 出度 `M`、建图 `efConstruction`、查询 `efSearch` | 较高（原向量 + 多层图边） | 极佳 Recall–Latency 曲线，支持增量写但内存重 |
| **PQ** [2] | 有损压缩单条向量表示 | 子空间数 $m$、码本大小 $K^*$ | 极低（常见 $16\times\text{–}64\times$ 压缩） | 大幅压低内存，引入量化误差，常与 IVF 组合并配重算 |

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 336" role="img" aria-labelledby="vr-t-ann vr-d-ann">
			<title id="vr-t-ann">HNSW 分层导航图跳跃路径与 IVF 倒排分区加 PQ 乘积量化机理对比</title>
			<desc id="vr-d-ann">左侧绘制 HNSW 三层图结构：从顶层 Layer 2 稀疏入口节点经长距跳转进入目标近域，垂直下潜至 Layer 1 与全量密集的 Layer 0，通过 efSearch 优先队列锁定查询 q 的近邻；右侧上方绘制 IVF 将平面切分为五个 Voronoi 聚类单元，查询时仅探测距 q 最近的 2 个高亮簇并跳过其余灰簇；右侧下方展示 PQ 将 768 维浮点向量切为 m 个子段并分别映射为 1 字节码字编号实现 48 倍压缩。</desc>
			<defs>
				<marker id="vr-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="vr-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="vr-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="430" height="304" rx="10"/>
			<text class="t-kicker t-model" x="34" y="40">HNSW · 多层跳表图由粗到细导航</text>
			<polygon class="card-soft" points="58,64 416,64 388,114 30,114"/>
			<text class="t-xs t-mono t-m" x="42" y="84">Layer 2</text>
			<text class="t-xs t-m" x="394" y="84" text-anchor="end">长距稀疏跳</text>
			<polygon class="card-soft" points="58,136 416,136 388,190 30,190"/>
			<text class="t-xs t-mono t-m" x="42" y="156">Layer 1</text>
			<text class="t-xs t-m" x="394" y="156" text-anchor="end">中程收敛</text>
			<polygon class="card-soft" points="58,212 416,212 388,274 30,274"/>
			<text class="t-xs t-mono t-b t-ink" x="42" y="232">Layer 0</text>
			<text class="t-xs t-m" x="394" y="232" text-anchor="end">全量局部精查</text>
			<line class="ln-soft" x1="112" y1="92" x2="294" y2="92"/>
			<path class="ln-ok" d="M118 92 H284" marker-end="url(#vr-ah-ok)"/>
			<path class="ln-model dash" d="M294 98 V158" marker-end="url(#vr-ah-mod)"/>
			<line class="ln-soft" x1="128" y1="166" x2="210" y2="166"/>
			<line class="ln-soft" x1="210" y1="166" x2="294" y2="166"/>
			<path class="ln-ok" d="M288 166 L236 168" marker-end="url(#vr-ah-ok)"/>
			<path class="ln-model dash" d="M226 174 V234" marker-end="url(#vr-ah-mod)"/>
			<line class="ln-soft" x1="100" y1="246" x2="162" y2="246"/>
			<line class="ln-soft" x1="162" y1="246" x2="226" y2="246"/>
			<line class="ln-soft" x1="226" y1="246" x2="314" y2="246"/>
			<line class="ln-soft" x1="226" y1="246" x2="270" y2="262"/>
			<path class="ln-ok" d="M232 248 L260 258" marker-end="url(#vr-ah-ok)"/>
			<circle class="r-user" cx="112" cy="92" r="7"/><text class="t-xs t-user t-b" x="112" y="79" text-anchor="middle">入口</text>
			<circle class="r-model" cx="294" cy="92" r="7"/>
			<circle class="tok-muted" cx="128" cy="166" r="6"/>
			<circle class="r-model" cx="226" cy="166" r="7"/>
			<circle class="r-model" cx="294" cy="166" r="6"/>
			<circle class="tok-muted" cx="100" cy="246" r="5"/>
			<circle class="tok-muted" cx="162" cy="246" r="5"/>
			<circle class="r-model" cx="226" cy="246" r="6"/>
			<circle class="tok-muted" cx="314" cy="246" r="5"/>
			<circle class="r-ok" cx="270" cy="262" r="8"/><text class="t-xs t-b t-ok" x="294" y="266">近邻 q*</text>
			<text class="t-xs t-m" x="34" y="302">控制旋钮：出度 M、建图 efConstruction、查询 efSearch</text>
			<rect class="zone" x="468" y="16" width="436" height="178" rx="10"/>
			<text class="t-kicker t-ctx" x="486" y="40">IVF · Voronoi 倒排分区（仅扫 n_probe 桶）</text>
			<rect class="tok-muted" x="486" y="54" width="128" height="114" rx="6"/>
			<rect class="r-ctx-hi" x="620" y="54" width="132" height="114" rx="6"/>
			<rect class="r-ctx" x="758" y="54" width="128" height="114" rx="6"/>
			<text class="t-xs t-m" x="550" y="74" text-anchor="middle">簇 c₁ · 跳过</text>
			<text class="t-xs t-b t-ctx" x="686" y="74" text-anchor="middle">簇 c₂ · 探测 ✓</text>
			<text class="t-xs t-b t-ctx" x="822" y="74" text-anchor="middle">簇 c₃ · 探测 ✓</text>
			<circle class="f-mut" cx="550" cy="116" r="5"/>
			<circle class="f-in" cx="686" cy="112" r="5"/>
			<circle class="f-in" cx="822" cy="118" r="5"/>
			<circle class="r-user" cx="732" cy="134" r="8"/><text class="t-xs t-b t-user" x="732" y="138" text-anchor="middle">q</text>
			<text class="t-xs t-m" x="686" y="158" text-anchor="middle">近界跨桶靠 n_probe 兜底</text>
			<rect class="zone" x="468" y="206" width="436" height="114" rx="10"/>
			<text class="t-kicker t-exec" x="486" y="230">PQ · 乘积量化（768d FP32 → 64 字节码字）</text>
			<rect class="tok" x="486" y="244" width="78" height="28" rx="4"/><text class="t-xs t-mono t-ink" x="525" y="262" text-anchor="middle">段 1 (12d)</text>
			<rect class="tok" x="570" y="244" width="78" height="28" rx="4"/><text class="t-xs t-mono t-ink" x="609" y="262" text-anchor="middle">段 2 (12d)</text>
			<text class="t-xs t-m" x="664" y="262" text-anchor="middle">···</text>
			<rect class="tok" x="680" y="244" width="84" height="28" rx="4"/><text class="t-xs t-mono t-ink" x="722" y="262" text-anchor="middle">段 64 (12d)</text>
			<path class="ln-ctx" d="M768 258 H798" marker-end="url(#vr-ah-ctx)"/>
			<rect class="r-exec" x="802" y="242" width="84" height="32" rx="5"/><text class="t-xs t-mono t-b t-exec" x="844" y="262" text-anchor="middle">64 Bytes</text>
			<text class="t-xs t-m" x="486" y="302">每段映射至 256 码本的 1 字节 ID，查询做 ADC 查表累加</text>
		</svg>
	</div>
	<figcaption>示意：HNSW 借多层图压缩遍历路径，IVF 借聚类分区跳过无关桶，PQ 借子空间码本压缩存储与带宽，三者可按需组合。</figcaption>
</figure>

---

## 过滤与混合重排

### 过滤与增量更新

真实业务检索极少在全库无条件裸搜，几乎总附带租户隔离、文档权限（ACL）、时间范围或语种条件。过滤放置的位置直接决定召回与延迟：

- **后过滤（Post-filtering）**：先取全局 ANN Top-$K$ 再按权限裁掉越权项。当租户可见文档仅占全库 $2\%$ 时，先取全局 Top-20 过滤后极可能一条不剩。
- **预过滤（Pre-filtering）**：先用倒排或位图筛出合法文档集合再算向量距离。若过滤后仅剩几千条，直接退回精确暴力扫描反而比走图索引更快；若合法集合仍有数百万条，则需依赖支持过滤感知的图遍历。
- **索引内过滤（Filtered Traversal）**：在 HNSW 图游走或 IVF 扫桶时同步检查位图，跳过不满足条件的节点并动态扩展探索宽度。

生产索引还须写明**数据新鲜度与更新规则**：新文档写入到可检索的延迟窗口、文档删除与权限撤销的即时生效保障（严禁只删原文展示却残留可召回向量）、以及嵌入模型版本升级时的双写与无缝切库方案。

### RRF 与两阶段重排

稠密向量擅长捕捉同义改写与语义意图，却对精确工单号、报错码、专有名词和罕见缩略词天然钝感；稀疏词法检索（如 BM25 [4]）恰好在精确词项匹配上稳如磐石，但无法跨越词汇鸿沟。生产检索因此普遍采用**稠密 + 稀疏双路并行召回**，再用倒数排名融合（RRF，Reciprocal Rank Fusion）合并两路候选 [5]：

$$
\operatorname{RRF}(d) = \sum_{r \in \mathcal{R}} \frac{1}{k_0 + \operatorname{rank}_r(d)}
$$

其中 $\mathcal{R}$ 为参与融合的检索路集合，$\operatorname{rank}_r(d) \ge 1$ 为文档 $d$ 在第 $r$ 路结果中的排名，平滑常数通常取 $k_0 = 60$。RRF 只消费各路排名而不依赖原始分数尺度，绕开了余弦分（$[0, 1]$）与 BM25 分（无上界）之间脆弱的线性加权校准。

取 $k_0 = 60$ 算一组对比：文档 A 在稠密路排第 1、在 BM25 路排第 10，其融合得分为 $\frac{1}{61} + \frac{1}{70} \approx 0.0307$；文档 B 在两路均排第 2，融合得分为 $\frac{1}{62} + \frac{1}{62} \approx 0.0323$。双路一致看好的文档 B 自然反超单路尖峰文档 A。

融合产出 Top-50 至 Top-200 候选后，系统进入高精度的重排阶段：可选延迟交互模型（ColBERT [6]）做词元级 MaxSim 匹配，或交由交叉编码器（Cross-encoder [7]）将查询与每篇候选文档拼接后运行联合自注意力，逐一输出精细相关性分并截出最终 Top-$K$ 交给下游应用或生成模型。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 274" role="img" aria-labelledby="vr-t-pipe vr-d-pipe">
			<title id="vr-t-pipe">稠密与稀疏双路混合召回、RRF 排名融合与重排漏斗流水线</title>
			<desc id="vr-d-pipe">左侧查询与权限条件分叉进入上下两条并行召回轨：上轨经查询编码器在千万级 ANN 向量库带权限过滤召回 Top-100；下轨经分词在 BM25 倒排索引召回 Top-100；两路汇入中央 RRF 融合器按 1/(60+rank) 合并去重至 Top-50，再送入交叉编码器联合注意力精排，最终输出 Top-10 证据，下方以漏斗读数直观展现候选集从千万级压缩至十条的逐级计算分配。</desc>
			<defs>
				<marker id="vr-p-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="vr-p-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="vr-p-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
				<marker id="vr-p-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-user" x="24" y="26">HYBRID RETRIEVAL &amp; RERANK · 候选集漏斗：10⁷ → 100 → 50 → 10</text>
			<path class="ln-ctx" d="M132 126 C164 126 164 82 194 82" marker-end="url(#vr-p-ctx)"/>
			<path class="ln" d="M132 146 C164 146 164 190 194 190" marker-end="url(#vr-p-ah)"/>
			<path class="ln-ctx" d="M446 82 C480 82 480 124 510 124" marker-end="url(#vr-p-ctx)"/>
			<path class="ln" d="M446 190 C480 190 480 148 510 148" marker-end="url(#vr-p-ah)"/>
			<path class="ln-obs" d="M622 136 H660" marker-end="url(#vr-p-obs)"/>
			<path class="ln-ok" d="M792 136 H824" marker-end="url(#vr-p-ok)"/>
			<rect class="r-user" x="24" y="98" width="106" height="76" rx="9"/>
			<text class="t-xs t-b t-user" x="77" y="128" text-anchor="middle">在线查询 q</text>
			<text class="t-xs t-m" x="77" y="148" text-anchor="middle">+ 租户 / ACL</text>
			<text class="t-xs t-m" x="77" y="164" text-anchor="middle">过滤条件</text>
			<rect class="r-ctx" x="198" y="48" width="246" height="68" rx="9"/>
			<text class="t-xs t-b t-ctx" x="216" y="72">稠密路 · 编码器 + ANN 索引</text>
			<text class="t-xs t-m" x="216" y="92">语义改写匹配 · 带权限过滤</text>
			<text class="t-xs t-mono t-ctx" x="430" y="106" text-anchor="end">Top-100</text>
			<rect class="card" x="198" y="156" width="246" height="68" rx="9"/>
			<text class="t-xs t-b t-ink" x="216" y="180">稀疏路 · 分词 + BM25 倒排</text>
			<text class="t-xs t-m" x="216" y="200">精确编号、代码与专有名词</text>
			<text class="t-xs t-mono t-m" x="430" y="214" text-anchor="end">Top-100</text>
			<rect class="r-obs" x="514" y="94" width="106" height="84" rx="9"/>
			<text class="t-xs t-b t-obs" x="567" y="120" text-anchor="middle">RRF 融合</text>
			<text class="t-xs t-mono t-m" x="567" y="140" text-anchor="middle">1/(60+rank)</text>
			<text class="t-xs t-obs" x="567" y="162" text-anchor="middle">去重 Top-50</text>
			<rect class="r-model" x="664" y="94" width="126" height="84" rx="9"/>
			<text class="t-xs t-b t-model" x="727" y="120" text-anchor="middle">重排精算</text>
			<text class="t-xs t-m" x="727" y="140" text-anchor="middle">Cross-encoder</text>
			<text class="t-xs t-m" x="727" y="160" text-anchor="middle">联合注意力打分</text>
			<rect class="r-ok" x="828" y="102" width="68" height="68" rx="9"/>
			<text class="t-xs t-b t-ok" x="862" y="132" text-anchor="middle">Top-K</text>
			<text class="t-xs t-m" x="862" y="152" text-anchor="middle">证据</text>
			<text class="t-xs t-m" x="24" y="254">召回层追全（毫秒级亚线性扫全库），重排层追准（仅对少量候选运行高成本联合交互）</text>
		</svg>
	</div>
	<figcaption>示意：混合检索并行结合稠密语义召回与 BM25 精确词法召回，经 RRF 排名融合后再交由高成本重排器对少量候选精排。</figcaption>
</figure>

---

## 验收与故障归因

向量数据库只是承载索引与过滤的存储引擎，无法替代检索链路的分层质量治理。系统上线前必须在真实查询与向量分布上绘制 **Recall–Latency–Memory 三维折中曲线**，同时校验权限过滤零越权、增量写入与删除可见性延迟。

当线上召回出现漏检或排序异常时，应按链路层级逐段隔离定位：

| 异常现象 | 优先排查层级 | 常见根因 |
| --- | --- | --- |
| Flat 精确搜索也找不到目标文档 | 编码器、分块或语料库 | 文本嵌入领域失配、切块过长稀释局部事实、文档未入库 |
| Flat 能找到，但 ANN 漏检 | 近似索引层 | `n_probe` 或 `efSearch` 过小、PQ 量化误差过大、度量与归一化不一致 |
| ANN 候选中存在，最终结果消失 | 过滤、融合或重排层 | 后过滤选择率过低、权限元数据陈旧、重排模型截断过短 |
| 离线评测高分，线上查询失效 | 版本对齐与新鲜度层 | 查询与文档编码器版本漂移、线上短查询/错别字分布未覆盖 |
| 最终生成回答缺少依据 | 下游拼装与生成层 | 证据排序靠后被上下文截断或生成模型幻觉，不应一律归咎于召回 |

---

## 参考文献

- [1] [Malkov & Yashunin (2020) · Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs](https://arxiv.org/abs/1603.09320)：提出 HNSW 分层邻接图索引算法及建图、检索复杂度分析。
- [2] [Jégou, Douze & Schmid (2011) · Product Quantization for Nearest Neighbor Search](https://inria.hal.science/inria-00514462)：提出乘积量化（PQ）与非对称距离计算（ADC），奠定高维向量紧致压缩基础。
- [3] [Johnson, Douze & Jégou (2019) · Billion-scale Similarity Search with GPUs](https://arxiv.org/abs/1702.08734)：FAISS 论文，系统阐述十亿级向量下 IVF、PQ 与 IVF-PQ 的组合索引与硬件加速设计。
- [4] [Robertson & Zaragoza (2009) · The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)：权威综述概率检索框架与 BM25 词频饱和、文档长度归一化机制。
- [5] [Cormack, Clarke & Buettcher (2009) · Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)：提出无须分数尺度校准的倒数排名融合（RRF）算法。
- [6] [Khattab & Zaharia (2020) · ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](https://arxiv.org/abs/2004.12832)：提出词元级延迟交互重排架构，弥合双编码器召回与交叉编码器精排之间的延迟鸿沟。
- [7] [Nogueira & Cho (2019) · Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085)：确立基于双向 Transformer 交叉编码器的第二阶段文档精排范式。
