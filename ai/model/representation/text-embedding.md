---
pageClass: cs-article
---

# 文本嵌入

文本嵌入模型将任意长度的查询、句子或文档压缩为固定维度的稠密向量，使大规模语义检索、聚类与去重可以归约成高效的向量内积计算，而不必在线逐对运行昂贵的深度交互网络 [1][2]。与静态词向量不同，文本嵌入直接以整句或段落的语义匹配关系为监督对象，空间几何完全由编码结构、池化读出与对比学习目标共同决定。

---

## 双编码器与池化

面向检索的文本嵌入普遍采用双编码器（Bi-encoder / Dual Encoder）架构：查询 $x_q$ 与文档 $x_d$ 分别经编码器 $f_\theta$ 与 $g_\phi$ 映射为 $d$ 维向量，再用点积或余弦相似度打分 [1][2]：

$$
q = f_\theta(x_q) \in \mathbb{R}^d,
\qquad
d_{\text{vec}} = g_\phi(x_d) \in \mathbb{R}^d,
\qquad
s(q, d_{\text{vec}}) = q^\top d_{\text{vec}}
$$

这一解耦设计允许离线提前计算并索引数千万篇文档向量，在线阶段只需编码一条查询并检索近邻。$f_\theta$ 与 $g_\phi$ 可以共享权重，也可以在非对称搜索（短查询配长文档）中分别参数化，或通过给查询与文档前置不同任务指令提示来区分角色。

编码器主干输出逐位置隐藏状态矩阵 $H = [h_1, \ldots, h_n] \in \mathbb{R}^{n \times d_h}$，将其压成单个序列向量主要有三种池化方式：

- **均值池化**（Mean Pooling）：对所有非填充有效位置 $m_i \in \{0, 1\}$ 取算术平均 $v = \frac{\sum_{i=1}^n m_i h_i}{\sum_{i=1}^n m_i}$，在双向编码器上通常比单取首位置更稳健 [1]。
- **特殊聚合位**（`[CLS]` 或末位 Token）：双向模型取句首 `[CLS]` 向量，因果自回归（Decoder-only）主干由于只有最末位置能看见左侧全部词元，普遍取最后一个有效 Token 或专用 `<EOS>` 位置的隐藏状态。
- **分段聚合**：超过模型最大上下文窗口的长文档按语义边界切块分别编码，保留块级向量用于召回，避免强行把整篇长文压进单一向量造成细节稀释。

未经匹配目标微调的预训练语言模型隐藏状态（即使做均值池化）并不适合直接检索：掩码语言模型或下一词预测只约束局部词分布，未约束整句向量在超球面上均匀分布 [1][3]。

---

## InfoNCE 与负例

### 批内对比矩阵

现代文本嵌入的核心训练目标是 InfoNCE 对比损失 [2][4]。给定一个包含 $B$ 对正样本的批次 $\{(q_i, d_i^+)\}_{i=1}^{B}$，将同批次内其他查询对应的文档 $d_j^+$（$j \ne i$）视作批内负例（In-batch Negatives），查询到文档方向的单向损失为：

$$
\mathcal{L}_{q \to d} = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{\exp\!\bigl(s(q_i, d_i^+) / \tau\bigr)}{\sum_{j=1}^{B} \exp\!\bigl(s(q_i, d_j^+) / \tau\bigr)}
$$

其中 $\tau > 0$ 为温度系数，用于缩放余弦相似度（通常位于 $[-1, 1]$）并控制 Softmax 分布的尖锐程度。温度越小，损失越集中在得分偏高的困难负例上；对称匹配任务还会叠加文档到查询方向的 $\mathcal{L}_{d \to q}$。

以 $B = 3$ 的具体批次为例，设除以温度 $\tau$ 后的相似度矩阵 $S$ 为：

$$
S =
\begin{bmatrix}
3.0 & 1.0 & 0.0 \\
0.4 & 2.5 & 1.0 \\
0.2 & 0.5 & 2.0
\end{bmatrix}
$$

对角线元素为正例得分。查询 $q_1$ 正确匹配 $d_1^+$ 的 Softmax 概率与单样本损失为：

$$
P(d_1^+ \mid q_1) = \frac{e^{3.0}}{e^{3.0} + e^{1.0} + e^{0.0}} \approx 0.844,
\qquad
\ell_1 = -\log 0.844 \approx 0.170
$$

此时若引入一条主题极为相近但不能回答问题的困难负例 $d_2$，使其缩放得分从 $1.0$ 升至 $2.8$，则 $P(d_1^+ \mid q_1)$ 骤降至 $\frac{e^{3.0}}{e^{3.0} + e^{2.8} + e^{0.0}} \approx 0.532$，损失飙升至 $\ell_1 \approx 0.631$，梯度会强力把 $q_1$ 与 $d_2$ 推开。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 330" role="img" aria-labelledby="te-t-infonce te-d-infonce">
			<title id="te-t-infonce">双编码器 InfoNCE 对比学习与批内及难负例相似度矩阵</title>
			<desc id="te-d-infonce">左侧查询塔与文档塔分别独立编码查询向量 q1 至 q3、正文档 d1+ 至 d3+ 及挖掘出的难负例 d1-；中间展示温度缩放后的 3×4 相似度矩阵，绿色对角线代表正样本对，弱灰格代表批内随机负例，右侧赤陶红高亮格代表得分 2.8 的高混淆难负例；右侧汇总逐行 Softmax 与 InfoNCE 梯度方向，拉高对角线并重点推开高分难负例。</desc>
			<defs>
				<marker id="te-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="te-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="te-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-user" x="24" y="28">DUAL ENCODERS · 独立编码</text>
			<text class="t-kicker t-model" x="292" y="28">SIMILARITY MATRIX · s(q, d) / τ</text>
			<text class="t-kicker t-ok" x="668" y="28">INFONCE GRADIENT</text>
			<path class="ln" d="M224 128 H286" marker-end="url(#te-ah)"/>
			<path class="ln" d="M224 238 C256 238 256 178 286 178" marker-end="url(#te-ah)"/>
			<path class="ln-ok" d="M612 116 H664" marker-end="url(#te-ah-ok)"/>
			<path class="ln-bd" d="M612 192 H664" marker-end="url(#te-ah-bd)"/>
			<rect class="r-user" x="24" y="54" width="198" height="104" rx="9"/>
			<text class="t-s t-b t-user" x="42" y="78">查询编码器 f_θ</text>
			<text class="t-xs t-m" x="42" y="98">池化 + L₂ 归一化</text>
			<rect class="tok" x="42" y="112" width="46" height="30" rx="4"/><text class="t-xs t-mono t-ink" x="65" y="131" text-anchor="middle">q₁</text>
			<rect class="tok" x="96" y="112" width="46" height="30" rx="4"/><text class="t-xs t-mono t-ink" x="119" y="131" text-anchor="middle">q₂</text>
			<rect class="tok" x="150" y="112" width="46" height="30" rx="4"/><text class="t-xs t-mono t-ink" x="173" y="131" text-anchor="middle">q₃</text>
			<rect class="r-ctx" x="24" y="182" width="198" height="108" rx="9"/>
			<text class="t-s t-b t-ctx" x="42" y="206">文档编码器 g_φ</text>
			<text class="t-xs t-m" x="42" y="226">正文档 + 挖掘难负例</text>
			<rect class="tok-ok" x="42" y="242" width="38" height="30" rx="4"/><text class="t-xs t-mono t-ok" x="61" y="261" text-anchor="middle">d₁⁺</text>
			<rect class="tok-ok" x="85" y="242" width="38" height="30" rx="4"/><text class="t-xs t-mono t-ok" x="104" y="261" text-anchor="middle">d₂⁺</text>
			<rect class="tok-ok" x="128" y="242" width="38" height="30" rx="4"/><text class="t-xs t-mono t-ok" x="147" y="261" text-anchor="middle">d₃⁺</text>
			<rect class="tok-bd" x="171" y="242" width="38" height="30" rx="4"/><text class="t-xs t-mono t-bd" x="190" y="261" text-anchor="middle">d₁⁻</text>
			<rect class="zone" x="292" y="54" width="318" height="236" rx="9"/>
			<text class="t-xs t-mono t-ok t-b" x="372" y="80" text-anchor="middle">d₁⁺</text>
			<text class="t-xs t-mono t-ok t-b" x="434" y="80" text-anchor="middle">d₂⁺</text>
			<text class="t-xs t-mono t-ok t-b" x="496" y="80" text-anchor="middle">d₃⁺</text>
			<text class="t-xs t-mono t-bd t-b" x="562" y="80" text-anchor="middle">d₁⁻ 难负</text>
			<text class="t-xs t-mono t-b t-ink" x="318" y="120" text-anchor="middle">q₁</text>
			<rect class="r-ok" x="344" y="96" width="56" height="40" rx="5"/><text class="t-xs t-mono t-b t-ok" x="372" y="120" text-anchor="middle">3.0</text>
			<rect class="tok-muted" x="406" y="96" width="56" height="40" rx="5"/><text class="t-xs t-mono t-m" x="434" y="120" text-anchor="middle">1.0</text>
			<rect class="tok-muted" x="468" y="96" width="56" height="40" rx="5"/><text class="t-xs t-mono t-m" x="496" y="120" text-anchor="middle">0.0</text>
			<rect class="r-bd" x="530" y="96" width="64" height="40" rx="5"/><text class="t-xs t-mono t-b t-bd" x="562" y="120" text-anchor="middle">2.8 !</text>
			<text class="t-xs t-mono t-b t-ink" x="318" y="170" text-anchor="middle">q₂</text>
			<rect class="tok-muted" x="344" y="146" width="56" height="40" rx="5"/><text class="t-xs t-mono t-m" x="372" y="170" text-anchor="middle">0.4</text>
			<rect class="r-ok" x="406" y="146" width="56" height="40" rx="5"/><text class="t-xs t-mono t-b t-ok" x="434" y="170" text-anchor="middle">2.5</text>
			<rect class="tok-muted" x="468" y="146" width="56" height="40" rx="5"/><text class="t-xs t-mono t-m" x="496" y="170" text-anchor="middle">1.0</text>
			<rect class="tok-muted" x="530" y="146" width="64" height="40" rx="5"/><text class="t-xs t-mono t-m" x="562" y="170" text-anchor="middle">0.3</text>
			<text class="t-xs t-mono t-b t-ink" x="318" y="220" text-anchor="middle">q₃</text>
			<rect class="tok-muted" x="344" y="196" width="56" height="40" rx="5"/><text class="t-xs t-mono t-m" x="372" y="220" text-anchor="middle">0.2</text>
			<rect class="tok-muted" x="406" y="196" width="56" height="40" rx="5"/><text class="t-xs t-mono t-m" x="434" y="220" text-anchor="middle">0.5</text>
			<rect class="r-ok" x="468" y="196" width="56" height="40" rx="5"/><text class="t-xs t-mono t-b t-ok" x="496" y="220" text-anchor="middle">2.0</text>
			<rect class="tok-muted" x="530" y="196" width="64" height="40" rx="5"/><text class="t-xs t-mono t-m" x="562" y="220" text-anchor="middle">0.6</text>
			<text class="t-xs t-m" x="451" y="268" text-anchor="middle">逐行 Softmax：每行仅对角线为正例，其余列为负例</text>
			<rect class="r-ok" x="668" y="72" width="228" height="84" rx="9"/>
			<text class="t-xs t-b t-ok" x="686" y="96">拉近正样本对（对角线）</text>
			<text class="t-xs t-m" x="686" y="118">提高 s(qᵢ, dᵢ⁺) / τ</text>
			<text class="t-xs t-m" x="686" y="138">巩固语义对齐（Alignment）</text>
			<rect class="r-bd-soft" x="668" y="172" width="228" height="106" rx="9"/>
			<text class="t-xs t-b t-bd" x="686" y="196">推开高分难负例（边界塑形）</text>
			<text class="t-xs t-m" x="686" y="218">高分负例贡献主要梯度</text>
			<text class="t-xs t-m" x="686" y="238">维持超球面均匀（Uniformity）</text>
			<text class="t-xs t-wn" x="686" y="260">需过滤假负例防止空间撕裂</text>
		</svg>
	</div>
	<figcaption>示意：双编码器离线可独立编码，训练期通过批内与难负例构成相似度矩阵，InfoNCE 拉高对角正例并重点压低高分难负例。</figcaption>
</figure>

### 批内与难负例

对比学习对样本质量高度敏感，不同负例来源塑造的决策边界差异巨大：

- **批内随机负例**（In-batch Negatives）：零额外编码成本，通过跨卡汇总（Cross-device All-gather）可把批次负例扩展到数千乃至数万条 [2]。但其绝大多数与查询主题毫无交集，训练中后期很快饱和，无法教模型区分细微事实差异。
- **词面难负例**（BM25 Hard Negatives）：用传统关键词检索召回高词面重叠却不含答案的段落 [2]。能有效迫使模型超越关键词匹配，但如果只用词面负例，模型也可能反向学会刻意躲避关键词重合。
- **稠密难负例与假负例清洗**：用上一轮训练好的双编码器召回高相似度候选，再借助交叉编码器（Cross-encoder）或大模型打分剔除实际能回答查询的候选，防止把未标注的正确文档误当作负例（False Negatives）。一旦假负例大量混入，梯度会把语义等价的文本强行拆散，直接损害召回率。
- **无监督构造视图**：在缺乏成对标注时，SimCSE 将同一句话两次送入带独立随机丢弃（Dropout）的编码器，以同一句子的两个微扰表示互作正对、同批其他句子作负例，低成本改善句向量空间的均匀度 [3]。

---

## Matryoshka 嵌套截断

高维文本嵌入（如 1024 维或 3072 维）带来成倍的向量索引内存与检索带宽开销。如果对普通训练得到的向量事后直接截取前 128 维，精度往往断崖式下跌，因为标准对比损失把语义信息均匀摊平在了全部维度上。

俄罗斯套娃表示学习（MRL，Matryoshka Representation Learning）在训练阶段直接把嵌套截断写进目标函数 [5]。选定一组由粗到细的前缀维度集合 $\mathcal{M} = \{m_1, m_2, \ldots, m_L\}$（例如 $\{64, 128, 256, 512, 1024\}$），对每个前缀切片 $q_{1:m}, d_{1:m}$ 同步计算 InfoNCE 损失并加权求和：

$$
\mathcal{L}_{\text{MRL}} = \sum_{m \in \mathcal{M}} c_m \, \mathcal{L}_{\text{InfoNCE}}\!\left(\operatorname{norm}(q_{1:m}),\; \operatorname{norm}(d_{1:m})\right)
$$

其中 $c_m > 0$ 为各粒度权重（常取等权 $c_m = 1$）。这一嵌套监督迫使编码器按信息熵从高到低排布特征：**最靠前的小维前缀承载粗粒度主干语义，靠后的维度逐步补充细粒度区分细节。**

以 1024 维 FP16 向量库（1000 万篇文档）为例：全维存储约占 20.48 GB；推理或建库时无需重新训练模型，只需截取前 256 维并重新执行一次 $L_2$ 归一化，内存立即降至 5.12 GB（压缩 $4\times$），且支持先用 128 维做高速初筛、再用 1024 维对少量候选重算精确得分的两级检索 [5]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 264" role="img" aria-labelledby="te-t-mrl te-d-mrl">
			<title id="te-t-mrl">Matryoshka 嵌套多粒度前缀监督与推理按需截断示意</title>
			<desc id="te-d-mrl">左侧展示单条 1024 维嵌入向量按 64、128、256、1024 维嵌套切分，上方多条同步分支将每一级前缀分别送入 InfoNCE 损失迫使核心语义前移；右侧展示部署阶段无需重训模型，直接截取目标前缀并重新 L2 归一化，以 1/4 至 1/8 内存换取高速近似召回。</desc>
			<defs>
				<marker id="te-m-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="te-m-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-model" x="24" y="28">TRAINING · 多尺度嵌套前缀同步施加 InfoNCE 损失</text>
			<text class="t-kicker t-ok" x="612" y="28">INFERENCE · 零重训按需截断</text>
			<line class="ln-soft dash" x1="586" y1="20" x2="586" y2="246"/>
			<path class="ln-ok" d="M556 176 H610" marker-end="url(#te-m-ok)"/>
			<rect class="r-ok" x="24" y="150" width="96" height="52" rx="5"/>
			<text class="t-xs t-mono t-b t-ok" x="72" y="174" text-anchor="middle">1..64</text>
			<text class="t-xs t-m" x="72" y="192" text-anchor="middle">核心主干</text>
			<rect class="r-ctx-hi" x="122" y="150" width="96" height="52" rx="5"/>
			<text class="t-xs t-mono t-b t-ctx" x="170" y="174" text-anchor="middle">65..128</text>
			<text class="t-xs t-m" x="170" y="192" text-anchor="middle">主题细化</text>
			<rect class="r-ctx" x="220" y="150" width="132" height="52" rx="5"/>
			<text class="t-xs t-mono t-b t-ink" x="286" y="174" text-anchor="middle">129..256</text>
			<text class="t-xs t-m" x="286" y="192" text-anchor="middle">领域边界</text>
			<rect class="r-model" x="354" y="150" width="198" height="52" rx="5"/>
			<text class="t-xs t-mono t-b t-model" x="453" y="174" text-anchor="middle">257..1024</text>
			<text class="t-xs t-m" x="453" y="192" text-anchor="middle">长尾与细微语义补充</text>
			<path class="ln-ok" d="M24 136 V126 H120 V136"/>
			<text class="t-xs t-mono t-b t-ok" x="72" y="118" text-anchor="middle">L_64</text>
			<path class="ln-ctx" d="M24 106 V96 H218 V106"/>
			<text class="t-xs t-mono t-b t-ctx" x="121" y="88" text-anchor="middle">L_128</text>
			<path class="ln" d="M24 76 V66 H352 V76"/>
			<text class="t-xs t-mono t-b t-ink" x="188" y="58" text-anchor="middle">L_256</text>
			<path class="ln-model" d="M24 214 V226 H552 V214"/>
			<text class="t-xs t-mono t-b t-model" x="288" y="244" text-anchor="middle">L_MRL = L_64 + L_128 + L_256 + L_1024（完整维度）</text>
			<rect class="card" x="614" y="56" width="262" height="60" rx="8"/>
			<text class="t-xs t-b t-ok" x="632" y="80">高速低存档 · 切前 128 维</text>
			<text class="t-xs t-m" x="632" y="102">存储减至 1/8 · 必须重新 L₂ 归一化</text>
			<rect class="card" x="614" y="130" width="262" height="60" rx="8"/>
			<text class="t-xs t-b t-ctx" x="632" y="154">平衡档 · 切前 256 维</text>
			<text class="t-xs t-m" x="632" y="176">存储减至 1/4 · 召回损失极小</text>
			<rect class="r-obs" x="614" y="204" width="262" height="40" rx="8"/>
			<text class="t-xs t-b t-obs" x="745" y="228" text-anchor="middle">两级漏斗：128 维初筛 → 1024 维重算</text>
		</svg>
	</div>
	<figcaption>示意：Matryoshka 训练把粗到细的语义按前缀顺序排布，部署时可直接切片并重新 L2 归一化以在存储与精度间弹性切换。</figcaption>
</figure>

---

## 交互粒度与边界

### 三类交互接口

把整篇文档压缩成单个向量必然损失精确词项、数字编号与局部否定关系。工程上不是无限拉大单向量维度，而是按召回与精排阶段切换不同交互接口 [6]：

延迟交互（Late Interaction，代表作 ColBERT）保留查询的 $m$ 个与文档的 $n$ 个经投影并 $L_2$ 归一化的词元向量，打分时对每个查询词元在文档中找最大内积再求和（MaxSim） [6]：

$$
s_{\text{late}}(q, d) = \sum_{i=1}^{m} \max_{1 \le j \le n} q_i^\top d_j
$$

三种架构的离线存储与交互代价构成清晰阶梯：

| 架构接口 | 离线可预存内容 | 查询与文档交互时机 | 主要工程代价 |
| --- | --- | --- | --- |
| **单向量双编码器** [1][2] | 每篇文档 1 条 $d$ 维向量 | 仅在最终单次点积时交互 | 强信息压缩瓶颈，易丢局部事实与精确词项 |
| **延迟交互**（MaxSim） [6] | 每篇文档 $n$ 条低维词元向量 | 逐词元最大相似度聚合 | 存储膨胀 $n$ 倍，需专用多向量索引压缩 |
| **交叉编码器**（Cross-encoder） | 无法预存独立文档向量 | 拼接后在网络内部全程联合自注意力 | 每个候选对都须完整前向，仅适合少量候选精排 |

### 代表方法对比

Sentence-BERT、DPR、SimCSE 与 ColBERT 分别改写了文本表示的不同维度，并非简单的单线替代关系：

| 代表工作 | 解决的核心痛点 | 监督信号与关键改造 | 适用边界 |
| --- | --- | --- | --- |
| **Sentence-BERT** [1] | BERT 逐对交互无法支撑海量句对检索 | 孪生网络共享权重 + 均值池化，结合 NLI 分类与回归目标 | 原始版本并非统一采用批内 InfoNCE |
| **DPR** [2] | 开放域问答需要从百万段落中快速召回证据 | 问答双编码器 + 批内负例 + BM25 难负例 | 优化的是问答证据召回，不等同于对称同义句匹配 |
| **SimCSE** [3] | 预训练句向量空间严重各向异性 | 无监督用同句双 Dropout 视图作正例；有监督引入 NLI 蕴含/矛盾对 | 无监督仍依赖隐式分布构造，未必直接最优适配长文档搜索 |
| **ColBERT** [6] | 单向量压缩损害局部词项与细粒度匹配 | 词元级投影 + MaxSim 延迟交互 | 逐词独立取最大值仍弱于全交互模型对语序与逻辑的联合推理 |

落地部署时还必须确保**任务目标与度量口径完全对齐**：语义搜索的正例是「能回答查询的证据」（主题相近却答非所问的段落是难负例），去重任务的正例是「事实等价改写」，聚类任务则允许同一主题聚拢。同时，在线查询编码器与离线文档索引必须经过兼容对齐与版本校验，并把模型版本、池化方式、截断长度与 Matryoshka 切片维度一并纳入索引元数据。

---

## 参考文献

- [1] [Reimers & Gurevych (2019) · Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://aclanthology.org/D19-1410/)：系统提出孪生双编码器架构与均值池化，解决预训练双向模型用于句向量检索的计算瓶颈。
- [2] [Karpukhin et al. (2020) · Dense Passage Retrieval for Open-Domain Question Answering](https://aclanthology.org/2020.emnlp-main.550/)：确立双编码器在开放域问答中的批内负例与 BM25 难负例训练范式。
- [3] [Gao, Yao & Chen (2021) · SimCSE: Simple Contrastive Learning of Sentence Embeddings](https://aclanthology.org/2021.emnlp-main.552/)：提出基于独立 Dropout 视图的无监督对比学习与基于 NLI 难负例的有监督句向量训练，并剖析对齐性与均匀性。
- [4] [van den Oord et al. (2018) · Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748)：形式化提出 InfoNCE 对比学习损失及其与互信息下界的理论联系。
- [5] [Kusupati et al. (2022) · Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147)：提出嵌套多前缀联合优化目标，实现单模型按需截断维度的高弹性表示。
- [6] [Khattab & Zaharia (2020) · ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](https://arxiv.org/abs/2004.12832)：提出延迟词元交互与 MaxSim 打分机制，在离线可预计算与细粒度匹配间取得平衡。
