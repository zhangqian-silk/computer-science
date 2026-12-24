---
pageClass: cs-article
---

# 多模态对齐

图像像素网格、音频波形与离散文本在原始数据结构和统计分布上截然不同。表示层的多模态对齐通过成对跨模态监督，将不同模态的独立编码器投影至同一个可度量的共享向量空间，使语义相关的跨模态内容彼此靠近，从而直接支撑文搜图、图搜文与开放词表零样本分类 [1][2]。

---

## 图像 Patch 化

在进入共享语义空间之前，连续的二维图像必须先转化为与文本相容的序列单元。视觉 Transformer（ViT，Vision Transformer）将高为 $H$、宽为 $W$、通道数为 $C$ 的输入图像按步长 $P$ 切分为不重叠的正方形图像块（Patch） [3]。当 $H$ 与 $W$ 均可被 $P$ 整除时，得到的 Patch 总数为：

$$
N = \frac{H W}{P^2}
$$

每个尺寸为 $P \times P \times C$ 的图像块展平为向量后，经可学习的线性投影映射到隐藏维度 $d$，叠加位置编码（并按需拼入一个全局 `[CLS]` 聚合位）送入 Transformer 编码器。

以标准输入 $224 \times 224$ 为例：采用 $P = 16$ 时，序列长度为 $N = 224^2 / 16^2 = 196$（加上 `[CLS]` 为 197 个 Token）；若将块边长缩小一半至 $P = 8$ 以看清微小文字或细粒物体，Patch 数会翻四倍至 $784$，标准自注意力的计算量随之暴增至原来的 $16$ 倍。音频则通常先转为梅尔频谱图再按时间帧或时频块切分。

**模态切分只完成「格式序列化」，本身不建立任何跨模态语义对应。** 让一张猫的图片与文本「一只猫」落在同一几何方向上，完全依赖后续的跨模态对齐目标。

---

## CLIP 对称对比

### 双向对比目标

CLIP（Contrastive Language-Image Pre-training）采用双塔架构：图像编码器 $f_{\text{img}}$ 与文本编码器 $f_{\text{text}}$ 各自将输入映射为全局向量，并经线性投影与 $L_2$ 归一化落到同一 $d$ 维单位超球面上 [1]：

$$
v_i = \operatorname{norm}\!\bigl(f_{\text{img}}(I_i)\bigr) \in \mathbb{R}^d,
\qquad
t_i = \operatorname{norm}\!\bigl(f_{\text{text}}(T_i)\bigr) \in \mathbb{R}^d
$$

对包含 $B$ 对图文样本的批次 $\{(I_i, T_i)\}_{i=1}^{B}$，计算所有两两组合的温度缩放余弦相似度矩阵 $S \in \mathbb{R}^{B \times B}$：

$$
S_{ij} = \frac{v_i^\top t_j}{\tau}
$$

其中 $\tau > 0$ 为可学习的温度参数（实现中常直接学习对数尺度 $\log(1/\tau)$ 并设上限防止梯度爆炸）。矩阵对角线 $(i, i)$ 是真实配对，其余 $B^2 - B$ 个非对角元素全部充当批内负例。CLIP 对矩阵同时沿「行」与「列」执行对称交叉熵对比损失 [1]：

$$
\mathcal{L}_{I \to T} = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{\exp(S_{ii})}{\sum_{j=1}^{B} \exp(S_{ij})},
\qquad
\mathcal{L}_{T \to I} = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{\exp(S_{ii})}{\sum_{j=1}^{B} \exp(S_{ji})}
$$

$$
\mathcal{L}_{\text{CLIP}} = \frac{1}{2}\left(\mathcal{L}_{I \to T} + \mathcal{L}_{T \to I}\right)
$$

取 $B = 2$ 的小算例检验：若温度缩放后的相似度矩阵为 $S = \left[\begin{smallmatrix} 2 & 0 \\ 0 & 2 \end{smallmatrix}\right]$，则图像找文本与文本找图像的正确匹配概率均为 $e^2 / (e^2 + 1) \approx 0.881$，对称损失 $\mathcal{L}_{\text{CLIP}} = -\log 0.881 \approx 0.127$。如果编码器发生坍缩把所有图文都映射到同一点（矩阵四个元素全相等），双向概率均退化为 $0.5$，损失升高至 $\log 2 \approx 0.693$——批内负例正是阻止表示坍缩的排斥力。

### 双塔与零样本

对称对比训练完成后，图像塔与文本塔彼此解耦，既可独立离线建库检索，也能直接构造**零样本分类**（Zero-shot Classification）接口：将候选类别名填入自然语言提示模板（如「一张猫的照片」「一张狗的照片」），经文本塔离线编成一组类别原型向量，推理时只需把图像向量与全部类别原型求内积并取最大值，无需为新任务额外训练固定分类头 [1]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 940 356" role="img" aria-labelledby="mm-t-clip mm-d-clip">
			<title id="mm-t-clip">CLIP 双塔图文对称对比相似度矩阵与零样本检索接口</title>
			<desc id="mm-d-clip">左侧图像编码器将三张分块后的图像映射为归一化向量 v1 至 v3，上方文本编码器将三条描述映射为归一化向量 t1 至 t3；中央 3×3 温度缩放相似度矩阵以绿色高亮对角线真实图文配对，灰色表示非对角负例，右侧与底部箭头分别标明沿行执行的图到文 Softmax 与沿列执行的文到图 Softmax 对称损失；最右侧展示推理期利用候选文本模板直接点积完成零样本分类的接口。</desc>
			<defs>
				<marker id="mm-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mm-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mm-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-model" x="238" y="26">TEXT TOWER · 文本编码器 f_text（归一化）</text>
			<text class="t-kicker t-ok" x="676" y="26">ZERO-SHOT · 零样本推理</text>
			<line class="ln-soft dash" x1="654" y1="18" x2="654" y2="338"/>
			<path class="ln-model" d="M296 84 V120" marker-end="url(#mm-ah-mod)"/>
			<path class="ln-model" d="M388 84 V120" marker-end="url(#mm-ah-mod)"/>
			<path class="ln-model" d="M480 84 V120" marker-end="url(#mm-ah-mod)"/>
			<path class="ln-ctx" d="M210 148 H246" marker-end="url(#mm-ah-ctx)"/>
			<path class="ln-ctx" d="M210 202 H246" marker-end="url(#mm-ah-ctx)"/>
			<path class="ln-ctx" d="M210 256 H246" marker-end="url(#mm-ah-ctx)"/>
			<path class="ln-ok" d="M532 148 H566" marker-end="url(#mm-ah-ok)"/>
			<path class="ln-ok" d="M296 286 V314" marker-end="url(#mm-ah-ok)"/>
			<rect class="r-model" x="252" y="42" width="88" height="40" rx="6"/><text class="t-xs t-mono t-b t-model" x="296" y="66" text-anchor="middle">t₁ 红杯子</text>
			<rect class="r-model" x="344" y="42" width="88" height="40" rx="6"/><text class="t-xs t-mono t-b t-model" x="388" y="66" text-anchor="middle">t₂ 蓝杯子</text>
			<rect class="r-model" x="436" y="42" width="88" height="40" rx="6"/><text class="t-xs t-mono t-b t-model" x="480" y="66" text-anchor="middle">t₃ 黑猫</text>
			<rect class="zone" x="20" y="102" width="188" height="196" rx="9"/>
			<text class="t-kicker t-ctx" x="34" y="122">IMAGE TOWER</text>
			<rect class="r-ctx" x="34" y="132" width="160" height="34" rx="5"/><text class="t-xs t-mono t-b t-ctx" x="114" y="153" text-anchor="middle">v₁ ← Patch(I₁)</text>
			<rect class="r-ctx" x="34" y="184" width="160" height="34" rx="5"/><text class="t-xs t-mono t-b t-ctx" x="114" y="205" text-anchor="middle">v₂ ← Patch(I₂)</text>
			<rect class="r-ctx" x="34" y="238" width="160" height="34" rx="5"/><text class="t-xs t-mono t-b t-ctx" x="114" y="259" text-anchor="middle">v₃ ← Patch(I₃)</text>
			<rect class="r-ok" x="252" y="126" width="88" height="44" rx="5"/><text class="t-xs t-mono t-b t-ok" x="296" y="152" text-anchor="middle">v₁ᵀt₁ / τ</text>
			<rect class="tok-muted" x="344" y="126" width="88" height="44" rx="5"/><text class="t-xs t-mono t-m" x="388" y="152" text-anchor="middle">v₁ᵀt₂ / τ</text>
			<rect class="tok-muted" x="436" y="126" width="88" height="44" rx="5"/><text class="t-xs t-mono t-m" x="480" y="152" text-anchor="middle">v₁ᵀt₃ / τ</text>
			<rect class="tok-muted" x="252" y="180" width="88" height="44" rx="5"/><text class="t-xs t-mono t-m" x="296" y="206" text-anchor="middle">v₂ᵀt₁ / τ</text>
			<rect class="r-ok" x="344" y="180" width="88" height="44" rx="5"/><text class="t-xs t-mono t-b t-ok" x="388" y="206" text-anchor="middle">v₂ᵀt₂ / τ</text>
			<rect class="tok-muted" x="436" y="180" width="88" height="44" rx="5"/><text class="t-xs t-mono t-m" x="480" y="206" text-anchor="middle">v₂ᵀt₃ / τ</text>
			<rect class="tok-muted" x="252" y="234" width="88" height="44" rx="5"/><text class="t-xs t-mono t-m" x="296" y="260" text-anchor="middle">v₃ᵀt₁ / τ</text>
			<rect class="tok-muted" x="344" y="234" width="88" height="44" rx="5"/><text class="t-xs t-mono t-m" x="388" y="260" text-anchor="middle">v₃ᵀt₂ / τ</text>
			<rect class="r-ok" x="436" y="234" width="88" height="44" rx="5"/><text class="t-xs t-mono t-b t-ok" x="480" y="260" text-anchor="middle">v₃ᵀt₃ / τ</text>
			<text class="t-xs t-b t-ok" x="572" y="144">行 Softmax</text>
			<text class="t-xs t-m" x="572" y="162">L_(I→T)</text>
			<text class="t-xs t-b t-ok" x="296" y="334" text-anchor="middle">列 Softmax · L_(T→I)</text>
			<text class="t-xs t-m" x="444" y="334" text-anchor="middle">仅对角线为正例</text>
			<rect class="r-user" x="676" y="48" width="244" height="62" rx="8"/>
			<text class="t-xs t-b t-user" x="694" y="70">1. 待测图像 → 单向量 v</text>
			<text class="t-xs t-m" x="694" y="92">离线编码或实时单次前向</text>
			<rect class="r-model" x="676" y="128" width="244" height="84" rx="8"/>
			<text class="t-xs t-b t-model" x="694" y="150">2. 候选类别模板 → {t_c}</text>
			<text class="t-xs t-m" x="694" y="172">"一张猫的照片" · "一张狗的照片"</text>
			<text class="t-xs t-m" x="694" y="194">类别集变化即改变相对分母</text>
			<rect class="r-ok" x="676" y="230" width="244" height="72" rx="8"/>
			<text class="t-xs t-b t-ok" x="694" y="254">3. argmax_c (vᵀ t_c)</text>
			<text class="t-xs t-m" x="694" y="276">无需固定分类头 · 仅作检索判别</text>
			<text class="t-xs t-m" x="694" y="294">不具备逐词图像描述生成能力</text>
		</svg>
	</div>
	<figcaption>示意：CLIP 通过批次相似度矩阵的行列双向 Softmax 对齐图像与文本全局向量，推理时凭候选文本原型点积实现零样本检索与分类。</figcaption>
</figure>

需要强调的是，零样本分类中由 Softmax 算出的概率（例如 `0.881`）只表示在**当前候选文本集合内**的相对排序，不代表「图中存在某物体的绝对客观概率」；更换提示词模板或增删干扰类别，分母与得分都会随之改变。同时，CLIP 并没有训练语言解码器，其单向量接口无法直接生成自然语言描述。

---

## SigLIP 逐对损失

CLIP 的对称 Softmax 存在显著的工程约束：计算每一行与每一列的分母需要知道整个全局批次 $B$ 的所有点积结果。在多机多卡大批量训练（例如 $B = 32\,768$）时，所有设备必须同步汇总全部图像与文本向量，带来沉重的全局通信开销与显存峰值，且小批次下对比信号明显偏弱 [2]。

SigLIP（Sigmoid Loss for Language Image Pre-Training）取消跨样本的全局 Softmax 归一化，改为对批次内每一对 $(I_i, T_j)$ 独立执行二分类 Sigmoid 损失 [2]：

$$
\mathcal{L}_{\text{SigLIP}} = -\frac{1}{B} \sum_{i=1}^{B} \sum_{j=1}^{B} \log \frac{1}{1 + \exp\!\Bigl(-z_{ij}\bigl(t \cdot v_i^\top t_j + b\bigr)\Bigr)}
$$

其中标签 $z_{ij} = +1$ 表示真实配对（$i = j$），$z_{ij} = -1$ 表示负对（$i \ne j$）；$t = \exp(t')$ 为可学习的正温度尺度；$b$ 为可学习的标量偏置项。因为单个批次中负对数量是正对的 $B - 1$ 倍，训练初期把偏置初始化为较大负值（如 $b = -10$），避免海量简单负对在第一步就把梯度彻底淹没 [2]。

| 对比维度 | CLIP（对称 Softmax） [1] | SigLIP（逐对 Sigmoid） [2] |
| --- | --- | --- |
| **归一化范围** | 整行与整列全局 Softmax 耦合 | 每对 $(i, j)$ 独立二分类，无全局分母 |
| **分布式通信** | 需跨设备汇总大矩阵计算双向分母 | 可按分块流水线轮转计算局部块损失，显存与通信更省 |
| **批次大小敏感度** | 依赖大批量（如 32k）维持充足负例密度 | 在较小批次下表现稳健，且更易平滑扩展到超大批量 |
| **关键稳定项** | 可学习温度上限截断 | 负初值偏置 $b$ 抵消正负样本严重不平衡 |

---

## 跨模态检索边界

### 模态间隙现象

即使对比学习充分收敛，图像向量与文本向量也**不会重合在超球面的同一块区域**。Liang 等人发现并量化了多模态对比空间中普遍存在的**模态间隙**（Modality Gap）：图像嵌入与文本嵌入各自聚集在单位超球面上彼此分离的两个狭窄圆锥内 [4]。这一现象由深度网络初始化时的天然圆锥分布与对比目标低温优化共同稳固。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 280" role="img" aria-labelledby="mm-t-gap mm-d-gap">
			<title id="mm-t-gap">单位超球面上的模态间隙与跨模态相对角度对齐示意</title>
			<desc id="mm-d-gap">左侧在单位圆弧切面上绘制出图像向量簇（左上方雾蓝锥区）与文本向量簇（右上方薰衣草紫锥区），两簇之间存在明显的空白模态间隙 Δ；配对的 v1 与 t1、v2 与 t2 跨越间隙保持相对角度顺序对应，右侧对比卡片点明该现象导致同模态内积普遍高于跨模态内积，从而影响检索阈值标定与混合索引。</desc>
			<rect class="zone" x="16" y="16" width="516" height="248" rx="10"/>
			<text class="t-kicker t-ctx" x="34" y="40">UNIT HYPERSPHERE · 图像锥与文本锥彼此分离</text>
			<path class="ln-soft dash" d="M84 226 A190 190 0 0 1 464 226"/>
			<circle class="f-mut" cx="274" cy="226" r="3.5"/>
			<text class="t-xs t-m" x="274" y="246" text-anchor="middle">原点 O（半径 = 1）</text>
			<path class="r-ctx" d="M274 226 L108 134 A190 190 0 0 1 196 54 Z" opacity="0.55"/>
			<path class="r-model" d="M274 226 L352 54 A190 190 0 0 1 440 134 Z" opacity="0.55"/>
			<path class="ln-ok dash" d="M138 100 Q274 34 410 100"/>
			<path class="ln-ok dash" d="M174 68 Q274 16 374 68"/>
			<circle class="f-in" cx="138" cy="100" r="5"/>
			<circle class="f-in" cx="174" cy="68" r="5"/>
			<circle class="f-model" cx="410" cy="100" r="5"/>
			<circle class="f-model" cx="374" cy="68" r="5"/>
			<text class="t-xs t-mono t-b t-ctx" x="116" y="96" text-anchor="end">v₁</text>
			<text class="t-xs t-mono t-b t-ctx" x="154" y="64" text-anchor="end">v₂</text>
			<text class="t-xs t-mono t-b t-model" x="424" y="96">t₁</text>
			<text class="t-xs t-mono t-b t-model" x="388" y="64">t₂</text>
			<text class="t-xs t-b t-ctx" x="122" y="176" text-anchor="middle">图像锥区</text>
			<text class="t-xs t-b t-model" x="426" y="176" text-anchor="middle">文本锥区</text>
			<rect class="r-wn" x="228" y="102" width="92" height="32" rx="6"/>
			<text class="t-xs t-b t-wn" x="274" y="122" text-anchor="middle">模态间隙 Δ</text>
			<rect class="r-ok" x="556" y="24" width="328" height="104" rx="9"/>
			<text class="t-s t-b t-ok" x="574" y="50">单向跨模态检索为何仍有效？</text>
			<text class="t-xs t-m" x="574" y="74">对比损失只要求配对 v₁·t₁ 高于非配对 v₁·t₂</text>
			<text class="t-xs t-m" x="574" y="94">即使跨过间隙 Δ，相对排序依然准确</text>
			<text class="t-xs t-ok" x="574" y="114">典型跨模态余弦集中在 0.25–0.35 区间</text>
			<rect class="r-bd-soft" x="556" y="144" width="328" height="114" rx="9"/>
			<text class="t-s t-b t-bd" x="574" y="170">工程落地时的直接陷阱</text>
			<text class="t-xs t-m" x="574" y="194">• 不可套用单模态检索的 0.7 相似度硬阈值</text>
			<text class="t-xs t-m" x="574" y="216">• 图文混放同一索引时，同模态近邻会压倒跨模态</text>
			<text class="t-xs t-m" x="574" y="238">• 须分模态建库或校准模态中心偏移量</text>
		</svg>
	</div>
	<figcaption>示意：对比对齐后的图像与文本向量仍分居超球面上彼此隔离的两个锥区，跨模态排序有效但绝对余弦值显著低于同模态相似度。</figcaption>
</figure>

模态间隙带来两条直接的工程约束：第一，图文匹配的典型余弦得分（常见在 $0.25\text{–}0.35$ 左右）远低于文本到文本的匹配得分，不能把单模态的相似度过滤阈值硬套到跨模态检索；第二，若把图像向量和文本向量混写入同一张向量索引，查询图像时排在最前的几乎全是其他图像而非对应文本，系统必须按模态分表检索或显式消除模态中心偏移 [4]。

### 组合失效与边界

将整张图像压缩进单个全局向量，赋予了双塔极高的检索吞吐，也划定了其语义表达的硬天花板：

- **词袋化与组合绑定失效**（Bag-of-Words Failure）：对比预训练中，大量随机负例只需凭粗粒度主体类别（「猫」与「汽车」）即可轻松区分，导致编码器倾向于捕捉物体集合而忽略属性绑定与空间关系 [5]。面对「红杯子旁边的蓝盒子」与「蓝杯子旁边的红盒子」，或者主宾语互换的场景，标准双塔的分辨力往往接近随机猜测，需要借助组合难负例微调才能缓解 [5]。
- **文字捷径与计数盲区**：图像中出现印刷体文字或水印时，模型容易走光学字符识别（OCR）捷径而非理解视觉场景；涉及精确计数、微小目标与多步空间推理时，全局池化向量早已把局部坐标信息压平。
- **检索表示与生成条件的接口边界**：双塔产出的是单条全局向量，专职跨模态召回与零样本分类；而需要看图问答或逐词描述的视觉语言生成模型，则会跳过全局池化，将视觉编码器输出的空间 Patch 序列经连接器投影为一组视觉 Token 送入语言模型解码器。两条路线往往共享同一视觉主干，但输出粒度与训练目标截然不同，不可混用。

---

## 参考文献

- [1] [Radford et al. (2021) · Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html)：提出 CLIP 双塔对称对比学习与自然语言提示驱动的零样本分类接口。
- [2] [Zhai et al. (2023) · Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343)：用逐对 Sigmoid 二分类损失替代全局 Softmax，解除跨设备全局归一化耦合并提升中小批量稳定性。
- [3] [Dosovitskiy et al. (2021) · An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)：提出 ViT 图像 Patch 切分与线性投影范式，使二维图像以序列形态进入 Transformer 编码器。
- [4] [Liang et al. (2022) · Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning](https://arxiv.org/abs/2203.02053)：揭示并量化多模态对比空间中图像与文本嵌入分离的模态间隙现象及其成因。
- [5] [Yuksekgonul et al. (2023) · When and Why Vision-Language Models Behave like Bags-of-Words, and What to Do About It?](https://arxiv.org/abs/2210.01936)：构建 ARO 基准实证双塔对比模型在关系、属性绑定与词序上的词袋化失效。
