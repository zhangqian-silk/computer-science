---
pageClass: cs-article
---

# 稀疏注意力

标准全局自注意力让序列中的每个位置与全部合法位置建立连接，交互边数随长度按 $O(n^2)$ 膨胀。**稀疏注意力（Sparse Attention）**直接裁剪注意力交互图，只允许每个查询访问一小部分选定的键集合，从数学定义上把连接复杂度降到次二次级别 [1][2][3]。

稀疏注意力与精确分块加速本质不同：后者保持全部 $n^2$ 条边不变，仅优化读写顺序；前者真正删去了一部分边，因此核心矛盾始终围绕两个问题展开——**删掉哪些边仍能保住多层连通性，以及如何让稀疏模式从静态规则演化为可随输入动态选路的结构**。

---

## 稀疏掩码与边数复杂度

用二值邻接矩阵 $A \in \{0, 1\}^{n \times n}$ 描述每个查询允许读取的键集合，对应的加性掩码矩阵 $M$ 定义为：

$$
M_{ij} = \begin{cases} 0, & A_{ij} = 1 \\ -\infty, & A_{ij} = 0 \end{cases}, \qquad H = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V
$$

若每个查询平均只保留 $k$ 条有效边（$k \ll n$），交互矩阵的非零条目数从 $n^2$ 降至 $nk$，注意力交互的渐近复杂度随之由 $O(n^2 d)$ 降为：

$$
O(n k d)
$$

当每步连接数 $k$ 为常数（例如固定窗口宽度 $w$）时，计算与活跃键存储均随序列长度呈线性增长 $O(n w d)$。需要注意的是，只有当底层计算真正跳过被屏蔽区域（通常要求稀疏图具备规则块结构）时，减少的边数才能转化为实际节省；如果先算完整 $QK^\top$ 再套掩码，依然支付了全部二次代价。

---

## 静态稀疏图样与连通性

### 四类典型连接图样

按连接图是否依赖输入内容，稀疏注意力分为**静态位置稀疏**与**动态内容稀疏**两大类。静态稀疏预先按相对坐标定死交互图样，最具代表性的结构包括滑动窗口、膨胀跨步、块稀疏以及全局锚点组合 [1][2][3]：

| 静态图样 | 单层连接方式 | 信息传播特性 | 主要短板 |
| --- | --- | --- | --- |
| **滑动窗口（Sliding Window）**[2] | 位置 $i$ 仅读取最近 $w$ 个邻居 | 局部连续性好，缓存可定长滚动 | 远距信息必须逐层接力，$L$ 层感受野约 $L w$ |
| **膨胀 / 跨步（Dilated / Strided）**[1] | 按固定步幅间隔采样历史位置 | 单层即可大幅拉大跨度，缩短图直径 | 容易跳过相邻关键细节，常需与局部窗口交替使用 |
| **块稀疏（Block-Sparse）** | 将序列切为固定大小块，仅块内或相邻块互连 | 内存访问高度规整，结构易于并行化 | 硬边界易割裂跨块语义依赖 |
| **局部 + 全局锚点**[2][3] | 少数全局词元双向连接全序列，其余走局部窗口 | 任意两位置在 2 层内即可经锚点中转互通 | 全局锚点成为信息汇总瓶颈；因果场景须防未来泄漏 |

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 306" role="img" aria-labelledby="sp-t-pat sp-d-pat">
			<title id="sp-t-pat">四种因果稀疏注意力掩码图样对比</title>
			<desc id="sp-d-pat">四枚 6 乘 6 下三角因果矩阵并列展示不同稀疏连接结构：01 滑动窗口仅点亮主对角线及其左侧局部带宽；02 膨胀跨步保留对角线并以固定步幅点亮历史列条纹；03 Attention Sink 加滑动窗口在局部对角带基础上常驻点亮最左首列锚点；04 原生稀疏注意力 NSA 将粗粒度块压缩、动态 Top-k 块选择与局部滑窗三条路径并行叠加。</desc>
			<rect class="zone" x="16" y="16" width="210" height="274" rx="10"/>
			<text class="t-xs t-b t-ctx" x="121" y="38" text-anchor="middle">01 · 滑动窗口（w = 2）</text>
			<rect class="r-ctx-hi" x="49" y="54" width="22" height="22" rx="3"/>
			<rect class="r-ctx-hi" x="49" y="78" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="73" y="78" width="22" height="22" rx="3"/>
			<rect class="tok" x="49" y="102" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="73" y="102" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="97" y="102" width="22" height="22" rx="3"/>
			<rect class="tok" x="49" y="126" width="22" height="22" rx="3"/><rect class="tok" x="73" y="126" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="97" y="126" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="121" y="126" width="22" height="22" rx="3"/>
			<rect class="tok" x="49" y="150" width="22" height="22" rx="3"/><rect class="tok" x="73" y="150" width="22" height="22" rx="3"/><rect class="tok" x="97" y="150" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="121" y="150" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="145" y="150" width="22" height="22" rx="3"/>
			<rect class="tok" x="49" y="174" width="22" height="22" rx="3"/><rect class="tok" x="73" y="174" width="22" height="22" rx="3"/><rect class="tok" x="97" y="174" width="22" height="22" rx="3"/><rect class="tok" x="121" y="174" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="145" y="174" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="169" y="174" width="22" height="22" rx="3"/>
			<text class="t-xs t-m" x="121" y="230" text-anchor="middle">仅看最近 w 个词元</text>
			<text class="t-xs t-m" x="121" y="250" text-anchor="middle">复杂度 O(nwd)</text>
			<text class="t-xs t-m" x="121" y="270" text-anchor="middle">远距依赖靠多层接力</text>
			<rect class="zone" x="242" y="16" width="210" height="274" rx="10"/>
			<text class="t-xs t-b t-obs" x="347" y="38" text-anchor="middle">02 · 膨胀 / 跨步采样</text>
			<rect class="r-obs" x="275" y="54" width="22" height="22" rx="3"/>
			<rect class="tok" x="275" y="78" width="22" height="22" rx="3"/><rect class="r-obs" x="299" y="78" width="22" height="22" rx="3"/>
			<rect class="r-obs" x="275" y="102" width="22" height="22" rx="3"/><rect class="tok" x="299" y="102" width="22" height="22" rx="3"/><rect class="r-obs" x="323" y="102" width="22" height="22" rx="3"/>
			<rect class="tok" x="275" y="126" width="22" height="22" rx="3"/><rect class="r-obs" x="299" y="126" width="22" height="22" rx="3"/><rect class="tok" x="323" y="126" width="22" height="22" rx="3"/><rect class="r-obs" x="347" y="126" width="22" height="22" rx="3"/>
			<rect class="r-obs" x="275" y="150" width="22" height="22" rx="3"/><rect class="tok" x="299" y="150" width="22" height="22" rx="3"/><rect class="r-obs" x="323" y="150" width="22" height="22" rx="3"/><rect class="tok" x="347" y="150" width="22" height="22" rx="3"/><rect class="r-obs" x="371" y="150" width="22" height="22" rx="3"/>
			<rect class="tok" x="275" y="174" width="22" height="22" rx="3"/><rect class="r-obs" x="299" y="174" width="22" height="22" rx="3"/><rect class="tok" x="323" y="174" width="22" height="22" rx="3"/><rect class="r-obs" x="347" y="174" width="22" height="22" rx="3"/><rect class="tok" x="371" y="174" width="22" height="22" rx="3"/><rect class="r-obs" x="395" y="174" width="22" height="22" rx="3"/>
			<text class="t-xs t-m" x="347" y="230" text-anchor="middle">按固定步幅跳跃采样</text>
			<text class="t-xs t-m" x="347" y="250" text-anchor="middle">单层跨度迅速拉大</text>
			<text class="t-xs t-m" x="347" y="270" text-anchor="middle">易漏掉步间局部线索</text>
			<rect class="zone" x="468" y="16" width="210" height="274" rx="10"/>
			<text class="t-xs t-b t-exec" x="573" y="38" text-anchor="middle">03 · Attention Sink + 滑窗</text>
			<rect class="r-exec" x="501" y="54" width="22" height="22" rx="3"/>
			<rect class="r-exec" x="501" y="78" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="525" y="78" width="22" height="22" rx="3"/>
			<rect class="r-exec" x="501" y="102" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="525" y="102" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="549" y="102" width="22" height="22" rx="3"/>
			<rect class="r-exec" x="501" y="126" width="22" height="22" rx="3"/><rect class="tok" x="525" y="126" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="549" y="126" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="573" y="126" width="22" height="22" rx="3"/>
			<rect class="r-exec" x="501" y="150" width="22" height="22" rx="3"/><rect class="tok" x="525" y="150" width="22" height="22" rx="3"/><rect class="tok" x="549" y="150" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="573" y="150" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="597" y="150" width="22" height="22" rx="3"/>
			<rect class="r-exec" x="501" y="174" width="22" height="22" rx="3"/><rect class="tok" x="525" y="174" width="22" height="22" rx="3"/><rect class="tok" x="549" y="174" width="22" height="22" rx="3"/><rect class="tok" x="573" y="174" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="597" y="174" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="621" y="174" width="22" height="22" rx="3"/>
			<text class="t-xs t-exec t-sb" x="573" y="230" text-anchor="middle">常驻首部 Sink 锚点</text>
			<text class="t-xs t-m" x="573" y="250" text-anchor="middle">承接多余 Softmax 概率质量</text>
			<text class="t-xs t-m" x="573" y="270" text-anchor="middle">消除滑窗移出首词后的崩溃</text>
			<rect class="zone" x="694" y="16" width="210" height="274" rx="10"/>
			<text class="t-xs t-b t-model" x="799" y="38" text-anchor="middle">04 · 原生稀疏 NSA 三路融合</text>
			<rect class="r-ctx-hi" x="727" y="54" width="22" height="22" rx="3"/>
			<rect class="r-ctx-hi" x="727" y="78" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="751" y="78" width="22" height="22" rx="3"/>
			<rect class="r-model" x="727" y="102" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="751" y="102" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="775" y="102" width="22" height="22" rx="3"/>
			<rect class="r-ok" x="727" y="126" width="22" height="22" rx="3"/><rect class="r-ok" x="751" y="126" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="775" y="126" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="799" y="126" width="22" height="22" rx="3"/>
			<rect class="r-model" x="727" y="150" width="22" height="22" rx="3"/><rect class="r-model" x="751" y="150" width="22" height="22" rx="3"/><rect class="tok" x="775" y="150" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="799" y="150" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="823" y="150" width="22" height="22" rx="3"/>
			<rect class="r-ok" x="727" y="174" width="22" height="22" rx="3"/><rect class="r-ok" x="751" y="174" width="22" height="22" rx="3"/><rect class="r-model" x="775" y="174" width="22" height="22" rx="3"/><rect class="tok" x="799" y="174" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="823" y="174" width="22" height="22" rx="3"/><rect class="r-ctx-hi" x="847" y="174" width="22" height="22" rx="3"/>
			<text class="t-xs t-model t-sb" x="799" y="230" text-anchor="middle">■ 粗粒块压缩分支</text>
			<text class="t-xs t-ok t-sb" x="799" y="250" text-anchor="middle">■ 动态 Top-k 精读块</text>
			<text class="t-xs t-ctx t-sb" x="799" y="270" text-anchor="middle">■ 局部滑动窗口</text>
		</svg>
	</div>
	<figcaption>示意：静态图样按固定几何裁剪连接；Attention Sink 通过常驻首部锚点保住归一化稳态；NSA 并行组合压缩、精选与滑窗三条通路实现可训练动态稀疏。</figcaption>
</figure>

### 多层接力与图直径算例

以长度为 $8$ 的双向序列为例，考察两种连通结构：

- **纯半径 $w = 1$ 滑动窗口**：每个位置只连接左右紧邻词元，位置 $1$ 的信息必须历经 $7$ 层接力才能抵达位置 $8$；并且沿途还要反复经过非线性层压缩，远距信号衰减明显。
- **叠加 1 个全局锚点**：所有位置双向连接该锚点，路径缩短为 $1 \to \text{global} \to 8$，仅需 $2$ 层即可完成全局通信。但在因果解码模型中，全局锚点若放在序列开头，只能保留当时可见的静态内容，绝不能先汇总未来信息再回传给早期位置，否则立即破坏自回归因果律。

---

## Attention Sink 机制

将预训练好的全局因果模型直接改为纯滑动窗口流式推理时，一旦开头几个词元滑出窗口，生成质量往往瞬间崩溃。StreamingLLM 揭示了背后的机制根源——**注意力汇聚（Attention Sink）**[4]。

$\operatorname{softmax}$ 强制每行所有注意力权重之和必须严格等于 $1$。当当前查询在历史上下文中找不到强相关词元、本应「少分配权重」时，模型仍然必须把剩余的概率质量倾倒到某些可见位置上。由于在因果掩码下，序列开头的最初几个词元（如 `<BOS>` 及前 2–4 个词元）对后面每一个位置都始终可见，模型在预训练中自然学会把它们当作**无害的概率垃圾桶**，用来承接多余的注意力权重。

一旦滑动窗口把最初的几个词元踢出缓存，原先倾倒在它们身上的巨大权重被迫重新涌入窗口内的普通内容词元，瞬间扰乱全部注意力分布。解决机制极其简洁：在滚动滑动窗口之外，**永久固定保留序列开头的 $k_{\text{sink}}$（通常取 4）个词元键值**，并用相邻连续位置编号维护相对相位，即可在定长缓存下维持稳定的无限流式生成 [4]。

---

## 动态稀疏与原生稀疏注意力 NSA

纯静态图样无法响应输入内容的变化——如果关键定义恰好落在滑动窗口之外，静态掩码只能靠多层间接传递甚至彻底错过。动态稀疏根据当前查询实时挑选高相关历史块，但传统「推理期后处理剪枝」存在两大缺陷：一方面，训练与推理的稀疏模式脱节导致掉点；另一方面，零散的词元级动态索引破坏了规整块结构。

**原生稀疏注意力（NSA，Native Sparse Attention）**将动态块稀疏直接融入从头预训练，把单层注意力拆成三条彼此互补的并行分支，再用可学习的门控标量 $g_t^{c} \in (0, 1)$ 按查询动态加权融合 [5]：

$$
o_t = \sum_{c \in \{\text{cmp},\, \text{slc},\, \text{win}\}} g_t^c \cdot \operatorname{Attention}\!\left(q_t,\, \tilde{K}_t^c,\, \tilde{V}_t^c\right)
$$

三条分支各司其职，且全部以规整块为粒度对齐：

- **压缩分支（$\text{cmp}$，Token Compression）**：把连续历史词元按固定块长切分并经可学习聚合网络压成粗粒度块级键值，以极低代价让查询一览全局脉络。
- **精选分支（$\text{slc}$，Token Selection）**：直接复用压缩分支算出的块级相关性分数，选出得分最高的 Top-$k$ 个原始细粒度块，在不损失细节的前提下跨长距精准精读关键证据。
- **滑动窗口分支（$\text{win}$，Sliding Window）**：固定覆盖最近 $w$ 个原始词元，保证局部语法与近期对话不受动态选块波动干扰，防止压缩与精选分支被局部高频模式垄断梯度。

三路分支相互正交、端到端联合训练，使模型既保持次二次复杂度，又避免推理期硬剪枝带来的分布偏移 [5]。

---

## 适用边界与能力取舍

裁剪注意力边数永远伴随着表达结构的变化。评估一种稀疏方案不能只看渐近复杂度阶数，而要结合任务依赖形态核对三点：

- **依赖局部性**：局部连续信号或分段文档极适合滑窗与块稀疏；需要跨十万词元做密集多跳检索的任务，则必须依赖动态精选分支或保留全局注意力层。
- **训练推理一致性**：后训练强加的静态稀疏掩码往往在复杂推理上折损明显；端到端原生训练稀疏结构（或稀疏层与全注意力层交替混合）更能保住长程精度。
- **缓存与配置语义**：窗口跨度、Sink 保留数与分块边界都属于模型数学定义的一部分；变动任一规则后，已有键值缓存与新查询的可见图不再一致，不能直接复用。

---

## 参考文献

- [1] [Child et al. (2019) Generating Long Sequences with Sparse Transformers](https://arxiv.org/abs/1904.10509)：提出因子化跨步与固定稀疏注意力模式，系统降低长序列连接复杂度。
- [2] [Beltagy et al. (2020) Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150)：结合滑动窗口、膨胀窗口与任务相关全局锚点构建线性复杂度注意力。
- [3] [Zaheer et al. (2020) Big Bird: Transformers for Longer Sequences](https://arxiv.org/abs/2007.14062)：融合局部、随机与全局三类边并分析稀疏图的通用逼近与图直径性质。
- [4] [Xiao et al. (2024) Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453)：揭示滑窗崩溃的 Attention Sink 成因并提出常驻首部词元的流式机制。
- [5] [Yuan et al. (2025) Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://arxiv.org/abs/2502.11089)：提出融合块压缩、动态块选择与滑动窗口的端到端原生稀疏注意力框架。
