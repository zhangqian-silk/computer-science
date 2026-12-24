---
pageClass: cs-article
---

# Attention 机制

神经网络处理变长序列时，若将全部源信息压进单个定长向量，长序列细节会在瓶颈处持续丢失。**注意力机制（Attention）**把固定压缩改为**按内容动态加权读取**：由当前查询向量（Query）向一组键（Key）发起匹配，将匹配分数归一化为概率分布，再对对应的值（Value）做加权求和 [1][2][3]。

这一过程既是可微的软检索，也是跨位置搬运信息的基础算子。拆开来看，Attention 的核心围绕四件事展开：读取接口与打分函数、缩放因子的方差根源、矩阵化计算与梯度回传，以及多头子空间分解。

---

## 按内容加权读取

设单个查询向量为 $q \in \mathbb{R}^{d_k}$，外部记忆由 $m$ 组键值对 $\{(k_i, v_i)\}_{i=1}^{m}$ 组成，其中键向量 $k_i \in \mathbb{R}^{d_k}$ 负责参与匹配，值向量 $v_i \in \mathbb{R}^{d_v}$ 承载被读取的内容。一次读取依次完成打分、归一化与聚合三步：

$$
e_i = s(q, k_i), \qquad \alpha_i = \frac{\exp(e_i)}{\sum_{j=1}^{m}\exp(e_j)}, \qquad c = \sum_{i=1}^{m} \alpha_i v_i
$$

其中 $e_i \in \mathbb{R}$ 为未归一化匹配分数，$\alpha_i \in (0,1)$ 为满足 $\sum_{i=1}^{m}\alpha_i = 1$ 的注意力权重，$c \in \mathbb{R}^{d_v}$ 为最终读出的上下文向量。

**键与值的职责严格分离。** $k_i$ 只决定「该项与当前需求有多相关」，$v_i$ 才决定「选中该项后真正搬走什么特征」。两者可以来自同一输入的不同线性投影，也可以分别来自检索索引与内容正文。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 916 300" role="img" aria-labelledby="att-t-read att-d-read">
			<title id="att-t-read">按内容加权读取的计算流与掩码截断机理</title>
			<desc id="att-d-read">从左至右展示单个 Query 向量与三组 Key-Value 记忆交互的全过程：左侧 Query 与各 Key 做缩放点积得到匹配分数，第三项经掩码置为负无穷；中间由 Softmax 转为高度不等的概率分布柱，被屏蔽项高度归零；右侧以权重分别调制各 Value 向量并线性混合为最终上下文向量 c。</desc>
			<defs>
				<marker id="att-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="att-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="att-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-user" x="24" y="28">01 · QUERY 与记忆槽</text>
			<text class="t-kicker t-model" x="348" y="28">02 · 缩放打分与 SOFTMAX 权重</text>
			<text class="t-kicker t-ok" x="676" y="28">03 · VALUE 加权聚合</text>
			<line class="ln-soft dash" x1="322" y1="36" x2="322" y2="276"/>
			<line class="ln-soft dash" x1="650" y1="36" x2="650" y2="276"/>
			<path class="ln" d="M138 148 C164 148 164 78 190 78" marker-end="url(#att-ah)"/>
			<path class="ln" d="M138 148 H190" marker-end="url(#att-ah)"/>
			<path class="ln" d="M138 148 C164 148 164 218 190 218" marker-end="url(#att-ah)"/>
			<path class="ln-model" d="M300 78 H348" marker-end="url(#att-ah-mod)"/>
			<path class="ln-model" d="M300 148 H348" marker-end="url(#att-ah-mod)"/>
			<path class="ln-bd dash" d="M300 218 H348" marker-end="url(#att-ah)"/>
			<path class="ln" d="M472 148 H504" marker-end="url(#att-ah)"/>
			<path class="ln-ok" d="M626 148 H676" marker-end="url(#att-ah-ok)"/>
			<path class="ln-ok" d="M776 148 H802" marker-end="url(#att-ah-ok)"/>
			<rect class="r-user" x="24" y="114" width="114" height="68" rx="8"/>
			<text class="t-s t-b t-user" x="81" y="142" text-anchor="middle">Query q</text>
			<text class="t-xs t-mono t-m" x="81" y="162" text-anchor="middle">[1, 0]</text>
			<rect class="r-ctx" x="194" y="54" width="104" height="48" rx="6"/>
			<text class="t-xs t-b t-ink" x="246" y="74" text-anchor="middle">k₁ [1, 0]</text>
			<text class="t-xs t-m" x="246" y="92" text-anchor="middle">v₁ [2, 0]</text>
			<rect class="r-ctx" x="194" y="124" width="104" height="48" rx="6"/>
			<text class="t-xs t-b t-ink" x="246" y="144" text-anchor="middle">k₂ [0, 1]</text>
			<text class="t-xs t-m" x="246" y="162" text-anchor="middle">v₂ [0, 4]</text>
			<rect class="tok-muted dash" x="194" y="194" width="104" height="48" rx="6"/>
			<text class="t-xs t-m" x="246" y="214" text-anchor="middle">k₃（已屏蔽）</text>
			<text class="t-xs t-bd" x="246" y="232" text-anchor="middle">mask = −∞</text>
			<rect class="r-model" x="352" y="54" width="118" height="188" rx="8"/>
			<text class="t-xs t-b t-model" x="411" y="76" text-anchor="middle">eᵢ = qᵀkᵢ / √dₖ</text>
			<rect class="card" x="366" y="88" width="90" height="32" rx="4"/>
			<text class="t-xs t-mono t-ink" x="411" y="108" text-anchor="middle">e₁ = 0.707</text>
			<rect class="card" x="366" y="132" width="90" height="32" rx="4"/>
			<text class="t-xs t-mono t-ink" x="411" y="152" text-anchor="middle">e₂ = 0.000</text>
			<rect class="r-bd-soft" x="366" y="196" width="90" height="32" rx="4"/>
			<text class="t-xs t-mono t-bd" x="411" y="216" text-anchor="middle">e₃ = −∞</text>
			<rect class="zone-subtle" x="508" y="54" width="118" height="188" rx="8"/>
			<text class="t-xs t-b t-ink" x="567" y="76" text-anchor="middle">Softmax 分布 α</text>
			<line class="ln-soft" x1="522" y1="212" x2="612" y2="212"/>
			<rect class="bar-p-hi" x="528" y="116" width="22" height="96" rx="3"/>
			<text class="t-xs t-mono t-br" x="539" y="108" text-anchor="middle">0.67</text>
			<text class="t-xs t-m" x="539" y="228" text-anchor="middle">α₁</text>
			<rect class="r-ctx-hi" x="558" y="164" width="22" height="48" rx="3"/>
			<text class="t-xs t-mono t-ctx" x="569" y="156" text-anchor="middle">0.33</text>
			<text class="t-xs t-m" x="569" y="228" text-anchor="middle">α₂</text>
			<rect class="r-bd" x="588" y="208" width="22" height="4" rx="1"/>
			<text class="t-xs t-mono t-bd" x="599" y="200" text-anchor="middle">0</text>
			<text class="t-xs t-m" x="599" y="228" text-anchor="middle">α₃</text>
			<rect class="r-obs" x="680" y="96" width="96" height="104" rx="8"/>
			<text class="t-xs t-b t-obs" x="728" y="122" text-anchor="middle">加权混合</text>
			<text class="t-xs t-mono t-ink" x="728" y="146" text-anchor="middle">0.67·v₁</text>
			<text class="t-xs t-mono t-ink" x="728" y="166" text-anchor="middle">+ 0.33·v₂</text>
			<text class="t-xs t-mono t-m" x="728" y="186" text-anchor="middle">+ 0·v₃</text>
			<rect class="r-ok" x="806" y="114" width="94" height="68" rx="8"/>
			<text class="t-xs t-b t-ok" x="853" y="140" text-anchor="middle">输出 c</text>
			<text class="t-xs t-mono t-ink" x="853" y="162" text-anchor="middle">[1.34, 1.32]</text>
		</svg>
	</div>
	<figcaption>示意：Query 与各 Key 经缩放点积打分后，由 Softmax 归一化为权重分布（掩码项权重归零），再对 Value 加权求和得到上下文向量 c。</figcaption>
</figure>

---

## 打分函数与缩放根源

打分函数 $s(q, k)$ 决定了匹配的计算成本与数值行为。从神经机器翻译到 Transformer，主流打分形式经历了从加性网络到缩放点积的收敛 [1][2][3]：

| 打分形式 | 数学表达 | 参数与计算特点 | 适用场景 |
| --- | --- | --- | --- |
| **加性注意力（Additive）**[1] | $v_a^\top \tanh(W_q q + W_k k)$ | 引入小型前馈层，支持 $q$ 与 $k$ 维度不同，但需逐对展开隐藏层 | 早期编码器-解码器对齐，单步维度较小 |
| **点积注意力（Dot-Product）**[2] | $q^\top k$ | 无额外打分参数，批量计算可直接归约为一次矩阵乘法 | $q, k$ 同维且 $d_k$ 较小的轻量场景 |
| **缩放点积（Scaled Dot-Product）**[3] | $q^\top k / \sqrt{d_k}$ | 保留矩阵乘法效率，同时消除维度增长带来的分数方差膨胀 | 现代 Transformer 主干标准形式 |

### 缩放因子的方差推导

高维空间中未缩放的点积会随维度增大而剧烈放大。设 $q, k \in \mathbb{R}^{d_k}$ 的各分量相互独立，且均满足零均值与单位方差（$\mathbb{E}[q_r] = \mathbb{E}[k_r] = 0$，$\operatorname{Var}(q_r) = \operatorname{Var}(k_r) = 1$），则点积 $z = \sum_{r=1}^{d_k} q_r k_r$ 的期望与方差满足：

$$
\mathbb{E}[z] = \sum_{r=1}^{d_k} \mathbb{E}[q_r]\mathbb{E}[k_r] = 0, \qquad \operatorname{Var}(z) = \sum_{r=1}^{d_k} \operatorname{Var}(q_r k_r) = \sum_{r=1}^{d_k} \mathbb{E}[q_r^2]\mathbb{E}[k_r^2] = d_k
$$

因此未缩放点积的标准差按 $\sqrt{d_k}$ 增长。当 $d_k = 64$ 或 $128$ 时，典型分数幅度会扩大 $8$ 至 $11$ 倍；送入 $\operatorname{softmax}$ 后，最大分量迅速趋近 $1$、其余分量趋近 $0$，分布进入极度尖锐的饱和区，反向传播梯度趋近于零。将点积除以 $\sqrt{d_k}$ 后，分数方差回到单位量级：

$$
\operatorname{Var}\!\left(\frac{q^\top k}{\sqrt{d_k}}\right) = \frac{d_k}{d_k} = 1
$$

这一推导给出的是初始化与稳态下的尺度动机，并不保证训练后期各分量始终严格独立或方差恒为 $1$；当模型进一步加深或特征幅值漂移时，仍需结合归一化手段控制点积尺度。

### 数值算例与掩码效应

取 $d_k = 2$，设查询 $q = [1, 0]$，两个有效键值对为 $k_1 = [1, 0],\, v_1 = [2, 0]$ 与 $k_2 = [0, 1],\, v_2 = [0, 4]$。按缩放点积计算：

1. **匹配分数**：$e_1 = (1 \cdot 1 + 0 \cdot 0)/\sqrt{2} \approx 0.707$，$e_2 = 0$。
2. **归一化权重**：$\alpha_1 = e^{0.707}/(e^{0.707} + e^0) \approx 0.670$，$\alpha_2 \approx 0.330$。
3. **加权聚合**：$c = 0.670 \cdot [2, 0] + 0.330 \cdot [0, 4] \approx [1.340, 1.320]$。

输出既不是硬复制最相似的 $v_1$，也不是键的线性组合，而是按匹配度混合后的值向量。若再引入第三项且将其掩码设为 $-\infty$，由于 $\exp(-\infty) = 0$，它既不贡献分母也不分走权重；若将第二项掩码设为 $-\infty$，分数变为 $(0.707, -\infty)$，权重坍缩为 $(1, 0)$，输出精确退化为 $v_1 = [2, 0]$。

---

## 矩阵化计算与梯度流向

将 $n_q$ 个查询和 $n_k$ 组键值对按行堆叠为矩阵 $Q \in \mathbb{R}^{n_q \times d_k}$、$K \in \mathbb{R}^{n_k \times d_k}$ 与 $V \in \mathbb{R}^{n_k \times d_v}$，批量缩放点积注意力写作 [3]：

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V
$$

其中掩码矩阵 $M \in \{0, -\infty\}^{n_q \times n_k}$ 在归一化之前屏蔽非法连接（如填充位置、未来词元或受限区域），$\operatorname{softmax}$ 沿每一行（即每个查询对全部键的维度）独立执行，输出张量形状为 $n_q \times d_v$。

### 双路反向传播与权重解释边界

训练期间，任务损失 $\mathcal{L}$ 沿两条路径回传到参数：经由 $V$ 路径更新值投影，决定**读出什么内容**；经由权重矩阵 $\alpha$ 路径更新 $Q, K$ 投影，决定**向哪里分配注意力**。对单个查询的分数 $e_j$ 求偏导可得：

$$
\frac{\partial \alpha_i}{\partial e_j} = \alpha_i(\mathbb{1}[i = j] - \alpha_j), \qquad \frac{\partial c}{\partial e_j} = \sum_{i=1}^{m} \frac{\partial \alpha_i}{\partial e_j} v_i = \alpha_j (v_j - c)
$$

第二式揭示了注意力梯度的直接几何意义：提高第 $j$ 项的匹配分数，只会把输出 $c$ 沿着 $v_j - c$ 的方向推向 $v_j$。如果所有候选的值向量 $v_j$ 高度接近，即便注意力权重剧烈变化，输出也几乎不动。因此**注意力权重热图反映的是相对混合比例，本身不能单独等同于模型的因果解释**。

### Cross-Attention 的跨序列接口

矩阵形式并不要求 $n_q = n_k$。当 $Q$ 来自目标解码状态、$K$ 与 $V$ 来自源序列编码表示时，即构成**交叉注意力（Cross-Attention）**。在神经机器翻译中，解码器在第 $t$ 步用当前状态 $s_{t-1}$ 查询编码器全部隐藏状态 $\{h_i\}_{i=1}^{n_k}$，每一步动态合成专属上下文 $c_t$，彻底解除了早期序列到序列模型把整句源文塞进单个向量的信息瓶颈 [1]。同一接口也直接通用于多模态条件生成：文本查询读取视觉特征网格，或生成主干读取外部检索片段。

---

## 多头子空间分解

单组缩放点积把每个查询的所有特征压成单一标量分数，难以在同一层同时关注句法依存、指代消解与局部搭配。**多头注意力（MHA，Multi-Head Attention）**将输入表示 $X_Q \in \mathbb{R}^{n_q \times d_{\text{model}}}$ 与 $X_{KV} \in \mathbb{R}^{n_k \times d_{\text{model}}}$ 并行投影到 $n_{\text{head}}$ 个低维子空间，独立执行注意力后再拼接融合 [3]：

$$
\operatorname{head}_r = \operatorname{Attention}(X_Q W_r^Q,\; X_{KV} W_r^K,\; X_{KV} W_r^V)
$$

$$
\operatorname{MHA}(X_Q, X_{KV}) = \operatorname{Concat}(\operatorname{head}_1, \ldots, \operatorname{head}_{n_{\text{head}}}) W^O
$$

其中 $W_r^Q, W_r^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$、$W_r^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$ 为第 $r$ 个头的独立投影矩阵，$W^O \in \mathbb{R}^{(n_{\text{head}} d_v) \times d_{\text{model}}}$ 负责跨头通道混合。

典型配置令 $d_k = d_v = d_{\text{model}} / n_{\text{head}}$。以 $d_{\text{model}} = 512$、$n_{\text{head}} = 8$ 为例，单头宽度为 $64$，所有头的投影总参数量与单头全宽配置保持同一量级，但获得了 $8$ 套独立的匹配分布。需要注意的是，多头分解提升的是**并行匹配自由度**，并不会减少总连接数——每个头仍需维护大小为 $n_q \times n_k$ 的分数交互表。

从结构边界看，Attention 只定义「如何在给定候选集上动态加权读取」。它本身不包含位置顺序，也不规定非线性通道变换或残差堆叠方式；当 $X_Q$ 与 $X_{KV}$ 来自同一序列并结合可见性掩码、位置编码与前馈网络时，才组装出完整的序列变换主干。

---

## 参考文献

- [1] [Bahdanau et al. (2015) Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)：提出加性注意力机制，以软对齐解除定长上下文向量瓶颈。
- [2] [Luong et al. (2015) Effective Approaches to Attention-based Neural Machine Translation](https://arxiv.org/abs/1508.04025)：系统比较点积、通用与拼接打分函数及全局/局部对齐结构。
- [3] [Vaswani et al. (2017) Attention Is All You Need](https://arxiv.org/abs/1706.03762)：确立缩放点积注意力、$\sqrt{d_k}$ 方差缩放动机与多头注意力标准形式。
