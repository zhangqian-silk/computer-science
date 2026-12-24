---
pageClass: cs-article
---

# 混合专家 MoE

在稠密 Transformer 中，扩大模型参数量必然同步拉高每个词元的前向与反向计算量。**混合专家（MoE，Mixture of Experts）**通过条件计算解耦参数容量与单词元算力：将原本单一的大型前馈网络替换为 $E$ 个并行子网络（专家），每个词元仅经由轻量路由器激活其中得分最高的 $k$ 个专家（$k \ll E$），注意力与归一化仍保持全量共享 [1][2][3]。

MoE 的核心设计始终围绕三个相互掣肘的机制展开：**稀疏路由与门控梯度、专家容量与词元丢弃，以及防止路由塌缩的负载均衡策略** [1][2][3][4][5]。

---

## Top-k 稀疏路由与共享专家

设有 $E$ 个独立的专家前馈网络 $\{f_1, \ldots, f_E\}$。给定词元隐藏向量 $x \in \mathbb{R}^{d_{\text{model}}}$，路由器（Router）用线性投影 $W_r \in \mathbb{R}^{E \times d_{\text{model}}}$ 计算每个专家的亲和度分数并转化为路由概率 $p(x) = \operatorname{softmax}(W_r x)$（部分现代架构改用逐专家 Sigmoid 亲和度 [6]）。选出得分最高的 $k$ 个专家集合 $\mathcal{T}(x)$，层输出为被选中专家的加权组合：

$$
y = \sum_{e \in \mathcal{T}(x)} \tilde{p}_e(x) \, f_e(x), \qquad \tilde{p}_e(x) = \frac{p_e(x)}{\sum_{j \in \mathcal{T}(x)} p_j(x)}
$$

其中 $\tilde{p}_e(x)$ 为在 Top-$k$ 集合内重新归一化的门控权重。取 $E = 4$、$k = 2$ 为例，若原始路由概率为 $p(x) = [0.10, 0.60, 0.20, 0.10]$，路由器仅激活专家 $2$ 和专家 $3$，归一化权重为 $\tilde{p}_2 = 0.60 / 0.80 = 0.75$、$\tilde{p}_3 = 0.25$，输出为 $y = 0.75 f_2(x) + 0.25 f_3(x)$；专家 $1$ 与 $4$ 不参与该词元计算。

### 门控梯度与单专家退化

虽然 $\operatorname{Top-}k$ 索引选择本身是离散不可微操作，但乘在专家输出上的门控系数 $\tilde{p}_e(x)$ 可微，从而让主任务损失把梯度回传给路由器权重 $W_r$。这里有一条关键细节：当 $k = 1$（如 Switch Transformer [3]）时，**绝不能在 Top-1 之后再做集合内归一化**——否则唯一选中专家的权重恒为 $1$，其对路由器 logits 的偏导恒为零，路由器将彻底失去主任务梯度；因此 Top-1 路由必须直接保留原始概率 $p_e(x)$ 乘以专家输出 [3]。

### 细粒度切分与常驻共享专家

早期 MoE 通常设置少量大尺寸专家（如 $8$ 选 $2$），容易导致不同专家之间重复学习高频通用语法与基础常识，降低参数利用效率。**DeepSeekMoE** 提出两项正交改进 [4]：

- **细粒度专家切分（Fine-Grained Segmentation）**：在保持总参数与激活参数不变的前提下，将每个大专家细分为 $m$ 个更窄的专家，并将激活数同步扩大为 $mk$，使组合自由度呈指数级提升。
- **常驻共享专家（Shared Experts）**：单独划出 $K_s$ 个共享专家对全部词元无条件激活，专门承接跨领域通用知识；其余路由专家只需聚焦差异化的垂类专长，减少路由专家之间的知识冗余 [4][6]：

$$
y = \sum_{s=1}^{K_s} f_s^{\text{shared}}(x) + \sum_{e \in \mathcal{T}(x)} \tilde{p}_e(x) \, f_e^{\text{routed}}(x)
$$

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 348" role="img" aria-labelledby="moe-t-route moe-d-route">
			<title id="moe-t-route">MoE 稀疏路由、共享专家、容量溢出与负载均衡机制</title>
			<desc id="moe-d-route">从左至右展示词元进入 MoE 层的路由与均衡机理：左侧输入词元同时走上方常驻共享专家通路与下方 Top-k 路由器，路由器在选路阶段叠加动态偏置 b_e 而门权保持原始分数；中间槽位队列对比常规满载专家与超容专家，超出容量 C 的词元被丢弃并沿下方残差旁路直通输出；右侧双卡对比传统辅助损失的梯度冲突与无辅助损失动态偏置的零梯度干扰特性。</desc>
			<defs>
				<marker id="moe-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="moe-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="moe-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="moe-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-user" x="24" y="28">01 · 常驻共享 + TOP-K 路由</text>
			<text class="t-kicker t-exec" x="316" y="28">02 · 专家容量 C 与溢出旁路</text>
			<text class="t-kicker t-model" x="634" y="28">03 · 负载均衡机制对比</text>
			<line class="ln-soft dash" x1="294" y1="36" x2="294" y2="324"/>
			<line class="ln-soft dash" x1="612" y1="36" x2="612" y2="324"/>
			<path class="ln-ok" d="M104 162 C130 162 132 76 156 76" marker-end="url(#moe-ah-ok)"/>
			<path class="ln" d="M104 162 H152" marker-end="url(#moe-ah)"/>
			<path class="ln-model" d="M276 146 C300 146 300 146 318 146" marker-end="url(#moe-ah-mod)"/>
			<path class="ln-bd" d="M276 178 C300 178 300 226 318 226" marker-end="url(#moe-ah-bd)"/>
			<path class="ln-ok" d="M276 76 H538 C554 76 558 144 558 152" marker-end="url(#moe-ah-ok)"/>
			<path class="ln" d="M518 146 H534" marker-end="url(#moe-ah)"/>
			<path class="ln" d="M518 226 C532 226 534 204 534 196" marker-end="url(#moe-ah)"/>
			<path class="ln-bd dash" d="M466 254 V292 H564 V206" marker-end="url(#moe-ah-bd)"/>
			<rect class="r-user" x="24" y="136" width="80" height="52" rx="7"/>
			<text class="t-xs t-b t-user" x="64" y="158" text-anchor="middle">词元 x</text>
			<text class="t-xs t-m" x="64" y="176" text-anchor="middle">批内 N 个</text>
			<rect class="r-ok" x="160" y="52" width="116" height="48" rx="7"/>
			<text class="t-xs t-b t-ok" x="218" y="72" text-anchor="middle">共享专家</text>
			<text class="t-xs t-m" x="218" y="90" text-anchor="middle">始终激活</text>
			<rect class="r-model" x="156" y="128" width="120" height="68" rx="8"/>
			<text class="t-xs t-b t-model" x="216" y="150" text-anchor="middle">Router</text>
			<text class="t-xs t-mono t-ink" x="216" y="168" text-anchor="middle">Top-k(s_e + b_e)</text>
			<text class="t-xs t-m" x="216" y="186" text-anchor="middle">门权仅用 s_e</text>
			<rect class="r-ctx" x="322" y="114" width="194" height="64" rx="7"/>
			<text class="t-xs t-b t-ctx" x="419" y="134" text-anchor="middle">专家 1（正常负载：3/4 槽）</text>
			<rect class="tok-hi" x="338" y="144" width="34" height="22" rx="3"/>
			<rect class="tok-hi" x="378" y="144" width="34" height="22" rx="3"/>
			<rect class="tok-hi" x="418" y="144" width="34" height="22" rx="3"/>
			<rect class="tok dash" x="458" y="144" width="34" height="22" rx="3"/>
			<rect class="r-bd-soft" x="322" y="194" width="194" height="64" rx="7"/>
			<text class="t-xs t-b t-bd" x="419" y="214" text-anchor="middle">专家 2（拥塞溢出：超容量 C）</text>
			<rect class="tok-exec" x="338" y="224" width="34" height="22" rx="3"/>
			<rect class="tok-exec" x="378" y="224" width="34" height="22" rx="3"/>
			<rect class="tok-exec" x="418" y="224" width="34" height="22" rx="3"/>
			<rect class="r-bd" x="458" y="224" width="44" height="22" rx="3"/>
			<text class="t-xs t-b t-bd" x="480" y="239" text-anchor="middle">丢弃</text>
			<text class="t-xs t-bd" x="434" y="308" text-anchor="middle">超容词元走残差旁路（Token Dropping）</text>
			<rect class="r-ok" x="538" y="152" width="54" height="52" rx="7"/>
			<text class="t-xs t-b t-ok" x="565" y="174" text-anchor="middle">加权</text>
			<text class="t-xs t-b t-ink" x="565" y="192" text-anchor="middle">汇总</text>
			<rect class="r-wn" x="634" y="54" width="262" height="114" rx="8"/>
			<text class="t-xs t-b t-wn" x="650" y="78">路线 A · 传统辅助损失 L_aux</text>
			<text class="t-xs t-mono t-ink" x="650" y="100">L = L_LM + α · E ∑ f_e P_e</text>
			<text class="t-xs t-m" x="650" y="124">• 均衡梯度直接叠加进主损失</text>
			<text class="t-xs t-m" x="650" y="144">• α 过大伤精度，α 过小仍塌缩</text>
			<rect class="r-ok" x="634" y="186" width="262" height="122" rx="8"/>
			<text class="t-xs t-b t-ok" x="650" y="210">路线 B · 无辅助损失动态偏置</text>
			<text class="t-xs t-mono t-ink" x="650" y="232">过载 → b_e − γ ；欠载 → b_e + γ</text>
			<text class="t-xs t-m" x="650" y="256">• 偏置仅影响 Top-k 选路门槛</text>
			<text class="t-xs t-m" x="650" y="276">• 不改动门控权重，零梯度干扰</text>
			<text class="t-xs t-ok t-sb" x="650" y="296">✓ 兼顾高负载均匀度与模型精度</text>
		</svg>
	</div>
	<figcaption>示意：词元同时流经共享专家与 Top-k 路由专家；单专家超出容量上限将触发词元丢弃并走残差旁路；无辅助损失动态偏置把均衡控制从梯度路径中剥离。</figcaption>
</figure>

---

## 专家容量与词元丢弃

稀疏路由如果放任自由分配，一个批次中可能出现大量词元涌向同一热门专家。在定长张量排布下，系统会按**容量因子（Capacity Factor）**$c_{\text{factor}}$ 为每个专家划定固定接收槽位数 $C$ [2][3]：

$$
C = \left\lceil \frac{N k}{E} \cdot c_{\text{factor}} \right\rceil
$$

其中 $N$ 为当前批次词元总数，$k$ 为每词元激活专家数，$E$ 为路由专家总数。

以 $N = 1\,024$、$k = 2$、$E = 8$、$c_{\text{factor}} = 1.25$ 为例，总路由分配数为 $N k = 2\,048$，理想均值每专家 $256$ 个词元，引入 $25\%$ 冗余后单专家容量上限为：

$$
C = \left\lceil \frac{1\,024 \times 2}{8} \times 1.25 \right\rceil = 320
$$

$8$ 个专家共预留 $2\,560$ 个槽位用于吸收不均衡波动。若某个热门专家依然收到 $600$ 个词元请求，超出的 $280$ 个词元无法进入该专家计算，触发**词元丢弃（Token Dropping）**——这些词元跳过该专家 FFN，仅沿残差连接直接传往下一层 [2][3]。容量因子过大则空槽位填充浪费算力，过小则丢弃率飙升损害语义完整，因此单纯调大 $c_{\text{factor}}$ 无法替代负载均衡。

---

## 负载均衡策略

如果路由器仅受主语言建模损失驱动，极易触发「马太效应」：初始阶段表现稍好的少数专家拿到更多样本、收敛更快，进而吸引更多词元，其余专家长期得不到梯度更新，最终演变为**路由塌缩（Routing Collapse）**——名义上拥有庞大的稀疏参数，实际上退化为少量稠密专家在工作 [1][3]。

### 辅助损失与 Router z-loss

传统方案在总训练损失中叠加一项可微的**辅助负载均衡损失（Auxiliary Load Balancing Loss）** [2][3]：

$$
\mathcal{L}_{\text{aux}} = \alpha \, E \sum_{e=1}^{E} f_e P_e
$$

其中 $f_e$ 是实际分配给专家 $e$ 的比例（按总分配数 $N k$ 归一化，满足 $\sum_e f_e = 1$），$P_e = \frac{1}{N}\sum_{x} p_e(x)$ 是批次内路由器分配给专家 $e$ 的平均概率，$\alpha > 0$ 为平衡系数。在理想均匀状态 $f_e = P_e = 1/E$ 下，$E \sum_e f_e P_e = 1$ 取得最小值；任何过度集中都会推高该惩罚项。

此外，为了防止路由器 logits 在深层混合精度训练中出现极端数值漂移，ST-MoE 提出了 **Router z-loss** [7]，对路由器原始 logits $z$ 的对数指数和平方施加轻量惩罚：

$$
\mathcal{L}_z = \frac{1}{N} \sum_{x} \left(\log \sum_{e=1}^{E} e^{z_e(x)}\right)^2
$$

传统辅助损失的固有矛盾在于**梯度干扰**：$\mathcal{L}_{\text{aux}}$ 与主语言任务 $\mathcal{L}_{\text{LM}}$ 共享路由器反向梯度。系数 $\alpha$ 设得过小压不住塌缩，设得过大则会强行把本应归属同一专业领域的词元推给不匹配的专家，直接拉低模型困惑度与下游精度 [5]。

### 无辅助损失动态偏置

DeepSeek 提出的**无辅助损失负载均衡（Auxiliary-Loss-Free Load Balancing）**彻底把均衡控制从梯度路径中拆离 [5][6]：为每个路由专家维护一个独立动态偏置标量 $b_e$，**只在决定 Top-$k$ 归属时叠加 $b_e$，而在计算最终输出加权系数时仍只使用原始亲和度分数 $s_e(x)$**：

$$
\mathcal{T}(x) = \operatorname{Top-}k\bigl(\{s_e(x) + b_e\}_{e=1}^{E}\bigr), \qquad \tilde{p}_e(x) = \frac{s_e(x)}{\sum_{j \in \mathcal{T}(x)} s_j(x)}
$$

每个训练步结束后，监控各专家实际负载并按固定更新步长 $\gamma$ 闭环微调偏置：

- 若专家 $e$ 本步**过载**，调低偏置 $b_e \leftarrow b_e - \gamma$，提高其入选门槛；
- 若专家 $e$ 本步**欠载**，调高偏置 $b_e \leftarrow b_e + \gamma$，吸引更多词元分流进入。

由于偏置更新不产生反向传播梯度，主任务损失可以毫无干扰地优化专家分工与门控权重，同时在极低词元丢弃率下维持全局负载均衡 [5][6]。实践中通常仅在序列级保留极微弱的补充均衡项，防止单个长序列内部出现极端偏斜 [6]。

---

## 容量、激活与边界权衡

评估 MoE 架构时，必须严格区分**总参数量**与**每词元激活参数量**：前者决定模型的知识容量上限与静态权重存储体积，后者决定单个词元的主干浮点计算量。

- **计算降维不等于存储减半**：即便每个词元只激活不到十分之一的参数，未激活专家的权重依然必须全部驻留以供任意新词元随时调用，且需要以足够的词元批量摊薄跨专家路由重排的开销。
- **对比基准必须对齐算力**：判断一个 MoE 架构是否有效，应与**同等激活计算预算或同等训练总算力**下的稠密模型对比质量，而非仅凭总参数量比较；同时核查路由稳定性、溢出率与不同领域下的真实专家分工。

---

## 参考文献

- [1] [Shazeer et al. (2017) Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)：提出稀疏门控 MoE 层、Top-k 路由与重要性负载均衡机制。
- [2] [Lepikhin et al. (2021) GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)：提出专家容量上限、词元丢弃与 Top-2 门控辅助均衡损失。
- [3] [Fedus et al. (2022) Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)：提出简化 Top-1 路由、容量因子分析与经典辅助均衡损失公式。
- [4] [Dai et al. (2024) DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)：提出细粒度专家切分与常驻共享专家结构以消除专家间知识冗余。
- [5] [Wang et al. (2024) Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664)：提出无辅助损失的动态偏置负载均衡策略，消除均衡惩罚对主任务的梯度干扰。
- [6] [DeepSeek-AI (2024) DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)：在超大规模 MoE 预训练中采用 Sigmoid 路由、共享专家与无辅助损失动态偏置均衡方案。
- [7] [Zoph et al. (2022) ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906)：系统分析稀疏路由训练稳定性并提出 Router z-loss。
