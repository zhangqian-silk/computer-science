---
pageClass: cs-article
---

# 最小 Decoder 与 KV Cache：张量流与增量推理

大语言模型（LLM，Large Language Model）在工程架构上收敛为自回归的 Decoder-only Transformer[1][2]。给定长度为 $T$ 的离散词元（Token）序列 $w_{1:T}$，模型将联合概率分解为逐位置条件概率的连乘：

$$
P_\theta(w_{1:T}) = \prod_{t=1}^{T} P_\theta(w_t \mid w_{<t})
$$

为清晰建立最小可运行骨架，本文聚焦**经典基础 Decoder**（词嵌入加绝对位置查表、Pre-LayerNorm、标准多头注意力与两层 GELU 前馈网络），将系统工程视角切分为四个正交维度：**逐层张量流转与维度符号**、**多头切分与内存步长视图**、**由因果掩码导出的键值缓存（KV Cache，Key-Value Cache）机制**，以及**缓存容量账与数值等价性边界**。

---

## 逐层张量流与经典基础骨架

全系列统一使用以下维度符号约定：批大小 $B$（一次并行处理的序列数）、本次前向输入长度 $T$、历史缓存长度 $S_{\text{past}}$、拼接后总长度 $S_{\text{total}} = S_{\text{past}} + T$、层数 $L$、单字隐藏维度 $d$、注意力头数 $H$、单头维度 $D = d / H$、前馈网络中间宽度 $d_{\text{ff}}$、词表大小 $V$，以及单元素字节数 $b$。

离散词元编号矩阵 $W \in \{0, \dots, V - 1\}^{B \times T}$ 进入网络后，同时通过两张可学习查找表映射为初始浮点隐藏状态 $X^{(0)} \in \mathbb{R}^{B \times T \times d}$：

$$
X^{(0)} = E_{\text{tok}}[W] + E_{\text{pos}}\!\left[\text{start\_pos} : \text{start\_pos} + T\right]
$$

其中词嵌入表 $E_{\text{tok}} \in \mathbb{R}^{V \times d}$ 回答「每个位置是什么词元」，绝对位置嵌入表 $E_{\text{pos}} \in \mathbb{R}^{S_{\max} \times d}$ 回答「每个词元排在第几位」，$S_{\max}$ 构成经典绝对位置表的上下文长度硬上限。随后张量 $X$ 依次穿过 $L$ 层结构相同的 Decoder 块，最后经末层层归一化（LayerNorm，Layer Normalization）[3] 与输出线性投影 $W_{\text{lm}} \in \mathbb{R}^{d \times V}$ 得到每个位置对全部 $V$ 个候选词元的未归一化打分（Logits）$Z \in \mathbb{R}^{B \times T \times V}$。

单个经典 Decoder 块由两条残差子层串联构成，每条子层遵循先归一化（Pre-LayerNorm）再计算并叠加残差的范式：

$$
\begin{aligned}
X' &= X + \operatorname{CausalSelfAttention}\!\left(\operatorname{LayerNorm}(X),\; \text{past\_kv}\right) \\
X_{\text{out}} &= X' + \operatorname{FFN}\!\left(\operatorname{LayerNorm}(X')\right)
\end{aligned}
$$

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 272" role="img" aria-labelledby="dec-t-flow dec-d-flow">
			<title id="dec-t-flow">经典 Decoder-only Transformer 单层前向传播张量流转示意</title>
			<desc id="dec-d-flow">形状为 [B, T, d] 的隐藏状态经 LayerNorm 后进入因果多头注意力子层，投影为 Q、K、V 并切分为 H 个头、拼接历史 KV 缓存、施加因果掩码计算注意力输出再叠加残差；随后再次 LayerNorm 进入两层 GELU 前馈网络，先升维至 d_ff 再压回 d，最后叠加残差传给下一层。</desc>
			<defs>
				<marker id="dec-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="dec-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="dec-ah-ex" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="r-user" x="14" y="100" width="98" height="68" rx="8"/>
			<text class="t-kicker t-user" x="63" y="120" text-anchor="middle">INPUT</text>
			<text class="t-b t-s t-ink" x="63" y="140" text-anchor="middle">隐藏状态 X</text>
			<text class="t-xs t-mono t-m" x="63" y="157" text-anchor="middle">[B, T, d]</text>
			<path class="ln" d="M112 134L146 134" marker-end="url(#dec-ah)"/>
			<path class="ln dash" d="M126 134L126 42L444 42L444 115" marker-end="url(#dec-ah)"/>
			<rect class="lbl-chip" x="234" y="30" width="104" height="22" rx="4"/>
			<text class="t-xs t-m" x="286" y="45" text-anchor="middle">残差直通路径</text>
			<rect class="r-model" x="150" y="72" width="252" height="126" rx="10"/>
			<text class="t-kicker t-model" x="166" y="92">CAUSAL MHA · 词间通信</text>
			<text class="t-xs t-ink" x="166" y="114">1. LayerNorm → 投影 Q, K, V 拆 H 头</text>
			<text class="t-xs t-ink" x="166" y="134">2. 拼接 past_kv → 点积 QKᵀ/√D</text>
			<text class="t-xs t-b t-model" x="166" y="154">3. 上三角因果掩码 (-∞) → Softmax</text>
			<text class="t-xs t-m" x="166" y="174">4. 权重 × V → 合并多头经 W_O 输出</text>
			<path class="ln-model" d="M402 134L428 134" marker-end="url(#dec-ah-mod)"/>
			<circle class="r-model" cx="444" cy="134" r="13"/>
			<text class="step-num t-model" x="444" y="138" text-anchor="middle">+</text>
			<path class="ln" d="M457 134L488 134" marker-end="url(#dec-ah)"/>
			<path class="ln dash" d="M472 134L472 232L716 232L716 152" marker-end="url(#dec-ah)"/>
			<rect class="lbl-chip" x="544" y="220" width="104" height="22" rx="4"/>
			<text class="t-xs t-m" x="596" y="235" text-anchor="middle">残差直通路径</text>
			<rect class="r-exec" x="492" y="72" width="184" height="126" rx="10"/>
			<text class="t-kicker t-exec" x="508" y="92">FEED-FORWARD · 单字加工</text>
			<text class="t-xs t-ink" x="508" y="116">1. LayerNorm 稳定特征分布</text>
			<text class="t-xs t-b t-exec" x="508" y="136">2. fc1 临时升维 d → d_ff (4d)</text>
			<text class="t-xs t-ink" x="508" y="156">3. GELU 逐元素非线性筛选</text>
			<text class="t-xs t-m" x="508" y="176">4. fc2 压回 [B, T, d] 对齐主干</text>
			<path class="ln-exec" d="M676 134L700 134" marker-end="url(#dec-ah-ex)"/>
			<circle class="r-exec" cx="716" cy="134" r="13"/>
			<text class="step-num t-exec" x="716" y="138" text-anchor="middle">+</text>
			<path class="ln" d="M729 134L746 134" marker-end="url(#dec-ah)"/>
			<rect class="r-ok" x="748" y="100" width="58" height="68" rx="8"/>
			<text class="t-kicker t-ok" x="777" y="122" text-anchor="middle">NEXT</text>
			<text class="t-xs t-b t-ink" x="777" y="142" text-anchor="middle">输出</text>
			<text class="t-xs t-mono t-m" x="777" y="157" text-anchor="middle">B,T,d</text>
		</svg>
	</div>
	<figcaption>示意：经典 Decoder-only Transformer 单层前向传播。标准多头注意力子层负责序列内部不同位置的横向信息聚合，两层 GELU 前馈子层对每个位置独立执行升维加工再压回，残差通路保留梯度与表示主干。</figcaption>
</figure>

把两条子层的职责边界切开后，参数分布与推理缓存的格局可以直接算清：

- **标准多头注意力（MHA，Multi-Head Attention）承担词间通信**：只有这一步让不同位置的词元交互。缩放点积注意力定义为：

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{D}} + M\right) V
$$

其中除以 $\sqrt{D}$ 抵消高维点积的方差膨胀，避免未归一化分数落入 $\operatorname{softmax}$ 饱和区；$M$ 为上三角因果掩码矩阵。单层 $W_Q, W_K, W_V, W_O$ 四个线性投影矩阵合计约 $4 d^2$ 参数，同时产生了推理期必须持久保留的历史 $K, V$ 状态。

- **两层前馈网络（FFN，Feed-Forward Network）承担单字独立加工与参数主体**：每个位置独立通过同一组两层全连接与高斯误差线性单元（GELU，Gaussian Error Linear Unit）[4]，词元之间不发生任何横向通信：

$$
\operatorname{FFN}(x) = \operatorname{GELU}(x W_1 + b_1)\, W_2 + b_2
$$

经典配置取 $d_{\text{ff}} = 4 d$，单层两块矩阵合计约 $2 d \cdot d_{\text{ff}} = 8 d^2$ 参数，**占单层总权重约 $2/3$**。由于每个词元算完后立即压回 $d$ 维且不依赖其他位置，增大 $d_{\text{ff}}$ 只增加模型权重，**完全不增加 KV Cache 显存**；而增大层数 $L$ 则同时线性放大串行延迟与 KV Cache 体积。

---

## 多头切分与张量步长视图

多头注意力并不是把计算拆成 $H$ 个孤立的小模型，而是将线性投影后的 $[B, T, d]$ 经 `view` 与 `transpose` 重排为四维张量 $[B, H, T, D]$。在底层批量矩阵乘法（Batched GEMM，Batched General Matrix Multiply）约定中，矩阵乘法只作用于最后两维：前两维 $(B, H)$ 作为互不干扰的并行索引——不同请求互不串行读取，不同注意力头在各自 $D$ 维子空间内独立算出 $[T, S_{\text{total}}]$ 注意力表，算完加权值矩阵后再反向重排拼接，交由 $W_O$ 统一融合。

理解 `view`、`transpose` 与 `contiguous` 的底层开销，关键在于区分物理缓冲区与逻辑元数据：张量底层始终是一段一维连续内存，访问元素 $(i_0, i_1, \dots)$ 按 $\sum_r i_r \cdot \text{stride}_r$ 寻址。`view` 与 `transpose` 均为零拷贝操作，仅修改 `shape` 与 `stride`；但 `transpose` 会使逻辑相邻元素在物理内存中发生步长倒挂，因此在合并多头重新调用 `view` 之前须执行 `contiguous` 按新顺序重排底层内存。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 248" role="img" aria-labelledby="mh-t mh-d">
			<title id="mh-t">多头视图重排与因果掩码（普通 Prefill 与分块 Prefill）示意</title>
			<desc id="mh-d">左侧展示形状从 [B, T, d] 经零拷贝 view 与 transpose 重排为 [B, H, T, D]，前两维作为独立批处理轴并行执行矩阵乘；右侧展示 3x3 普通 Prefill 因果掩码与已有 2 个历史词元后的 2x4 分块 Prefill 偏移掩码。</desc>
			<defs>
				<marker id="mh-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mh-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="386" height="216" rx="10"/>
			<text class="t-kicker t-ctx" x="32" y="38">VIEW &amp; TRANSPOSE · 多头切分（零拷贝改元数据）</text>
			<rect class="r-ctx" x="32" y="54" width="104" height="62" rx="6"/>
			<text class="t-xs t-b t-ink" x="84" y="76" text-anchor="middle">投影后矩阵</text>
			<text class="t-xs t-mono t-m" x="84" y="96" text-anchor="middle">[B, T, d]</text>
			<path class="ln" d="M136 85L162 85" marker-end="url(#mh-ah)"/>
			<rect class="r-obs" x="166" y="54" width="102" height="62" rx="6"/>
			<text class="t-xs t-b t-ink" x="217" y="76" text-anchor="middle">view 切头</text>
			<text class="t-xs t-mono t-obs" x="217" y="96" text-anchor="middle">[B, T, H, D]</text>
			<path class="ln-model" d="M268 85L290 85" marker-end="url(#mh-ah-mod)"/>
			<rect class="r-model" x="294" y="54" width="94" height="62" rx="6"/>
			<text class="t-xs t-b t-model" x="341" y="76" text-anchor="middle">transpose</text>
			<text class="t-xs t-mono t-model" x="341" y="96" text-anchor="middle">[B, H, T, D]</text>
			<rect class="card-soft" x="32" y="132" width="356" height="84" rx="8"/>
			<text class="t-xs t-b t-ink" x="46" y="154">Batched GEMM 约定：前两维并行隔离，仅乘最后两维</text>
			<text class="t-xs t-mono t-model" x="46" y="175">Q [B,H,T,D] @ Kᵀ [B,H,D,S] → [B,H,T,S]</text>
			<text class="t-xs t-m" x="46" y="198">算完权重 × V 后反序 transpose + contiguous + view 拼回 [B, T, d]</text>
			<rect class="zone-subtle" x="422" y="16" width="382" height="216" rx="10"/>
			<text class="t-kicker t-bd" x="438" y="38">CAUSAL MASK · 下三角可见，上三角置 -∞</text>
			<text class="t-xs t-b t-ink" x="438" y="60">普通 Prefill（S_past=0, T=3）</text>
			<rect class="tok-ok" x="438" y="70" width="34" height="24" rx="3"/><text class="t-xs t-ok" x="455" y="86" text-anchor="middle">ok</text>
			<rect class="tok-bd" x="476" y="70" width="34" height="24" rx="3"/><text class="t-xs t-bd" x="493" y="86" text-anchor="middle">-∞</text>
			<rect class="tok-bd" x="514" y="70" width="34" height="24" rx="3"/><text class="t-xs t-bd" x="531" y="86" text-anchor="middle">-∞</text>
			<rect class="tok-ok" x="438" y="98" width="34" height="24" rx="3"/><text class="t-xs t-ok" x="455" y="114" text-anchor="middle">ok</text>
			<rect class="tok-ok" x="476" y="98" width="34" height="24" rx="3"/><text class="t-xs t-ok" x="493" y="114" text-anchor="middle">ok</text>
			<rect class="tok-bd" x="514" y="98" width="34" height="24" rx="3"/><text class="t-xs t-bd" x="531" y="114" text-anchor="middle">-∞</text>
			<rect class="tok-ok" x="438" y="126" width="34" height="24" rx="3"/><text class="t-xs t-ok" x="455" y="142" text-anchor="middle">ok</text>
			<rect class="tok-ok" x="476" y="126" width="34" height="24" rx="3"/><text class="t-xs t-ok" x="493" y="142" text-anchor="middle">ok</text>
			<rect class="tok-ok" x="514" y="126" width="34" height="24" rx="3"/><text class="t-xs t-ok" x="531" y="142" text-anchor="middle">ok</text>
			<text class="t-xs t-b t-ink" x="614" y="60">分块 Prefill（S_past=2, T=2）</text>
			<text class="t-xs t-mono t-m" x="614" y="76">k=0   k=1   k=2   k=3</text>
			<rect class="tok-hi" x="614" y="84" width="34" height="24" rx="3"/><text class="t-xs t-ctx" x="631" y="100" text-anchor="middle">ok</text>
			<rect class="tok-hi" x="652" y="84" width="34" height="24" rx="3"/><text class="t-xs t-ctx" x="669" y="100" text-anchor="middle">ok</text>
			<rect class="tok-ok" x="690" y="84" width="34" height="24" rx="3"/><text class="t-xs t-ok" x="707" y="100" text-anchor="middle">ok</text>
			<rect class="tok-bd" x="728" y="84" width="34" height="24" rx="3"/><text class="t-xs t-bd" x="745" y="100" text-anchor="middle">-∞</text>
			<rect class="tok-hi" x="614" y="112" width="34" height="24" rx="3"/><text class="t-xs t-ctx" x="631" y="128" text-anchor="middle">ok</text>
			<rect class="tok-hi" x="652" y="112" width="34" height="24" rx="3"/><text class="t-xs t-ctx" x="669" y="128" text-anchor="middle">ok</text>
			<rect class="tok-ok" x="690" y="112" width="34" height="24" rx="3"/><text class="t-xs t-ok" x="707" y="128" text-anchor="middle">ok</text>
			<rect class="tok-ok" x="728" y="112" width="34" height="24" rx="3"/><text class="t-xs t-ok" x="745" y="128" text-anchor="middle">ok</text>
			<rect class="card" x="438" y="168" width="350" height="48" rx="6"/>
			<text class="t-xs t-b t-ink" x="452" y="188">通用遮蔽条件：k_pos &gt; q_pos（其中 q_pos = S_past + i）</text>
			<text class="t-xs t-m" x="452" y="206">当单步 Decode（T=1）时，q_pos 位于最末位，天然无需掩码</text>
		</svg>
	</div>
	<figcaption>示意：左侧为多头切分的零拷贝元数据重排过程；右侧展示普通 Prefill 与分块 Prefill 下的因果掩码矩阵，二者统一由 k_pos &gt; S_past + i 判定。</figcaption>
</figure>

---

## 从因果掩码直接推导 KV Cache

因果掩码在 $\operatorname{softmax}$ 之前将所有 $k_{\text{pos}} > q_{\text{pos}}$ 的分数置为 $-\infty$，使得 $\exp(-\infty) = 0$，未来位置对当前位置的注意力权重严格为零。

**这一约束在推理期导出一条决定系统形态的不变量：当第 $S$ 个新词元到达时，此前所有历史位置 $0 \dots S-1$ 的键向量 $K$ 与值向量 $V$ 均不依赖后续输入，在剩余整个生成过程中永远保持不变。**

若推理不做缓存，每生成一个新词元都需把不断变长的前缀重新送入网络全量前向计算。设提示词长度为 $S_{\text{in}}$、生成长度为 $T_{\text{out}}$，则全量重算累计处理的词元总数为：

$$
N_{\text{recompute}} = \sum_{t=0}^{T_{\text{out}}-1} (S_{\text{in}} + t) = T_{\text{out}} S_{\text{in}} + \frac{T_{\text{out}}(T_{\text{out}} - 1)}{2} = O(T_{\text{out}}^2)
$$

其中绝大部分计算都在重复投影早已算过的历史 $K$ 与 $V$。将每层历史位置的 $K$、$V$ 张量以只追加（Append-only）缓冲持久保存在显存中，即构成 **KV Cache**，并将一次生成自然劈分为两个计算特征迥异的阶段：

- **Prefill（预填充）**：将整段提示词 $[B, S_{\text{in}}, d]$ 一次性并行前向计算，通过大矩阵乘法（GEMM，General Matrix Multiply）填充全部 $L$ 层的初始 KV Cache，并由末位置输出首个生成词元。
- **Decode（自回归解码）**：后续每步仅输入刚生成的单个词元 $[B, 1, d]$，仅算单步 $(q_t, k_t, v_t)$，把 $(k_t, v_t)$ 追加至缓存末尾，再用单行 $q_t$ 扫描完整历史缓存计算注意力。此时每步线性投影退化为矩阵-向量乘（GEMV，General Matrix-Vector Multiply），总投影工作量从 $O(T_{\text{out}}^2)$ 骤降至 $O(S_{\text{in}} + T_{\text{out}})$。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 238" role="img" aria-labelledby="kv-t-inc kv-d-inc">
			<title id="kv-t-inc">Prefill 填充缓存与 Decode 增量查询对比</title>
			<desc id="kv-d-inc">上方展示 Prefill 阶段：整段提示词并行投影生成完整 K、V 写入缓存，并由末位置输出首个生成词元；下方展示 Decode 阶段：仅将新生成的单个词元投影出 q_t、k_t、v_t，把 k_t、v_t 追加到缓存末尾，再用单行 q_t 读取全部历史 K、V 完成注意力计算。</desc>
			<defs>
				<marker id="kv-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kv-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kv-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone-subtle" x="16" y="14" width="788" height="92" rx="10"/>
			<text class="t-kicker t-model" x="30" y="34">PHASE 1 · PREFILL（整段提示词并行计算，建立初始 KV Cache）</text>
			<rect class="r-user" x="30" y="48" width="44" height="28" rx="4"/><text class="t-xs t-user" x="52" y="66" text-anchor="middle">t₀</text>
			<rect class="r-user" x="78" y="48" width="44" height="28" rx="4"/><text class="t-xs t-user" x="100" y="66" text-anchor="middle">t₁</text>
			<rect class="r-user" x="126" y="48" width="44" height="28" rx="4"/><text class="t-xs t-user" x="148" y="66" text-anchor="middle">t₂</text>
			<rect class="r-user" x="174" y="48" width="44" height="28" rx="4"/><text class="t-xs t-user" x="196" y="66" text-anchor="middle">t₃</text>
			<text class="t-xs t-mono t-m" x="124" y="94" text-anchor="middle">输入形状 [B, S_in, d]</text>
			<path class="ln" d="M226 62L272 62" marker-end="url(#kv-ah)"/>
			<rect class="r-model" x="276" y="42" width="186" height="46" rx="8"/>
			<text class="t-s t-b t-ink" x="369" y="62" text-anchor="middle">全量矩阵乘 GEMM</text>
			<text class="t-xs t-m" x="369" y="79" text-anchor="middle">并行算出 K₀..₃, V₀..₃</text>
			<path class="ln-ctx" d="M462 62L506 62" marker-end="url(#kv-ah-ctx)"/>
			<rect class="r-ctx-hi" x="510" y="42" width="142" height="46" rx="8"/>
			<text class="t-xs t-b t-ctx" x="581" y="61" text-anchor="middle">写入 KV Cache</text>
			<text class="t-xs t-mono t-m" x="581" y="78" text-anchor="middle">[2, L, B, H, 4, D]</text>
			<path class="ln-ok" d="M652 62L692 62" marker-end="url(#kv-ah-ok)"/>
			<rect class="r-ok" x="696" y="46" width="90" height="36" rx="6"/>
			<text class="t-xs t-b t-ok" x="741" y="68" text-anchor="middle">首字 y₀</text>
			<rect class="zone-subtle" x="16" y="122" width="788" height="102" rx="10"/>
			<text class="t-kicker t-ctx" x="30" y="142">PHASE 2 · DECODE（每步仅输入 1 个新词元，追加并读取全量历史 KV）</text>
			<rect class="r-user" x="30" y="158" width="66" height="32" rx="4"/>
			<text class="t-xs t-b t-user" x="63" y="178" text-anchor="middle">新词 yₜ</text>
			<text class="t-xs t-mono t-m" x="63" y="209" text-anchor="middle">[B, 1, d]</text>
			<path class="ln" d="M100 174L146 174" marker-end="url(#kv-ah)"/>
			<rect class="r-exec" x="150" y="152" width="166" height="48" rx="8"/>
			<text class="t-s t-b t-ink" x="233" y="172" text-anchor="middle">仅算单步 qₜ, kₜ, vₜ</text>
			<text class="t-xs t-exec" x="233" y="189" text-anchor="middle">矩阵-向量乘 GEMV</text>
			<path class="ln-ctx" d="M316 174L362 174" marker-end="url(#kv-ah-ctx)"/>
			<rect class="r-ctx" x="366" y="152" width="286" height="54" rx="8"/>
			<text class="t-xs t-b t-ink" x="380" y="170">追加 kₜ, vₜ 并扫描完整缓存</text>
			<rect class="tok-muted" x="380" y="177" width="38" height="20" rx="3"/><text class="t-xs t-m" x="399" y="191" text-anchor="middle">KV₀</text>
			<rect class="tok-muted" x="422" y="177" width="38" height="20" rx="3"/><text class="t-xs t-m" x="441" y="191" text-anchor="middle">KV₁</text>
			<rect class="tok-muted" x="464" y="177" width="38" height="20" rx="3"/><text class="t-xs t-m" x="483" y="191" text-anchor="middle">KV₂</text>
			<rect class="tok-muted" x="506" y="177" width="38" height="20" rx="3"/><text class="t-xs t-m" x="525" y="191" text-anchor="middle">KV₃</text>
			<rect class="tok-hi" x="548" y="177" width="44" height="20" rx="3"/><text class="t-xs t-b t-ctx" x="570" y="191" text-anchor="middle">+KVₜ</text>
			<text class="t-xs t-mono t-m" x="622" y="191" text-anchor="middle">qₜ · Kᵀ</text>
			<path class="ln-ok" d="M652 174L692 174" marker-end="url(#kv-ah-ok)"/>
			<rect class="r-ok" x="696" y="156" width="90" height="36" rx="6"/>
			<text class="t-xs t-b t-ok" x="741" y="178" text-anchor="middle">下一字 yₜ₊₁</text>
		</svg>
	</div>
	<figcaption>示意：因果掩码确保历史 K、V 在后续步骤中保持不变。Prefill 一次填充初始缓存，Decode 每步仅做长度 1 的增量投影并读取全量历史缓存。</figcaption>
</figure>

---

## 经典 MHA 的 KV Cache 容量账

KV Cache 以显存空间换取计算时间。在经典标准 MHA 中，每层每个头都独立保存一份键与值张量，因此 $B$ 条长度为 $S$ 的序列在 $L$ 层中占用的 KV Cache 原始字节数为：

$$
M_{\text{KV}} = 2 \cdot L \cdot B \cdot S \cdot H \cdot D \cdot b = 2 \cdot L \cdot B \cdot S \cdot d \cdot b
$$

其中系数 $2$ 对应 $K$ 与 $V$ 两份张量，$b$ 为单元素字节数（FP32 取 $4$，BF16/FP16 取 $2$，FP8/INT8 取 $1$）。从公式可直接看出，KV 容量与批大小 $B$、序列长度 $S$、层数 $L$ 及隐藏宽度 $d$ 均呈严格线性正比：

| 模型规模示例 | 配置（$L, H, D$，精度） | 单词元 KV 体积 | 长上下文单请求体积 | 工程启示 |
| --- | --- | --- | --- | --- |
| 教学验证模型 | $L=4, H=4, D=32$（FP32，$b=4$） | $4\text{ KiB}$ | $S=512$ 时占 $2.0\text{ MiB}$ | 便于在 CPU 上逐字节核对理论账与张量实际内存 |
| 经典 7B/8B 规格（MHA） | $L=32, H=32, D=128$（BF16，$b=2$） | $512\text{ KiB}$ | $S=32\,768$ 时占 **$16\text{ GiB}$** | 仅单条请求的缓存即追平甚至超过模型本身权重体积 |

这也直接揭示了经典 MHA 在长上下文与高并发服务中的核心矛盾：当上下文拉长至数万词元、并发批大小放大至数十条时，KV Cache 不仅迅速耗尽显存，还迫使每步 Decode 从片外显存搬运海量历史缓存——这正是现代大模型随后引入头共享压缩与位置编码重构的直接动因。

---

## 核心实现路径与常见隐蔽缺陷

将经典骨架的入口位置查表与单层增量注意力抽离为最小实现，最容易出错的两个接口边界清晰可见——**绝对位置偏移 `start_pos`** 与 **分块因果掩码偏移**：

```python
def model_forward(input_ids, tok_emb, pos_emb, blocks, final_norm, lm_head, past_kv=None):
    # input_ids: [B, T]，Prefill 时 T = S_in，Decode 时 T = 1
    B, T = input_ids.shape
    start_pos = 0 if past_kv is None else past_kv.seq_len
    positions = arange(start_pos, start_pos + T)
    x = tok_emb(input_ids) + pos_emb(positions)[None, :, :]    # [B, T, d]
    next_layers = []
    for layer_idx, block in enumerate(blocks):
        layer_past = None if past_kv is None else past_kv.layers[layer_idx]
        x, layer_next = block(x, past_kv=layer_past)
        next_layers.append(layer_next)
    return lm_head(final_norm(x)), next_layers                 # logits: [B, T, V]


def causal_mha_forward(x, w_q, w_k, w_v, w_o, H, D, past_kv=None):
    # split_heads: [B, T, d] -> view([B, T, H, D]) -> transpose(1, 2) -> [B, H, T, D]
    q = split_heads(w_q(x), H, D)
    k = split_heads(w_k(x), H, D)
    v = split_heads(w_v(x), H, D)

    S_past = 0 if past_kv is None else past_kv[0].shape[2]
    if past_kv is not None:
        k = concat([past_kv[0], k], dim=2)                     # [B, H, S_past + T, D]
        v = concat([past_kv[1], v], dim=2)
    next_kv = (k, v)

    scores = (q @ k.transpose(-2, -1)) / sqrt(D)               # [B, H, T, S_total]
    if T > 1:                                                  # Prefill 与分块 Prefill 均须加 S_past 偏移
        q_pos = arange(S_past, S_past + T)[:, None]
        k_pos = arange(0, S_past + T)[None, :]
        scores = scores.masked_fill(k_pos > q_pos, -inf)

    out = softmax(scores, dim=-1) @ v                          # [B, H, T, D]
    out = out.transpose(1, 2).contiguous().view(B, T, H * D)   # 合并多头回 [B, T, d]
    return w_o(out), next_kv
```

在编写与调试增量推理时，两类静默错误不会触发任何张量形状异常，却会直接破坏生成结果：

<div class="cs-pair">
	<div class="is-bad">
		<span class="cs-pair__tag">易错做法</span>
		<p>Decode 步直接按当前输入长度 <code>arange(0, T)</code> 查位置表，并通过人工肉眼对比“生成文本像不像”来验收 KV Cache。</p>
		<p class="cs-pair__why">Decode 时 <code>T = 1</code>，每个新词元都会被误查位置 0 的向量；而在随机采样下，数值偏差可能被掩盖或随机放大，肉眼无法定位偏移或掩码错位。</p>
	</div>
	<div class="is-good">
		<span class="cs-pair__tag">可靠做法</span>
		<p>统一由 <code>start_pos = past_kv.seq_len</code> 驱动位置查表与分块掩码偏移，并在固定随机种子与前缀下逐位比对“全量重算”与“增量缓存”每一步的 Logits 最大绝对误差。</p>
		<p class="cs-pair__why">FP32 精度下两条路径每步最大绝对误差应稳定低于 $10^{-5}$，且贪心解码序列逐位一致，能将任何位置偏移、掩码错位或缓存拼接缺陷在第一步立刻暴露。</p>
	</div>
</div>

---

## 工程边界与常见失效对照

检验一套最小 Decoder 与 KV Cache 实现是否严密，应固定小型配置执行四类不变量验证：**因果不变性**（篡改 $t+1$ 之后输入，断言 $0 \dots t$ 输出误差严格为 $0$）、**批次独立性**（互换批内样本顺序，输出严格对应互换）、**多步与分块 KV 等价性**（核对每步 Logits 最大误差 $< 10^{-5}$）以及**字节账核对**（实际分配张量字节数与 $2 L B S H D b$ 逐字节一致），并配套「漏传 `start_pos` 必然显著偏离」的反面用例。需注意，CPU 语义验证仅保证数学与接口正确，不代表 GPU 真实加速比。

| 常见现象 | 核心根因 | 排查与工程对策 |
| --- | --- | --- |
| Prefill 输出正常，进入 Decode 后生成迅速退化或复读 | 位置查表漏传 `start_pos = past_kv.seq_len`，新词元全按位置 0 查表 | 构造单步 Decode 对比测试，断言 `logits_full[:, -1]` 与增量步最大误差 $< 10^{-5}$ |
| 分块 Prefill 输出与整段 Prefill 不一致 | `past_kv` 非空且 `T > 1` 时，因果掩码仍按 `k_pos > i` 遮蔽而漏加 `S_past` | 统一使用 `k_pos > S_past + i` 构造掩码，并加入多段分块等价性单元测试 |
| 批内并发多条不同请求时出现内容互相干扰 | `view` / `transpose` 轴号写错，或归一化误沿 Batch 维归约 | 执行批次样本互换测试（Batch Independence），排查一切跨样本广播操作 |
| 长序列训练或推理时注意力权重出现 `NaN` | 因果掩码整行全被置为 $-\infty$（如全 `<PAD>` 行）导致 `softmax` 出现 $0/0$ | 确保每行至少保留一个有效可见位置，或在 FP32 中执行 Softmax 后清零无效位 |
| 合并多头调用 `view` 时抛出不连续张量异常 | `transpose(1, 2)` 仅交换步长元数据导致物理内存非连续 | 调用 `transpose(1, 2).contiguous().view(...)` 或改用 `reshape` 完成内存重排 |
| 序列长度刚超过上限即触发索引越界 | 经典绝对位置表 `pos_emb` 物理行数固定为 `max_seq_len` | 显式校验 `start_pos + T <= max_seq_len`，长上下文场景改用相对/旋转位置编码 |

---

## 参考文献

- [1] [Vaswani 等：Attention Is All You Need（NeurIPS 2017）](https://arxiv.org/abs/1706.03762)：提出原始 Transformer 与 Scaled Dot-Product Multi-Head Attention 架构。
- [2] [Radford 等：Language Models are Unsupervised Multitask Learners（GPT-2，2019）](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)：系统确立 Pre-LayerNorm Decoder-only 语言模型骨架与自回归生成范式。
- [3] [Ba 等：Layer Normalization（2016）](https://arxiv.org/abs/1607.06450)：提出沿特征维度做均值与方差归一化的 LayerNorm 方法。
- [4] [Hendrycks & Gimpel：Gaussian Error Linear Units (GELUs)（2016）](https://arxiv.org/abs/1606.08415)：提出经典 Transformer 前馈网络默认采用的平滑非线性激活函数 GELU。
