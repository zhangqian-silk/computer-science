---
pageClass: cs-article
---

# Transformer 架构

**Transformer** 彻底抛弃了循环递推主干，转而将「跨位置全局交互的多头注意力」与「逐位置独立变换的前馈网络」交替堆叠，再以残差连接和归一化维持统一的层间接口 [1]。任意两位置间的信息路径长度从此缩短为常数 $O(1)$，训练阶段得以跨整条序列全面并行；但它的完整行为并非只由注意力公式决定，归一化位置、位置编码、可见性掩码与读出目标共同塑造了不同架构家族。

---

## 层结构与归一化

设批大小为 $B$、序列长度为 $n$、隐藏宽度为 $d_{\text{model}}$、注意力头数为 $n_{\text{head}}$、单头维度为 $d_{\text{head}} = d_{\text{model}} / n_{\text{head}}$、前馈网络中间宽度为 $d_{\text{ff}}$。离散词元查嵌入表并结合位置信息（加性绝对位置向量，或在注意力层内部施加相对偏置与旋转位置编码）后，形成输入隐藏张量 $H^{(0)} \in \mathbb{R}^{B \times n \times d_{\text{model}}}$。

### Pre-LN 与 Post-LN

原始论文采用 **Post-LN** 结构，将层归一化（LayerNorm）置于残差相加之后 [1]；现代深层模型普遍转向 **Pre-LN** 结构，将归一化前移到每个子层的输入端 [2]：

$$
\text{Pre-LN}:\quad
\tilde{H}^{(\ell)} = H^{(\ell-1)} + \operatorname{MHA}\!\left(\operatorname{LN}\!\left(H^{(\ell-1)}\right)\right),\qquad
H^{(\ell)} = \tilde{H}^{(\ell)} + \operatorname{FFN}\!\left(\operatorname{LN}\!\left(\tilde{H}^{(\ell)}\right)\right)
$$

$$
\text{Post-LN}:\quad
\tilde{H}^{(\ell)} = \operatorname{LN}\!\left(H^{(\ell-1)} + \operatorname{MHA}\!\left(H^{(\ell-1)}\right)\right),\qquad
H^{(\ell)} = \operatorname{LN}\!\left(\tilde{H}^{(\ell)} + \operatorname{FFN}\!\left(\tilde{H}^{(\ell)}\right)\right)
$$

**Pre-LN 在残差主干上保留了一条不被任何归一化截断的恒等直通路径。** 理论与实证分析表明，Post-LN 在初始化阶段的输出层附近梯度方差极大，必须依赖精细的学习率预热（Warmup）才能收敛；Pre-LN 使各层梯度尺度在训练初期就保持平稳，即便加深到上百层也能稳定优化，代价是深层残差累积可能削弱顶层表示的相对更新幅度，需要在末层额外补充一次最终归一化 [2]。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 328" role="img" aria-labelledby="tr-t-ln tr-d-ln">
			<title id="tr-t-ln">Pre-LN 与 Post-LN Transformer Block 残差路径与子层分工对照</title>
			<desc id="tr-d-ln">左右两栏对称对比 Pre-LN 与 Post-LN 结构。左栏 Pre-LN 中绿色恒等残差主干直线贯通输入到输出，LN 位于多头注意力与前馈网络支路内部，反向梯度无阻直达底层；右栏 Post-LN 中 LN 直接串联在残差加法之后，每次叠加都截断主干，深层初始化易引发梯度失稳。</desc>
			<defs>
				<marker id="tr-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tr-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tr-ah-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="414" height="296" rx="10"/>
			<text class="t-kicker t-ok" x="32" y="38">01 · Pre-LN（现代深层主流 · 梯度直通主干）</text>
			<rect class="r-user" x="32" y="72" width="56" height="36" rx="6"/>
			<text class="t-xs t-mono t-b t-ink" x="60" y="94" text-anchor="middle">Hˡ⁻¹</text>
			<path class="ln-ok" d="M92 90H390" marker-end="url(#tr-ah-ok)"/>
			<circle class="r-ok" cx="218" cy="90" r="12"/>
			<text class="t-s t-b t-ok" x="218" y="95" text-anchor="middle">+</text>
			<circle class="r-ok" cx="356" cy="90" r="12"/>
			<text class="t-s t-b t-ok" x="356" y="95" text-anchor="middle">+</text>
			<rect class="r-ok" x="396" y="72" width="24" height="36" rx="5"/>
			<text class="t-xs t-mono t-b t-ok" x="408" y="94" text-anchor="middle">Hˡ</text>
			<text class="t-xs t-ok t-sb" x="286" y="72" text-anchor="middle">无截断恒等残差公路</text>
			<path class="ln" d="M114 90V178H132" marker-end="url(#tr-ah-m)"/>
			<path class="ln" d="M204 178H218V106" marker-end="url(#tr-ah-m)"/>
			<rect class="r-obs" x="136" y="128" width="68" height="28" rx="5"/>
			<text class="t-xs t-b t-obs" x="170" y="146" text-anchor="middle">LN / RMS</text>
			<rect class="r-model" x="136" y="162" width="68" height="32" rx="6"/>
			<text class="t-xs t-b t-model" x="170" y="182" text-anchor="middle">MHA 通信</text>
			<path class="ln" d="M250 90V178H268" marker-end="url(#tr-ah-m)"/>
			<path class="ln" d="M340 178H356V106" marker-end="url(#tr-ah-m)"/>
			<rect class="r-obs" x="272" y="128" width="68" height="28" rx="5"/>
			<text class="t-xs t-b t-obs" x="306" y="146" text-anchor="middle">LN / RMS</text>
			<rect class="r-exec" x="272" y="162" width="68" height="32" rx="6"/>
			<text class="t-xs t-b t-exec" x="306" y="182" text-anchor="middle">FFN 加工</text>
			<rect class="card-soft" x="32" y="232" width="382" height="62" rx="8"/>
			<text class="t-xs t-b t-ok" x="48" y="254">梯度行为：∂Hˡ / ∂Hˡ⁻¹ = I + 支路雅可比</text>
			<text class="t-xs t-m" x="48" y="276">初始化即平稳，可省去脆弱预热，需在末层额外补一次 LN</text>
			<rect class="zone-subtle" x="450" y="16" width="414" height="296" rx="10"/>
			<text class="t-kicker t-wn" x="466" y="38">02 · Post-LN（2017 原始设计 · 主干被 LN 截断）</text>
			<rect class="r-user" x="466" y="72" width="52" height="36" rx="6"/>
			<text class="t-xs t-mono t-b t-ink" x="492" y="94" text-anchor="middle">Hˡ⁻¹</text>
			<path class="ln-wn" d="M522 90H830" marker-end="url(#tr-ah-wn)"/>
			<circle class="r-wn" cx="590" cy="90" r="12"/>
			<text class="t-s t-b t-wn" x="590" y="95" text-anchor="middle">+</text>
			<rect class="r-wn" x="624" y="74" width="40" height="32" rx="5"/>
			<text class="t-xs t-b t-wn" x="644" y="94" text-anchor="middle">LN</text>
			<circle class="r-wn" cx="742" cy="90" r="12"/>
			<text class="t-s t-b t-wn" x="742" y="95" text-anchor="middle">+</text>
			<rect class="r-wn" x="776" y="74" width="40" height="32" rx="5"/>
			<text class="t-xs t-b t-wn" x="796" y="94" text-anchor="middle">LN</text>
			<rect class="r-ctx" x="836" y="72" width="22" height="36" rx="4"/>
			<text class="t-xs t-mono t-b t-ctx" x="847" y="94" text-anchor="middle">Hˡ</text>
			<path class="ln" d="M532 90V164H544" marker-end="url(#tr-ah-m)"/>
			<path class="ln" d="M590 144V106" marker-end="url(#tr-ah-m)"/>
			<rect class="r-model" x="548" y="148" width="76" height="32" rx="6"/>
			<text class="t-xs t-b t-model" x="586" y="168" text-anchor="middle">MHA 通信</text>
			<path class="ln" d="M684 90V164H696" marker-end="url(#tr-ah-m)"/>
			<path class="ln" d="M742 144V106" marker-end="url(#tr-ah-m)"/>
			<rect class="r-exec" x="700" y="148" width="76" height="32" rx="6"/>
			<text class="t-xs t-b t-exec" x="738" y="168" text-anchor="middle">FFN 加工</text>
			<rect class="card-soft" x="466" y="232" width="382" height="62" rx="8"/>
			<text class="t-xs t-b t-wn" x="482" y="254">梯度行为：每层 LN 雅可比串联，顶层梯度方差偏大</text>
			<text class="t-xs t-m" x="482" y="276">需严格配合学习率 Warmup，但浅层稳定收敛后表示紧致</text>
		</svg>
	</div>
	<figcaption>示意：Pre-LN 把归一化移入支路保留了无截断恒等残差通路，使深层模型无需脆弱预热即可稳定训练；Post-LN 在每次相加后重新归一化主干。</figcaption>
</figure>

### 子层分工与张量流转

一个完整 Block 把序列处理清晰拆成两项正交运算：

- **多头注意力（MHA）负责跨位置通信**：对输入投影生成查询 $Q$、键 $K$、值 $V$ 并拆分至 $n_{\text{head}}$ 个独立子空间，执行缩放点积注意力 $\operatorname{softmax}\!\left(QK^\top / \sqrt{d_{\text{head}}} + M\right)V$，其中 $M$ 为可见性掩码。只有这一步在词元之间交换信息。
- **前馈网络（FFN）负责逐位置特征重组**：每个词元独立通过 $\operatorname{FFN}(x) = W_2\,\phi(W_1 x + b_1) + b_2$（现代变体常采用门控结构如 SwiGLU，并以 RMSNorm 取代 LayerNorm），升维至 $d_{\text{ff}}$（经典取 $4 d_{\text{model}}$）筛选组合后再压回 $d_{\text{model}}$。

| 计算阶段 | 张量形状 | 核心作用 |
| --- | --- | --- |
| 层输入隐藏状态 | $[B, n, d_{\text{model}}]$ | 各位置当前表示 |
| 多头投影与重排 | $[B, n_{\text{head}}, n, d_{\text{head}}]$ | 在独立子空间并行表示查询、键与值 |
| 注意力权重矩阵 | $[B, n_{\text{head}}, n, n]$ | 决定每位置从可见历史读取多少信息 |
| 多头拼接与输出投影 | $[B, n, d_{\text{model}}]$ | 融合跨位置上下文并回加残差 |
| 前馈网络中间层 | $[B, n, d_{\text{ff}}]$ | 逐位置扩展通道与非线性变换 |
| 层输出隐藏状态 | $[B, n, d_{\text{model}}]$ | 保持维度恒定以支持任意深度堆叠 |

---

## 三类架构与掩码

共享同一套 Block 部件，仅通过改变**注意力可见性掩码 $M$** 与**训练目标**，Transformer 便分化为三类主流架构接口 [1][3]：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 284" role="img" aria-labelledby="tr-t-mask tr-d-mask">
			<title id="tr-t-mask">Encoder-only、Decoder-only 与 Encoder-Decoder 的可见性掩码对照</title>
			<desc id="tr-d-mask">三栏并排呈现 4x4 注意力可见性矩阵（绿色表示允许读取、红色表示置为负无穷遮蔽）：左栏 Encoder-only 全矩阵双向可见；中栏 Decoder-only 仅下三角及对角线可见，严格屏蔽未来词元；右栏 Encoder-Decoder 中源端双向可见、目标端自注意力采用下三角因果掩码，且目标端通过交叉注意力全量读取全部源端表示。</desc>
			<rect class="zone" x="16" y="16" width="262" height="252" rx="10"/>
			<text class="t-kicker t-ok" x="32" y="38">01 · ENCODER-ONLY</text>
			<text class="t-xs t-m" x="32" y="56">全双向可见（如 BERT）</text>
			<text class="t-xs t-mono t-m" x="78" y="80">k₁    k₂    k₃    k₄</text>
			<text class="t-xs t-mono t-m" x="48" y="104">q₁</text>
			<text class="t-xs t-mono t-m" x="48" y="134">q₂</text>
			<text class="t-xs t-mono t-m" x="48" y="164">q₃</text>
			<text class="t-xs t-mono t-m" x="48" y="194">q₄</text>
			<rect class="tok-ok" x="72" y="88" width="32" height="24" rx="3"/><rect class="tok-ok" x="108" y="88" width="32" height="24" rx="3"/><rect class="tok-ok" x="144" y="88" width="32" height="24" rx="3"/><rect class="tok-ok" x="180" y="88" width="32" height="24" rx="3"/>
			<rect class="tok-ok" x="72" y="118" width="32" height="24" rx="3"/><rect class="tok-ok" x="108" y="118" width="32" height="24" rx="3"/><rect class="tok-ok" x="144" y="118" width="32" height="24" rx="3"/><rect class="tok-ok" x="180" y="118" width="32" height="24" rx="3"/>
			<rect class="tok-ok" x="72" y="148" width="32" height="24" rx="3"/><rect class="tok-ok" x="108" y="148" width="32" height="24" rx="3"/><rect class="tok-ok" x="144" y="148" width="32" height="24" rx="3"/><rect class="tok-ok" x="180" y="148" width="32" height="24" rx="3"/>
			<rect class="tok-ok" x="72" y="178" width="32" height="24" rx="3"/><rect class="tok-ok" x="108" y="178" width="32" height="24" rx="3"/><rect class="tok-ok" x="144" y="178" width="32" height="24" rx="3"/><rect class="tok-ok" x="180" y="178" width="32" height="24" rx="3"/>
			<text class="t-xs t-m" x="147" y="230" text-anchor="middle">每位置同时读左右全文</text>
			<text class="t-xs t-ok t-sb" x="147" y="250" text-anchor="middle">适合分类、标注与向量检索</text>
			<rect class="zone" x="304" y="16" width="262" height="252" rx="10"/>
			<text class="t-kicker t-model" x="320" y="38">02 · DECODER-ONLY</text>
			<text class="t-xs t-m" x="320" y="56">下三角因果掩码（如 GPT）</text>
			<text class="t-xs t-mono t-m" x="366" y="80">k₁    k₂    k₃    k₄</text>
			<text class="t-xs t-mono t-m" x="336" y="104">q₁</text>
			<text class="t-xs t-mono t-m" x="336" y="134">q₂</text>
			<text class="t-xs t-mono t-m" x="336" y="164">q₃</text>
			<text class="t-xs t-mono t-m" x="336" y="194">q₄</text>
			<rect class="tok-ok" x="360" y="88" width="32" height="24" rx="3"/><rect class="tok-bd" x="396" y="88" width="32" height="24" rx="3"/><rect class="tok-bd" x="432" y="88" width="32" height="24" rx="3"/><rect class="tok-bd" x="468" y="88" width="32" height="24" rx="3"/>
			<rect class="tok-ok" x="360" y="118" width="32" height="24" rx="3"/><rect class="tok-ok" x="396" y="118" width="32" height="24" rx="3"/><rect class="tok-bd" x="432" y="118" width="32" height="24" rx="3"/><rect class="tok-bd" x="468" y="118" width="32" height="24" rx="3"/>
			<rect class="tok-ok" x="360" y="148" width="32" height="24" rx="3"/><rect class="tok-ok" x="396" y="148" width="32" height="24" rx="3"/><rect class="tok-ok" x="432" y="148" width="32" height="24" rx="3"/><rect class="tok-bd" x="468" y="148" width="32" height="24" rx="3"/>
			<rect class="tok-ok" x="360" y="178" width="32" height="24" rx="3"/><rect class="tok-ok" x="396" y="178" width="32" height="24" rx="3"/><rect class="tok-ok" x="432" y="178" width="32" height="24" rx="3"/><rect class="tok-ok" x="468" y="178" width="32" height="24" rx="3"/>
			<text class="t-xs t-bd" x="448" y="104" text-anchor="middle">−∞</text>
			<text class="t-xs t-bd" x="484" y="134" text-anchor="middle">−∞</text>
			<text class="t-xs t-m" x="435" y="230" text-anchor="middle">仅读当前与过去，严格禁偷看</text>
			<text class="t-xs t-model t-sb" x="435" y="250" text-anchor="middle">适合通用自回归生成与对话</text>
			<rect class="zone" x="592" y="16" width="272" height="252" rx="10"/>
			<text class="t-kicker t-ctx" x="608" y="38">03 · ENCODER-DECODER</text>
			<text class="t-xs t-m" x="608" y="56">源双向 + 目标因果 + 交叉读取（T5）</text>
			<text class="t-xs t-mono t-m" x="654" y="80">s₁    s₂    t₁    t₂</text>
			<text class="t-xs t-mono t-m" x="622" y="104">s₁</text>
			<text class="t-xs t-mono t-m" x="622" y="134">s₂</text>
			<text class="t-xs t-mono t-m" x="622" y="164">t₁</text>
			<text class="t-xs t-mono t-m" x="622" y="194">t₂</text>
			<rect class="tok-hi" x="648" y="88" width="32" height="24" rx="3"/><rect class="tok-hi" x="684" y="88" width="32" height="24" rx="3"/><rect class="tok-muted" x="720" y="88" width="32" height="24" rx="3"/><rect class="tok-muted" x="756" y="88" width="32" height="24" rx="3"/>
			<rect class="tok-hi" x="648" y="118" width="32" height="24" rx="3"/><rect class="tok-hi" x="684" y="118" width="32" height="24" rx="3"/><rect class="tok-muted" x="720" y="118" width="32" height="24" rx="3"/><rect class="tok-muted" x="756" y="118" width="32" height="24" rx="3"/>
			<rect class="tok-hi" x="648" y="148" width="32" height="24" rx="3"/><rect class="tok-hi" x="684" y="148" width="32" height="24" rx="3"/><rect class="tok-ok" x="720" y="148" width="32" height="24" rx="3"/><rect class="tok-bd" x="756" y="148" width="32" height="24" rx="3"/>
			<rect class="tok-hi" x="648" y="178" width="32" height="24" rx="3"/><rect class="tok-hi" x="684" y="178" width="32" height="24" rx="3"/><rect class="tok-ok" x="720" y="178" width="32" height="24" rx="3"/><rect class="tok-ok" x="756" y="178" width="32" height="24" rx="3"/>
			<text class="t-xs t-ctx" x="682" y="164" text-anchor="middle">Cross</text>
			<text class="t-xs t-m" x="728" y="230" text-anchor="middle">源端独立编码，目标端条件解码</text>
			<text class="t-xs t-ctx t-sb" x="728" y="250" text-anchor="middle">适合翻译、摘要与条件改写</text>
		</svg>
	</div>
	<figcaption>示意：三类 Transformer 架构共享核心 Block，但注意力可见性掩码（全双向、下三角因果与源/目标混合）决定了截然不同的任务接口。</figcaption>
</figure>

| 架构家族 | 注意力可见性 | 典型预训练目标 | 代表模型 |
| --- | --- | --- | --- |
| Encoder-only | 序列内双向全可见 | 掩码语言建模、替换检测 | BERT、DeBERTa |
| Decoder-only | 严格下三角因果掩码 | 下一词自回归预测 | GPT、Llama |
| Encoder-Decoder | 源端双向、目标端因果加交叉读取 | 条件去噪与序列到序列生成 | 原始 Transformer、T5 [3] |

长度为 $4$ 的因果掩码矩阵写为：

$$
M = \begin{bmatrix}
0 & -\infty & -\infty & -\infty \\
0 & 0 & -\infty & -\infty \\
0 & 0 & 0 & -\infty \\
0 & 0 & 0 & 0
\end{bmatrix}
$$

在 Softmax 前将 $M$ 加到缩放点积分数上，被置为 $-\infty$ 的上三角位置归一化后权重严格归零。训练期整条目标序列因此可以一次前向并行算出全部位置的预测损失，而无需像循环网络那样按时间步串行等待。

---

## 训练与推理形态

训练阶段所有真实词元已知，无论哪种架构都能以大批量矩阵乘法高效吃满算力。进入推理阶段后，三类结构的运行形态显著分化：

- **Encoder-only 单次前向完结**：输入完整已知，只需执行一次双向编码即可由任务头输出结果，无须缓存历史状态。
- **因果 Decoder 分裂为两阶段**：第一阶段 **Prefill（预填充）** 一次性并行处理整段提示词并写入各层键值缓存（KV Cache）；第二阶段 **Decode（逐词解码）** 每步只输入刚生成的 $1$ 个新词元，计算其查询向量并与历史缓存做注意力，再将新键值追加进缓存。

由于每步生成的词元不可预知，Decode 阶段必然按步串行，且每步都要把全部权重与历史 KV Cache 从显存搬入计算单元，瓶颈从计算密集转为显存带宽受限。

忽略元数据与对齐开销时，单条样本的 KV Cache 显存占用为：

$$
\text{Memory}_{\text{KV}} = 2 \times L \times n \times n_{\text{kv}} \times d_{\text{head}} \times b
$$

其中 $2$ 对应 Key 与 Value 两份张量，$L$ 为层数，$n$ 为当前上下文长度，$n_{\text{kv}}$ 为键值头数，$b$ 为单元素字节数。以典型模型配置 $L = 32$、$n_{\text{kv}} = 8$（采用分组查询注意力 GQA，Grouped-Query Attention [4]）、$d_{\text{head}} = 128$、FP16（$b = 2$）为例，每增加 $1$ 个词元需占用：

$$
2 \times 32 \times 8 \times 128 \times 2 = 131\,072\text{ bytes} = 128\text{ KiB}
$$

当上下文拉长到 $8\,192$ 个词元时，单条请求的缓存即达 $1\text{ GiB}$。GQA 通过让多个查询头共享同一组键值头，在不牺牲太多表达力的前提下成倍削减 $n_{\text{kv}}$，已成为现代长上下文解码器的标配 [4]。

---

## 复杂度与边界

单层 Transformer 的主要计算由两项构成：全局自注意力的两两交互开销为 $O(n^2 d_{\text{model}})$，前馈网络的逐位置投影开销为 $O(n d_{\text{model}}^2)$。短序列、宽模型场景下，FFN 的 $d_{\text{model}}^2$ 项主导总浮点计算量；随着上下文增长至数万乃至百万词元，$n^2$ 注意力项和线性膨胀的 KV Cache 会迅速成为显存与延迟上限。

硬件级优化（如分块在线 Softmax 融合算子避免物化 $n \times n$ 中间矩阵）、稀疏注意力、混合专家前馈层（MoE）以及状态空间混合主干分别瞄准上述不同瓶颈。同时需要清醒界定架构本身的能力边界：

- **位置感知不自动完备**：因果掩码只施加偏序约束，相对距离感知与长度外推强依赖具体位置编码设计。
- **注意力权重不等于因果解释**：高注意力分数反映信息聚合相关性，而非严格的人类逻辑因果证明。
- **统计拟合不自带事实核验**：语言建模目标只优化条件概率分布，无法凭架构本身避免幻觉或更新截止日期后的外部知识。

---

## 参考文献

- [1] [Vaswani et al. (2017) · Attention Is All You Need](https://arxiv.org/abs/1706.03762)：正式提出 Transformer 编码-解码架构、缩放点积多头注意力与位置编码。
- [2] [Xiong et al. (2020) · On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)：从理论上证明 Pre-LN 与 Post-LN 在初始化阶段的梯度尺度差异，解释深层 Pre-LN 稳定收敛机理。
- [3] [Raffel et al. (2020) · Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://jmlr.org/papers/v21/20-074.html)：系统对比 Encoder-only、Decoder-only 与 Encoder-Decoder 架构及去噪目标（T5）。
- [4] [Ainslie et al. (2023) · GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)：提出分组查询注意力，在保持多头质量的同时大幅压缩 KV Cache 体积与读取带宽。
