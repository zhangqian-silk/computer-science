---
pageClass: cs-article
---

# 现代 Decoder 的 Infra 演进：RMSNorm、RoPE、GQA、SwiGLU 与 MoE

当经典 Decoder 骨架扩展至百亿参数、数万词元上下文与高并发在线服务时，制约训练稳定性与推理吞吐的瓶颈不再是宏观结构拓扑，而是**片外显存访存次数**、**KV Cache 容量与带宽**、**长上下文位置外推边界**以及**参数规模与单步算力的强耦合**。

现代开源大模型（如 Llama-3[1]、Qwen、DeepSeek[6] 等）并未推翻 Decoder-only 主干，而是在经典骨架的四个组件位点上做了精准的工程替换，并在超大规模场景下进一步引入稀疏混合专家（MoE，Mixture of Experts）。从系统工程视角拆解，这一演进涵盖五个正交维度：**Pre-RMSNorm 降归一化访存**、**RoPE 消除绝对位置表上限**、**GQA 与 MLA 压缩 KV Cache 带宽**、**SwiGLU 门控前馈的参数守恒**，以及**稀疏 MoE 带来的显存与激活算力分裂**。

---

## 从经典骨架到现代默认配置：四项组件替换总览

统一沿用全系列符号：批大小 $B$、本次输入长度 $T$、历史缓存长度 $S_{\text{past}}$、层数 $L$、隐藏宽度 $d$、查询头数 $H$、键值头数 $H_{\text{kv}}$、单头维度 $D = d / H$、前馈中间宽度 $d_{\text{ff}}$、单元素字节数 $b$。四项替换各自瞄准一个明确的硬件或扩展瓶颈：

| 组件位点 | 经典基础骨架 | 现代默认配置 | 解决的 Infra 瓶颈与工程代价 |
| --- | --- | --- | --- |
| **归一化** | LayerNorm（减均值再除标准差） | **Pre-RMSNorm**[2] | 省去均值归约与偏置项，减少逐元素访存与片上归约开销，保留深层训练缩放稳定性 |
| **位置表示** | 绝对位置查表 $E_{\text{pos}} \in \mathbb{R}^{S_{\max} \times d}$ | **旋转位置编码（RoPE，Rotary Position Embedding）**[3] | 消除固定长度表硬上限，使点积自然依赖相对距离 $m - n$，并支持频率缩放外推更长上下文 |
| **注意力头共享** | 标准多头注意力（MHA，$H_{\text{kv}} = H$） | **分组查询注意力（GQA，Grouped-Query Attention）**[4] / **MLA**[6] | 多组 Query 头共享同一组 KV 头，KV Cache 显存占用与 Decode 搬运带宽按 $H / H_{\text{kv}}$ 成倍下降 |
| **前馈网络** | 两层线性加 GELU：$d \to 4d \to d$ | **SwiGLU**[5]（或稀疏 **MoE**[7]） | 门控提升同等算力建模质量；SwiGLU 多引入一块权重矩阵，常取 $d_{\text{ff}} \approx \frac{8}{3}d$ 保持单层总参数守恒 |

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 264" role="img" aria-labelledby="mod-t-diff mod-d-diff">
			<title id="mod-t-diff">经典 Decoder 骨架到现代默认配置的四项工程替换示意</title>
			<desc id="mod-d-diff">上方列出经典骨架的四个位点：绝对位置表 pos_emb、Pre-LayerNorm、标准 MHA 缓存全部 H 份 KV、两层 GELU 前馈网络；下方对照现代默认配置的四个位点：移除入口位置表并在注意力内部对 Q 和 K 施加 RoPE、Pre-RMSNorm、GQA 仅缓存 H_kv 份 KV、三矩阵 SwiGLU 门控前馈网络，箭头标明每处替换对应的硬件收益。</desc>
			<defs>
				<marker id="mod-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="mod-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone-subtle" x="16" y="14" width="788" height="92" rx="10"/>
			<text class="t-kicker" x="32" y="34">BASELINE · 经典基础骨架（Lab 01）</text>
			<rect class="card" x="32" y="46" width="168" height="46" rx="6"/>
			<text class="t-xs t-b t-ink" x="116" y="65" text-anchor="middle">入口 pos_emb 查表</text>
			<text class="t-xs t-m" x="116" y="82" text-anchor="middle">受限于 max_seq_len</text>
			<rect class="card" x="220" y="46" width="168" height="46" rx="6"/>
			<text class="t-xs t-b t-ink" x="304" y="65" text-anchor="middle">Pre-LayerNorm</text>
			<text class="t-xs t-m" x="304" y="82" text-anchor="middle">求均值 + 求方差两项</text>
			<rect class="card" x="408" y="46" width="184" height="46" rx="6"/>
			<text class="t-xs t-b t-ink" x="500" y="65" text-anchor="middle">标准 MHA（H_kv = H）</text>
			<text class="t-xs t-m" x="500" y="82" text-anchor="middle">每头独立存 KV，显存大</text>
			<rect class="card" x="612" y="46" width="176" height="46" rx="6"/>
			<text class="t-xs t-b t-ink" x="700" y="65" text-anchor="middle">两层 GELU FFN</text>
			<text class="t-xs t-m" x="700" y="82" text-anchor="middle">2 矩阵，d_ff = 4d</text>
			<path class="ln-ok" d="M116 92L116 140" marker-end="url(#mod-ah-ok)"/>
			<path class="ln-ok" d="M304 92L304 140" marker-end="url(#mod-ah-ok)"/>
			<path class="ln-ok" d="M500 92L500 140" marker-end="url(#mod-ah-ok)"/>
			<path class="ln-ok" d="M700 92L700 140" marker-end="url(#mod-ah-ok)"/>
			<rect class="lbl-chip" x="54" y="108" width="124" height="20" rx="4"/><text class="t-xs t-ok" x="116" y="122" text-anchor="middle">取消表长上限</text>
			<rect class="lbl-chip" x="242" y="108" width="124" height="20" rx="4"/><text class="t-xs t-ok" x="304" y="122" text-anchor="middle">减均值访存</text>
			<rect class="lbl-chip" x="424" y="108" width="152" height="20" rx="4"/><text class="t-xs t-ok" x="500" y="122" text-anchor="middle">KV 显存/带宽降 G 倍</text>
			<rect class="lbl-chip" x="634" y="108" width="132" height="20" rx="4"/><text class="t-xs t-ok" x="700" y="122" text-anchor="middle">门控提质守参</text>
			<rect class="zone" x="16" y="144" width="788" height="106" rx="10"/>
			<text class="t-kicker t-model" x="32" y="164">MODERN · 现代 Decoder 默认配置（Lab 02）</text>
			<rect class="r-obs" x="32" y="176" width="168" height="58" rx="6"/>
			<text class="t-xs t-b t-obs" x="116" y="196" text-anchor="middle">RoPE 旋转 Q / K</text>
			<text class="t-xs t-ink" x="116" y="213" text-anchor="middle">无 pos_emb 查表</text>
			<text class="t-xs t-mono t-m" x="116" y="227" text-anchor="middle">先旋再写 KV Cache</text>
			<rect class="r-model" x="220" y="176" width="168" height="58" rx="6"/>
			<text class="t-xs t-b t-model" x="304" y="196" text-anchor="middle">Pre-RMSNorm</text>
			<text class="t-xs t-ink" x="304" y="213" text-anchor="middle">仅按均方根缩放</text>
			<text class="t-xs t-mono t-m" x="304" y="227" text-anchor="middle">无均值、无 bias</text>
			<rect class="r-ctx-hi" x="408" y="176" width="184" height="58" rx="6"/>
			<text class="t-xs t-b t-ctx" x="500" y="196" text-anchor="middle">GQA（H_kv &lt; H）</text>
			<text class="t-xs t-ink" x="500" y="213" text-anchor="middle">缓存按 H_kv 存，不展开</text>
			<text class="t-xs t-mono t-m" x="500" y="227" text-anchor="middle">算分前再逻辑广播</text>
			<rect class="r-exec" x="612" y="176" width="176" height="58" rx="6"/>
			<text class="t-xs t-b t-exec" x="700" y="196" text-anchor="middle">SwiGLU（或 MoE）</text>
			<text class="t-xs t-ink" x="700" y="213" text-anchor="middle">3 矩阵，d_ff ≈ 8d/3</text>
			<text class="t-xs t-mono t-m" x="700" y="227" text-anchor="middle">SiLU(xW_g) ⊙ xW_u</text>
		</svg>
	</div>
	<figcaption>示意：现代 Decoder 保持主干残差拓扑不变，仅对四个高成本组件做定点替换，使模型在长上下文、显存占用与片上访存效率上获得显著工程收益。</figcaption>
</figure>

---

## Pre-RMSNorm 与 RoPE：更轻的归一化与无表长上限的位置编码

### 1. Pre-RMSNorm：省去均值中心化的轻量归一化

对单个位置向量 $x \in \mathbb{R}^{d}$，经典 LayerNorm 需要先遍历一次求均值 $\mu$、再遍历一次求中心化方差 $\sigma^2$，最后缩放加偏置。**均方根层归一化**（RMSNorm，Root Mean Square Layer Normalization）[2] 经验发现平移不变性对深层 Transformer 贡献微弱，真正起稳定作用的是尺度不变性，因而直接省去均值与偏置项：

$$
\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}} \odot \gamma
$$

其中 $\gamma \in \mathbb{R}^{d}$ 为可学习缩放向量，$\varepsilon$ 为防除零小常数（常取 $10^{-5}$ 或 $10^{-6}$）。由于归一化属于典型的内存带宽受限逐元素归约算子，去掉均值计算与偏置读写能直接减少单次核函数中的片上归约指令与参数搬运，同时更容易与后续线性投影融合。

### 2. RoPE：用二维旋转替代绝对位置查表

绝对位置表 $E_{\text{pos}} \in \mathbb{R}^{S_{\max} \times d}$ 在超过 $S_{\max}$ 后直接越界，且位置信息在入口相加后容易在深层被残差流冲淡。**RoPE**[3] 彻底删掉入口位置表，改为在每一层注意力计算点积之前，将 $q, k \in \mathbb{R}^{D}$ 拆分为 $D/2$ 对二维坐标，按绝对位置 $m$ 乘以角度 $m \theta_j$（其中基频 $\theta_j = \text{base}^{-2j/D}$，经典取 $\text{base} = 10\,000$，长上下文模型常提高至 $500\,000$ 或 $1\,000\,000$）的二维旋转矩阵：

$$
\begin{pmatrix} x'_{2j} \\ x'_{2j+1} \end{pmatrix} =
\begin{pmatrix} \cos(m\theta_j) & -\sin(m\theta_j) \\ \sin(m\theta_j) & \cos(m\theta_j) \end{pmatrix}
\begin{pmatrix} x_{2j} \\ x_{2j+1} \end{pmatrix}
$$

旋转矩阵的正交性带来两条关键工程性质：
- **相对位置内积不变性**：$(R_m q)^\top (R_n k) = q^\top R_{n - m} k$，注意力分数只依赖两词元的相对距离 $n - m$，且模长保持不变。
- **KV Cache 增量复用边界**：必须在写入 KV Cache **之前**对新词元的 $k$ 施加位置 $m = \text{start\_pos} + i$ 的旋转。一旦旋好写入缓存，历史 $K$ 在后续全部 Decode 步中保持绝对位置旋转态不变，新步只需对新 $q_t$ 施加位置 $S_{\text{past}}$ 的旋转即可与全部历史 $K$ 正确匹配。

需注意，RoPE 虽无数组越界硬上限，但若推理长度远超训练期见过的最大旋转相位，高频与低频维度组合失配仍会导致困惑度骤升，生产长上下文模型通常需辅以基频拉大或 YaRN 频率插值加长文本继续训练[1]。

---

## GQA 与 MLA：把 KV Cache 体积与 Decode 带宽压低数倍

在标准 MHA 中，$H$ 个查询头各自拥有独立的 $K, V$ 投影与缓存；但实验表明不同注意力头学到的键值表示高度冗余。**分组查询注意力**（GQA，Grouped-Query Attention）[4] 将 $H$ 个查询头均匀分成 $H_{\text{kv}}$ 组（每组 $G = H / H_{\text{kv}}$ 个查询头），同组查询头共享同一份 $K, V$ 投影与历史缓存。其两端特例分别为标准 MHA（$H_{\text{kv}} = H$）与多查询注意力（MQA，Multi-Query Attention，$H_{\text{kv}} = 1$）。

引入 $H_{\text{kv}}$ 后，KV Cache 容量公式更新为：

$$
M_{\text{KV}} = 2 \cdot L \cdot B \cdot S \cdot H_{\text{kv}} \cdot D \cdot b
$$

缓存体积与每步 Decode 搬运历史 KV 的显存带宽同步缩减为原来的 $H_{\text{kv}} / H$。更进一步，DeepSeek-V2 提出的**多头潜在注意力**（MLA，Multi-Head Latent Attention）[6] 不再直接缓存展开后的多头 $K, V$，而是将其低秩压缩为单条联合潜向量 $c_t^{KV} \in \mathbb{R}^{d_c}$（$d_c \ll H \cdot D$）存入缓存，在推理时利用矩阵乘法结合律把还原投影矩阵吸收进 $W_Q$ 与 $W_O$，在长上下文场景下进一步把缓存压低至同规格 GQA 的数分之一。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 226" role="img" aria-labelledby="gqa-t gqa-d">
			<title id="gqa-t">MHA、GQA、MQA 与 MLA 的键值头组织与单字 KV 缓存体积对比</title>
			<desc id="gqa-d">对比四种注意力组织方式在 8B 规模 BF16 下的 KV 缓存开销：MHA 全部 32 个查询头各配独立 KV 头占 512 KiB/token；GQA 每 4 个查询头共享 1 组 KV 头降为 128 KiB/token；MQA 全部共享 1 组 KV 头降为 16 KiB/token；MLA 改为缓存低秩联合潜向量 c_KV 进一步压缩显存并配合矩阵吸收完成推理。</desc>
			<rect class="zone" x="16" y="16" width="186" height="194" rx="10"/>
			<text class="t-kicker t-bd" x="30" y="38">MHA · H_kv = H</text>
			<text class="t-xs t-m" x="30" y="56">每个 Q 独享 1 组 KV</text>
			<rect class="tok" x="30" y="68" width="32" height="22" rx="3"/><text class="t-xs t-ink" x="46" y="83" text-anchor="middle">Q₀</text>
			<rect class="tok" x="68" y="68" width="32" height="22" rx="3"/><text class="t-xs t-ink" x="84" y="83" text-anchor="middle">Q₁</text>
			<rect class="tok" x="106" y="68" width="32" height="22" rx="3"/><text class="t-xs t-ink" x="122" y="83" text-anchor="middle">Q₂</text>
			<rect class="tok" x="144" y="68" width="32" height="22" rx="3"/><text class="t-xs t-ink" x="160" y="83" text-anchor="middle">Q₃</text>
			<rect class="tok-bd" x="30" y="106" width="32" height="24" rx="3"/><text class="t-xs t-bd" x="46" y="122" text-anchor="middle">KV₀</text>
			<rect class="tok-bd" x="68" y="106" width="32" height="24" rx="3"/><text class="t-xs t-bd" x="84" y="122" text-anchor="middle">KV₁</text>
			<rect class="tok-bd" x="106" y="106" width="32" height="24" rx="3"/><text class="t-xs t-bd" x="122" y="122" text-anchor="middle">KV₂</text>
			<rect class="tok-bd" x="144" y="106" width="32" height="24" rx="3"/><text class="t-xs t-bd" x="160" y="122" text-anchor="middle">KV₃</text>
			<text class="t-xs t-b t-ink" x="30" y="158">8B 单字：512 KiB</text>
			<text class="t-xs t-m" x="30" y="178">32K 单请求：16 GiB</text>
			<text class="t-xs t-bd" x="30" y="196">基准 1.0×（显存压力大）</text>
			<rect class="r-ok" x="216" y="16" width="192" height="194" rx="10"/>
			<text class="t-kicker t-ok" x="230" y="38">GQA · 主流默认</text>
			<text class="t-xs t-m" x="230" y="56">每组 G 个 Q 共享 1 组 KV</text>
			<rect class="tok" x="230" y="68" width="34" height="22" rx="3"/><text class="t-xs t-ink" x="247" y="83" text-anchor="middle">Q₀</text>
			<rect class="tok" x="270" y="68" width="34" height="22" rx="3"/><text class="t-xs t-ink" x="287" y="83" text-anchor="middle">Q₁</text>
			<rect class="tok" x="314" y="68" width="34" height="22" rx="3"/><text class="t-xs t-ink" x="331" y="83" text-anchor="middle">Q₂</text>
			<rect class="tok" x="354" y="68" width="34" height="22" rx="3"/><text class="t-xs t-ink" x="371" y="83" text-anchor="middle">Q₃</text>
			<rect class="r-ctx-hi" x="230" y="106" width="74" height="24" rx="3"/><text class="t-xs t-b t-ctx" x="267" y="122" text-anchor="middle">共享 KV₀</text>
			<rect class="r-ctx-hi" x="314" y="106" width="74" height="24" rx="3"/><text class="t-xs t-b t-ctx" x="351" y="122" text-anchor="middle">共享 KV₁</text>
			<text class="t-xs t-b t-ink" x="230" y="158">8B 单字：128 KiB</text>
			<text class="t-xs t-m" x="230" y="178">32K 单请求：4 GiB</text>
			<text class="t-xs t-b t-ok" x="230" y="196">显存与带宽直降 4×</text>
			<rect class="zone-subtle" x="422" y="16" width="186" height="194" rx="10"/>
			<text class="t-kicker t-wn" x="436" y="38">MQA · H_kv = 1</text>
			<text class="t-xs t-m" x="436" y="56">全部 Q 共享 1 组 KV</text>
			<rect class="tok" x="436" y="68" width="32" height="22" rx="3"/><text class="t-xs t-ink" x="452" y="83" text-anchor="middle">Q₀</text>
			<rect class="tok" x="474" y="68" width="32" height="22" rx="3"/><text class="t-xs t-ink" x="490" y="83" text-anchor="middle">Q₁</text>
			<rect class="tok" x="512" y="68" width="32" height="22" rx="3"/><text class="t-xs t-ink" x="528" y="83" text-anchor="middle">Q₂</text>
			<rect class="tok" x="550" y="68" width="32" height="22" rx="3"/><text class="t-xs t-ink" x="566" y="83" text-anchor="middle">Q₃</text>
			<rect class="r-wn" x="436" y="106" width="146" height="24" rx="3"/><text class="t-xs t-b t-wn" x="509" y="122" text-anchor="middle">全局唯一 KV₀</text>
			<text class="t-xs t-b t-ink" x="436" y="158">8B 单字：16 KiB</text>
			<text class="t-xs t-m" x="436" y="178">32K 单请求：0.5 GiB</text>
			<text class="t-xs t-wn" x="436" y="196">压缩 32×，易有质量折损</text>
			<rect class="zone-subtle" x="622" y="16" width="182" height="194" rx="10"/>
			<text class="t-kicker t-model" x="636" y="38">MLA · 低秩潜向量</text>
			<text class="t-xs t-m" x="636" y="56">缓存压缩态 c_KV</text>
			<rect class="r-obs" x="636" y="68" width="154" height="26" rx="4"/><text class="t-xs t-obs" x="713" y="85" text-anchor="middle">矩阵吸收进 W_Q / W_O</text>
			<rect class="r-model" x="636" y="106" width="154" height="24" rx="3"/><text class="t-xs t-b t-model" x="713" y="122" text-anchor="middle">低秩潜向量 c_t (d_c)</text>
			<text class="t-xs t-b t-ink" x="636" y="158">显著低于同规格 GQA</text>
			<text class="t-xs t-m" x="636" y="178">保留多头表达自由度</text>
			<text class="t-xs t-model" x="636" y="196">需专用矩阵吸收核函数</text>
		</svg>
	</div>
	<figcaption>示意：GQA 是当前开源稠密大模型在质量与 KV Cache 显存之间的主流平衡点；MLA 则通过低秩联合潜向量缓存进一步突破长上下文显存上限。</figcaption>
</figure>

---

## SwiGLU 与稀疏 MoE：参数守恒及显存与算力的分裂

### 1. SwiGLU 门控前馈网络与 $d_{\text{ff}} \approx \frac{8}{3}d$ 守恒账

经典两层前馈网络仅使用 $W_1, W_2$ 两块矩阵（参数量 $2 d \cdot d_{\text{ff}}$，取 $d_{\text{ff}} = 4d$ 时为 $8 d^2$）。现代大模型普遍替换为 **SwiGLU**[5]，新增一路门控分支，由三块无偏置线性矩阵构成：

$$
\operatorname{SwiGLU}(x) = \left(\operatorname{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}
$$

其中 $\operatorname{SiLU}(u) = u \cdot \sigma(u)$，$\odot$ 为逐元素乘法。三块矩阵参数量为 $3 d \cdot d_{\text{ff}}$；为了在换用 SwiGLU 后保持单层参数量仍接近经典 $8 d^2$，工程上将中间宽度缩为 $d_{\text{ff}} \approx \frac{8}{3} d$，再向上对齐至 128 或 256 的整数倍以迎合 GPU Tensor Core 对齐要求（如 Llama-3 8B 中 $d = 4\,096$，取 $d_{\text{ff}} = 14\,336 = 3.5 d$；常规模型常取 $2.67 d \sim 3.5 d$）[1]。

### 2. 从稠密 FFN 到稀疏 MoE：总显存与激活算力彻底脱钩

当参数规模继续突破千亿，给每个词元都执行全部 FFN 矩阵的算力成本难以为继。**稀疏混合专家**（MoE，Mixture of Experts）[7] 将每层的单个大 FFN 拆分为 $E$ 个结构相同的专家前馈网络（如 $E = 8$ 或 $E = 64$），并加设一个轻量线性路由器（Router），对每个词元仅挑选得分最高的 $k$ 个专家参与计算（常取 $k = 2$）：

$$
\operatorname{MoE}(x) = \sum_{e \in \operatorname{TopK}(x W_r,\; k)} g_e(x)\,\operatorname{FFN}_e(x)
$$

站在 Infra 视角，MoE 彻底改写了系统的显存与算力账本：
- **显存按总参数 $\Phi_{\text{total}}$ 买单，算力按激活参数 $\Phi_{\text{active}}$ 买单**：即便每次推理只激活 15%～25% 参数，所有 $E$ 个专家权重仍必须常驻显存，否则动态换入的 PCIe 延迟将直接击穿响应时间。
- **有效算术强度下降与路由不均**：批内 $B$ 条请求被路由器打散分配给 $E$ 个不同专家后，每个专家实际拿到的有效微批大小缩水为约 $B \cdot k / E$，更容易滑回显存带宽受限区；同时热点专家过载会引发多卡部署下的尾延迟与跨卡 All-to-All 通信瓶颈。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 226" role="img" aria-labelledby="moe-t moe-d">
			<title id="moe-t">稠密 SwiGLU 与稀疏 MoE 在总显存与单步激活算力上的差异示意</title>
			<desc id="moe-d">左侧展示稠密 SwiGLU 前馈网络：三块矩阵全量驻留显存，每个词元均 100% 激活全部参数；右侧展示稀疏 MoE：所有专家权重全量常驻显存，路由器对每个词元仅激活 Top-2 专家，导致总显存由总参数决定，而单步计算量与每专家有效批大小按激活比例显著缩小。</desc>
			<defs>
				<marker id="moe-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="moe-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="350" height="194" rx="10"/>
			<text class="t-kicker t-exec" x="32" y="38">DENSE · 稠密 SwiGLU 前馈网络</text>
			<rect class="r-user" x="32" y="88" width="56" height="34" rx="5"/><text class="t-xs t-b t-user" x="60" y="109" text-anchor="middle">x [d]</text>
			<path class="ln" d="M88 98L128 74" marker-end="url(#moe-ah)"/>
			<path class="ln" d="M88 112L128 132" marker-end="url(#moe-ah)"/>
			<rect class="r-exec" x="132" y="56" width="96" height="36" rx="6"/><text class="t-xs t-b t-exec" x="180" y="78" text-anchor="middle">SiLU(W_gate)</text>
			<rect class="r-exec" x="132" y="116" width="96" height="36" rx="6"/><text class="t-xs t-b t-exec" x="180" y="138" text-anchor="middle">W_up</text>
			<path class="ln" d="M228 74L254 98" marker-end="url(#moe-ah)"/>
			<path class="ln" d="M228 134L254 112" marker-end="url(#moe-ah)"/>
			<circle class="r-obs" cx="264" cy="105" r="11"/><text class="step-num t-obs" x="264" y="109" text-anchor="middle">⊙</text>
			<path class="ln" d="M275 105L296 105" marker-end="url(#moe-ah)"/>
			<rect class="r-ctx" x="298" y="86" width="54" height="38" rx="6"/><text class="t-xs t-b t-ink" x="325" y="109" text-anchor="middle">W_down</text>
			<text class="t-xs t-ink" x="32" y="176">• 显存 = 100% 权重，算力 = 100% 权重</text>
			<text class="t-xs t-m" x="32" y="196">• 批内全部词元合并做一次大 GEMM</text>
			<rect class="zone-subtle" x="384" y="16" width="420" height="194" rx="10"/>
			<text class="t-kicker t-model" x="400" y="38">SPARSE · MoE（全部专家驻留显存，每词仅激活 Top-2）</text>
			<rect class="r-user" x="400" y="88" width="52" height="34" rx="5"/><text class="t-xs t-b t-user" x="426" y="109" text-anchor="middle">x [d]</text>
			<path class="ln" d="M452 105L482 105" marker-end="url(#moe-ah)"/>
			<rect class="r-model" x="486" y="84" width="76" height="42" rx="6"/>
			<text class="t-xs t-b t-model" x="524" y="103" text-anchor="middle">Router</text>
			<text class="t-xs t-m" x="524" y="119" text-anchor="middle">Top-k=2</text>
			<path class="ln-ok" d="M562 96L610 68" marker-end="url(#moe-ah-ok)"/>
			<path class="ln-ok" d="M562 114L610 132" marker-end="url(#moe-ah-ok)"/>
			<rect class="r-ok" x="614" y="52" width="76" height="28" rx="4"/><text class="t-xs t-b t-ok" x="652" y="70" text-anchor="middle">Expert 0 ✓</text>
			<rect class="tok-muted" x="614" y="86" width="76" height="28" rx="4"/><text class="t-xs t-m" x="652" y="104" text-anchor="middle">Expert 1 休眠</text>
			<rect class="r-ok" x="614" y="120" width="76" height="28" rx="4"/><text class="t-xs t-b t-ok" x="652" y="138" text-anchor="middle">Expert 2 ✓</text>
			<rect class="tok-muted" x="706" y="86" width="82" height="28" rx="4"/><text class="t-xs t-m" x="747" y="104" text-anchor="middle">Expert 3 休眠</text>
			<rect class="r-obs" x="706" y="52" width="82" height="28" rx="4"/><text class="t-xs t-b t-obs" x="747" y="70" text-anchor="middle">加权汇总</text>
			<text class="t-xs t-b t-bd" x="400" y="176">• 显存按总参数 Φ_total，算力仅按激活参数 Φ_active</text>
			<text class="t-xs t-m" x="400" y="196">• 批大小被拆分至各专家，更容易带宽受限且需防负载不均</text>
		</svg>
	</div>
	<figcaption>示意：SwiGLU 与 MoE 的系统边界对比。MoE 用更大总显存换取更低单词算力，但在低并发与多卡部署下引入路由碎片与跨卡通信新挑战。</figcaption>
</figure>

---

## 核心实现路径与常见隐蔽缺陷

在经典骨架之上叠加现代四件套时，最关键的两个工程不变式位于注意力子层：**RoPE 旋转与 KV Cache 写入的先后次序**，以及 **GQA 缓存存储形态与计算期广播形态的分离**：

```python
def modern_gqa_rope_forward(x, w_q, w_k, w_v, w_o, rope_cos, rope_sin, H, H_kv, D, past_kv=None):
    # 1. Q 按 H 头投影，K/V 仅按 H_kv 头投影（H % H_kv == 0）
    q = split_heads(w_q(x), H, D)                             # [B, H, T, D]
    k = split_heads(w_k(x), H_kv, D)                          # [B, H_kv, T, D]
    v = split_heads(w_v(x), H_kv, D)                          # [B, H_kv, T, D]

    # 2. 按 start_pos = S_past 取出旋转角度，先对当前步 q, k 施加 RoPE 再写入缓存
    S_past = 0 if past_kv is None else past_kv[0].shape[2]
    cos = rope_cos[S_past : S_past + T]                       # [T, D/2]
    sin = rope_sin[S_past : S_past + T]
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)

    # 3. 缓存严格按 H_kv 形态持久化，绝不在写入缓存前展开成 H 头
    if past_kv is not None:
        k = concat([past_kv[0], k], dim=2)                    # [B, H_kv, S_total, D]
        v = concat([past_kv[1], v], dim=2)
    next_kv = (k, v)

    # 4. 仅在算注意力分数前把 H_kv 逻辑广播成 H 头（每组重复 G = H // H_kv 次）
    k_exp = repeat_kv(k, repeats=H // H_kv)                   # [B, H, S_total, D]
    v_exp = repeat_kv(v, repeats=H // H_kv)

    scores = (q @ k_exp.transpose(-2, -1)) / sqrt(D)
    if T > 1:
        q_pos = arange(S_past, S_past + T)[:, None]
        k_pos = arange(0, S_past + T)[None, :]
        scores = scores.masked_fill(k_pos > q_pos, -inf)

    out = softmax(scores, dim=-1) @ v_exp
    return w_o(merge_heads(out)), next_kv
```

在把经典骨架升级为现代配置的过程中，以下两类实现错误最具隐蔽性：

<div class="cs-pair">
	<div class="is-bad">
		<span class="cs-pair__tag">反模式：先展开再存缓存，或缓存未旋转的 K</span>
		<p>将 <code>repeat_kv(k)</code> 展开到 $H$ 头后再存入 <code>past_kv</code>；或者把未旋转的原始 $K$ 存入缓存，待每步 Decode 时重算整段历史 RoPE。</p>
		<p class="cs-pair__why">前者让 GQA 的显存与带宽压缩收益彻底归零；后者把每步 Decode 的位置计算开销从 $O(1)$ 退化为 $O(S_{\text{total}})$，且容易在增量路径与全量路径之间引入索引错位。</p>
	</div>
	<div class="is-good">
		<span class="cs-pair__tag">可靠做法：先按 start_pos 旋转，再按 H_kv 原样落盘</span>
		<p>严格对新步 $(q_t, k_t)$ 施加 <code>start_pos = S_past</code> 旋转后，将 <code>[B, H_kv, S_total, D]</code> 紧凑存入缓存，并在单元测试中同时校验“全量 vs 增量等价”与“实测字节数严格等于 $2 L B S H_{\text{kv}} D b$”。</p>
		<p class="cs-pair__why">既锁死了缓存显存缩减 $H / H_{\text{kv}}$ 倍的真实收益，又保证 RoPE 相对位置内积在 Prefill、分块 Prefill 与多步 Decode 下逐位等价。</p>
	</div>
</div>

---

## 工程边界与常见失效对照

验证现代 Decoder 升级包时，除复用基础版的因果不变性、批次独立性与分块 Prefill 等价性测试外，必须额外核验三项专有不变量：**RoPE 相对位置不变性**（同时平移 $q, k$ 位置 $\Delta$ 时点积结果误差 $< 10^{-5}$）、**GQA 字节账精确缩减**（实测缓存字节数严格等于 MHA 的 $H_{\text{kv}} / H$），以及 **SwiGLU 与 MoE 路由守恒**（Top-$k$ 路由权重之和为 1，单步激活参数量显著低于总参数量）。

| 常见现象 | 核心根因 | 排查与工程对策 |
| --- | --- | --- |
| 换用 GQA 后 KV 显存占用与 MHA 完全相同 | 误把 `repeat_kv` 之后的 `[B, H, S, D]` 张量存入了 KV Cache | 断言 `k_cache.shape[1] == cfg.n_kv_heads`，并直接比对 `actual_bytes == 2*L*B*S*H_kv*D*b` |
| 开启 RoPE 后 Prefill 正常、Decode 首步输出即偏离全量重算 | RoPE 角度切片漏传 `start_pos = past_kv.seq_len`，或对已缓存的 `past_k` 重复二次旋转 | 固定 `cos/sin` 仅作用于当前新增的 `q, k`，并加「漏传 `start_pos` 必然报错」的反例测试 |
| 换用 SwiGLU 后模型参数量意外暴涨 50% | 沿用经典 $d_{\text{ff}} = 4d$ 而忽略 SwiGLU 有三块矩阵（`gate` / `up` / `down`） | 将 $d_{\text{ff}}$ 调整为约 $\frac{8}{3}d$ 并对齐至 64/128 倍数，对账单层 FFN 参数量 |
| RoPE 长文本在训练长度外突然复读或输出乱码 | 虽无查表越界，但超出训练分布的高频旋转相位导致注意力失焦 | 避免无适配直接外推，启用大基频 $\text{base}$ 或 YaRN 频率缩放配合长上下文微调 |
| 替换为 MoE 后单请求延迟反而慢于同激活参数量的稠密模型 | 小批 Decode 下每专家有效批大小过小，权重搬运与路由调度开销反超算力节省 | 合并专家 GEMM（Grouped GEMM）、提升并发批大小，并在多卡部署时监控各专家负载均衡度 |

---

## 参考文献

- [1] [Meta AI：The Llama 3 Herd of Models（2024）](https://arxiv.org/abs/2407.21783)：详述 Llama-3 系列采用 Pre-RMSNorm、RoPE（大基频）、GQA 与 SwiGLU 的完整工程配置与长上下文扩展细节。
- [2] [Zhang & Sennrich：Root Mean Square Layer Normalization（NeurIPS 2019）](https://arxiv.org/abs/1910.07467)：提出省略均值中心化的 RMSNorm 及其数值稳定性与效率优势。
- [3] [Su 等：RoFormer: Enhanced Transformer with Rotary Position Embedding（2021）](https://arxiv.org/abs/2104.09864)：提出通过二维旋转将相对位置信息直接注入查询与键内积的 RoPE 方法。
- [4] [Ainslie 等：GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints（EMNLP 2023）](https://arxiv.org/abs/2305.13245)：提出分组查询注意力，在接近 MHA 质量的前提下成倍降低 KV Cache 显存与访存带宽。
- [5] [Shazeer：GLU Variants Improve Transformer（2020）](https://arxiv.org/abs/2002.05202)：系统比较 SwiGLU 等门控前馈网络变体在语言建模上的质量与参数效率。
- [6] [DeepSeek-AI：DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model（2024）](https://arxiv.org/abs/2405.04434)：提出多头潜在注意力（MLA）与细粒度 MoE 架构，大幅压低长上下文推理期 KV Cache 占用。
- [7] [Jiang 等：Mixtral of Experts（2024）](https://arxiv.org/abs/2401.04088)：给出开源稀疏混合专家模型（8×7B，Top-2 路由）的总参数显存与激活参数算力工程实证。
