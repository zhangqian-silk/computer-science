---
aside: false
pageClass: cs-article
---

# 最小 Decoder 与 KV Cache：张量流与增量推理

现代大语言模型（如 Llama、Qwen、DeepSeek 的稠密主干）在结构上高度收敛为 **Decoder-only Transformer**[1][2]。理解大模型训练与推理系统的底层逻辑，起点是把一次前向传播里每个张量的维度变化彻底看清，并从中直接推导出训练的二次复杂度瓶颈与推理的 KV Cache 机制。

---

## 现代 Decoder-only 的单层数据流

与 2017 年面向机器翻译的原始 Encoder-Decoder 架构[1]不同，现代生成式语言模型仅保留自回归解码器，并将四处关键组件演进为更利于深层稳定训练与高效推理的形态：

- **归一化位置与形式**：从 Post-LayerNorm 改为 **Pre-RMSNorm**[3]，在进入子层前归一化并省去减均值步骤，既改善深层梯度传播，又减少逐元素访存。
- **位置编码**：采用 **旋转位置编码（RoPE）**[4]，在计算点积前对查询（Query）与键（Key）向量做二维旋转，使注意力分数自然依赖相对位置。
- **注意力头共享**：采用 **分组查询注意力（Grouped-Query Attention, GQA）**[5]，多个 Query 头共享同一组 Key/Value 头，直接成倍压低推理阶段的历史缓存体积。
- **门控前馈网络**：将两层线性加 ReLU 替换为 **SwiGLU**[6]，通过门控支路动态调制特征通道。

设单批次包含 $B$ 条序列、长度为 $S$、隐藏维度为 $d$、Query 头数为 $N_q$、KV 头数为 $N_{kv}$、单头维度 $D = d / N_q$、前馈中间维度为 $d_{\text{ff}}$。一条输入经过单个 Transformer 块时，张量形状依次流转如下：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 268" role="img" aria-labelledby="dec-t-flow dec-d-flow">
			<title id="dec-t-flow">现代 Decoder-only 单层前向传播张量流转示意</title>
			<desc id="dec-d-flow">形状为 [B, S, d] 的隐藏状态 x 经 RMSNorm 后进入多头注意力支路，分别投影为 Q、K、V 并施以 RoPE 与因果掩码，算出 [B, Nq, S, S] 注意力权重后与 V 相乘经 W_O 输出并与 x 残差相加；随后再次经 RMSNorm 进入 SwiGLU FFN，先升维至 d_ff 门控相乘再降维回 d，最后与残差相加输出下一层输入。</desc>
			<defs>
				<marker id="dec-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="dec-ah-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="card" x="16" y="100" width="96" height="66" rx="8"/>
			<text class="t-kicker" x="64" y="120" text-anchor="middle">INPUT</text>
			<text class="t-b t-s" x="64" y="140" text-anchor="middle">隐藏状态 x</text>
			<text class="t-xs t-mono t-m" x="64" y="156" text-anchor="middle">[B, S, d]</text>
			<path class="ln" d="M112 133L146 133" marker-end="url(#dec-ah)"/>
			<path class="ln dash" d="M126 133L126 42L444 42L444 114" marker-end="url(#dec-ah)"/>
			<rect class="lbl-chip" x="234" y="30" width="104" height="22" rx="4"/>
			<text class="t-xs t-m" x="286" y="45" text-anchor="middle">残差直通路径</text>
			<rect class="card-accent" x="150" y="74" width="252" height="122" rx="10"/>
			<text class="t-kicker t-br" x="166" y="94">CAUSAL GQA ATTENTION · 词间混合</text>
			<text class="t-xs t-m" x="166" y="114">1. RMSNorm → 投影 Q, K, V（GQA 头共享）</text>
			<text class="t-xs t-m" x="166" y="134">2. RoPE 旋转 → 分数矩阵 QKᵀ/√D [B,Nq,S,S]</text>
			<text class="t-xs t-b t-br" x="166" y="154">3. 上三角因果掩码 (-∞) → Softmax 权重</text>
			<text class="t-xs t-m" x="166" y="174">4. 权重 × V → 拼接并经 W_O 输出 [B, S, d]</text>
			<path class="ln-br" d="M402 133L430 133" marker-end="url(#dec-ah-br)"/>
			<circle class="step-ring-br" cx="444" cy="133" r="13"/>
			<text class="step-num-on" x="444" y="137" text-anchor="middle">+</text>
			<path class="ln" d="M457 133L488 133" marker-end="url(#dec-ah)"/>
			<path class="ln dash" d="M472 133L472 228L716 228L716 151" marker-end="url(#dec-ah)"/>
			<rect class="lbl-chip" x="544" y="216" width="104" height="22" rx="4"/>
			<text class="t-xs t-m" x="596" y="231" text-anchor="middle">残差直通路径</text>
			<rect class="card" x="492" y="74" width="184" height="122" rx="10"/>
			<text class="t-kicker" x="508" y="94">SWIGLU FFN · 单字加工</text>
			<text class="t-xs t-m" x="508" y="116">1. RMSNorm</text>
			<text class="t-xs t-m" x="508" y="136">2. W_gate / W_up 升维至 d_ff</text>
			<text class="t-xs t-m" x="508" y="156">3. SiLU(gate) ⊙ up 门控筛选</text>
			<text class="t-xs t-m" x="508" y="176">4. W_down 压回 [B, S, d]</text>
			<path class="ln" d="M676 133L701 133" marker-end="url(#dec-ah)"/>
			<circle class="step-ring" cx="716" cy="133" r="13"/>
			<text class="step-num" x="716" y="137" text-anchor="middle">+</text>
			<path class="ln" d="M729 133L746 133" marker-end="url(#dec-ah)"/>
			<rect class="card-soft" x="748" y="100" width="58" height="66" rx="8"/>
			<text class="t-kicker" x="777" y="122" text-anchor="middle">NEXT</text>
			<text class="t-xs t-b" x="777" y="142" text-anchor="middle">输出</text>
			<text class="t-xs t-mono t-m" x="777" y="156" text-anchor="middle">B,S,d</text>
		</svg>
	</div>
	<figcaption>示意：现代 Decoder-only Transformer 单层前向传播。Attention 负责不同位置之间的横向信息融合，FFN 对每个位置独立做非线性升维加工，两条子层均由残差路径托底。</figcaption>
</figure>

把这两个子层的职责切分开来看，很多系统设计选择会立刻清晰：

- **Attention 负责词间通信**：只有这一步让序列中不同位置的 token 发生交互，也正因为如此，它产生了与序列长度相关的 $[B, N_q, S, S]$ 分数矩阵以及推理期需要保存的历史状态。
- **FFN 负责单字独立加工与参数承载**：所有位置各自独立通过同一组大矩阵 $(W_{\text{gate}}, W_{\text{up}}, W_{\text{down}})$，互不通信。以 Llama-3 8B 公开结构参数为例（$d = 4096$，$d_{\text{ff}} = 14336$，$N_q = 32$，$N_{kv} = 8$）[2]，单层 Attention 四个投影矩阵合计约 $41.9\text{M}$ 参数，而 SwiGLU FFN 三个矩阵合计达 $176.2\text{M}$ 参数，**占单层权重约 80%**。

---

## 从因果掩码直接推导 KV Cache

自回归语言建模要求预测第 $t$ 个位置的下一个词时，只能依赖位置 $0, 1, \dots, t$ 的已知信息，不能看到未来位置。实现手段是在 Softmax 之前，对注意力分数矩阵 $QK^\top / \sqrt{D}$ 的上三角部分叠加 $-\infty$ 因果掩码（Causal Mask），使未来位置的归一化权重恒为 $0$。

**因果掩码带来一条决定整个推理系统形态的不变量：当新 token 在位置 $S$ 到来时，所有历史位置 $0 \dots S-1$ 的键向量 $K$ 与值向量 $V$ 均不依赖后续输入，在剩余生成步骤中永远不会再改变。**

如果推理时不做缓存，每生成一个新 token 都把不断拉长的前缀重新送进网络做全量前向计算，计算复杂度随输出长度 $T$ 呈 $O(T^2)$ 增长，其中绝大部分工作都在重复生成早已算过的历史 $K$ 和 $V$。将每层历史位置的 $K$、$V$ 张量持久保存在显存中，即构成 **KV Cache**：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 236" role="img" aria-labelledby="kv-t-inc kv-d-inc">
			<title id="kv-t-inc">Prefill 填充缓存与 Decode 增量查询对比</title>
			<desc id="kv-d-inc">上方展示 Prefill 阶段：整段提示词并行投影生成完整 K、V 写入缓存，并由末位置输出首个生成 token；下方展示 Decode 阶段：仅将新生成的单个 token 投影出 q_t、k_t、v_t，把 k_t、v_t 追加到缓存末尾，再用单行 q_t 读取全部历史 K、V 完成注意力计算。</desc>
			<defs>
				<marker id="kv-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="kv-ah-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone-subtle" x="16" y="14" width="788" height="92" rx="10"/>
			<text class="t-kicker" x="30" y="34">PHASE 1 · PREFILL（整段提示词并行计算，建立初始 KV Cache）</text>
			<rect class="tok" x="30" y="48" width="44" height="28" rx="4"/><text class="t-xs" x="52" y="66" text-anchor="middle">t₀</text>
			<rect class="tok" x="78" y="48" width="44" height="28" rx="4"/><text class="t-xs" x="100" y="66" text-anchor="middle">t₁</text>
			<rect class="tok" x="126" y="48" width="44" height="28" rx="4"/><text class="t-xs" x="148" y="66" text-anchor="middle">t₂</text>
			<rect class="tok" x="174" y="48" width="44" height="28" rx="4"/><text class="t-xs" x="196" y="66" text-anchor="middle">t₃</text>
			<text class="t-xs t-mono t-m" x="124" y="94" text-anchor="middle">输入形状 [B, S_prompt, d]</text>
			<path class="ln" d="M226 62L272 62" marker-end="url(#kv-ah)"/>
			<rect class="card" x="276" y="42" width="186" height="46" rx="8"/>
			<text class="t-s t-b" x="369" y="62" text-anchor="middle">全量矩阵乘 GEMM</text>
			<text class="t-xs t-m" x="369" y="79" text-anchor="middle">并行算出 K₀..₃, V₀..₃</text>
			<path class="ln" d="M462 62L506 62" marker-end="url(#kv-ah)"/>
			<rect class="card-soft" x="510" y="42" width="142" height="46" rx="8"/>
			<text class="t-xs t-b" x="581" y="61" text-anchor="middle">写入 KV Cache</text>
			<text class="t-xs t-mono t-m" x="581" y="78" text-anchor="middle">[2, L, B, Nkv, 4, D]</text>
			<path class="ln-br" d="M652 62L692 62" marker-end="url(#kv-ah-br)"/>
			<rect class="tok-hi" x="696" y="46" width="90" height="36" rx="6"/>
			<text class="t-xs t-b t-br" x="741" y="68" text-anchor="middle">首字 y₀</text>
			<rect class="zone-subtle" x="16" y="122" width="788" height="100" rx="10"/>
			<text class="t-kicker t-br" x="30" y="142">PHASE 2 · DECODE（每步仅输入 1 个新 token，追加并读取全量历史 KV）</text>
			<rect class="tok-hi" x="30" y="158" width="66" height="32" rx="4"/>
			<text class="t-xs t-b t-br" x="63" y="178" text-anchor="middle">新词 yₜ</text>
			<text class="t-xs t-mono t-m" x="63" y="208" text-anchor="middle">[B, 1, d]</text>
			<path class="ln-br" d="M100 174L146 174" marker-end="url(#kv-ah-br)"/>
			<rect class="card-accent" x="150" y="152" width="166" height="48" rx="8"/>
			<text class="t-s t-b" x="233" y="172" text-anchor="middle">仅算单步 qₜ, kₜ, vₜ</text>
			<text class="t-xs t-m" x="233" y="189" text-anchor="middle">矩阵-向量乘 GEMV</text>
			<path class="ln-br" d="M316 174L362 174" marker-end="url(#kv-ah-br)"/>
			<rect class="card" x="366" y="152" width="286" height="54" rx="8"/>
			<text class="t-xs t-b" x="380" y="170">追加 kₜ, vₜ 并扫描完整缓存</text>
			<rect class="tok-muted" x="380" y="177" width="38" height="20" rx="3"/><text class="t-xs t-m" x="399" y="191" text-anchor="middle">KV₀</text>
			<rect class="tok-muted" x="422" y="177" width="38" height="20" rx="3"/><text class="t-xs t-m" x="441" y="191" text-anchor="middle">KV₁</text>
			<rect class="tok-muted" x="464" y="177" width="38" height="20" rx="3"/><text class="t-xs t-m" x="483" y="191" text-anchor="middle">KV₂</text>
			<rect class="tok-muted" x="506" y="177" width="38" height="20" rx="3"/><text class="t-xs t-m" x="525" y="191" text-anchor="middle">KV₃</text>
			<rect class="tok-hi" x="548" y="177" width="44" height="20" rx="3"/><text class="t-xs t-b t-br" x="570" y="191" text-anchor="middle">+KVₜ</text>
			<text class="t-xs t-m" x="622" y="191" text-anchor="middle">qₜ · Kᵀ</text>
			<path class="ln-br" d="M652 174L692 174" marker-end="url(#kv-ah-br)"/>
			<rect class="tok-hi" x="696" y="156" width="90" height="36" rx="6"/>
			<text class="t-xs t-b t-br" x="741" y="178" text-anchor="middle">下一字 yₜ₊₁</text>
		</svg>
	</div>
	<figcaption>示意：因果掩码确保历史 K、V 在后续步骤中保持不变。Prefill 一次填充初始缓存，Decode 每步仅做长度 1 的增量投影并读取全量历史缓存。</figcaption>
</figure>

---

## KV Cache 的容量账与头共享压缩

对于标准 MHA、GQA 与 MQA 架构，单条长度为 $S$ 的序列在 $L$ 层中占用的 KV Cache 原始字节数为：

$$
M_{\text{KV}} = 2 \cdot L \cdot S \cdot N_{kv} \cdot D \cdot b
$$

其中系数 $2$ 对应 K 与 V 两份张量，$b$ 为单个元素的字节数（BF16/FP16 取 $2$，FP8/INT8 取 $1$）。

以 Llama-3 8B（$L=32, N_q=32, N_{kv}=8, D=128$，BF16 $b=2$）[2] 为算例：

- **若采用标准 MHA（$N_{kv}=32$）**：每 1 个 token 需占 $2 \times 32 \times 32 \times 128 \times 2 = 524,288\text{ B} = 512\text{ KiB}$；当上下文达到 $32,768$ tokens 时，仅单条请求的 KV Cache 就高达 **$16\text{ GiB}$**，超过模型本身的 BF16 权重体积。
- **采用 GQA（$N_{kv}=8$）**：每 token 降至 **$128\text{ KiB}$**，$32\text{K}$ 上下文下单请求占用降至 **$4\text{ GiB}$**，显存容量与每次 Decode 的 KV 搬运带宽直接缩减为原来的 $1/4$。
- **进一步压缩（MLA）**：DeepSeek-V2 提出的多头潜在注意力（Multi-Head Latent Attention, MLA）[7] 不再直接缓存展开后的 $K, V$，而是将其低秩压缩为联合潜向量缓存，在推理时通过权重吸收还原，进一步压低长上下文的显存门槛。

| 注意力形态 | KV 头数 | 单 token KV 体积（以 8B 规格 BF16 计） | 工程取舍 |
| --- | --- | --- | --- |
| MHA | $N_{kv} = N_q = 32$ | $512\text{ KiB}$ | 表达自由度最高，长上下文与高并发下显存最快耗尽 |
| GQA | $N_{kv} = 8$（每 4 个 Q 共享 1 组） | $128\text{ KiB}$ | 质量与显存的均衡点，成为主流开源模型默认配置[5] |
| MQA | $N_{kv} = 1$ | $16\text{ KiB}$ | 极致省显存，但极端共享可能带来训练稳定性与质量折损 |
| MLA | 低秩联合潜向量 | 低于同规格 GQA | 显著缩小缓存，但需要专门的权重吸收与核函数适配[7] |

---

## 最小可验证核心逻辑

将上述单层注意力与增量缓存抽离为最小 Python 风格实现，能直接暴露出**位置偏移**与**缓存拼接**这两个最容易写错的工程细节：

```python
def causal_gqa_attention(
    x,                  # [B, T, d]：Prefill 时 T=S_prompt，Decode 时 T=1
    w_q, w_k, w_v, w_o,
    rope_fn,
    past_kv=None,       # (k_cache, v_cache)，形状各为 [B, N_kv, S_past, D]
):
    q = split_heads(x @ w_q, n_heads=N_Q)          # [B, N_q, T, D]
    k = split_heads(x @ w_k, n_heads=N_KV)         # [B, N_kv, T, D]
    v = split_heads(x @ w_v, n_heads=N_KV)         # [B, N_kv, T, D]

    start_pos = 0 if past_kv is None else past_kv[0].shape[2]
    q, k = rope_fn(q, k, start_pos=start_pos)      # 必须按绝对位置偏移旋转

    if past_kv is not None:
        k = concat([past_kv[0], k], dim=2)         # [B, N_kv, S_past + T, D]
        v = concat([past_kv[1], v], dim=2)
    next_kv = (k, v)

    k_exp = repeat_kv(k, repeats=N_Q // N_KV)      # 逻辑展开对齐 Query 头数
    v_exp = repeat_kv(v, repeats=N_Q // N_KV)

    scores = (q @ k_exp.transpose(-2, -1)) / sqrt(D)
    if T > 1:                                      # Prefill 需遮蔽未来；单步 Decode 天然可见全部历史
        scores = apply_causal_mask(scores, offset=start_pos)

    out = softmax(scores, dim=-1) @ v_exp          # [B, N_q, T, D]
    return merge_heads(out) @ w_o, next_kv
```

实现时最常见的两类隐蔽缺陷，往往不会触发形状报错，却会让生成结果完全崩坏：

1. **RoPE 漏加 `start_pos` 偏移**：Decode 每步输入长度为 $1$，若未传入历史长度作为位置偏移，每个新 token 都会被误标为位置 $0$，生成内容迅速退化。
2. **仅比较生成文本而非数值 Logits**：随机采样会放大微小浮点误差导致文本分叉；验证 KV Cache 正确性的唯一可靠基准，是在相同固定前缀下对比「全量重算」与「缓存增量」每一步输出 logits 的最大绝对误差。

---

## 可复现验证清单

检验手写 Decoder-only 与 KV Cache 实现是否严密，不必依赖大规模预训练权重，在 CPU 或单张消费级 GPU 上用小型配置（如词表 256、2–4 层、隐藏维 64、$N_q=4, N_{kv}=2$）即可完成全部结构与数值验证：

- **因果不变性测试**：固定随机权重与输入序列，仅修改位置 $t+1$ 之后的 token ID，断言位置 $0 \dots t$ 输出的 logits 最大绝对误差严格为 $0$。
- **批次独立性测试**：将同一批次内两条不同样本互换顺序再做前向传播，断言输出张量按相同顺序互换，排查隐藏的跨样本广播错误。
- **KV Cache 数值等价性测试**：在相同权重与固定前缀下，分别用「每步全量重算」与「增量追加 `past_kv`」连续生成 64、256、512 个 token，比对每步 logits 的最大绝对误差（FP32 下通常应 $< 10^{-5}$），而非仅观察采样文本是否相似。
- **缓存体积与加速核对**：记录实际分配的 KV 张量字节数，对照理论公式 $2 L S N_{kv} D b$ 核验步长与对齐开销，并绘制两种路径随生成长度增长的耗时曲线。

---

## 参考文献

- [1] [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762)：提出原始 Transformer 与 Scaled Dot-Product Multi-Head Attention 架构。
- [2] [The Llama 3 Herd of Models (Meta AI, 2024)](https://arxiv.org/abs/2407.21783)：详述 Llama-3 8B/70B/405B 的现代 Decoder-only 结构参数、GQA 配置与长上下文扩展细节。
- [3] [Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)](https://arxiv.org/abs/1910.07467)：提出去掉均值中心化的 RMSNorm 及其数值稳定性与计算效率优势。
- [4] [RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al., 2021)](https://arxiv.org/abs/2104.09864)：提出通过复数/二维旋转将相对位置信息直接注入 Query 与 Key 内积的 RoPE 方法。
- [5] [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (Ainslie et al., 2023)](https://arxiv.org/abs/2305.13245)：提出分组查询注意力，在接近 MHA 质量的前提下成倍降低 KV Cache 容量与访存带宽。
- [6] [GLU Variants Improve Transformer (Shazeer, 2020)](https://arxiv.org/abs/2002.05202)：实证比较 SwiGLU 等门控前馈网络变体在语言建模任务上的表现。
- [7] [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (DeepSeek-AI, 2024)](https://arxiv.org/abs/2405.04434)：提出多头潜在注意力（MLA），通过低秩键值联合压缩显著降低推理期 KV Cache 占用。
