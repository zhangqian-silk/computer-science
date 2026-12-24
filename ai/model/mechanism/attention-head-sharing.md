---
pageClass: cs-article
---

# MHA、MQA、GQA 与 MLA

自回归解码每生成一个新词元，都要读取全部历史位置的键与值缓存（KV Cache）。标准多头注意力为每个查询头保留一套独立的键值投影，当层数与上下文长度同时拉高时，键值状态体积很快成为制约长序列容量的主要瓶颈。

**注意力头共享与低秩压缩**旨在不改变注意力加权读取接口的前提下，压缩每个历史词元必须保存的键值状态量。围绕这一目标，结构演化出两条主线：在显式头空间减少键值头数的 **MHA → MQA → GQA** 路线 [1][2][3]，以及在潜在低维空间联合压缩键值的 **MLA** 路线 [4]。

---

## 四种头结构对比

设每层包含 $n_{\text{head}}$ 个查询头、$n_{\text{kv}}$ 个键值头，单头维度为 $d_{\text{head}}$，序列长度为 $T$。对于显式头方案（MHA、MQA、GQA），单条序列在单层需缓存的键值元素总数为：

$$
N_{\text{KV}}^{\text{explicit}} = 2\,T\,n_{\text{kv}}\,d_{\text{head}}
$$

查询向量仅参与当前步匹配、无需为未来保存，因此缩减缓存容量的杠杆全部落在历史键值表示上。四种结构的头组织方式与单词元单层缓存元素数对比如下：

| 结构 | 键值组织方式 | 单词元单层缓存元素数 | 核心权衡 |
| --- | --- | --- | --- |
| **MHA**[1] | $n_{\text{kv}} = n_{\text{head}}$，查询头与键值头一一对应 | $2\,n_{\text{head}}\,d_{\text{head}}$ | 表达自由度最高，缓存体积与读流量最大 |
| **MQA**[2] | $n_{\text{kv}} = 1$，全部查询头共享唯一一组键值头 | $2\,d_{\text{head}}$ | 压缩比达到 $n_{\text{head}}$ 倍，但键值容量缩减剧烈，易出现质量波动 |
| **GQA**[3] | $1 < n_{\text{kv}} < n_{\text{head}}$，每组 $g = n_{\text{head}} / n_{\text{kv}}$ 个查询头共享一套键值 | $2\,n_{\text{kv}}\,d_{\text{head}}$ | 在缓存缩减与表达容量间连续可调，成为主流折中方案 |
| **MLA**[4] | 键值联合投影至维度 $d_c$ 的低秩潜向量，另配共享位置键 $d_R$ | $d_c + d_R$ | 各头从共享潜向量恢复各自键值内容，在极低缓存下保持高秩表达 |

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 920 396" role="img" aria-labelledby="ahs-t-cmp ahs-d-cmp">
			<title id="ahs-t-cmp">MHA、GQA、MQA 与 MLA 四种注意力头结构对比</title>
			<desc id="ahs-d-cmp">2 乘 2 四格同构对比四种结构在 4 个查询头下的键值组织与缓存元素量：01 MHA 为四个查询头分别配独立键值头；02 GQA 将四个查询头分为两组共享两个键值头；03 MQA 令全部查询头共享单一键值头；04 MLA 将键值联合压缩为单条低秩潜向量 c_j 并行搭配独立共享的旋转位置键 k_j^R，计算时通过矩阵吸收避免展开存储完整键值。</desc>
			<defs>
				<marker id="ahs-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ahs-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone" x="16" y="16" width="436" height="176" rx="10"/>
			<text class="t-kicker t-ctx" x="32" y="38">01 · MHA（多头独立：n_kv = n_head）</text>
			<text class="t-xs t-m" x="436" y="38" text-anchor="end">缓存：2 n_head d_head</text>
			<rect class="r-user" x="40" y="56" width="76" height="28" rx="5"/><text class="t-xs t-mono t-user t-b" x="78" y="74" text-anchor="middle">Q₁</text>
			<rect class="r-user" x="142" y="56" width="76" height="28" rx="5"/><text class="t-xs t-mono t-user t-b" x="180" y="74" text-anchor="middle">Q₂</text>
			<rect class="r-user" x="244" y="56" width="76" height="28" rx="5"/><text class="t-xs t-mono t-user t-b" x="282" y="74" text-anchor="middle">Q₃</text>
			<rect class="r-user" x="346" y="56" width="76" height="28" rx="5"/><text class="t-xs t-mono t-user t-b" x="384" y="74" text-anchor="middle">Q₄</text>
			<path class="ln" d="M78 84V120" marker-end="url(#ahs-ah)"/>
			<path class="ln" d="M180 84V120" marker-end="url(#ahs-ah)"/>
			<path class="ln" d="M282 84V120" marker-end="url(#ahs-ah)"/>
			<path class="ln" d="M384 84V120" marker-end="url(#ahs-ah)"/>
			<rect class="r-ctx" x="40" y="124" width="76" height="34" rx="5"/><text class="t-xs t-mono t-ctx t-sb" x="78" y="145" text-anchor="middle">K₁ / V₁</text>
			<rect class="r-ctx" x="142" y="124" width="76" height="34" rx="5"/><text class="t-xs t-mono t-ctx t-sb" x="180" y="145" text-anchor="middle">K₂ / V₂</text>
			<rect class="r-ctx" x="244" y="124" width="76" height="34" rx="5"/><text class="t-xs t-mono t-ctx t-sb" x="282" y="145" text-anchor="middle">K₃ / V₃</text>
			<rect class="r-ctx" x="346" y="124" width="76" height="34" rx="5"/><text class="t-xs t-mono t-ctx t-sb" x="384" y="145" text-anchor="middle">K₄ / V₄</text>
			<text class="t-xs t-m" x="234" y="178" text-anchor="middle">1 : 1 独占键值，容量最大</text>
			<rect class="zone" x="468" y="16" width="436" height="176" rx="10"/>
			<text class="t-kicker t-ok" x="484" y="38">02 · GQA（分组共享：1 &lt; n_kv &lt; n_head）</text>
			<text class="t-xs t-ok" x="888" y="38" text-anchor="end">缓存：2 n_kv d_head</text>
			<rect class="r-user" x="492" y="56" width="76" height="28" rx="5"/><text class="t-xs t-mono t-user t-b" x="530" y="74" text-anchor="middle">Q₁</text>
			<rect class="r-user" x="594" y="56" width="76" height="28" rx="5"/><text class="t-xs t-mono t-user t-b" x="632" y="74" text-anchor="middle">Q₂</text>
			<rect class="r-user" x="696" y="56" width="76" height="28" rx="5"/><text class="t-xs t-mono t-user t-b" x="734" y="74" text-anchor="middle">Q₃</text>
			<rect class="r-user" x="798" y="56" width="76" height="28" rx="5"/><text class="t-xs t-mono t-user t-b" x="836" y="74" text-anchor="middle">Q₄</text>
			<path class="ln" d="M530 84V102H632V84"/>
			<path class="ln" d="M581 102V120" marker-end="url(#ahs-ah)"/>
			<path class="ln" d="M734 84V102H836V84"/>
			<path class="ln" d="M785 102V120" marker-end="url(#ahs-ah)"/>
			<rect class="r-ok" x="524" y="124" width="114" height="34" rx="5"/><text class="t-xs t-mono t-ok t-b" x="581" y="145" text-anchor="middle">组 1：K₁ / V₁</text>
			<rect class="r-ok" x="728" y="124" width="114" height="34" rx="5"/><text class="t-xs t-mono t-ok t-b" x="785" y="145" text-anchor="middle">组 2：K₂ / V₂</text>
			<text class="t-xs t-m" x="686" y="178" text-anchor="middle">同组查询不同，注意力权重仍各自独立</text>
			<rect class="zone" x="16" y="206" width="436" height="176" rx="10"/>
			<text class="t-kicker t-wn" x="32" y="228">03 · MQA（单组共享：n_kv = 1）</text>
			<text class="t-xs t-wn" x="436" y="228" text-anchor="end">缓存：2 d_head</text>
			<rect class="r-user" x="40" y="246" width="76" height="28" rx="5"/><text class="t-xs t-mono t-user t-b" x="78" y="264" text-anchor="middle">Q₁</text>
			<rect class="r-user" x="142" y="246" width="76" height="28" rx="5"/><text class="t-xs t-mono t-user t-b" x="180" y="264" text-anchor="middle">Q₂</text>
			<rect class="r-user" x="244" y="246" width="76" height="28" rx="5"/><text class="t-xs t-mono t-user t-b" x="282" y="264" text-anchor="middle">Q₃</text>
			<rect class="r-user" x="346" y="246" width="76" height="28" rx="5"/><text class="t-xs t-mono t-user t-b" x="384" y="264" text-anchor="middle">Q₄</text>
			<path class="ln" d="M78 274V292H384V274"/>
			<path class="ln" d="M180 274V292"/>
			<path class="ln" d="M282 274V292"/>
			<path class="ln" d="M232 292V310" marker-end="url(#ahs-ah)"/>
			<rect class="r-wn" x="164" y="314" width="136" height="34" rx="5"/><text class="t-xs t-mono t-wn t-b" x="232" y="335" text-anchor="middle">共享唯一 K / V</text>
			<text class="t-xs t-m" x="234" y="368" text-anchor="middle">极致压缩键值缓存，表达瓶颈最明显</text>
			<rect class="zone" x="468" y="206" width="436" height="176" rx="10"/>
			<text class="t-kicker t-model" x="484" y="228">04 · MLA（低秩联合压缩 + 解耦 RoPE）</text>
			<text class="t-xs t-model" x="888" y="228" text-anchor="end">缓存：d_c + d_R</text>
			<rect class="r-user" x="492" y="246" width="176" height="28" rx="5"/><text class="t-xs t-mono t-user t-b" x="580" y="264" text-anchor="middle">吸收后查询 U_Kᵀ q_t^C</text>
			<rect class="r-obs" x="716" y="246" width="158" height="28" rx="5"/><text class="t-xs t-mono t-obs t-b" x="795" y="264" text-anchor="middle">位置查询 q_t^R</text>
			<path class="ln-model" d="M580 274V310" marker-end="url(#ahs-ah-mod)"/>
			<path class="ln" d="M795 274V310" marker-end="url(#ahs-ah)"/>
			<rect class="r-model" x="492" y="314" width="176" height="34" rx="5"/><text class="t-xs t-mono t-model t-b" x="580" y="335" text-anchor="middle">潜向量 c_j（宽 d_c）</text>
			<rect class="r-exec" x="716" y="314" width="158" height="34" rx="5"/><text class="t-xs t-mono t-exec t-b" x="795" y="335" text-anchor="middle">共享位置键 k_j^R（宽 d_R）</text>
			<text class="t-xs t-m" x="686" y="368" text-anchor="middle">只缓存 c_j 与 k_j^R，各头通过独立 U_K/U_V 恢复差异内容</text>
		</svg>
	</div>
	<figcaption>示意：MHA、GQA 与 MQA 通过减少显式键值头数压缩缓存；MLA 改在潜空间联合压缩键值，并用独立解耦分支承载旋转位置信息。</figcaption>
</figure>

---

## 显式头共享的映射与容量

在分组查询注意力（GQA，Grouped-Query Attention）中，当 $n_{\text{head}}$ 可被 $n_{\text{kv}}$ 整除时，第 $h_q$ 个查询头（$0 \le h_q < n_{\text{head}}$）映射到的键值头编号为 [3]：

$$
g(h_q) = \left\lfloor \frac{h_q \, n_{\text{kv}}}{n_{\text{head}}} \right\rfloor
$$

以 $n_{\text{head}} = 32$、$n_{\text{kv}} = 8$ 为例，每 $4$ 个查询头共用 $1$ 组键值。单步位置 $t$ 上，第 $h$ 个查询头的读取运算写作：

$$
\alpha_{t,j}^{(h)} = \operatorname{softmax}_{j \le t}\!\left(\frac{(q_t^{(h)})^\top k_j^{(g(h))}}{\sqrt{d_{\text{head}}}}\right), \qquad o_t^{(h)} = \sum_{j \le t} \alpha_{t,j}^{(h)} v_j^{(g(h))}
$$

### 共享键值与独立权重

虽然同组查询头读取同一份历史键值 $(k_j^{(g(h))}, v_j^{(g(h))})$，但每个查询头仍拥有独立的查询投影矩阵 $W_h^Q$，生成的查询向量 $q_t^{(h)}$ 互不相同。因此同组头得到的注意力权重分布 $\alpha_{t,j}^{(h)}$ 和输出 $o_t^{(h)}$ 依然各自独立。此外，头共享仅缩减键值缓存体积，并未改变因果交互图，长度为 $T$ 的全序列训练计算阶数仍为 $O(n_{\text{head}} T^2 d_{\text{head}})$。

对于已有 MHA 权重，不能在推理期简单平均合并键值头而不重训；原论文通过将组内原始键/值投影矩阵取均值作为初始化，再追加少量继续训练，使模型在接近 MHA 质量的同时获得大幅缩减的键值缓存 [3]。

### 容量算例

设批大小 $B = 1$、层数 $L = 32$、序列长度 $T = 8\,192$、查询头数 $n_{\text{head}} = 32$、单头维度 $d_{\text{head}} = 128$，每个标量占 $b_{\text{elem}} = 2$ 字节（16 位浮点）。理论总键值缓存字节数为：

$$
M_{\text{KV}} = 2\,B\,L\,T\,n_{\text{kv}}\,d_{\text{head}}\,b_{\text{elem}}
$$

代入不同键值头数，整条序列在 32 层上的纯键值容量对照如下：

| 方案 | 键值头数 $n_{\text{kv}}$ | 理论总字节数 | 等效容量 | 相对 MHA 比例 |
| --- | ---: | ---: | ---: | ---: |
| **MHA** | $32$ | $4\,294\,967\,296$ | $4\text{ GiB}$ | $100\%$ |
| **GQA** | $8$ | $1\,073\,741\,824$ | $1\text{ GiB}$ | $25\%$ |
| **MQA** | $1$ | $134\,217\,728$ | $128\text{ MiB}$ | $3.125\%$ |

---

## MLA 低秩联合压缩与解耦 RoPE

显式头共享把多个头绑在同一组键和值上，必然损失跨头键值的多样性。DeepSeek-V2 提出的**多头潜在注意力（MLA，Multi-head Latent Attention）**换了一条参数化路径：将每个历史词元的键与值联合压缩进同一低维潜向量，再由每个头通过独立的上投影矩阵恢复各自的内容表示 [4]。

### 低秩投影与矩阵吸收恒等式

设位置 $j$ 的输入隐藏状态为 $x_j \in \mathbb{R}^{d_{\text{model}}}$，先由共享降维矩阵 $W^{DKV} \in \mathbb{R}^{d_c \times d_{\text{model}}}$ 压缩为低秩潜向量 $c_j \in \mathbb{R}^{d_c}$（通常 $d_c \ll n_{\text{head}} d_{\text{head}}$），再由第 $h$ 个头的独立上投影矩阵 $U_K^{(h)}, U_V^{(h)} \in \mathbb{R}^{d_{\text{head}} \times d_c}$ 恢复内容键与内容值：

$$
c_j = W^{DKV} x_j, \qquad k_j^{C,(h)} = U_K^{(h)} c_j, \qquad v_j^{C,(h)} = U_V^{(h)} c_j
$$

推理阶段若真的把每个历史 $c_j$ 逐一乘以 $U_K^{(h)}, U_V^{(h)}$ 还原，计算与存储优势就会丧失。MLA 的精妙之处在于利用矩阵乘法结合律完成**权重吸收（Weight Absorption）**：

$$
(q_t^{C,(h)})^\top k_j^{C,(h)} = (q_t^{C,(h)})^\top U_K^{(h)} c_j = \left((U_K^{(h)})^\top q_t^{C,(h)}\right)^\top c_j
$$

$$
o_t^{(h)} = \sum_{j \le t} \alpha_{t,j}^{(h)} U_V^{(h)} c_j = U_V^{(h)} \left(\sum_{j \le t} \alpha_{t,j}^{(h)} c_j\right)
$$

上投影矩阵 $U_K^{(h)}$ 直接向右吸收进当前步的查询投影，$U_V^{(h)}$ 移到加权求和之外并可吸收进输出投影 $W^O$。如此一来，整个历史序列只需缓存紧凑潜向量 $c_j$，每个头却依然拥有彼此不同的键空间与值空间。

### 解耦旋转位置编码

一旦在内容键 $k_j^C$ 上施加旋转位置编码（RoPE），上述矩阵吸收就会被破坏：位置 $t$ 的查询与位置 $j$ 的键内积变为 $(q_t^C)^\top R_t^\top R_j U_K c_j$，夹在中间的相对旋转矩阵 $R_{j-t}$ 随历史位置 $j$ 变化，无法再把 $U_K$ 一次性吸收进静态查询权重中。

MLA 的解法是**解耦内容与位置分支（Decoupled RoPE）**[4]：内容分支 $(q_t^{C,(h)}, k_j^{C,(h)})$ 不做旋转，保持可吸收性；另设一条低维位置分支，为每个头分配维度为 $d_R$ 的旋转查询 $q_t^{R,(h)}$，而所有头共享同一旋转位置键 $k_j^R = \operatorname{RoPE}(W^{KR} x_j) \in \mathbb{R}^{d_R}$。拼接后单头打分分解为两项内积之和：

$$
s_{t,j}^{(h)} = \frac{(q_t^{C,(h)})^\top k_j^{C,(h)} + (q_t^{R,(h)})^\top k_j^R}{\sqrt{d_{\text{head}} + d_R}}
$$

每层每个历史词元只需缓存潜向量 $c_j$ 与共享位置键 $k_j^R$，共 $d_c + d_R$ 个元素。以 DeepSeek-V2 配置 $n_{\text{head}} = 128$、$d_{\text{head}} = 128$、$d_c = 512$、$d_R = 64$ 为例：

- 标准 MHA 每层每词元需存 $2 \times 128 \times 128 = 32\,768$ 个元素；
- MLA 每层每词元仅存 $512 + 64 = 576$ 个元素，仅为 MHA 的 **$1.76\%$**，等效于仅保存 $2.25$ 组显式 GQA 键值头，却维持了全部 $128$ 个头的独立内容上投影能力 [4]。

需要区分的是，上述权重吸收是给定低秩参数化后的代数恒等式，它要求模型按 MLA 结构从头训练或专门转换，并非对任意已训练 MHA 权重的无损后处理压缩。

---

## 参考文献

- [1] [Vaswani et al. (2017) Attention Is All You Need](https://arxiv.org/abs/1706.03762)：提出标准多头注意力（MHA）结构。
- [2] [Shazeer (2019) Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)：提出多查询注意力（MQA），通过单组共享键值缓解自回归解码的缓存瓶颈。
- [3] [Ainslie et al. (2023) GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)：提出分组查询注意力（GQA）及基于均值初始化的增量微调方法。
- [4] [DeepSeek-AI (2024) DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)：提出多头潜在注意力（MLA），联合低秩键值压缩与解耦 RoPE 实现极低缓存占用。
