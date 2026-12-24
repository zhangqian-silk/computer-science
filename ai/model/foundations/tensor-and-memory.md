---
pageClass: cs-article
---

# Tensor、形状与内存

张量（Tensor）在运行时同时包含**逻辑视图**与**物理存储**两层结构。逻辑形状决定多维坐标语义，步长（Stride）把逻辑坐标映射到一维线性地址，数据类型（dtype）规定每个元素的比特编码，设备（device）界定缓冲区所在的物理内存空间。一个转置操作可以零拷贝修改元数据，但下游算子若要求内存连续，依然会触发隐式搬运。

---

## 逻辑视图与物理存储

无论逻辑上是二维矩阵还是四维注意力张量，底层存储（Storage）始终是一段连续的一维字节数组 [1][2]。一个张量由四个基本元数据共同定义：

| 属性 | 决定的运行时语义 | 常见工程误判 |
| --- | --- | --- |
| shape | 每一逻辑维度的元素个数 $[s_0, s_1, \ldots, s_{k-1}]$ | 把逻辑维度顺序直接等同于物理存放顺序 |
| stride | 沿各维度前进 $1$ 步需跨越的底层元素数 | 转置后未核查步长，误以为底层仍连续 |
| dtype | 每个标量的编码格式与字节宽度 $b$ | 仅按权重名称估算显存，忽略中间累加精度 |
| device | 缓冲区位于主机内存（CPU）还是显存（GPU） | 忽略跨设备拷贝与隐式主机同步停顿 |

对于 $k$ 维张量，逻辑索引 $(i_0, i_1, \ldots, i_{k-1})$ 对应的物理元素偏移由线性寻址公式唯一确定 [2]：

$$
\text{offset}(i_0, \ldots, i_{k-1}) = \text{base} + \sum_{r=0}^{k-1} i_r \cdot \text{stride}_r
$$

在 C 风格行主序（Row-Major）连续布局下，最末维相邻元素在内存中紧挨着存放，各维步长等于右侧所有维度大小的乘积：

$$
\text{stride}_r = \prod_{m=r+1}^{k-1} s_m \qquad (\text{stride}_{k-1} = 1)
$$

以形状 $[2, 3]$ 的连续矩阵为例，其一维物理存储依次为 `[0, 1, 2, 3, 4, 5]`，步长为 `[3, 1]`，逻辑元素 $(1, 2)$ 的偏移为 $1 \times 3 + 2 \times 1 = 5$。若对该矩阵执行转置，框架无需搬动任何字节，只需把元数据改为 `shape=[3, 2]`、`stride=[1, 3]`：此时访问逻辑元素 $(2, 1)$ 算出的偏移为 $2 \times 1 + 1 \times 3 = 5$，仍然指向同一块物理槽位。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 326" role="img" aria-labelledby="tm-t-stride tm-d-stride">
			<title id="tm-t-stride">同一段一维物理内存上的连续视图、转置视图与零步长广播视图</title>
			<desc id="tm-d-stride">底部为一段包含 6 个连续槽位 [0..5] 的一维物理缓冲区；上方并列展示三种共享同一缓冲区的逻辑视图：左侧原始 [2,3] 矩阵按 stride=(3,1) 顺序映射相邻槽位；中间转置 [3,2] 视图仅将元数据改为 stride=(1,3) 实现零拷贝，按行读取时在底层物理地址上跨步跳跃（0、3、1、4、2、5）；右侧 [3,2] 广播视图把列步长设为 0，使同一行左右两列均指向同一物理槽位而不额外分配内存。</desc>
			<defs>
				<marker id="tm-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah-ex" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="tm-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<text class="t-kicker t-ctx" x="28" y="28">VIEW A · 原始连续视图</text>
			<text class="t-kicker t-exec" x="328" y="28">VIEW B · 转置视图（非连续）</text>
			<text class="t-kicker t-model" x="636" y="28">VIEW C · 广播视图（零步长）</text>
			<path class="ln-ctx" d="M126 172 C126 204 200 204 200 232" marker-end="url(#tm-ah-ctx)"/>
			<path class="ln-ctx" d="M186 172 C186 204 360 204 360 232" marker-end="url(#tm-ah-ctx)"/>
			<path class="ln-exec" d="M416 172 C416 204 290 204 290 232" marker-end="url(#tm-ah-ex)"/>
			<path class="ln-exec" d="M476 172 C476 204 490 204 490 232" marker-end="url(#tm-ah-ex)"/>
			<path class="ln-model" d="M724 172 C724 208 584 208 584 232" marker-end="url(#tm-ah-mod)"/>
			<path class="ln-model dash" d="M784 172 C784 214 600 214 600 232" marker-end="url(#tm-ah-mod)"/>
			<rect class="r-ctx" x="28" y="44" width="236" height="128" rx="8"/>
			<text class="t-xs t-mono t-ctx t-sb" x="146" y="66" text-anchor="middle">shape=[2,3]  stride=[3,1]</text>
			<rect class="tok-hi" x="64" y="80" width="48" height="32" rx="4"/><text class="t-xs t-mono t-ink" x="88" y="100" text-anchor="middle">a₀ (0)</text>
			<rect class="tok-hi" x="122" y="80" width="48" height="32" rx="4"/><text class="t-xs t-mono t-ink" x="146" y="100" text-anchor="middle">a₁ (1)</text>
			<rect class="tok-hi" x="180" y="80" width="48" height="32" rx="4"/><text class="t-xs t-mono t-ink" x="204" y="100" text-anchor="middle">a₂ (2)</text>
			<rect class="tok-hi" x="64" y="118" width="48" height="32" rx="4"/><text class="t-xs t-mono t-ink" x="88" y="138" text-anchor="middle">a₃ (3)</text>
			<rect class="tok-hi" x="122" y="118" width="48" height="32" rx="4"/><text class="t-xs t-mono t-ink" x="146" y="138" text-anchor="middle">a₄ (4)</text>
			<rect class="tok-hi" x="180" y="118" width="48" height="32" rx="4"/><text class="t-xs t-mono t-ink" x="204" y="138" text-anchor="middle">a₅ (5)</text>
			<rect class="r-exec" x="328" y="44" width="236" height="128" rx="8"/>
			<text class="t-xs t-mono t-exec t-sb" x="446" y="66" text-anchor="middle">shape=[3,2]  stride=[1,3]</text>
			<rect class="tok-exec" x="384" y="76" width="52" height="26" rx="4"/><text class="t-xs t-mono t-ink" x="410" y="93" text-anchor="middle">a₀ (0)</text>
			<rect class="tok-exec" x="444" y="76" width="52" height="26" rx="4"/><text class="t-xs t-mono t-ink" x="470" y="93" text-anchor="middle">a₃ (3)</text>
			<rect class="tok-exec" x="384" y="106" width="52" height="26" rx="4"/><text class="t-xs t-mono t-ink" x="410" y="123" text-anchor="middle">a₁ (1)</text>
			<rect class="tok-exec" x="444" y="106" width="52" height="26" rx="4"/><text class="t-xs t-mono t-ink" x="470" y="123" text-anchor="middle">a₄ (4)</text>
			<rect class="tok-exec" x="384" y="136" width="52" height="26" rx="4"/><text class="t-xs t-mono t-ink" x="410" y="153" text-anchor="middle">a₂ (2)</text>
			<rect class="tok-exec" x="444" y="136" width="52" height="26" rx="4"/><text class="t-xs t-mono t-ink" x="470" y="153" text-anchor="middle">a₅ (5)</text>
			<rect class="r-model" x="636" y="44" width="236" height="128" rx="8"/>
			<text class="t-xs t-mono t-model t-sb" x="754" y="66" text-anchor="middle">shape=[3,2]  stride=[1,0]</text>
			<rect class="tok-model" x="692" y="76" width="52" height="26" rx="4"/><text class="t-xs t-mono t-ink" x="718" y="93" text-anchor="middle">a₀ (0)</text>
			<rect class="tok-model dash" x="752" y="76" width="52" height="26" rx="4"/><text class="t-xs t-mono t-model" x="778" y="93" text-anchor="middle">a₀ (0)</text>
			<rect class="tok-model" x="692" y="106" width="52" height="26" rx="4"/><text class="t-xs t-mono t-ink" x="718" y="123" text-anchor="middle">a₁ (1)</text>
			<rect class="tok-model dash" x="752" y="106" width="52" height="26" rx="4"/><text class="t-xs t-mono t-model" x="778" y="123" text-anchor="middle">a₁ (1)</text>
			<rect class="tok-model" x="692" y="136" width="52" height="26" rx="4"/><text class="t-xs t-mono t-ink" x="718" y="153" text-anchor="middle">a₂ (2)</text>
			<rect class="tok-model dash" x="752" y="136" width="52" height="26" rx="4"/><text class="t-xs t-mono t-model" x="778" y="153" text-anchor="middle">a₂ (2)</text>
			<rect class="zone" x="128" y="236" width="644" height="72" rx="10"/>
			<text class="t-kicker" x="148" y="256">PHYSICAL 1D STORAGE · 单份连续物理内存（零拷贝共享，仅偏移计算不同）</text>
			<rect class="tok" x="148" y="266" width="84" height="30" rx="4"/><text class="t-xs t-mono t-b t-ink" x="190" y="285" text-anchor="middle">[0] a₀</text>
			<rect class="tok" x="238" y="266" width="84" height="30" rx="4"/><text class="t-xs t-mono t-b t-ink" x="280" y="285" text-anchor="middle">[1] a₁</text>
			<rect class="tok" x="328" y="266" width="84" height="30" rx="4"/><text class="t-xs t-mono t-b t-ink" x="370" y="285" text-anchor="middle">[2] a₂</text>
			<rect class="tok" x="418" y="266" width="84" height="30" rx="4"/><text class="t-xs t-mono t-b t-ink" x="460" y="285" text-anchor="middle">[3] a₃</text>
			<rect class="tok" x="508" y="266" width="84" height="30" rx="4"/><text class="t-xs t-mono t-b t-ink" x="550" y="285" text-anchor="middle">[4] a₄</text>
			<rect class="tok" x="598" y="266" width="84" height="30" rx="4"/><text class="t-xs t-mono t-b t-ink" x="640" y="285" text-anchor="middle">[5] a₅</text>
			<text class="t-xs t-m" x="700" y="285">6 × b 字节</text>
		</svg>
	</div>
	<figcaption>示意：原始视图、转置视图与零步长广播视图均可共享同一段底层物理内存；差异只体现在步长元数据以及按逻辑行遍历时的地址跳跃方式。</figcaption>
</figure>

---

## 视图、连续与广播

### 视图别名与复制

对上述转置后的 `[3, 2]` 视图按新的逻辑行序展开，期望顺序为 `[0, 3, 1, 4, 2, 5]`，与底层 `[0, 1, 2, 3, 4, 5]` 不一致，因此它处于**非连续**状态 [1]。若此时直接调用 `view(-1)`，框架会立即报错；调用 `reshape(-1)` 或显式 `contiguous()` 时，框架不得不新申请一段连续缓冲区并按新顺序逐元素搬运。

多头注意力中的维度重排是典型例子：线性投影输出 `[B, T, d_model]` 经 `view(B, T, n_head, d_head)` 与 `transpose(1, 2)` 变为 `[B, n_head, T, d_head]`，前两步均不拷贝数据；但在注意力输出合并多头时，反向执行 `transpose(1, 2)` 后必须调用 `contiguous()` 重排内存，才能安全 `view(B, T, d_model)`。

共享底层存储同时带来**内存别名**（Aliasing）风险：原地修改一个切片或转置视图，会同步改写共享同一存储的原张量。在自动微分图中，原地覆写反向传播仍需读取的前向激活会直接触发版本校验报错。

### 广播机制与零步长

不同形状的张量做逐元素运算时，框架按**右对齐广播规则**自动匹配维度 [3]：从最末维向左逐维比对，两个张量在每一维必须满足「长度相等」或「其中一方长度为 $1$」；缺失的高维自动在左侧补 $1$。

以偏置加法为例：设激活张量 $A$ 形状为 $[2, 3, 4]$，通道偏置 $b$ 形状为 $[4]$（右对齐补齐为 $[1, 1, 4]$），输出形状为 $[2, 3, 4]$；若张量形状为 $[2, 1, 4]$ 与 $[3, 4]$ 相加，右对齐补齐后分别沿第 $1$ 维与第 $0$ 维扩展，结果为 $[2, 3, 4]$。反之，$[2, 3, 4]$ 与 $[2, 3]$ 在最末维 $4 \ne 3$ 且均不为 $1$，直接报错。

广播之所以高效，是因为它同样不复制数据，而是将扩展维度的步长设为 $0$：无论沿该维索引前进多少步，$i_r \cdot 0 = 0$ 恒指同一物理元素。也正因为多个逻辑坐标映射到同一地址，对广播后的零步长视图执行原地写入会产生未定义覆盖行为，框架通常会禁止此类原地操作。

---

## 常见模型张量形状

设批大小为 $B$、序列长度为 $T$、模型隐藏宽度为 $d_{\text{model}}$、Query 头数为 $n_{\text{head}}$、KV 头数为 $n_{\text{kv}}$、单头维度 $d_{\text{head}} = d_{\text{model}} / n_{\text{head}}$、前馈中间宽度为 $d_{\text{ff}}$、词表规模为 $|\mathcal{V}|$，语言模型主干中的核心张量形状如下：

| 张量对象 | 典型形状 | 语义角色 |
| --- | --- | --- |
| 词元编号 | $[B, T]$ | 离散整型索引，用于查嵌入表 |
| 隐藏状态 | $[B, T, d_{\text{model}}]$ | 各解码器层之间的标准流转接口 |
| 注意力 Query | $[B, n_{\text{head}}, T, d_{\text{head}}]$ | 发起跨位置相似度查询 |
| 注意力 Key / Value | $[B, n_{\text{kv}}, T, d_{\text{head}}]$ | 提供被检索键与聚合内容；GQA 下 $n_{\text{kv}} < n_{\text{head}}$ [4] |
| 前馈中间激活 | $[B, T, d_{\text{ff}}]$ | 逐位置升维非线性变换 |
| 词表 Logits | $[B, T, |\mathcal{V}|]$ | 每个位置对全部候选词元的未归一化分数 |

分组查询注意力（GQA，Grouped-Query Attention）[4] 将多个 Query 头共享同一组 Key 和 Value 头，投影输出形状由 $n_{\text{head}}$ 缩减至 $n_{\text{kv}}$，直接按 $n_{\text{head}} / n_{\text{kv}}$ 比例削减解码阶段的缓存占用。推导复杂算子时，始终先绑定语义轴名称，再写重排与切分代码，能大幅降低多头并行或张量并行中的维度错位。

---

## 显存占用核算

单张量的逻辑字节数等于元素总数乘以单元素字节数 $b$：

$$
M_{\text{tensor}} = \left(\prod_{r=0}^{k-1} s_r\right) \cdot b
$$

但真实进程的显存远不止权重本身。推理阶段与训练阶段的显存结构存在数量级差异：

**推理期显存**由静态权重、动态增长的键值缓存（KV Cache）、单层临时激活以及内存分配器保留块组成。对于 $L$ 层 Transformer，单元素占 $b$ 字节（BF16 / FP16 下 $b = 2$），批大小 $B$、总序列长度 $S$ 的 KV 缓存总字节数为：

$$
M_{\text{KV}} = 2 \cdot L \cdot B \cdot S \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot b
$$

其中系数 $2$ 对应 Key 与 Value 两份缓存。代入典型 7B 参数量级 GQA 模型估算（$L = 32$、$n_{\text{kv}} = 8$、$d_{\text{head}} = 128$、BF16 $b = 2$）：BF16 静态权重约占 $7 \times 10^9 \times 2 \approx 14\text{ GB}$；单条长度 $S = 8192$ 序列的 KV 缓存约为 $2 \times 32 \times 1 \times 8192 \times 8 \times 128 \times 2 \approx 1.07\text{ GB}$；当并发批大小升至 $B = 32$ 时，仅 KV 缓存便突破 $34\text{ GB}$，超过模型权重本身。

**混合精度训练期显存**（以标准 AdamW 配合 FP32 主权重为例 [5]）为每个参数 $\Psi$ 同时维护五份静态状态：低精度前向权重（$2\Psi$ 字节）、低精度梯度（$2\Psi$ 字节）、FP32 主权重副本（$4\Psi$ 字节）、FP32 一阶动量 $m$（$4\Psi$ 字节）与 FP32 二阶矩 $v$（$4\Psi$ 字节）：

$$
M_{\text{static, train}} = (2 + 2 + 4 + 4 + 4)\Psi = 16\Psi\text{ bytes}
$$

同样是 7B 模型，仅静态训练状态就需要 $7 \times 10^9 \times 16 \approx 112\text{ GB}$，达到纯推理权重的 $8$ 倍，且尚未计入随批大小 $B$、序列长度 $T$ 与层数 $L$ 线性膨胀的反向传播中间激活。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 900 264" role="img" aria-labelledby="tm-t-mem tm-d-mem">
			<title id="tm-t-mem">7B 模型在 BF16 推理与混合精度 AdamW 训练下的显存构成对比</title>
			<desc id="tm-d-mem">上下两条按同一字节比例尺左对齐的水平堆叠条对比 7B 模型的显存账本：上条 BF16 推理仅需 14 GB 静态权重，外加随并发和上下文长度线性扩展的 KV Cache；下条混合精度 AdamW 训练静态部分即达 112 GB（每参数 16 字节，含 14 GB BF16 权重、14 GB 梯度、28 GB FP32 主权重、28 GB 一阶矩与 28 GB 二阶矩），右侧还需额外预留前向激活与算子临时缓冲区。</desc>
			<text class="t-kicker t-ok" x="24" y="28">BF16 INFERENCE · 7B 模型推理显存（2 B / 参数 + 动态 KV Cache）</text>
			<rect class="r-ctx" x="24" y="42" width="84" height="44" rx="5"/>
			<text class="t-xs t-b t-ctx" x="66" y="61" text-anchor="middle">BF16 权重</text>
			<text class="t-xs t-mono t-m" x="66" y="77" text-anchor="middle">14 GB</text>
			<rect class="r-ok dash" x="114" y="42" width="180" height="44" rx="5"/>
			<text class="t-xs t-b t-ok" x="204" y="61" text-anchor="middle">动态 KV Cache（随 B × S 增长）</text>
			<text class="t-xs t-mono t-m" x="204" y="77" text-anchor="middle">GQA 8k 单条 ≈ 1.1 GB</text>
			<rect class="tok-muted" x="300" y="42" width="88" height="44" rx="5"/>
			<text class="t-xs t-m" x="344" y="68" text-anchor="middle">激活/缓冲</text>
			<line class="ln-soft dash" x1="24" y1="108" x2="876" y2="108"/>
			<text class="t-kicker t-exec" x="24" y="132">MIXED-PRECISION ADAMW TRAINING · 7B 模型训练显存（16 B / 参数静态状态 = 112 GB）</text>
			<rect class="r-ctx" x="24" y="146" width="84" height="48" rx="5"/>
			<text class="t-xs t-b t-ctx" x="66" y="166" text-anchor="middle">BF16 权重</text>
			<text class="t-xs t-mono t-m" x="66" y="183" text-anchor="middle">14 GB (2B)</text>
			<rect class="r-obs" x="112" y="146" width="84" height="48" rx="5"/>
			<text class="t-xs t-b t-obs" x="154" y="166" text-anchor="middle">梯度 g</text>
			<text class="t-xs t-mono t-m" x="154" y="183" text-anchor="middle">14 GB (2B)</text>
			<rect class="r-user" x="200" y="146" width="168" height="48" rx="5"/>
			<text class="t-xs t-b t-user" x="284" y="166" text-anchor="middle">FP32 主权重副本</text>
			<text class="t-xs t-mono t-m" x="284" y="183" text-anchor="middle">28 GB (4B)</text>
			<rect class="r-model" x="372" y="146" width="168" height="48" rx="5"/>
			<text class="t-xs t-b t-model" x="456" y="166" text-anchor="middle">AdamW 一阶矩 m</text>
			<text class="t-xs t-mono t-m" x="456" y="183" text-anchor="middle">28 GB (4B)</text>
			<rect class="r-exec" x="544" y="146" width="168" height="48" rx="5"/>
			<text class="t-xs t-b t-exec" x="628" y="166" text-anchor="middle">AdamW 二阶矩 v</text>
			<text class="t-xs t-mono t-m" x="628" y="183" text-anchor="middle">28 GB (4B)</text>
			<rect class="r-bd-soft dash" x="718" y="146" width="158" height="48" rx="5"/>
			<text class="t-xs t-b t-bd" x="797" y="166" text-anchor="middle">前向激活 + 碎片</text>
			<text class="t-xs t-m" x="797" y="183" text-anchor="middle">随 B · T · L 激增</text>
			<path class="ln-exec" d="M24 206 V214 H712 V206"/>
			<text class="t-xs t-b t-exec" x="368" y="234" text-anchor="middle">静态训练状态合计 112 GB（推理纯权重的 8 倍），未计入反向传播缓存激活与通信缓冲</text>
		</svg>
	</div>
	<figcaption>示意：按 7B 模型同比例对比可见，训练期显存大头位于 FP32 主权重与优化器一阶/二阶矩；推理期随序列拉长，动态 KV Cache 会反超权重成为主导。</figcaption>
</figure>

此外，实际进程峰值显存还会包含内存对齐填充、算子临时工作区（Workspace）、分布式通信缓冲区、CUDA 上下文以及缓存分配器（Caching Allocator）保留的空闲块，因此逻辑公式值只能作为显存下界，不能直接等同于硬件 OOM 临界值。

---

## 设备差异与诊断

CPU 与 GPU 在张量布局上的底层共性极强：两者同样受缓存行局部性、向量化对齐、访存带宽与非连续跨步读取惩罚影响，因此 `shape`、`stride` 与分块（Blocking）在主机端同样重要。两者的工程差异在于 GPU 拥有数千级并行线程、可编程片上共享内存（Shared Memory）、独立高带宽显存（HBM）以及不可忽视的核函数启动延迟。

在 CPU 上可以低成本验证张量语义、步长计算、广播行为、量化编码与分片逻辑，但不能把 CPU 的执行耗时直接外推到 GPU 的 Tensor Core 吞吐、Warp 分歧或 HBM 带宽表现。

排查张量相关的性能回退或显存尖峰时，重点检查五类常见问题：

- **隐式拷贝**：转置或切片后反复触发 `contiguous()` 或 `clone()` 造成多余显存读写；
- **主机—设备隐式同步**：在训练热循环中频繁调用 `.item()` 或 `.cpu()`，迫使 GPU 流水线停等；
- **碎片化分配**：短生命周期小张量频繁申请与释放，拉高缓存分配器的保留水位；
- **引用滞留**：把带计算图引用的损失张量直接存进日志列表，导致整张前向激活图长期无法回收；
- **通信前后重排**：分布式归约前将分散梯度打平打包（Pack）产生双倍瞬时峰值。

面对任意关键张量，能随口答出其逻辑轴语义、是否内存连续、读写字节数、是否触发新分配、驻留设备以及释放时机，就基本掌握了从数学公式落到硬件执行的桥梁。

---

## 参考文献

- [1] [PyTorch Documentation: Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html)：列出零拷贝视图操作清单、共享存储语义以及非连续视图的 `contiguous` 行为。
- [2] [NumPy Documentation: Internal organization of NumPy arrays](https://numpy.org/doc/stable/dev/internals.html)：阐述多维数组的连续物理缓冲区与步长线性寻址模型。
- [3] [PyTorch Documentation: Broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html)：定义多维张量右对齐维度匹配与广播扩展规则。
- [4] [Ainslie et al. (2023) GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)：说明 KV 头数压缩对注意力投影形状与推理缓存显存的影响。
- [5] [Rajbhandari et al. (2020) ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)：拆解混合精度 Adam 训练中权重、梯度、FP32 主副本与优化器状态的每参数 16 字节静态显存账本。
