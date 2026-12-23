---
pageClass: cs-article
---

# 推理瓶颈、量化与分页 KV Cache

大语言模型（LLM，Large Language Model）在线推理的系统复杂性，源于自回归生成把同一条请求劈成了硬件瓶颈截然相反的两个阶段。设模型总参数量为 $\Phi$、权重单元素字节数为 $b_{\text{w}}$、硬件峰值算力为 $\pi$、有效显存带宽为 $\beta$，则在并发批大小为 $B$、当前上下文长度为 $S$ 时，单步 Decode 的物理耗时下界同时受算力与显存搬运两道门限约束：

$$
t_{\text{decode}}(B, S) \ge \max\!\left(\frac{2\,\Phi\,B}{\pi},\;\; \frac{\Phi\,b_{\text{w}} + B \cdot M_{\text{KV}}(S)}{\beta}\right)
$$

围绕这条物理下界，推理优化的全部核心技术可以沿三个正交维度展开：**两阶段算术强度与临界批大小**、**用比特精度换显存带宽与容量的量化体系**，以及**像操作系统虚拟内存一样消除碎片的分页 KV Cache 与前缀共享**。

---

## Prefill 与 Decode 的物理分裂与临界批大小

一条含 $S_{\text{in}}$ 个输入词元的请求依次经历两段计算特征完全相反的流程：

- **Prefill（预填充，决定首字延迟 TTFT，Time to First Token）**：整段提示词以矩阵 $[B, S_{\text{in}}, d_{\text{model}}]$ 一次性并行前向投影，参与矩阵乘法的总词元数 $B \cdot S_{\text{in}}$ 足够大，算术强度远高于硬件拐点 $I_{\text{ridge}} = \pi / \beta$，属于典型的**算力受限**（Compute-bound）阶段。
- **Decode（自回归解码，决定每字间隔 TPOT，Time per Output Token）**：每步仅送入 $[B, 1, d_{\text{model}}]$，但每一层仍必须把整套模型权重 $\Phi b_{\text{w}}$ 与全部 $B$ 条请求的历史 KV Cache 从显存完整搬进计算单元读一遍。小批量时矩阵乘退化为矩阵-向量乘（GEMV），属于极端的**显存带宽受限**（Memory-bound）阶段。

在短上下文忽略 KV 搬运的近似下，令算力项与带宽项相等，即可推出 Decode 从带宽受限跨入算力受限所需的**临界批大小（Critical Batch Size）**：

$$
\frac{2\,\Phi\,B^*}{\pi} = \frac{\Phi\,b_{\text{w}}}{\beta} \quad\Longrightarrow\quad B^* = \frac{\pi}{\beta} \cdot \frac{b_{\text{w}}}{2} = I_{\text{ridge}} \cdot \frac{b_{\text{w}}}{2}
$$

对于 BF16 权重（$b_{\text{w}} = 2$），$B^*$ 在数值上直接等于硬件拐点算术强度 $I_{\text{ridge}}$——在现代数据中心 GPU 上通常高达 **$150 \sim 300$**。这意味着当并发批大小远小于 $B^*$ 时，增加并发几乎不拉长单步延迟（权重复用免费摊薄带宽），直到遇到两道天花板之一：要么 $B$ 触及 $B^*$ 转入算力受限，要么更早一步——$B \cdot M_{\text{KV}}(S)$ 先把显存容量撑爆。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 250" role="img" aria-labelledby="inf-t-split inf-d-split">
			<title id="inf-t-split">Decode 吞吐随批大小 B 爬坡与两道物理天花板示意</title>
			<desc id="inf-d-split">横轴为并发批大小 B，纵轴为总 Decode 吞吐（tokens/s）。低并发区吞吐随 B 近似线性爬升，因为读一次权重可同时服务 B 条请求；长上下文下往往尚未到达临界批大小 B* 就先撞上 KV Cache 显存容量墙，短上下文则最终到达算力受限平顶。</desc>
			<defs>
				<marker id="inf-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone-subtle" x="62" y="24" width="388" height="176" rx="0"/>
			<text class="t-kicker t-ctx" x="78" y="44">BANDWIDTH-BOUND · 读权重被 B 摊薄（吞吐线性爬坡）</text>
			<text class="t-kicker t-model" x="466" y="44">COMPUTE-BOUND · 触及算力顶棚</text>
			<line class="ln" x1="62" y1="200" x2="778" y2="200" marker-end="url(#inf-ah)"/>
			<line class="ln" x1="62" y1="200" x2="62" y2="20" marker-end="url(#inf-ah)"/>
			<line class="ln-soft dash" x1="450" y1="24" x2="450" y2="200"/>
			<line class="ln-bd dash" x1="330" y1="54" x2="330" y2="200"/>
			<path class="ln-model" d="M62 200 L450 64 L754 64"/>
			<circle class="f-model" cx="450" cy="64" r="4.5"/>
			<rect class="lbl-chip" x="382" y="76" width="136" height="22" rx="4"/>
			<text class="t-xs t-b t-model" x="450" y="91" text-anchor="middle">临界批 B* ≈ I_ridge·b/2</text>
			<rect class="r-bd-soft" x="218" y="142" width="224" height="24" rx="4"/>
			<text class="t-xs t-b t-bd" x="330" y="158" text-anchor="middle">长上下文常提前撞上 KV 显存容量墙</text>
			<circle class="hollow" cx="122" cy="178" r="4.5"/>
			<text class="t-xs t-ink" x="134" y="182">B=1 单请求：受限于 β / 权重体积</text>
			<text class="t-xs t-m" x="420" y="232" text-anchor="middle">并发批大小 B（定性示意）</text>
			<text class="t-xs t-m" x="24" y="112" text-anchor="middle" transform="rotate(-90 24 112)">系统总吞吐 (tokens/s)</text>
		</svg>
	</div>
	<figcaption>定性示意：Decode 阶段通过增大批大小 B 摊薄权重搬运开销，但长上下文高并发下往往未触及算力拐点 B* 便先受限于 KV Cache 显存容量墙。</figcaption>
</figure>

在单请求（$B = 1$）条件下，物理上界退化为一条极易手算的带宽定律：

$$
\text{单请求 Decode 速度上界 (tokens/s)} \approx \frac{\beta}{\Phi\,b_{\text{w}} + M_{\text{KV}}(S)}
$$

以 $7\text{B}$ 稠密模型、有效显存带宽 $200\text{ GB/s}$ 为例：FP16 权重约 $14\text{ GB}$，每吐 1 个词元至少搬运 $14\text{ GB}$，理论极限不会超过 $200 / 14 \approx 14.3\text{ tokens/s}$；若将权重压至 4-bit（约 $4\text{ GB}$），搬运量砍至原来的 $1/3.5$，速度上限随之一跃升至约 $50\text{ tokens/s}$。**在带宽受限区，权重压缩比例几乎直接等同于单路生成加速比。**

---

## 推理量化：用比特精度换带宽与容量

量化将高精度浮点张量映射为低位宽整数或低位浮点表示，同时从分子和分母两侧缓解推理瓶颈。以最常见的非对称仿射量化为例，张量元素 $x$ 经缩放因子（Scale）$s$ 与零点（Zero-point）$z$ 映射至 $b$ 位整数：

$$
q = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{x}{s}\right) + z,\; 0,\; 2^b - 1\right), \qquad \hat{x} = s \cdot (q - z)
$$

若整张大矩阵共用一组 $(s, z)$，单个极端大值会拉宽量化步长，导致其余绝大多数普通数值全部被抹平。工程上普遍采用**分组量化（Group-wise Quantization）**：每连续 $g$ 个权重元素（常见 $g = 128$）共享一个 FP16 缩放因子与可选零点，其有效平均位宽为：

$$
b_{\text{eff}} = b + \frac{b_{\text{meta}}}{g}
$$

当 $b = 4, g = 128$ 且元数据为 16-bit Scale 时，$b_{\text{eff}} \approx 4.125\text{ bit}$，仅多付 $3\%$ 存储即可大幅保住精度。按量化对象与硬件执行通路，主流路线分为三类：

| 量化路线 | 权重 / 激活位宽 | 核心收益与适用区间 | 代表算法与工程前提 |
| --- | --- | --- | --- |
| **权重量化（W4A16）** | 4-bit 权重 / 16-bit 激活 | 权重体积与单路 Decode 带宽砍至约 $1/4$；**低并发提速最显著** | **AWQ**[1]（按激活幅值识别并缩放保护关键通道）、**GPTQ**[2]（用近似 Hessian 逐层补偿误差）；反量化必须在寄存器内与矩阵乘融合 |
| **权重激活同量化（W8A8 / FP8）** | 8-bit / 8-bit | 体积减半的同时启用 INT8 / FP8 Tensor Core，**兼顾 Prefill 与大批量 Decode** | **SmoothQuant**[3]（数学等价缩放将激活离群值平滑迁移至权重）、Hopper/Ada 原生 FP8；强依赖硬件低比特指令支持 |
| **KV Cache 量化** | KV 压至 FP8 / INT8 | 长上下文高并发下直接将可用 KV 槽位翻倍，延后撞显存墙 | 须单独评测长文档检索（Needle-in-a-Haystack）与复杂推理精度损失，常按逐头或逐通道定标 |

激活量化比权重量化难得多，根因在于大模型隐藏激活中存在少量**持续集中在固定通道上的离群值（Activation Outliers）**——其幅值可比常规通道大出百倍。SmoothQuant[3] 利用恒等变换 $Y = (X \operatorname{diag}(s)^{-1}) \cdot (\operatorname{diag}(s) W)$，在不改变数学结果的前提下将激活的剧烈波动按通道平滑分摊给分布更规整的权重，使两边同时适合 8-bit 量化。

<div class="cs-pair">
	<div class="is-bad">
		<span class="cs-pair__tag">反模式：分步反量化</span>
		<p>将 4-bit 权重从 HBM 读出后，先调用独立核函数整体还原成 FP16 写回 HBM，再调用标准 FP16 GEMM 算子相乘。</p>
		<p class="cs-pair__why">额外增加一整轮 FP16 权重写回与重读，HBM 流量不降反升，峰值显存也退回 FP16 水平，量化加速彻底归零。</p>
	</div>
	<div class="is-good">
		<span class="cs-pair__tag">正确路径：片上融合反量化（Fused W4A16）</span>
		<p>核函数直接从 HBM 加载 4-bit 打包权重到寄存器，在片上就地解包乘以组缩放因子，立即送入乘加单元与激活相乘并累加输出。</p>
		<p class="cs-pair__why">HBM 侧始终只搬运 4-bit 字节流，零中间 FP16 权重落盘，真实兑现接近理论上限的带宽加速。</p>
	</div>
</div>

---

## PagedAttention：像操作系统页表一样管理 KV Cache

即便通过 GQA 与量化压低了单词元缓存体积，早期连续分配引擎依然会浪费超过一半的显存。原因在于生成长度在请求到达时未知，引擎被迫按 `max_seq_len` 为每条请求预先划出连续大块，导致三类浪费：

1. **预留浪费**：为可能永远不会生成的未来词元提前占位；
2. **内部碎片**：请求提前吐出 `<EOS>` 结束前，尾部剩余槽位无法借给其他并发请求；
3. **外部碎片与共享障碍**：物理连续区间交错释放留下大量无法拼合的空洞，且多条请求的相同系统提示词无法零拷贝共享。

vLLM 提出的 **PagedAttention**[4] 借鉴操作系统虚拟内存分页机制，将每条序列的逻辑 KV Cache 切分为固定容量 $B_s$（如每块 $16$ 个词元）的逻辑块，通过**块表**（Block Table）映射到显存池中任意离散的物理块（Physical Block）。对于逻辑位置 $p$，其物理槽位由下式唯一寻址：

$$
\text{physical\_block} = \text{block\_table}\!\left[\left\lfloor \frac{p}{B_s} \right\rfloor\right], \qquad \text{slot\_offset} = p \bmod B_s
$$

分页机制彻底消除了预留浪费与外部碎片，唯一残余的内部碎片仅发生在每条序列的最后一个未满块中，期望浪费仅为 $\frac{B_s - 1}{2}$ 个词元（当 $B_s = 16$ 且平均序列长 $512$ 时，碎片率低于 $1.5\%$）。PagedAttention 核函数在读取 $K, V$ 时直接按块表间接寻址，与连续存储注意力的数学结果严格等价。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 274" role="img" aria-labelledby="pg-t pg-d">
			<title id="pg-t">PagedAttention 的逻辑块表映射与前缀物理块共享</title>
			<desc id="pg-d">请求 A 与请求 B 共享相同系统提示词前缀，二者逻辑块 0 均通过各自块表指向物理块 2（引用计数 ref=2）；请求 A 的私有后缀指向物理块 5，请求 B 的私有后缀指向物理块 0，其余物理块保留在空闲链表中按需分配。</desc>
			<defs>
				<marker id="pg-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="pg-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="r-user" x="18" y="24" width="236" height="100" rx="8"/>
			<text class="t-kicker t-user" x="34" y="44">REQUEST A · 逻辑 KV 块</text>
			<rect class="r-ok" x="34" y="56" width="96" height="28" rx="4"/>
			<text class="t-xs t-b t-ok" x="82" y="74" text-anchor="middle">块 0 · 公共前缀</text>
			<rect class="r-ctx" x="138" y="56" width="100" height="28" rx="4"/>
			<text class="t-xs t-ink" x="188" y="74" text-anchor="middle">块 1 · A 私有</text>
			<text class="t-xs t-mono t-m" x="34" y="108">Block Table A: [2, 5]</text>
			<rect class="r-user" x="18" y="148" width="236" height="100" rx="8"/>
			<text class="t-kicker t-user" x="34" y="168">REQUEST B · 逻辑 KV 块</text>
			<rect class="r-ok" x="34" y="180" width="96" height="28" rx="4"/>
			<text class="t-xs t-b t-ok" x="82" y="198" text-anchor="middle">块 0 · 公共前缀</text>
			<rect class="r-ctx" x="138" y="180" width="100" height="28" rx="4"/>
			<text class="t-xs t-ink" x="188" y="198" text-anchor="middle">块 1 · B 私有</text>
			<text class="t-xs t-mono t-m" x="34" y="232">Block Table B: [2, 0]</text>
			<rect class="zone-subtle" x="454" y="18" width="348" height="238" rx="10"/>
			<text class="t-kicker t-ctx" x="472" y="40">GPU HBM · 物理 KV 块池（按需分配，无须连续）</text>
			<rect class="r-ctx" x="472" y="56" width="146" height="52" rx="6"/>
			<text class="t-xs t-b t-ink" x="486" y="76">物理块 0</text>
			<text class="t-xs t-mono t-ctx" x="486" y="96">ref=1 · B 私有</text>
			<rect class="card-soft" x="636" y="56" width="146" height="52" rx="6"/>
			<text class="t-xs t-m" x="650" y="76">物理块 1</text>
			<text class="t-xs t-mono t-m" x="650" y="96">ref=0 · Free List</text>
			<rect class="r-ok" x="472" y="122" width="146" height="54" rx="6"/>
			<text class="t-xs t-b t-ok" x="486" y="142">物理块 2（共享前缀）</text>
			<text class="t-xs t-mono t-ok" x="486" y="162">ref=2 · 只读 / COW</text>
			<rect class="card-soft" x="636" y="122" width="146" height="54" rx="6"/>
			<text class="t-xs t-m" x="650" y="142">物理块 3</text>
			<text class="t-xs t-mono t-m" x="650" y="162">ref=0 · Free List</text>
			<rect class="card-soft" x="472" y="190" width="146" height="50" rx="6"/>
			<text class="t-xs t-m" x="486" y="210">物理块 4</text>
			<text class="t-xs t-mono t-m" x="486" y="229">ref=0 · Free List</text>
			<rect class="r-ctx" x="636" y="190" width="146" height="50" rx="6"/>
			<text class="t-xs t-b t-ink" x="650" y="210">物理块 5</text>
			<text class="t-xs t-mono t-ctx" x="650" y="229">ref=1 · A 私有</text>
			<path class="ln-ok" d="M254 70C340 70 368 140 468 145" marker-end="url(#pg-ah-ok)"/>
			<path class="ln-ok" d="M254 194C340 194 368 158 468 154" marker-end="url(#pg-ah-ok)"/>
			<path class="ln" d="M254 102C374 102 380 214 632 215" marker-end="url(#pg-ah)"/>
			<path class="ln" d="M254 226C358 226 356 82 468 82" marker-end="url(#pg-ah)"/>
			<rect class="lbl-chip" x="288" y="138" width="128" height="24" rx="4"/>
			<text class="t-xs t-b t-ok" x="352" y="154" text-anchor="middle">零拷贝共享 (ref=2)</text>
		</svg>
	</div>
	<figcaption>示意：PagedAttention 通过逻辑块表解耦连续寻址与物理布局。仅尾块存在不足 B_s 的轻微内部碎片，且多条请求的相同前缀可直接共享同一物理块。</figcaption>
</figure>

### 分页分配器的四大核心不变量

将分页 KV 管理器视作轻量内存分配器，在任意并发准入、分叉采样（Beam Search / Parallel Sampling）、抢占与取消序列下，系统正确性由四条硬不变量守护：

- **块数守恒**：空闲链表块数与引用计数大于零的活跃块数之和恒等于物理总块数 $N_{\text{free}} + N_{\text{active}} = N_{\text{total}}$。
- **原子准入**：申请 $k$ 块而剩余不足时必须整笔拒绝，绝不留下部分已分配块泄漏。
- **写时复制（COW，Copy-on-Write）隔离**：两条序列通过 `fork` 共享末尾未满块（`refcount > 1`）时，任一序列追加新词元前必须分配新物理块拷贝旧内容并递减原块引用计数，避免互相覆盖历史 KV。
- **幂等释放与前缀复用**：序列结束释放时仅在 `refcount` 归零后才回收至空闲池（或转入可驱逐缓存池）；重复释放不得造成双重入队。

### 跨请求前缀缓存：块哈希与前缀树（RadixAttention）

在 PagedAttention 之上，现代引擎进一步在请求结束后保留已算好的前缀物理块，使后续共享相同系统提示词或多轮历史的请求直接跳过对应段的 Prefill 计算：

- **vLLM 自动前缀缓存（APC，Automatic Prefix Caching）**：对每个已填满的逻辑块，按「前驱块哈希 + 当前块词元序列」递归计算内容哈希并建立哈希表索引；只要前缀从第 0 个词元起逐块一致即可命中，空闲块不足时按最近最少使用（LRU，Least Recently Used）顺序驱逐无活跃引用的缓存块。
- **SGLang RadixAttention**[5]：将全部历史请求的前缀 KV 组织为一棵压缩基数树（Radix Tree），树边承载词元片段与物理块索引，叶子节点挂接 LRU 驱逐队列。相比固定块粒度的哈希匹配，前缀树在多轮 Agent 对话、少样本提示共享与树状分支推理下能自然匹配任意长度的最长公共前缀。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 228" role="img" aria-labelledby="rdx-t rdx-d">
			<title id="rdx-t">RadixAttention 前缀树共享与 LRU 驱逐示意</title>
			<desc id="rdx-d">根节点下挂载公共系统提示词节点，分支为多轮对话 A 与分支 B；同一物理 KV 前缀被多条路径零拷贝复用，只有引用计数归零的空闲叶节点进入 LRU 驱逐候选。</desc>
			<defs>
				<marker id="rdx-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="rdx-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="rdx-ah-mod" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="r-user" x="20" y="88" width="94" height="48" rx="8"/>
			<text class="t-xs t-b t-user" x="67" y="110" text-anchor="middle">ROOT</text>
			<text class="t-xs t-m" x="67" y="126" text-anchor="middle">空前缀</text>
			<path class="ln-ok" d="M114 112L170 112" marker-end="url(#rdx-ah-ok)"/>
			<rect class="r-ok" x="174" y="76" width="188" height="72" rx="8"/>
			<text class="t-kicker t-ok" x="190" y="96">SHARED PREFIX · 命中复用</text>
			<text class="t-xs t-b t-ink" x="190" y="116">System Prompt + Tools</text>
			<text class="t-xs t-mono t-ok" x="190" y="135">ref=2 · 跳过全部 Prefill</text>
			<path class="ln-ok" d="M362 96C404 96 404 54 446 54" marker-end="url(#rdx-ah-ok)"/>
			<path class="ln" d="M362 128C404 128 404 166 446 166" marker-end="url(#rdx-ah)"/>
			<rect class="r-ctx-hi" x="450" y="24" width="164" height="60" rx="8"/>
			<text class="t-xs t-b t-ink" x="464" y="46">会话 A · 第 1 轮历史</text>
			<text class="t-xs t-mono t-ctx" x="464" y="66">ref=1 · 正在追问</text>
			<path class="ln-model" d="M614 54L650 54" marker-end="url(#rdx-ah-mod)"/>
			<rect class="r-model" x="654" y="34" width="146" height="40" rx="6"/>
			<text class="t-xs t-b t-model" x="727" y="58" text-anchor="middle">新问题（仅算增量）</text>
			<rect class="card-soft" x="450" y="136" width="164" height="62" rx="8"/>
			<text class="t-xs t-m" x="464" y="158">历史会话 B（已结束）</text>
			<text class="t-xs t-mono t-m" x="464" y="178">ref=0 · 留驻缓存池</text>
			<path class="ln dash" d="M614 166L650 166" marker-end="url(#rdx-ah)"/>
			<rect class="r-wn" x="654" y="142" width="146" height="50" rx="6"/>
			<text class="t-xs t-ink" x="727" y="164" text-anchor="middle">显存紧张时优先</text>
			<text class="t-xs t-b t-wn" x="727" y="182" text-anchor="middle">按 LRU 驱逐叶节点</text>
		</svg>
	</div>
	<figcaption>示意：RadixAttention 用压缩前缀树管理跨请求 KV 缓存。新请求沿树匹配最长公共前缀，仅对未命中后缀执行增量 Prefill；已结束且引用归零的叶节点保留至显存吃紧时按 LRU 回收。</figcaption>
</figure>

---

## 工程边界与常见失效对照

验证带宽受限规律与分页管理器正确性时，可在单机上同时执行两类测试：一是固定 7B 稠密模型对比 FP16 与 4-bit 在单并发下的 Decode 吞吐，用 $\text{实测 tok/s} \times \text{权重字节数}$ 反推有效内存带宽并与硬件标称带宽核对；二是对分页分配器注入高强度随机操作流（准入、追加、分叉、取消、OOM），全程断言块数守恒、零双重回收与写时复制隔离。

| 常见现象 | 核心根因 | 排查与工程对策 |
| --- | --- | --- |
| 单请求吐字极慢，GPU 计算利用率长期低于 10% | 小批量 Decode 处于深度带宽受限区，每步搬运整套权重只吐 1 词元 | 核对带宽上界；启用融合 W4A16/FP8 量化，或通过提高并发批大小摊薄权重读取 |
| 并发略增即出现频繁排队或 KV 抢占 | 长上下文下 $B \cdot M_{\text{KV}}(S)$ 提前撞上显存容量墙 | 优先选用 GQA 模型；启用前缀缓存、调优块大小，或在精度达标前提下开启 FP8 KV 量化 |
| 4-bit 量化后吞吐反而没有提升 | 缺乏片上融合反量化核函数，或并发已超 $B^*$ 进入算力受限区 | 核查引擎实际调用的反量化 Kernel；高并发大批量场景优先评估 W8A8 / 原生 FP8 |
| 开启前缀缓存后长提示词 TTFT 依然未降 | 请求头部插入了动态时间戳、请求 ID 或变序工具列表，破坏严格前缀匹配 | 将不变的系统指令与工具声明置于最前，动态字段统一后置（静前动后） |
| 高并发分叉采样下出现随机乱码或断言崩溃 | 分页分配器漏做写时复制（COW），导致两条分支互相覆盖同一共享物理尾块 | 写入任何尾块前强制校验 `refcount == 1`，并用随机故障注入测试覆盖 COW 路径 |

---

## 参考文献

- [1] [Lin 等：AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration（MLSys 2024）](https://arxiv.org/abs/2306.00978)：提出基于激活幅值保护关键权重通道的 W4A16 量化方法。
- [2] [Frantar 等：GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers（ICLR 2023）](https://arxiv.org/abs/2210.17323)：提出利用近似二阶信息逐层误差补偿的大模型后训练量化算法。
- [3] [Xiao 等：SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models（ICML 2023）](https://arxiv.org/abs/2211.10438)：通过数学等价缩放将激活离群值平滑迁移至权重，实现高效的 W8A8 推理。
- [4] [Kwon 等：Efficient Memory Management for Large Language Model Serving with PagedAttention（SOSP 2023）](https://arxiv.org/abs/2309.06180)：vLLM 原始论文，系统提出分页 KV Cache、块表间接寻址与写时复制共享机制。
- [5] [Zheng 等：SGLang: Efficient Execution of Structured Language Model Programs（NeurIPS 2024）](https://arxiv.org/abs/2312.07104)：提出基于前缀树自动复用多轮与分支 KV Cache 的 RadixAttention 架构。
