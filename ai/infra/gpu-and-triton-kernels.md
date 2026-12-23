---
pageClass: cs-article
---

# GPU 执行模型与 Triton 自定义算子

在大语言模型（LLM，Large Language Model）的训练与推理链路中，除大批量矩阵乘法由底层高度优化的数学库承接外，大量归一化、位置编码、激活函数、Softmax 与定制注意力长期落在显存带宽受限区。对于这类带宽受限算子，端到端执行时间的下界近似由片外高带宽显存（HBM，High Bandwidth Memory）的总读写字节数决定：

$$
t_{\text{mem-bound}} \approx \frac{\text{Bytes}_{\text{HBM read}} + \text{Bytes}_{\text{HBM write}}}{\beta_{\text{HBM}}}
$$

因此，编写高性能自定义算子的第一性原则并非晦涩的汇编指令排布，而是一条朴素的访存最小化目标：**尽可能把中间计算留在紧贴计算核心的片上高速存储里一次算完，削减对慢速 HBM 的往返趟数**。围绕这一原则，底层算子工程可拆解为四个正交维度：**GPU 存储金字塔与线程执行层级**、**编译与手写工具选型阶梯**、**Triton 块级融合范式**，以及**分块在线 Softmax（Online Softmax）与 IO 感知注意力核心算法**。

---

## GPU 存储层级与 SIMT 执行模型

现代 NVIDIA GPU 由数十至上百个**流多处理器**（SM，Streaming Multiprocessor）构成[1]。决定性能的核心物理事实是：存储越靠近算术逻辑单元，容量越小，但带宽比全局显存高出整整一个数量级以上。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 248" role="img" aria-labelledby="gpu-t gpu-d">
			<title id="gpu-t">GPU 存储层级与算子融合减少 HBM 往返示意</title>
			<desc id="gpu-d">左侧展示 GPU 存储金字塔：顶层是每个 SM 内的寄存器与共享内存 SRAM（容量极小、带宽极高），中层是全芯片共享的 L2 缓存，底层是大容量但相对慢速的 HBM；右侧以 Softmax 为例对比未融合多趟 HBM 往返与融合算子单次读写的流量差异。</desc>
			<rect class="zone-subtle" x="16" y="16" width="356" height="216" rx="10"/>
			<text class="t-kicker t-ctx" x="32" y="38">GPU MEMORY HIERARCHY · 越往上越快越小</text>
			<rect class="r-ok" x="62" y="54" width="264" height="44" rx="6"/>
			<text class="t-xs t-b t-ok" x="194" y="73" text-anchor="middle">Registers + SRAM（Shared Memory）</text>
			<text class="t-xs t-ink" x="194" y="90" text-anchor="middle">单 SM 几十至数百 KB · 片上带宽 ~20+ TB/s 级</text>
			<rect class="r-obs" x="48" y="110" width="292" height="44" rx="6"/>
			<text class="t-xs t-b t-obs" x="194" y="129" text-anchor="middle">L2 Cache（全芯片共享）</text>
			<text class="t-xs t-ink" x="194" y="146" text-anchor="middle">数十 MB · 跨 SM 共享高速缓存</text>
			<rect class="r-bd-soft" x="32" y="166" width="324" height="48" rx="6"/>
			<text class="t-xs t-b t-bd" x="194" y="186" text-anchor="middle">HBM / Global Memory（全局显存）</text>
			<text class="t-xs t-ink" x="194" y="204" text-anchor="middle">24–80+ GB · 带宽 ~0.3–3.3 TB/s（主要瓶颈）</text>
			<rect class="zone" x="394" y="16" width="410" height="216" rx="10"/>
			<text class="t-kicker t-model" x="410" y="38">KERNEL FUSION · 以 Softmax 为例对比 HBM 往返</text>
			<rect class="r-bd-soft" x="410" y="54" width="378" height="70" rx="8"/>
			<text class="t-xs t-b t-bd" x="424" y="73">未融合（逐算子执行：max → sub → exp → sum → div）</text>
			<text class="t-xs t-ink" x="424" y="93">每步从 HBM 读整行再把中间结果写回 HBM，触发多趟全局访存</text>
			<text class="t-xs t-mono t-bd" x="424" y="113">总 HBM 流量：~4–5 倍完整张量读写</text>
			<rect class="r-ok" x="410" y="138" width="378" height="78" rx="8"/>
			<text class="t-xs t-b t-ok" x="424" y="158">融合算子（Fused Softmax · 一次载入片上算完）</text>
			<text class="t-xs t-ink" x="424" y="178">1 次从 HBM 载入整行至寄存器/SRAM → 片上完成全部归约与除</text>
			<text class="t-xs t-b t-ok" x="424" y="198">总 HBM 流量：仅 1 次读 + 1 次写（端到端提速常达 2–4×）</text>
		</svg>
	</div>
	<figcaption>示意：GPU 片上存储与 HBM 之间存在数量级带宽差。对带宽受限算子，算子融合将多趟 HBM 往返压缩为单次读写，是提速的直接来源。</figcaption>
</figure>

执行层面，GPU 采用**单指令多线程**（SIMT，Single Instruction, Multiple Threads）三级并行层次，且有四项硬件机制直接左右实测带宽与算力[1]：

- **Thread 与 Warp（线程束）**：硬件最小调度单位是 **Warp**（NVIDIA GPU 为 32 个线程锁步执行同一条指令）。同一 Warp 内若发生条件分支分叉（Warp Divergence），两条分支会被串行化执行。
- **合并访存（Memory Coalescing）**：同一 Warp 的 32 个线程若同时读取物理地址连续的一段显存，硬件将其合并为极少数完整缓存行事务；若按大步长跨步离散读取（例如未转置的列访问），大量读入字节被丢弃，有效带宽骤降。
- **Thread Block 与 Grid（线程块与网格）**：一个 Block 内的所有线程常驻同一个 SM，共享该 SM 的片上 **SRAM（Shared Memory）** 并可屏障同步；Grid 由成百上千个独立 Block 组成，硬件通过大量在途 Warp 零开销切换隐藏 HBM 高达数百周期的访问延迟（Occupancy / Latency Hiding）。
- **张量核心（Tensor Core）**：专精小块低精度矩阵乘加（如 BF16 / FP8 / INT8）的专用单元，吞吐远超通用标量单元，但要求矩阵维度与内存地址满足特定对齐步长。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 218" role="img" aria-labelledby="co-t co-d">
			<title id="co-t">GPU 线程层次映射与合并访存对比示意</title>
			<desc id="co-d">左侧展示 Grid 由多个 Thread Block 组成并派发至各 SM，每个 Block 内部按 32 线程构成 Warp 并共享片上 SRAM；右侧对比相邻线程读取连续地址实现合并访存与跨步离散读取导致带宽浪费。</desc>
			<rect class="zone" x="16" y="16" width="386" height="186" rx="10"/>
			<text class="t-kicker t-exec" x="32" y="38">SIMT HIERARCHY · 网格 → 线程块 → 线程束</text>
			<rect class="r-ctx" x="32" y="52" width="108" height="132" rx="8"/>
			<text class="t-xs t-b t-ink" x="86" y="72" text-anchor="middle">Grid</text>
			<rect class="tok" x="44" y="84" width="38" height="22" rx="3"/><text class="t-xs t-ink" x="63" y="99" text-anchor="middle">B0</text>
			<rect class="r-model" x="88" y="84" width="38" height="22" rx="3"/><text class="t-xs t-b t-model" x="107" y="99" text-anchor="middle">B1</text>
			<rect class="tok" x="44" y="112" width="38" height="22" rx="3"/><text class="t-xs t-ink" x="63" y="127" text-anchor="middle">B2</text>
			<rect class="tok" x="88" y="112" width="38" height="22" rx="3"/><text class="t-xs t-ink" x="107" y="127" text-anchor="middle">B3</text>
			<text class="t-xs t-m" x="86" y="164" text-anchor="middle">动态派发至空闲 SM</text>
			<rect class="r-model" x="156" y="52" width="230" height="132" rx="8"/>
			<text class="t-xs t-b t-model" x="172" y="74">单 SM 执行 Thread Block B1</text>
			<text class="t-xs t-ink" x="172" y="96">• 拆为若干 Warp（每组 32 线程锁步）</text>
			<text class="t-xs t-ink" x="172" y="116">• 块内共享片上 SRAM 与同步屏障</text>
			<text class="t-xs t-m" x="172" y="136">• 某 Warp 等 HBM 时瞬切另一 Warp</text>
			<text class="t-xs t-b t-model" x="172" y="162">→ 用并发占用率隐藏显存高延迟</text>
			<rect class="zone-subtle" x="420" y="16" width="384" height="186" rx="10"/>
			<text class="t-kicker t-obs" x="436" y="38">MEMORY COALESCING · 步长决定有效带宽</text>
			<rect class="r-ok" x="436" y="54" width="352" height="60" rx="6"/>
			<text class="t-xs t-b t-ok" x="450" y="74">连续合并访存（stride = 1）：T0→A[0], T1→A[1], T2→A[2]</text>
			<text class="t-xs t-ink" x="450" y="96">合并为单次 128B 缓存行事务，带宽利用率逼近 100%</text>
			<rect class="r-bd-soft" x="436" y="126" width="352" height="60" rx="6"/>
			<text class="t-xs t-b t-bd" x="450" y="146">跨步离散访存（stride = S）：T0→A[0], T1→A[S], T2→A[2S]</text>
			<text class="t-xs t-ink" x="450" y="168">触发多笔非满载事务，大量读入字节被丢弃，带宽断崖下跌</text>
		</svg>
	</div>
	<figcaption>示意：左侧为 GPU 三级并发调度如何通过 Warp 瞬切隐藏访存延迟；右侧对比相邻线程连续读取与跨步读取对 HBM 事务合并的决定性影响。</figcaption>
</figure>

---

## 为什么选择 Triton，而不是直接手写 CUDA？

面向大模型编写高性能算子，工程上存在从自动编译到底层手写的三层工具阶梯：

| 工具层次 | 编程抽象单位 | 适用场景 | 工程权衡 |
| --- | --- | --- | --- |
| **`torch.compile` + CUDA Graph**[4] | Python 计算图自动编译与计算图捕获 | 常规逐元素算子自动融合、消除小批 Decode 的 CPU 核函数发射开销 | **第一优先手段**，零手写成本；但对复杂自定义分块算法（如定制稀疏注意力）优化空间有限 |
| **Triton**[2] | **Block（张量分块）级编程** | Fused RMSNorm、Fused Softmax、RoPE、Cross-Entropy、简化 FlashAttention、融合反量化 | 以 Python 描述块级数据搬运与归约，编译器自动处理合并访存、Shared Memory 分配与 Warp 规约，以约 $1/5$ 代码量逼近手工 CUDA 性能 |
| **CUDA C++ / CUTLASS** | Thread / Warp 精细指令控制 | 极限压榨新一代硬件特性（如 Hopper TMA 异步拷贝、WGMMA 流水线、极致 GEMM） | 性能天花板最高，但研发、调试与跨代 GPU 架构维护成本陡增 |

对绝大多数大模型系统工程师而言，Triton 是性价比最高的底层切入点：它强制开发者以「一次把哪块数据从 HBM 搬进 SRAM、算完一次写回」的 IO 视角思考，同时屏蔽了最易出错的线程同步与共享内存 Bank 冲突细节。

### Kernel Launch 开销、CUDA Graph 与 `torch.compile` 边界

在小批量 Decode 场景下，瓶颈经常不在单个核函数算得慢，而在于 **CPU 核函数发射开销（Kernel Launch Overhead）**。一次标准 Transformer 单步 Decode 若未经融合与图捕获，每层可能拆散为十余次细碎算子调用（RMSNorm、QKV 投影、RoPE、KV 写入、注意力、残差相加、SwiGLU 门控），32 层合计发射超过 400 次核函数；当单次 Python 调度加 CUDA API 发射耗时约 $5 \sim 15\,\mu\text{s}$、而小矩阵 GPU 实际算力耗时不足 $5\,\mu\text{s}$ 时，GPU 执行队列会出现大量空洞（Bubble）。

工程上按投入产出比逐级化解：

- **`torch.compile`（TorchInductor）**[4]：自动将相邻的逐元素算子与归约算子融合为单一 Triton 核函数，减少片外显存读写趟数与核函数数量，适合绝大多数常规网络结构。
- **CUDA Graph**：在预热期把整段 Decode 前向的全部核函数序列录制为一张静态图，推理期 CPU 仅需**一次图重放（Graph Replay）**即可发射数百个算子，彻底消灭逐层发射空洞。其硬约束是**录制期间张量形状与内存地址必须静态固定**，因此生产推理引擎通常预先为若干离散批大小档位（如 $B \in \{1, 2, 4, 8, 16, 32, 64\}$）录制多张图，运行时向上取整补齐，且任何依赖张量数值的 Python 动态分支或 CPU-GPU 同步（如 `.item()`）都会中断图捕获。
- **手写 Triton 核的介入边界**：只有当编译器无法自动推导出算法级分块重排（如 Online Softmax / FlashAttention、PagedAttention 间接页表寻址、W4A16 融合反量化），或 Profiler 已证实目标热点占端到端耗时核心比例时，才值得投入手写自定义核函数。

---

## 用 Triton 写 Fused Softmax 的四步核心范式

几乎所有带宽受限的 Triton 算子都遵循同一套四步骨架：**按 `program_id` 定位数据块 → 生成偏移与越界掩码 → 从 HBM 一次加载至片上 → 片上算完一次写回**[3]。以逐行数值安全 Softmax 为例：

```python
import triton
import triton.language as tl

@triton.jit
def fused_softmax_kernel(
    out_ptr, in_ptr,
    input_row_stride, output_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,           # 编译期常量，取 >= n_cols 的最小 2 的幂
):
    row_idx = tl.program_id(0)          # 每个 Program 处理一整行
    row_start = in_ptr + row_idx * input_row_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols         # 尾部越界保护，兼容非 2 的幂列宽

    # 1. 仅从 HBM 读一次整行（越界位填 -inf，确保不影响最大值且 exp(-inf) = 0）
    row = tl.load(row_start + col_offsets, mask=mask, other=-float("inf"))

    # 2. 全程在片上寄存器 / SRAM 完成安全 Softmax，零中间结果写回 HBM
    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_out = numerator / denominator

    # 3. 仅向 HBM 写回一次最终结果
    out_start = out_ptr + row_idx * output_row_stride
    tl.store(out_start + col_offsets, softmax_out, mask=mask)
```

这段 20 行代码直接暴露了两条极易踩坑的底层边界：

- **掩码填充值必须符合代数单位元**：`BLOCK_SIZE` 须为 2 的幂以配合高效并行归约；但真实列宽往往不是 2 的幂。若把越界位误填为 `0.0` 而非 `-inf`，一方面当整行全为负数时 `tl.max` 会被误拉高到 `0.0`，另一方面 $\exp(0) = 1$ 会把无效位置加进分母，彻底污染归一化概率。
- **超长行的寄存器溢出（Register Spilling）边界**：当列宽远超单 SM 寄存器与 SRAM 容量（如 $150\,000$ 维词表的输出层交叉熵或 $32\text{K}$ 长序列注意力）时，单次 `tl.load` 会迫使编译器把溢出变量回写至慢速本地显存导致性能暴跌，此时必须演进为**循环分块 + 在线 Softmax**。

---

## 分块在线 Softmax 与 FlashAttention 核心算法

标准安全 Softmax 需要先扫一遍整行求全局最大值 $m$，再扫一遍求指数和 $\ell$，最后再扫一遍归一化并乘以 $V$。当行宽过大无法一次装进 SRAM 时，直接把序列切成多个块分别算局部 Softmax 再拼接是错误的——因为不同分块的局部最大值与归一化分母各不相同。

**在线 Softmax（Online Softmax）**与 **FlashAttention**[5] 通过维护两个极小的行状态量——当前运行最大值 $m$ 与当前归一化分母 $\ell$——在**单次循环分块扫描**中完成与全局 Softmax 数学严格等价的精确累加。

设已处理完前若干块得到状态 $(m_{\text{old}}, \ell_{\text{old}}, O_{\text{old}})$；当新一块原始分数 $S_{\text{blk}} = Q_{\text{blk}} K_{\text{blk}}^\top / \sqrt{d_{\text{head}}}$ 载入 SRAM 时，记块内局部最大值为 $m_{\text{blk}} = \max(S_{\text{blk}})$、未归一化局部权重为 $\tilde{P}_{\text{blk}} = \exp(S_{\text{blk}} - m_{\text{blk}})$、局部指数和为 $\ell_{\text{blk}} = \sum \tilde{P}_{\text{blk}}$，则精确合并递推式仅为三行：

$$
\begin{aligned}
m_{\text{new}} &= \max(m_{\text{old}},\; m_{\text{blk}}) \\
\ell_{\text{new}} &= e^{m_{\text{old}} - m_{\text{new}}}\,\ell_{\text{old}} + e^{m_{\text{blk}} - m_{\text{new}}}\,\ell_{\text{blk}} \\
O_{\text{new}} &= \frac{e^{m_{\text{old}} - m_{\text{new}}}\,\ell_{\text{old}}\,O_{\text{old}} + e^{m_{\text{blk}} - m_{\text{new}}}\,\tilde{P}_{\text{blk}} V_{\text{blk}}}{\ell_{\text{new}}}
\end{aligned}
$$

每一轮扫描都只保留常数大小的 $(m, \ell, O)$ 在片上寄存器中，彻底消灭 $[T, T]$ 分数矩阵在 HBM 中的实体化落盘。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 236" role="img" aria-labelledby="on-t on-d">
			<title id="on-t">分块 Online Softmax / FlashAttention 片上滚动更新机制示意</title>
			<desc id="on-d">Query 块常驻片上 SRAM；外循环依次将 K、V 分块从 HBM 载入 SRAM 算出局部块分数、局部最大值与局部指数和，随后依据新旧最大值差值 e^(m_old - m_new) 对历史分母和输出累加器做重缩放修正并合并，全部块遍历完毕后仅将最终输出写回 HBM 一次。</desc>
			<defs>
				<marker id="on-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="on-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone-subtle" x="16" y="18" width="194" height="200" rx="10"/>
			<text class="t-kicker t-ctx" x="32" y="40">HBM · 分块流入</text>
			<rect class="r-ctx" x="32" y="56" width="162" height="32" rx="4"/><text class="t-xs t-ink" x="113" y="76" text-anchor="middle">K₁, V₁ 块（第 1 轮）</text>
			<rect class="r-ctx-hi" x="32" y="98" width="162" height="32" rx="4"/><text class="t-xs t-b t-ctx" x="113" y="118" text-anchor="middle">K₂, V₂ 块（当前轮）</text>
			<rect class="tok-muted" x="32" y="140" width="162" height="32" rx="4"/><text class="t-xs t-m" x="113" y="160" text-anchor="middle">K₃, V₃ 块（下一轮）</text>
			<text class="t-xs t-bd" x="113" y="198" text-anchor="middle">绝不把 [T, T] 写回 HBM</text>
			<path class="ln-ctx" d="M210 114L254 114" marker-end="url(#on-ah-ctx)"/>
			<rect class="zone" x="258" y="18" width="386" height="200" rx="10"/>
			<text class="t-kicker t-model" x="274" y="40">ON-CHIP SRAM / REGISTERS · 片上滚动重缩放</text>
			<rect class="r-model" x="274" y="56" width="354" height="44" rx="6"/>
			<text class="t-xs t-b t-model" x="288" y="75">1. 常驻 Q 块 × 当前 K 块 → 局部 S_blk、m_blk、l_blk</text>
			<text class="t-xs t-ink" x="288" y="92">块宽仅 B_r × B_c，完全装入单 SM 共享内存</text>
			<rect class="r-obs" x="274" y="112" width="354" height="90" rx="6"/>
			<text class="t-xs t-b t-obs" x="288" y="132">2. 动态校正历史状态（无须重扫旧块）</text>
			<text class="t-xs t-mono t-ink" x="288" y="154">m_new = max(m_old, m_blk)</text>
			<text class="t-xs t-mono t-ink" x="288" y="172">l_new = exp(m_old - m_new)·l_old + exp(m_blk - m_new)·l_blk</text>
			<text class="t-xs t-mono t-b t-obs" x="288" y="190">O_new = 重缩放合并旧累加器 O_old 与当前块 P̃_blk·V_blk</text>
			<path class="ln-ok" d="M644 114L678 114" marker-end="url(#on-ah-ok)"/>
			<rect class="r-ok" x="682" y="64" width="122" height="100" rx="8"/>
			<text class="t-kicker t-ok" x="743" y="88" text-anchor="middle">FINAL WRITE</text>
			<text class="t-xs t-b t-ink" x="743" y="112" text-anchor="middle">全部块扫完</text>
			<text class="t-xs t-b t-ok" x="743" y="132" text-anchor="middle">仅写回 1 次 O</text>
			<text class="t-xs t-mono t-ok" x="743" y="152" text-anchor="middle">显存 O(T)</text>
		</svg>
	</div>
	<figcaption>示意：Online Softmax 通过按新旧最大值差值实时重缩放历史分母与输出累加器，在仅占用 O(B_r · B_c) 片上内存的前提下给出与全量注意力的精确等价结果。</figcaption>
</figure>

<div class="cs-pair">
	<div class="is-bad">
		<span class="cs-pair__tag">反例：分块独立 Softmax 后直接拼接</span>
		<p>将长行切成左右两段，各自调用局部 <code>softmax</code> 后直接相加或拼接结果。</p>
		<p class="cs-pair__why">两段局部归一化分母完全独立，各自内部权重之和均为 1，合起来权重总和变成 2 且失去了跨块数值大小对比，输出彻底失真。</p>
	</div>
	<div class="is-good">
		<span class="cs-pair__tag">正解：运行最大值 + 分母重缩放（Online Softmax）</span>
		<p>每遇到更大值 $m_{\text{new}}$，用缩放系数 $\exp(m_{\text{old}} - m_{\text{new}})$ 统一修正此前所有累加权重与输出，使整行始终共享同一个全局归一化基准。</p>
		<p class="cs-pair__why">最终结果与整行一次算出的标准 Softmax 在浮点精度内严格等价，同时将 HBM 显存占用与往返趟数双双压低至线性量级。</p>
	</div>
</div>

---

## 工程边界与常见失效对照

编写自定义算子前须遵循 Amdahl 定律：先用 Profiler 证实目标算子占端到端耗时大头且有效带宽远低于硬件上限，再按「`torch.compile` / CUDA Graph → Triton → CUDA」顺序推进。检验任何 Triton 核函数都必须覆盖非 2 的幂边界尺寸（如 7、31、33、127、4097）、极端极大/极小幅值输入以及 FP32 参考基准误差核对。

| 常见现象 | 核心根因 | 排查与工程对策 |
| --- | --- | --- |
| 自定义算子在 1024 列宽正确，换 1000 或 127 列宽出现精度漂移或 `NaN` | `tl.load` 漏配 `mask` 越界读脏数据，或越界 `other` 误填 `0.0` 污染 Softmax 最大值与分母 | 所有非对齐维度强制加 `mask = offs < n_cols`，并按算子语义设置单位元（Softmax 填 `-inf`，求和填 `0.0`） |
| 融合算子在极长行宽（如 32K）下反而比 PyTorch 原生更慢 | `BLOCK_SIZE` 过大导致单 SM 寄存器耗尽，触发 Register Spilling 回落到本地显存 | 缩小单块宽度改用循环分块（Online Softmax / 规约循环），并用 Nsight Compute 核查 `spill_stores` |
| 算子理论算术强度达标，实测有效带宽却不到标称值 20% | 线程按列跨步读取导致非合并访存（Non-coalesced），或共享内存存在严重 Bank Conflict | 核对张量底层 `stride`，确保最内层 `tl.arange` 对应连续步长 1 维度 |
| 单算子微基准提速 3 倍，接入模型端到端几乎无变化 | 目标算子仅占端到端耗时极小比例，或火焰图瓶颈实际在 CPU 核函数发射空洞 | 先看端到端 Profiler 占比，发射开销主导时优先上 CUDA Graph 而非死磕单核 |
| Triton 算子首次调用耗时极长，误判为核函数性能差 | 首次触发即时编译（JIT）与 `autotune` 搜寻最优 `BLOCK_SIZE` / `num_warps` | 基准测试前强制执行预热（Warmup），正式计时使用 `triton.testing.do_bench` 并同步设备 |

---

## 参考文献

- [1] [NVIDIA：CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)：NVIDIA 官方对 SM、Warp、Shared Memory、内存合并访问与同步原语的权威规格说明。
- [2] [Tillet 等：Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations（MAPL 2019）](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf)：Triton 原始论文，阐述基于块级抽象自动管理 Shared Memory 与合并访存的编译思想。
- [3] [Triton 官方教程：Fused Softmax 与 Fused Attention](https://triton-lang.org/main/getting-started/tutorials/index.html)：Triton 官方维护的 Fused Softmax、矩阵乘法与 FlashAttention 教学源码。
- [4] [PyTorch 官方文档：torch.compile 与 TorchInductor](https://docs.pytorch.org/docs/stable/torch.compiler.html)：PyTorch 官方图编译、算子自动融合与 CUDA Graph 集成机制说明。
- [5] [Dao 等：FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness（NeurIPS 2022）](https://arxiv.org/abs/2205.14135)：提出结合片上分块与 Online Softmax 递推公式的 IO 感知精确注意力算法。
