---
aside: false
pageClass: cs-article
---

# GPU 执行模型与 Triton 自定义算子

理解 GPU 底层存储层级与线程组织方式，是看懂算子融合（Kernel Fusion）、CUDA Graph 以及手写高性能 Triton 算子的前提。对于大模型训推而言，绝大多数自定义算子追求的不是奇技淫巧的指令排布，而是一条朴素原则：**尽可能把中间结果留在极快的片上内存里算完，少跑几趟慢速全局显存（HBM）。**

---

## GPU 的存储层级与 SIMT 执行模型

现代 NVIDIA GPU 由数十至上百个 **流多处理器（Streaming Multiprocessor, SM）** 构成。从系统性能视角看，最关键的是**存储越靠近计算核心，容量越小但带宽高出几个数量级**：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 246" role="img" aria-labelledby="gpu-t gpu-d">
			<title id="gpu-t">GPU 存储层级与算子融合减少 HBM 往返示意</title>
			<desc id="gpu-d">左侧展示 GPU 存储金字塔：最顶层是每个 SM 内的寄存器与共享内存 SRAM（容量极小、带宽极高），中层是全局 L2 缓存，底层是大容量但相对慢速的 HBM；右侧对比未融合算子三次往返 HBM 与融合算子仅一次读写 HBM 的访存差异。</desc>
			<defs>
				<marker id="gpu-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="gpu-ah-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone-subtle" x="16" y="16" width="356" height="214" rx="10"/>
			<text class="t-kicker" x="32" y="38">GPU MEMORY HIERARCHY · 越往上越快越小</text>
			<rect class="card-accent" x="62" y="54" width="264" height="44" rx="6"/>
			<text class="t-xs t-b t-br" x="194" y="73" text-anchor="middle">Registers + SRAM（Shared Memory）</text>
			<text class="t-xs t-m" x="194" y="90" text-anchor="middle">单 SM 几十–几百 KB · 片上极速（~20+ TB/s 级）</text>
			<rect class="card" x="48" y="110" width="292" height="44" rx="6"/>
			<text class="t-xs t-b" x="194" y="129" text-anchor="middle">L2 Cache（全芯片共享）</text>
			<text class="t-xs t-m" x="194" y="146" text-anchor="middle">数十 MB · 跨 SM 共享高速缓存</text>
			<rect class="card-soft" x="32" y="166" width="324" height="48" rx="6"/>
			<text class="t-xs t-b" x="194" y="186" text-anchor="middle">HBM / Global Memory（全局显存）</text>
			<text class="t-xs t-m" x="194" y="204" text-anchor="middle">24–80+ GB · 带宽 ~0.3–3.3 TB/s（主要瓶颈）</text>
			<rect class="zone" x="394" y="16" width="410" height="214" rx="10"/>
			<text class="t-kicker t-br" x="410" y="38">KERNEL FUSION · 以 Softmax 为例对比 HBM 往返</text>
			<rect class="card" x="410" y="54" width="378" height="68" rx="8"/>
			<text class="t-xs t-b" x="424" y="73">未融合（PyTorch 逐算子执行：max → exp → sum → div）</text>
			<text class="t-xs t-m" x="424" y="93">每一步都从 HBM 读入整行、算完写回 HBM，触发多趟全局访存</text>
			<text class="t-xs t-mono t-m" x="424" y="111">HBM 读写次数：~4–5 次完整张量往返</text>
			<rect class="card-accent" x="410" y="136" width="378" height="78" rx="8"/>
			<text class="t-xs t-b t-br" x="424" y="156">融合算子（Fused Softmax · 一次读入 SRAM 算完）</text>
			<text class="t-xs t-m" x="424" y="176">1 次从 HBM 读入整行到寄存器/SRAM → 片上完成减最大、指数与归一</text>
			<text class="t-xs t-b t-br" x="424" y="196">HBM 读写次数：1 次读 + 1 次写（端到端提速常达 2–4×）</text>
		</svg>
	</div>
	<figcaption>示意：GPU 片上内存与全局显存之间存在数量级带宽差距。对带宽受限算子，算子融合把多次 HBM 往返合并为单次加载与写回，是提速的根本来源。</figcaption>
</figure>

执行层面，GPU 通过三级线程层次调度并行计算[1]：

- **Thread 与 Warp**：最小调度单位是 **Warp**（NVIDIA 硬件为 32 个线程锁步执行同一条指令，SIMT）。同一 Warp 内若出现条件分支分叉（Warp Divergence），两条路径将被串行执行；相邻线程访问连续显存地址可合并为单次内存事务（Coalesced Memory Access），跨步离散访问则会白白浪费带宽。
- **Thread Block（线程块）**：一组协作线程被分配到同一个 SM 上执行，共享该 SM 的片上 **SRAM（Shared Memory）** 并可通过屏障同步。
- **Grid（网格）**：由大量独立的 Block 组成，硬件调度器将它们动态派发到空闲 SM 上，并利用大量在途 Warp 快速切换来隐藏 HBM 的高访问延迟（Latency Hiding）。
- **Tensor Core**：专门针对小块低精度矩阵乘加（如 BF16 / FP8 / INT8）设计的专用硬件单元，算力远高于通用 CUDA Core，但要求矩阵维度满足特定对齐步长才能打满。

---

## 为什么选择 Triton，而不是直接手写 CUDA？

在面向大模型编写自定义算子时，工程上有三个逐级下探的工具层次：

| 工具层次 | 编程抽象单位 | 适用场景 | 工程权衡 |
| --- | --- | --- | --- |
| **`torch.compile` + CUDA Graph** | Python 计算图自动编译与图捕获 | 常规逐元素融合、消除 Python 发射开销（尤其是小批 Decode） | 零手写算子成本，应作为**第一优先手段**；对复杂分块算法（如自定义注意力）优化能力有限 |
| **Triton**[2] | **Block（张量分块）级编程** | Fused RMSNorm、Fused Softmax、RoPE、Cross-Entropy、简化 FlashAttention、量化反量化融合 | 用 Python 语法写分块逻辑，编译器自动处理合并访存、Shared Memory 分配与 Warp 内规约，以 1/5 代码量达到接近手工 CUDA 的性能 |
| **CUDA C++ / CUTLASS** | Thread / Warp 精细控制 | 极致压榨新架构硬件特性（如 Hopper TMA / WGMMA 异步流水线、极限 GEMM/FlashAttention-3） | 性能天花板最高，但研发与跨架构维护成本陡增 |

**对于绝大多数大模型训推工程师，Triton 是性价比最高的底层切入点**：它逼迫写作者以「一次把哪块数据从 HBM 搬进 SRAM、算完直接写回」的硬件心智思考，同时屏蔽了最容易出错的底层线程同步与 Bank Conflict 繁琐细节。

---

## 用 Triton 写一个 Fused Softmax 的核心范式

Triton 程序的核心思维只需抓住四步：**定位当前 Program 负责的数据块 → 生成偏移与越界掩码 → 从 HBM 一次加载到片上 → 在片上算完一次写回**。以逐行 Softmax 为例[3]：

```python
import triton
import triton.language as tl

@triton.jit
def fused_softmax_kernel(
    out_ptr, in_ptr,
    input_row_stride, output_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,           # 编译期常量，通常取 >= n_cols 的最小 2 的幂
):
    row_idx = tl.program_id(0)          # 每个 Program（类似一个 Thread Block）处理一整行
    row_start = in_ptr + row_idx * input_row_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols         # 尾部边界保护，防止越界读取

    # 1. 仅从 HBM 读取一次整行（越界位填 -inf 不影响最大值与指数和）
    row = tl.load(row_start + col_offsets, mask=mask, other=-float("inf"))

    # 2. 全程在片上寄存器 / SRAM 完成安全 Softmax，零 HBM 中间写回
    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_out = numerator / denominator

    # 3. 仅向 HBM 写回一次最终结果
    out_start = out_ptr + row_idx * output_row_stride
    tl.store(out_start + col_offsets, softmax_out, mask=mask)
```

从这 20 行代码里，可以清晰看到两个极易被忽略的底层边界：

- **`BLOCK_SIZE` 必须为 2 的幂并配齐 `mask`**：Triton 的并行规约（`tl.max`、`tl.sum`）在 2 的幂块宽上最高效；现实中的隐藏维或词表长度往往不是 2 的幂，漏掉 `mask` 或把无效位填 `0` 而非 `-inf` 会直接污染 Softmax 归一化结果。
- **行超长时的分块演进**：当列数 `n_cols` 远超单 SM 寄存器/SRAM 容量（如 15 万维词表的输出层 Cross-Entropy），单次 `tl.load` 会触发寄存器溢出（Register Spilling）回落到本地内存反而变慢，此时需要改用**循环分块 + Online Softmax** 分段处理——这正是 FlashAttention 与高效 Fused Cross-Entropy 的共同底座。

---

## 算子优化检查清单

在决定动手写自定义核函数之前，按以下顺序排除更廉价的瓶颈：

1. **先用 Profiler 确认它确实占大头**：遵循 Amdahl 定律，只优化端到端耗时占比高、且实测带宽利用率远低于硬件上限的算子。
2. **先试 `torch.compile` 与 CUDA Graph**：若火焰图里充斥大量细碎小 Kernel 且 GPU 间歇出现空洞，问题通常是 CPU 发射瓶颈（Launch Overhead），用 CUDA Graph 捕获往往立竿见影。
3. **带宽受限才做融合，算力受限调矩阵分块与精度**：逐元素与归约类算子（Norm、RoPE、Softmax、激活）靠 Triton 融合逼近 HBM 带宽极限；GEMM 类算子优先依赖 cuBLAS / CUTLASS 或切换 FP8/BF16 Tensor Core 路径。
4. **严格做多边界数值核验**：用非 2 的幂长度（如 7、31、33、127、4097）、全极大/极小值和 FP32 参考基线校验误差，绝不只测 `1024` 这种整齐维度。

---

## 可复现验证清单

检验自定义 Triton 算子必须同时覆盖数值边界正确性与硬件带宽利用率两项硬指标：

- **Fused Softmax 与 Fused RMSNorm 基准测试**：分别实现 Triton 融合版本，在多组非 2 的幂列宽（如 7、31、33、127、4097）与极端幅值输入上核对与 FP32 PyTorch 基线的最大绝对误差；再通过 `triton.testing.do_bench` 统计实测有效带宽（$\text{读写总字节} / \text{耗时}$）及占 GPU 标称 HBM 带宽的比例。
- **分块 Online Softmax 反例与修复**：实现简化版分块前向注意力时，先构造「直接拼接两个分块局部 Softmax 导致数值错误」的反例，再引入运行最大值与分母重缩放修正，验证与 PyTorch SDPA 输出的一致性以及长序列下显存峰值由 $O(S^2)$ 降至 $O(S)$ 的拐点。

---

## 参考文献

- [1] [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)：NVIDIA 官方对 SM、Warp、Shared Memory、内存合并访问与同步原语的权威规格说明。
- [2] [Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations (Tillet et al., MAPL 2019)](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf)：Triton 原始论文，阐述基于块级抽象自动管理 Shared Memory 与合并访存的编译思想。
- [3] [Triton Official Tutorials — Fused Softmax & Fused Attention](https://triton-lang.org/main/getting-started/tutorials/index.html)：Triton 官方维护的 Fused Softmax、矩阵乘法与 FlashAttention 教学源码。
- [4] [PyTorch torch.compile & TorchInductor Documentation](https://docs.pytorch.org/docs/stable/torch.compiler.html)：PyTorch 官方图编译、算子自动融合与 CUDA Graph 集成机制文档。
