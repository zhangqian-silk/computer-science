---
aside: false
pageClass: cs-article
---

# 推理瓶颈、量化与分页 KV Cache

大语言模型推理系统的全部复杂性，根源于**自回归生成将一次请求硬生生劈成了硬件特性截然相反的两个阶段**：首字前的并行计算吃算力，首字后的逐词生成极度饥渴显存带宽，且动态增长的 KV Cache 成为高并发下的显存主矛盾。

---

## Prefill 与 Decode 的本质分裂

一条包含 $S_{\text{in}}$ 个输入 token 的请求进入引擎后，依次经历两个阶段：

- **Prefill（预填充，决定首字延迟 TTFT）**：将整段提示词构成矩阵 $[B, S_{\text{in}}, d]$ 一次性送入网络，并行完成线性投影与注意力计算，写入初始 KV Cache，并从最后一个位置采样出首个输出 token。因为参与矩阵乘法的 token 总数大，算术强度远高于硬件拐点，**Prefill 属于典型的算力受限（Compute-bound）阶段**。
- **Decode（自回归解码，决定每字间隔 TPOT）**：此后每生成一个新 token，送入模型的输入只有 $[B, 1, d]$。当单请求或小批量生成时，矩阵乘法退化为**矩阵-向量乘（GEMV）**，计算量极小，但每一层仍须把**全部模型权重与所有历史 KV Cache** 从显存完整搬进计算单元读一遍。**Decode 属于极端的显存带宽受限（Memory-bound）阶段**。

这一机制直接导出一条在任何设备上都极度好用的**单请求 Decode 速度物理上界公式**：

$$
\text{Decode 吞吐上界 (tokens/s)} \approx \frac{\text{有效内存带宽 (GB/s)}}{\text{单步需读取的模型权重字节数} + \text{当前 KV Cache 字节数}}
$$

以一个 $7\text{B}$ 稠密模型在单请求短上下文下的算例来直观感受带宽瓶颈：

- **FP16 权重（约 $14\text{ GB}$）**：假设某设备的有效实测显存带宽为 $200\text{ GB/s}$，每吐 1 个 token 至少搬运 $14\text{ GB}$，理论极限不会超过 $200 / 14 \approx 14.3\text{ tokens/s}$。
- **4-bit 量化权重（约 $4\text{ GB}$）**：搬运字节数骤降至原来的 $1/3.5$，理论速度上限随之跃升至约 $50\text{ tokens/s}$——**在带宽受限区，把权重压缩一半，几乎直接等于把生成速度翻倍**。

增大推理并发批大小 $B$ 同样能提高权重复用率（读一次权重同时服务 $B$ 个请求），但代价是 $B$ 条请求的 **KV Cache 占用线性叠加**，很快撞上显存容量墙。

---

## 推理量化：用比特精度换带宽与容量

量化通过将 16 位浮点权重或激活映射到更低位宽（8-bit / 4-bit）并附带分组缩放因子（Scale / Zero-point），同时缓解显存容量与 Decode 带宽两个痛点。不同量化路线服务于不同瓶颈区间：

| 量化方案 | 权重 / 激活位宽 | 核心收益与适用阶段 | 代表方法与工程要点 |
| --- | --- | --- | --- |
| 权重量化（W4A16） | 4-bit 权重 / 16-bit 激活 | 权重体积与 Decode 搬运量砍至约 $1/4$；显著提速小批量生成 | AWQ[1]（按激活幅值保护 salient 权重通道）、GPTQ[2]（基于二阶 Hessian 逐层补偿误差）；反量化需在寄存器/片上融合完成，避免回写 HBM |
| 权重与激活同量化（W8A8 / FP8） | 8-bit / 8-bit | 体积减半的同时直接调用硬件 INT8 / FP8 Tensor Core，**兼顾 Prefill 与大批量 Decode** | SmoothQuant[3]（将激活离群值平滑迁移至权重）、NVIDIA Hopper/Ada 原生 FP8；对硬件架构有明确要求 |
| KV Cache 量化 | KV 压至 FP8 / INT8 | 长上下文与高并发下直接将可用并发槽位翻倍 | 需单独验证长文档检索与多步推理的精度退化，常按逐头或逐通道设 scale |

量化落地的一条常见误区是**只看权重文件变小、忽略反量化路径**：若引擎没有专用融合核函数，而是在计算前先把 INT4 权重整体反量化成 FP16 写回显存再做矩阵乘，峰值显存与带宽反而得不到改善。

---

## PagedAttention：像操作系统页表一样管理 KV Cache

在早期静态连续分配引擎中，系统无法预知一条请求最终会生成多少 token，只能按 `max_seq_len` 为每条请求预先划出一整块连续显存。这种做法带来三类严重浪费：

1. **预留浪费**：为可能永远不会生成的未来位置提前占位；
2. **内部碎片**：请求提前遇到结束符（EOS）释放前，剩余槽位无法借给其他请求；
3. **外部碎片与无法共享**：不同请求的物理连续区间相互交错，相同系统提示词（System Prompt）的前缀 KV 难以零拷贝共享。

vLLM 提出的 **PagedAttention**[4] 借鉴操作系统的虚拟内存分页思想，把每条序列的 KV Cache 拆分为固定容量 $B_s$（例如每块 16 个 token）的逻辑块，并通过 **块表（Block Table）** 映射到显存中任意离散的物理块（Physical Block）。

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 820 272" role="img" aria-labelledby="pg-t pg-d">
			<title id="pg-t">PagedAttention 的逻辑块表映射与前缀物理块共享</title>
			<desc id="pg-d">请求 A 与请求 B 共享相同系统提示词前缀，二者逻辑块 0 均通过各自块表指向物理块 2（引用计数 ref=2）；请求 A 的私有后缀指向物理块 5，请求 B 的私有后缀指向物理块 0，剩余物理块保留在空闲链表中按需分配。</desc>
			<defs>
				<marker id="pg-ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="pg-ah-br" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-br" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="card" x="18" y="24" width="236" height="100" rx="8"/>
			<text class="t-kicker" x="34" y="44">REQUEST A · 逻辑 KV 块</text>
			<rect class="tok-hi" x="34" y="56" width="96" height="28" rx="4"/>
			<text class="t-xs t-b t-br" x="82" y="74" text-anchor="middle">块 0 · 公共前缀</text>
			<rect class="tok" x="138" y="56" width="100" height="28" rx="4"/>
			<text class="t-xs" x="188" y="74" text-anchor="middle">块 1 · A 私有</text>
			<text class="t-xs t-mono t-m" x="34" y="108">Block Table A: [2, 5]</text>
			<rect class="card" x="18" y="148" width="236" height="100" rx="8"/>
			<text class="t-kicker" x="34" y="168">REQUEST B · 逻辑 KV 块</text>
			<rect class="tok-hi" x="34" y="180" width="96" height="28" rx="4"/>
			<text class="t-xs t-b t-br" x="82" y="198" text-anchor="middle">块 0 · 公共前缀</text>
			<rect class="tok" x="138" y="180" width="100" height="28" rx="4"/>
			<text class="t-xs" x="188" y="198" text-anchor="middle">块 1 · B 私有</text>
			<text class="t-xs t-mono t-m" x="34" y="232">Block Table B: [2, 0]</text>
			<rect class="zone-subtle" x="454" y="18" width="348" height="236" rx="10"/>
			<text class="t-kicker" x="472" y="40">GPU HBM · 物理 KV 块池（按需分配，无须连续）</text>
			<rect class="card" x="472" y="56" width="146" height="52" rx="6"/>
			<text class="t-xs t-b" x="486" y="76">物理块 0</text>
			<text class="t-xs t-mono t-m" x="486" y="96">ref=1 · B 私有</text>
			<rect class="card-soft" x="636" y="56" width="146" height="52" rx="6"/>
			<text class="t-xs t-m" x="650" y="76">物理块 1</text>
			<text class="t-xs t-mono t-m" x="650" y="96">ref=0 · Free List</text>
			<rect class="card-accent" x="472" y="122" width="146" height="54" rx="6"/>
			<text class="t-xs t-b t-br" x="486" y="142">物理块 2（共享前缀）</text>
			<text class="t-xs t-mono t-br" x="486" y="162">ref=2 · 只读 / COW</text>
			<rect class="card-soft" x="636" y="122" width="146" height="54" rx="6"/>
			<text class="t-xs t-m" x="650" y="142">物理块 3</text>
			<text class="t-xs t-mono t-m" x="650" y="162">ref=0 · Free List</text>
			<rect class="card-soft" x="472" y="190" width="146" height="50" rx="6"/>
			<text class="t-xs t-m" x="486" y="210">物理块 4</text>
			<text class="t-xs t-mono t-m" x="486" y="229">ref=0 · Free List</text>
			<rect class="card" x="636" y="190" width="146" height="50" rx="6"/>
			<text class="t-xs t-b" x="650" y="210">物理块 5</text>
			<text class="t-xs t-mono t-m" x="650" y="229">ref=1 · A 私有</text>
			<path class="ln-br" d="M254 70C340 70 368 140 468 145" marker-end="url(#pg-ah-br)"/>
			<path class="ln-br" d="M254 194C340 194 368 158 468 154" marker-end="url(#pg-ah-br)"/>
			<path class="ln" d="M254 102C374 102 380 214 632 215" marker-end="url(#pg-ah)"/>
			<path class="ln" d="M254 226C358 226 356 82 468 82" marker-end="url(#pg-ah)"/>
			<rect class="lbl-chip" x="288" y="138" width="128" height="24" rx="4"/>
			<text class="t-xs t-b t-br" x="352" y="154" text-anchor="middle">零拷贝共享 (ref=2)</text>
		</svg>
	</div>
	<figcaption>示意：PagedAttention 通过逻辑块表解耦连续寻址与物理布局。仅最后一块存在不足 B_s 的轻微内部碎片，且多条请求的相同前缀可直接共享同一物理块。</figcaption>
</figure>

对于逻辑位置 $p$，其物理地址由 $\text{physical\_block} = \text{block\_table}[\lfloor p / B_s \rfloor]$ 与块内偏移 $p \bmod B_s$ 唯一确定。PagedAttention 核函数在读取 $K, V$ 时直接按块表间接寻址，不改变注意力的数学结果。

### 分页分配器的核心不变量

将分页 KV 管理器视作一个轻量内存分配器，其正确性由以下原子操作与不变量约束（Python 风格伪代码）：

```python
class PagedKVAllocator:
    def allocate(self, seq, num_blocks: int) -> bool:
        if len(self.free_blocks) < num_blocks:
            return False                        # 原子准入：空间不足时不产生部分分配
        for _ in range(num_blocks):
            bid = self.free_blocks.pop()
            self.refcount[bid] = 1
            seq.block_table.append(bid)
        return True

    def fork(self, src_seq, dst_seq) -> None:
        dst_seq.block_table = list(src_seq.block_table)
        for bid in dst_seq.block_table:
            self.refcount[bid] += 1             # 共享物理块，仅递增引用计数

    def ensure_writable_tail(self, seq) -> bool:
        tail_bid = seq.block_table[-1]
        if self.refcount[tail_bid] == 1:
            return True                         # 独占尾块，可直接原地追加 token
        if not self.free_blocks:
            return False
        new_bid = self.free_blocks.pop()        # 写时复制（Copy-on-Write）隔离共享尾块
        copy_block_data(src=tail_bid, dst=new_bid)
        self.refcount[tail_bid] -= 1
        self.refcount[new_bid] = 1
        seq.block_table[-1] = new_bid
        return True

    def release(self, seq) -> None:
        while seq.block_table:                  # 幂等释放，防止重复回收损坏空闲链表
            bid = seq.block_table.pop()
            self.refcount[bid] -= 1
            if self.refcount[bid] == 0:
                self.free_blocks.append(bid)
```

生产级前缀缓存（如 vLLM Automatic Prefix Caching 与 SGLang **RadixAttention**[5]）在此基础上更进一步：请求结束后不立即销毁已满的只读物理块，而是以 token 序列哈希或前缀树（Radix Tree）索引保留在显存池中，按 LRU 淘汰。后续请求命中相同系统提示词或多轮对话历史时，直接跳过该段前缀的 Prefill 计算。

---

## 推理性能诊断速查

| 观察现象 | 根因判断 | 优先排查与对策 |
| --- | --- | --- |
| 单请求吐字慢，GPU 计算利用率极低 | Decode 受限于显存带宽 | 核对权重精度与带宽上界；启用 W4A16/FP8 量化或增大并发批大小 |
| 并发稍增即频繁排队或抢占 | KV Cache 容量成为瓶颈 | 核对模型是否使用 GQA；调整块大小、开启前缀缓存或启用 FP8 KV 量化 |
| 长系统提示词场景首字延迟居高不下 | 重复对公共前缀执行 Prefill | 启用 Prefix Caching / RadixAttention，并确保提示词前缀稳定（不变字段前置） |
| 4-bit 量化后吞吐未按预期提升 | 缺少融合反量化核函数或已越过拐点进入算力受限 | 检查实际调用的 kernel 路径；大批量下优先评估 W8A8/FP8 |

---

## 可复现验证清单

带宽受限规律与分页分配器正确性均可在单机环境中直接构造对照实验加以验证：

- **Decode 带宽公式实测**：在同一 7B 稠密模型下分别运行 FP16（约 $14\text{ GB}$）与 4-bit 量化（约 $4.5\text{ GB}$）权重，在短提示词单并发条件下测量稳态 Prefill 与 Decode 吞吐，用 $\text{实测 Decode tok/s} \times \text{权重字节数}$ 反推有效内存带宽，并与硬件标称带宽对照。
- **分页分配器不变量压力测试**：用 Python 或 Go 实现分页分配器模拟器，先通过固定轨迹验证「共享尾块 Copy-on-Write → 取消子序列 → 引用归零回收」，再注入随机事件流（`admit`、`append`、`fork`、`cancel`、`OOM`），持续断言总块数守恒、无重复回收、OOM 零部分提交以及共享只读块不被写入破坏。

---

## 参考文献

- [1] [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration (Lin et al., MLSys 2024)](https://arxiv.org/abs/2306.00978)：提出基于激活幅值保护关键权重通道的 W4A16 量化方法。
- [2] [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers (Frantar et al., ICLR 2023)](https://arxiv.org/abs/2210.17323)：提出利用近似二阶信息逐层误差补偿的大模型后训练量化算法。
- [3] [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models (Xiao et al., ICML 2023)](https://arxiv.org/abs/2211.10438)：通过数学等价缩放将激活离群值平滑迁移至权重，实现高效的 W8A8 推理。
- [4] [Efficient Memory Management for Large Language Model Serving with PagedAttention (Kwon et al., SOSP 2023)](https://arxiv.org/abs/2309.06180)：vLLM 原始论文，系统提出分页 KV Cache、块表间接寻址与写时复制共享机制。
- [5] [SGLang: Efficient Execution of Structured Language Model Programs (Zheng et al., NeurIPS 2024)](https://arxiv.org/abs/2312.07104)：提出基于前缀树自动复用多轮与分支 KV Cache 的 RadixAttention 架构。
