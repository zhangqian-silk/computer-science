# AI Infra 实验总目录（01–07）

本目录收录 `ai/infra/` 全部 7 篇专题文章对应的**自包含可运行实验**，按「**骨架与演进 → 推理系统 → 训练系统 → 硬件与算子**」四组顺序编号。每套 Lab 与对应文档严格共享同一套维度符号（`B, T, S_past, L, d, H, H_kv, D, d_ff, V, b`）与验证不变量。

## 全景索引与阅读路线

| 分组 | Lab 目录 | 对应专题文档 | 前置 Lab | 核心验证闭环 |
| --- | --- | --- | --- | --- |
| **1. 骨架与演进** | `01-mini-decoder-kv` | [最小 Decoder 与 KV Cache](../mini-transformer-and-kv-cache.md) | 无 | 经典基础版 Decoder、Prefill/Decode、KV 字节账与 `start_pos` 反例 |
| **1. 骨架与演进** | `02-modern-decoder-evolution` | [现代 Decoder 的 Infra 演进](../modern-decoder-evolution.md) | `01` | Pre-RMSNorm、RoPE 相对位置不变性、GQA 压缩、SwiGLU 守恒与稀疏 MoE |
| **2. 推理系统** | `03-inference-bandwidth-paging` | [推理瓶颈、量化与分页 KV Cache](../inference-bandwidth-and-kv-paging.md) | `01`, `02` | Decode 带宽上界与 $B^*$、SmoothQuant W8A8、PagedAttention 块池与 COW 故障注入 |
| **2. 推理系统** | `04-serving-scheduler-engine` | [在线推理调度与引擎架构](../serving-scheduling-and-engines.md) | `03` | Static/Continuous/Chunked 批调度、RadixCache、无偏投机采样与 FSM 约束解码 |
| **3. 训练系统** | `05-training-memory-roofline` | [单卡训练显存账与 Roofline 性能模型](../training-memory-and-roofline.md) | `01`, `02` | $16\Phi$ 静态账、激活账、Roofline 拐点、梯度累积与重计算等价 |
| **3. 训练系统** | `06-distributed-parallelism` | [分布式训练与并行策略](../distributed-training-parallelism.md) | `05` | ZeRO-1/2/3、Ring AllReduce、1F1B 气泡、Megatron TP 与真实 2 进程 Gloo DDP |
| **4. 硬件与算子** | `07-gpu-triton-kernels` | [GPU 执行模型与 Triton 自定义算子](../gpu-and-triton-kernels.md) | `03` 或 `05` | HBM 流量账、Online Softmax 正反例、分块 FlashAttention 与 Triton 融合核 |

## 推荐学习链路

- **推理主线（直达 vLLM / SGLang）**：`01 → 02 → 03 → 04 → 07`
- **训练主线**：`01 → 02 → 05 → 06 → 07`

每个 Lab 内部统一采用三步阅读法：**① 运行并读 `scripts/walkthrough_*.py` → ② 读核心包源码 → ③ 读 `tests/test_*.py` 正反例验收**。
