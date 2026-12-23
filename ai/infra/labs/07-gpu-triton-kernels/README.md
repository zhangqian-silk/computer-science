# Lab 07 · GPU 执行模型、Online Softmax 与 Triton 自定义算子

- **对应文档**：[GPU 执行模型与 Triton 自定义算子](../../gpu-and-triton-kernels.md)
- **前置 Lab**：`03-inference-bandwidth-paging` 或 `05-training-memory-roofline`

## 推荐代码阅读顺序（3 步）

1. 单步演示：`scripts/walkthrough_kernels.py`
2. 核心实现：`gpu_triton_kernels/online_softmax.py` → `gpu_triton_kernels/triton_kernels.py`
3. 边界尺寸、极值与分块 FlashAttention 测试：`tests/test_kernels.py`

## 验证内容

1. **HBM 流量账**：对比未融合多趟 Softmax 与片上融合 Softmax 的总 HBM 读写字节数。
2. **反例 vs 正解（Online Softmax）**：现场演示直接拼接分块 Softmax 为何错误，并用非 2 的幂列宽（`7, 31, 33, 127, 257`）与极端大数值（`±500`）验证 Online Softmax 与标准 Softmax 严格等价。
3. **分块 FlashAttention（不分配 $[T, T]$）**：在因果与非因果及非对齐序列长度（`19, 64, 73`）下与 PyTorch SDPA 逐元素对账（误差 $< 10^{-5}$）。
4. **Triton GPU 融合核源码**：自带完整 `@triton.jit` 的 `Fused Softmax` 与 `Fused RMSNorm` 内核，无 GPU 环境自动切安全参考路径验证接口，迁移至 Colab L4 / A100 CUDA 环境自动走真实 Triton 融合核。

## 快速运行

```bash
cd ai/infra/labs/07-gpu-triton-kernels
uv sync
uv run python scripts/walkthrough_kernels.py
uv run pytest -v
```
