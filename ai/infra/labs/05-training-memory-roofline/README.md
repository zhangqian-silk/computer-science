# Lab 05 · 单卡训练显存账与 Roofline 性能模型

- **对应文档**：[单卡训练显存账与 Roofline 性能模型](../../training-memory-and-roofline.md)
- **前置 Lab**：`01-mini-decoder-kv`、`02-modern-decoder-evolution`

## 推荐代码阅读顺序（3 步）

1. 单步演示：`scripts/walkthrough_memory_roofline.py`
2. 核心实现：`training_memory_roofline/accounting.py`
3. 显存账、梯度累积与激活重计算测试：`tests/test_memory_roofline.py`

## 验证内容

1. **四块显存账精确对平**：用公式与真实 PyTorch 模型（权重 + 梯度 + AdamW 一二阶矩）逐字节核对 $16\Phi$ 静态常驻账，以及 FlashAttention / Activation Checkpointing 对长序列激活显存的定量压降。
2. **Roofline 算术强度判定**：对比大批量 GEMM（$M=4096$，算力受限）与单步 Decode GEMV（$M=1$，带宽受限）的算术强度与性能上界。
3. **梯度累积数值等价**：实测证明「拆为 $a$ 步微批次累积」与「整批前反向」梯度及更新后权重一致（误差 $< 10^{-5}$）。
4. **激活重计算数值等价**：实测证明 `torch.utils.checkpoint` 重算路径与标准反向梯度完全一致。

## 快速运行

```bash
cd ai/infra/labs/05-training-memory-roofline
uv sync
uv run python scripts/walkthrough_memory_roofline.py
uv run pytest -v
```
