# Lab 02 · 现代 Decoder 的 Infra 演进（RMSNorm / RoPE / GQA / SwiGLU / MoE）

- **对应文档**：[现代 Decoder 的 Infra 演进：RMSNorm、RoPE、GQA、SwiGLU 与 MoE](../../modern-decoder-evolution.md)
- **前置 Lab**：`01-mini-decoder-kv`

## 推荐代码阅读顺序（3 步）

1. 先运行并阅读单步对照脚本：`scripts/walkthrough_modern_evolution.py`（直观看到 RoPE 相对位置不变性、GQA 显存直降 2×/4×、SwiGLU 参数守恒与 MoE 总参数/激活参数分裂）
2. 对照 `01-mini-decoder-kv/mini_decoder_kv/model.py` 阅读：`modern_decoder_evolution/model.py`（`RMSNorm` → `RotaryEmbedding` / `apply_rope` → `repeat_kv` → `ModernGQAAttention` → `SwiGLUFeedForward` / `SparseMoEFeedForward`）
3. 最后阅读正反例测试：`tests/test_modern_evolution.py`（重点关注 GQA 不得提前展开写缓存、RoPE 漏传 `start_pos` 的反例测试）

## 快速运行

```bash
cd ai/infra/labs/02-modern-decoder-evolution
uv venv --python 3.12
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -e ".[dev]"

.venv/bin/python scripts/walkthrough_modern_evolution.py
.venv/bin/pytest -v
```
