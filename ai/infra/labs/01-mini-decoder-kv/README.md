# Lab 01 · 最小 Decoder 与 KV Cache（经典基础版）

- **对应文档**：[最小 Decoder 与 KV Cache：张量流与增量推理](../../mini-transformer-and-kv-cache.md)
- **前置 Lab**：无（全系列起点）
- **后续演进**：`02-modern-decoder-evolution`（在此基础上逐项叠加 RMSNorm / RoPE / GQA / SwiGLU / MoE）

## 渐进路线：先打透经典基础版，再逐项叠加现代优化

本 Lab 刻意从**最简经典 Decoder-only 骨架（Step 1）**起步，先排除一切后发优化带来的阅读噪音：

- **词表与位置**：UTF-8 字节查表（256 行，天然覆盖全 Unicode） + 可学习位置查表 `pos_emb`
- **归一化**：PyTorch 内置 `nn.LayerNorm`
- **注意力**：标准多头因果注意力（**MHA**）+ 显式追加写 **KV Cache**
- **前馈网络**：经典两层 `Linear -> GELU -> Linear`

等基础版的张量流、因果掩码、训练闭环与 KV Cache 全部实测吃透后，再在后续增量迭代（Step 2）中逐项叠加并实测对比现代架构优化：
1. `LayerNorm` → `RMSNorm`
2. 位置查表 `pos_emb` → 旋转位置编码 `RoPE`
3. 标准 `MHA` → 分组查询注意力 `GQA`（对照实测 KV Cache 体积成倍缩减）
4. 两层 `GELU FFN` → 门控前馈 `SwiGLU`

## 目录结构

```text
mini-decoder-kv/
├── pyproject.toml              # uv 项目与依赖定义（自包含，可单目录迁出）
├── mini_decoder_kv/
│   └── model.py                # 经典 Decoder-only + 显式 KV Cache（零花活基础版）
├── tests/
│   └── test_invariants.py      # 因果性、批次独立性、KV 等价性、位置偏移与字节账测试
└── scripts/
    ├── walkthrough_trace.py    # 3 字符 ("hi!") 单步透视演示：打印查表、3x3 掩码与缓存追加
    ├── train_tiny.py           # 最小字节级训练闭环 + 训练后 KV Cache 续写校验
    └── bench_kv_cache.py       # 无 Cache vs KV Cache 耗时、加速比与内存账实测
```

## 快速运行

前置依赖：`uv`（推荐）与 Python `>=3.10`。

### macOS (Apple Silicon MPS) 或已有 CUDA 环境

```bash
cd ai/infra/labs/01-mini-decoder-kv
uv sync
```

### 纯 CPU Linux 服务器（安装轻量 CPU 版 PyTorch，不拉取 CUDA 库）

```bash
cd ai/infra/labs/01-mini-decoder-kv
uv venv
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv pip install -e . pytest
```

> 使用上述纯 CPU 手动安装方式时，下方命令请用 `.venv/bin/pytest` 和 `.venv/bin/python`（或 `uv run --no-sync ...`），避免 `uv run` 重新按默认索引替换为 CUDA 版 PyTorch。

## 验证与学习命令

```bash
# 0. 单步透视演示（最适合入门：3 字符看清查表、3x3 因果掩码、缓存追加与对账）
uv run python scripts/walkthrough_trace.py

# 1. 运行全部结构与数值不变量测试
uv run pytest -v

# 2. 跑通最小字节级训练闭环，并验证训练后有无 KV Cache 输出严格一致
uv run python scripts/train_tiny.py --device auto --steps 120

# 3. 实测不同生成长度下的全量重算 vs KV Cache 加速比与字节账
uv run python scripts/bench_kv_cache.py --device auto --gen-lens 64,128,256,512

# 4. （可选）在 Apple Silicon MPS 上输出带硬件元信息的 JSON，供文章回填数据
uv run python scripts/bench_kv_cache.py --device mps --dtype float32 --gen-lens 64,128,256,512 --json-out runs/mps-fp32.json
```
