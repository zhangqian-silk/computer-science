# Lab 03 · 推理带宽、量化与分页 KV Cache

- **对应文档**：[推理瓶颈、量化与分页 KV Cache](../../inference-bandwidth-and-kv-paging.md)
- **前置 Lab**：`01-mini-decoder-kv`、`02-modern-decoder-evolution`

## 推荐代码阅读顺序（3 步）

1. 单步演示：`scripts/walkthrough_bandwidth_paging.py`
2. 核心实现：`inference_bandwidth_paging/quantization.py` → `inference_bandwidth_paging/paged_kv.py`
3. 故障注入与守恒测试：`tests/test_bandwidth_paging.py`

## 验证内容

1. **Decode 带宽上界与临界批大小 $B^*$**：核对 FP16 vs 4-bit 单请求生成速率极限与有效位宽公式 $b + 16/g$。
2. **SmoothQuant 离群值平滑**：构造 $100\times$ 通道激活离群值，验证恒等缩放 $Y = (X\operatorname{diag}(s)^{-1})(\operatorname{diag}(s)W)$ 数学零失真且大幅压低 W8A8 量化误差。
3. **PagedAttention 真实块池间接寻址与 COW**：将 KV 写入离散物理块池，校验块表间接寻址输出与连续注意力最大误差 $< 10^{-6}$，并用 500 步随机故障注入压力测试验证总块数守恒、OOM 零泄露与幂等释放。

## 快速运行

```bash
cd ai/infra/labs/03-inference-bandwidth-paging
uv sync
uv run python scripts/walkthrough_bandwidth_paging.py
uv run pytest -v
```
