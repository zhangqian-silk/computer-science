"""Lab 6 单步透视演示：HBM 流量账、分块 Softmax 反例 vs 正解、分块 FlashAttention 精确对账。"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from gpu_triton_kernels import (
    HAS_TRITON_CUDA,
    compare_softmax_hbm_traffic,
    fused_rmsnorm,
    fused_softmax,
    naive_broken_tiled_softmax,
    online_softmax_tiled,
    tiled_flash_attention_forward,
)


def main() -> None:
    print("============================================================")
    print("第 1 站：Fused Softmax 削减 HBM 读写流量账（4096 × 4096, BF16）")
    print("============================================================")
    cmp = compare_softmax_hbm_traffic(rows=4096, cols=4096, elem_bytes=2)
    print(
        f"未融合 HBM 读写={cmp.unfused_bytes / 1e6:.1f} MB | "
        f"融合 HBM 读写={cmp.fused_bytes / 1e6:.1f} MB | "
        f"理论访存缩减={cmp.traffic_reduction:.1f}×"
    )
    print(f"当前运行环境 HAS_TRITON_CUDA = {HAS_TRITON_CUDA}")

    print("\n============================================================")
    print("第 2 站：反例 vs 正解（非 2 的幂列宽 n_cols=37，分块=16）")
    print("============================================================")
    torch.manual_seed(0)
    x = torch.randn(4, 37) * 5.0
    ref = torch.softmax(x, dim=-1)
    broken = naive_broken_tiled_softmax(x, block_size=16)
    online = online_softmax_tiled(x, block_size=16)
    print(f"【反例】各块独立 Softmax 直接拼接：行和={broken[0].sum().item():.3f}（应为 1.0），最大误差={(broken - ref).abs().max().item():.3e}")
    print(f"【正解】Online Softmax 重缩放    ：行和={online[0].sum().item():.3f}（精确 1.0），最大误差={(online - ref).abs().max().item():.3e}")

    print("\n============================================================")
    print("第 3 站：分块 FlashAttention（不分配 [T, T]）vs 标准因果注意力对账")
    print("============================================================")
    q = torch.randn(2, 4, 73, 32)  # 故意选用非 2 的幂序列长 T=73
    k = torch.randn(2, 4, 73, 32)
    v = torch.randn(2, 4, 73, 32)
    out_ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out_flash = tiled_flash_attention_forward(q, k, v, block_q=16, block_kv=16, causal=True)
    print(f"T=73, block=(16,16) 分块 FlashAttention 最大绝对误差 = {(out_flash - out_ref).abs().max().item():.3e}")

    w = torch.ones(37)
    rms_out = fused_rmsnorm(x, w)
    sm_out = fused_softmax(x)
    print(f"fused_softmax 误差={(sm_out - ref).abs().max().item():.3e} | fused_rmsnorm 形状={list(rms_out.shape)}")


if __name__ == "__main__":
    main()
