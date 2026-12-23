"""Lab 6 模块 B：可直接运行在 CUDA GPU 上的 Triton Fused Softmax 与 Fused RMSNorm 核函数。

在无 NVIDIA GPU 的开发机（如纯 CPU 服务器或 Mac）上导入时安全降级到等价参考实现，
迁至 Colab L4 / A100 等 CUDA 环境后自动切换至真实 @triton.jit GPU 融合核。
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON_CUDA = bool(torch.cuda.is_available())
except ImportError:
    triton = None
    tl = None
    HAS_TRITON_CUDA = False


if triton is not None and tl is not None:

    @triton.jit
    def _fused_softmax_kernel(
        out_ptr,
        in_ptr,
        in_row_stride,
        out_row_stride,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        row_start = in_ptr + row_idx * in_row_stride
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols

        # 1. 一次从 HBM 加载整行（越界位填 -inf，既不拉高最大值，exp(-inf)=0 也不污染分母）
        row = tl.load(row_start + col_offsets, mask=mask, other=-float("inf"))
        row_minus_max = row - tl.max(row, axis=0)
        num = tl.exp(row_minus_max)
        den = tl.sum(num, axis=0)
        out = num / den

        # 2. 片上算完仅向 HBM 写回一次
        tl.store(out_ptr + row_idx * out_row_stride + col_offsets, out, mask=mask)

    @triton.jit
    def _fused_rmsnorm_kernel(
        out_ptr,
        in_ptr,
        weight_ptr,
        in_row_stride,
        out_row_stride,
        n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols

        # 越界位填 0.0（求和单位元），再除以真实的 n_cols 而非 BLOCK_SIZE
        x = tl.load(in_ptr + row_idx * in_row_stride + col_offsets, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / n_cols
        inv_rms = tl.rsqrt(mean_sq + eps)
        tl.store(out_ptr + row_idx * out_row_stride + col_offsets, x * inv_rms * w, mask=mask)


def fused_softmax(x: torch.Tensor) -> torch.Tensor:
    """对二维张量 [n_rows, n_cols] 逐行执行融合 Softmax（CUDA+Triton 走融合核，否则走安全参考实现）。"""
    assert x.ndim == 2
    if HAS_TRITON_CUDA and x.is_cuda:
        n_rows, n_cols = x.shape
        block_size = triton.next_power_of_2(n_cols)
        out = torch.empty_like(x)
        _fused_softmax_kernel[(n_rows,)](
            out, x, x.stride(0), out.stride(0), n_cols, BLOCK_SIZE=block_size
        )
        return out
    return torch.softmax(x.float(), dim=-1).to(x.dtype)


def fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """对二维张量 [n_rows, n_cols] 逐行执行融合 RMSNorm（CUDA+Triton 走融合核，否则走参考实现）。"""
    assert x.ndim == 2 and weight.shape == (x.shape[1],)
    if HAS_TRITON_CUDA and x.is_cuda:
        n_rows, n_cols = x.shape
        block_size = triton.next_power_of_2(n_cols)
        out = torch.empty_like(x)
        _fused_rmsnorm_kernel[(n_rows,)](
            out, x, weight, x.stride(0), out.stride(0), n_cols, eps, BLOCK_SIZE=block_size
        )
        return out
    x_fp32 = x.float()
    inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_fp32 * inv_rms).to(x.dtype) * weight
