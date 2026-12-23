"""Lab 3 模块 A：Decode 带宽上界、分组仿射量化与 SmoothQuant 激活离群值迁移。

==============================================================================
核心公式速查
==============================================================================
1. 单请求 Decode 速度物理上界：
     tok/s <= β / (Φ * b_w + M_KV(S))

2. 临界批大小（从带宽受限跨入算力受限所需的并发批大小）：
     B* = (π / β) * (b_w / 2) = I_ridge * (b_w / 2)

3. 分组非对称仿射量化（每组 g 个元素共享 FP16 scale 与 zero-point）：
     q    = clamp(round(x / s) + z, 0, 2^b - 1)
     x̂    = s * (q - z)
     b_eff = b + b_meta / g

4. SmoothQuant 恒等通道迁移（将激活离群值平滑分摊到权重，不改变矩阵乘数学结果）：
     Y = X @ W = (X · diag(s)^-1) @ (diag(s) · W)
     其中 s_j = max(|X[:, j]|)^α / max(|W[j, :]|)^(1-α)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def decode_tokens_per_sec_ceiling(
    bandwidth_gb_s: float,
    weight_bytes: float,
    kv_bytes: float = 0.0,
) -> float:
    """给定有效显存带宽 β (GB/s) 与单步需搬运的总字节数，返回单请求 Decode 理论极速 (tok/s)。"""
    total_gb = (weight_bytes + kv_bytes) / 1e9
    return bandwidth_gb_s / max(total_gb, 1e-12)


def critical_batch_size(peak_tflops: float, bandwidth_gb_s: float, weight_elem_bytes: float) -> float:
    """临界批大小 B* = I_ridge * (b_w / 2)。"""
    ridge = (peak_tflops * 1000.0) / bandwidth_gb_s
    return ridge * (weight_elem_bytes / 2.0)


def effective_bits_per_weight(bits: int, group_size: int, meta_bits_per_group: int = 16) -> float:
    """分组量化后的有效平均位宽：b_eff = b + b_meta / g。"""
    return bits + meta_bits_per_group / group_size


@dataclass(frozen=True)
class QuantizedTensor:
    qdata: torch.Tensor   # 整数网格上的量化值 [..., n_groups, group_size]
    scales: torch.Tensor  # 每组缩放因子 s [..., n_groups, 1]
    zeros: torch.Tensor   # 每组零点 z     [..., n_groups, 1]
    bits: int
    group_size: int
    orig_shape: tuple[int, ...]


def quantize_groupwise(x: torch.Tensor, bits: int = 4, group_size: int = 64) -> QuantizedTensor:
    """沿最后一维按 group_size 分组执行非对称仿射量化。"""
    if x.shape[-1] % group_size != 0:
        raise ValueError(f"Last dim ({x.shape[-1]}) must be divisible by group_size ({group_size})")
    qmax = (1 << bits) - 1

    orig_shape = tuple(x.shape)
    grouped = x.float().reshape(*x.shape[:-1], x.shape[-1] // group_size, group_size)
    xmin = grouped.amin(dim=-1, keepdim=True)
    xmax = grouped.amax(dim=-1, keepdim=True)

    # 避免全常量组除零
    scales = (xmax - xmin).clamp(min=1e-8) / qmax
    zeros = torch.round(-xmin / scales).clamp(0, qmax)
    qdata = torch.round(grouped / scales + zeros).clamp(0, qmax).to(torch.int32)
    return QuantizedTensor(
        qdata=qdata,
        scales=scales,
        zeros=zeros,
        bits=bits,
        group_size=group_size,
        orig_shape=orig_shape,
    )


def dequantize_groupwise(qt: QuantizedTensor) -> torch.Tensor:
    """按 x̂ = s * (q - z) 还原浮点张量。"""
    restored = qt.scales * (qt.qdata.float() - qt.zeros)
    return restored.reshape(qt.orig_shape)


def smoothquant_migrate(
    x: torch.Tensor,
    w: torch.Tensor,
    alpha: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SmoothQuant 通道平滑迁移：对输入 X [N, K] 与权重 W [K, M] 做数学等价缩放。

    Returns:
        x_smooth : X / s（离群值被压平）
        w_smooth : s * W（承接迁移过来的幅值）
        s        : 通道缩放向量 [K]
    """
    act_max = x.abs().amax(dim=0).clamp(min=1e-5)      # [K]
    weight_max = w.abs().amax(dim=1).clamp(min=1e-5)   # [K]
    s = (act_max.pow(alpha) / weight_max.pow(1.0 - alpha)).clamp(min=1e-5)
    x_smooth = x / s[None, :]
    w_smooth = w * s[:, None]
    return x_smooth, w_smooth, s
