from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from gpu_triton_kernels import (
    compare_softmax_hbm_traffic,
    fused_rmsnorm,
    fused_softmax,
    naive_broken_tiled_softmax,
    online_softmax_tiled,
    tiled_flash_attention_forward,
)


def test_hbm_traffic_reduction_for_fused_softmax() -> None:
    """融合 Softmax 仅 1 读 1 写，相对未融合多趟往返应至少压缩 3× 流量。"""
    cmp = compare_softmax_hbm_traffic(rows=1024, cols=2048, elem_bytes=2)
    assert cmp.fused_bytes == 2 * 1024 * 2048 * 2
    assert cmp.traffic_reduction >= 3.0


@pytest.mark.parametrize("n_cols", [7, 31, 33, 127, 257])
def test_online_softmax_matches_reference_on_non_power_of_two(n_cols: int) -> None:
    """在多种非 2 的幂列宽与极端幅值输入下，Online Softmax 必须与标准 Softmax 严格等价且零 NaN。"""
    torch.manual_seed(n_cols)
    x = torch.randn(4, n_cols) * 200.0 + 500.0  # 故意构造极大正数检验防溢出
    ref = torch.softmax(x, dim=-1)
    out = online_softmax_tiled(x, block_size=16)
    assert not torch.isnan(out).any()
    assert (out - ref).abs().max().item() < 1e-6


def test_naive_tiled_softmax_counterexample_breaks() -> None:
    """反面教材断言：直接拼接局部 Softmax 必然导致行和 > 1 且数值严重错误。"""
    torch.manual_seed(1)
    x = torch.randn(2, 40)
    ref = torch.softmax(x, dim=-1)
    broken = naive_broken_tiled_softmax(x, block_size=16)
    assert broken[0].sum().item() > 2.5
    assert (broken - ref).abs().max().item() > 0.1


@pytest.mark.parametrize("seq_len", [19, 64, 73])
@pytest.mark.parametrize("causal", [True, False])
def test_tiled_flash_attention_matches_sdpa(seq_len: int, causal: bool) -> None:
    """分块 FlashAttention（任意非对齐长度、因果与非因果）必须与 PyTorch SDPA 严格等价。"""
    torch.manual_seed(seq_len + int(causal))
    q = torch.randn(2, 3, seq_len, 16)
    k = torch.randn(2, 3, seq_len, 16)
    v = torch.randn(2, 3, seq_len, 16)

    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    out = tiled_flash_attention_forward(q, k, v, block_q=16, block_kv=12, causal=causal)
    assert (out - ref).abs().max().item() < 1e-5


def test_fused_softmax_and_rmsnorm_interfaces() -> None:
    """校验 Triton / CPU 统一封装接口在非 2 的幂宽度下的数值正确性。"""
    torch.manual_seed(9)
    x = torch.randn(8, 77)
    w = torch.randn(77)
    assert (fused_softmax(x) - torch.softmax(x, dim=-1)).abs().max().item() < 1e-6
    ref_rms = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w
    assert (fused_rmsnorm(x, w) - ref_rms).abs().max().item() < 1e-6
