"""Lab 02 不变量与反例测试：覆盖 RMSNorm / RoPE / GQA / SwiGLU / MoE。"""

from __future__ import annotations

import pytest
import torch

from modern_decoder_evolution import (
    ModernConfig,
    ModernDecoderLM,
    RMSNorm,
    RotaryEmbedding,
    apply_rope,
)


def _make_model(**overrides) -> ModernDecoderLM:
    torch.manual_seed(1234)
    params = dict(
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=176,
        max_seq_len=128,
    )
    params.update(overrides)
    cfg = ModernConfig(**params)
    return ModernDecoderLM(cfg).eval()


def test_rmsnorm_scale_invariance_and_zero_bias() -> None:
    norm = RMSNorm(dim=32, eps=1e-6)
    x = torch.randn(2, 5, 32)
    # RMSNorm 对正标量缩放近似不变（当 eps 远小于方差时）
    y1 = norm(x * 10.0)
    y2 = norm(x * 100.0)
    assert (y1 - y2).abs().max().item() < 1e-4
    # 验证无偏置参数（仅有 weight 一项参数）
    assert list(dict(norm.named_parameters()).keys()) == ["weight"]


def test_rope_relative_position_invariance() -> None:
    torch.manual_seed(7)
    rope = RotaryEmbedding(head_dim=32, max_seq_len=256)
    q = torch.randn(2, 4, 1, 32)
    k = torch.randn(2, 4, 1, 32)

    m, n, shift = 9, 23, 87
    cos_m, sin_m = rope.get_cos_sin(m, 1, q.device, q.dtype)
    cos_n, sin_n = rope.get_cos_sin(n, 1, k.device, k.dtype)
    dot_orig = (apply_rope(q, cos_m, sin_m) * apply_rope(k, cos_n, sin_n)).sum(dim=-1)

    cos_ms, sin_ms = rope.get_cos_sin(m + shift, 1, q.device, q.dtype)
    cos_ns, sin_ns = rope.get_cos_sin(n + shift, 1, k.device, k.dtype)
    dot_shifted = (apply_rope(q, cos_ms, sin_ms) * apply_rope(k, cos_ns, sin_ns)).sum(dim=-1)

    assert (dot_orig - dot_shifted).abs().max().item() < 1e-5


@pytest.mark.parametrize("n_kv_heads", [1, 2, 4])
def test_gqa_kv_cache_numerical_equivalence(n_kv_heads: int) -> None:
    model = _make_model(n_kv_heads=n_kv_heads)
    prompt = torch.randint(0, 256, (2, 7))

    toks_ref, logits_ref = model.generate_without_cache(prompt, max_new_tokens=6, return_step_logits=True)
    toks_kv, logits_kv, cache = model.generate_with_cache(prompt, max_new_tokens=6, return_step_logits=True)

    assert cache is not None
    assert torch.equal(toks_ref, toks_kv)
    max_err = max((a - b).abs().max().item() for a, b in zip(logits_ref, logits_kv, strict=True))
    assert max_err < 1e-5, f"GQA KV Cache diverged: max_err={max_err:.3e}"


def test_gqa_chunked_prefill_equivalence() -> None:
    model = _make_model(n_kv_heads=1)
    tokens = torch.randint(0, 256, (2, 11))

    with torch.no_grad():
        full_logits, _ = model(tokens, past_kv=None, use_cache=False)
        logits_1, cache = model(tokens[:, :5], past_kv=None, use_cache=True)
        logits_2, cache = model(tokens[:, 5:9], past_kv=cache, use_cache=True)
        logits_3, _ = model(tokens[:, 9:], past_kv=cache, use_cache=True)

    chunked_logits = torch.cat([logits_1, logits_2, logits_3], dim=1)
    assert (full_logits - chunked_logits).abs().max().item() < 1e-5


def test_missing_rope_start_pos_breaks_equivalence() -> None:
    """【反面测试】Decode 步若漏传 start_pos=past_kv.seq_len，RoPE 角度错位会立刻导致输出偏离。"""
    model = _make_model(n_kv_heads=2)
    tokens = torch.randint(0, 256, (1, 10))

    with torch.no_grad():
        ref_logits, _ = model(tokens, past_kv=None, use_cache=False)
        _, cache = model(tokens[:, :-1], past_kv=None, use_cache=True)
        good_logits, _ = model(tokens[:, -1:], past_kv=cache, use_cache=False)
        buggy_logits, _ = model(tokens[:, -1:], past_kv=cache, use_cache=False, pos_offset=0)

    err_good = (ref_logits[:, -1] - good_logits[:, -1]).abs().max().item()
    err_buggy = (ref_logits[:, -1] - buggy_logits[:, -1]).abs().max().item()
    assert err_good < 1e-5
    assert err_buggy > 1e-3 and err_buggy > err_good * 1000


def test_gqa_kv_memory_shrinks_by_group_factor() -> None:
    """验证缓存按 H_kv 紧凑保存，绝未被误存为展开后的 H 头。"""
    prompt = torch.randint(0, 256, (2, 12))
    actual_by_kv: dict[int, int] = {}

    for n_kv in (4, 2, 1):
        model = _make_model(n_heads=4, n_kv_heads=n_kv)
        with torch.no_grad():
            _, cache = model(prompt, past_kv=None, use_cache=True)
        assert cache is not None
        assert cache.layers[0][0].shape[1] == n_kv
        expected = model.cfg.theoretical_kv_bytes(batch_size=2, seq_len=12, dtype=torch.float32)
        assert cache.actual_bytes() == expected
        actual_by_kv[n_kv] = cache.actual_bytes()

    assert actual_by_kv[4] == actual_by_kv[2] * 2
    assert actual_by_kv[4] == actual_by_kv[1] * 4


def test_swiglu_parameter_parity_with_classic_ffn() -> None:
    d = 128
    classic_ffn_params = 2 * d * (4 * d)
    swiglu_d_ff = 352  # 约 8/3 * d 对齐 32 倍数
    swiglu_params = 3 * d * swiglu_d_ff
    assert abs(swiglu_params - classic_ffn_params) / classic_ffn_params < 0.05


def test_sparse_moe_routing_and_active_param_split() -> None:
    model = _make_model(use_moe=True, n_experts=4, top_k=2, moe_d_ff=128)
    acct = model.cfg.parameter_accounting()
    actual_total = sum(p.numel() for p in model.parameters())

    assert acct["total_params"] == actual_total
    assert acct["active_params"] < acct["total_params"]

    prompt = torch.randint(0, 256, (2, 8))
    toks_ref, logits_ref = model.generate_without_cache(prompt, max_new_tokens=4, return_step_logits=True)
    toks_kv, logits_kv, cache = model.generate_with_cache(prompt, max_new_tokens=4, return_step_logits=True)
    assert cache is not None
    assert torch.equal(toks_ref, toks_kv)
    max_err = max((a - b).abs().max().item() for a, b in zip(logits_ref, logits_kv, strict=True))
    assert max_err < 1e-5
    # Top-2 路由每次前向总专家调用数应严格等于 N * top_k
    assert sum(model.blocks[0].ffn.last_expert_counts) == 2 * 1 * 2
