"""结构与数值不变量测试套件：检验手写 Transformer 与 KV Cache 是否存在隐蔽 Bug。

写大模型推理代码时，最危险的 Bug 往往不会报形状错误（Shape Error），而是静默算错数值。
下面 6 组测试专门针对最常见的 6 类隐蔽故障设计：
  1. test_causal_invariance               : 抓“未来信息泄漏”（因果掩码写错或方向反了）
  2. test_batch_independence              : 抓“跨样本串扰”（view/transpose 轴号写错）
  3. test_kv_cache_numerical_equivalence  : 抓“缓存拼接/切片漂移”（长步生成逐步误差核对）
  4. test_chunked_prefill_equivalence     : 抓“分块预填充掩码偏移错误”（past_len 未计入 q_pos）
  5. test_missing_position_offset_breaks  : 反面演示“Decode 漏传位置偏移”为什么会瞬间毁掉输出
  6. test_kv_cache_memory_accounting      : 核对实际显存/内存占用与公式 2*L*B*S*H*D*b 逐字节一致
"""

from __future__ import annotations

import pytest
import torch

from mini_decoder_kv import MiniDecoderLM, ModelConfig


def _make_model(
    n_heads: int = 4,
    n_layers: int = 2,
    d_model: int = 64,
    d_ff: int = 256,
    max_seq_len: int = 512,
) -> MiniDecoderLM:
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=256,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        max_seq_len=max_seq_len,
    )
    model = MiniDecoderLM(cfg)
    model.eval()
    return model


@torch.no_grad()
def test_causal_invariance() -> None:
    """【不变量 1 · 因果性】修改位置 t+1 之后的字节，位置 0..t 的输出误差必须严格为 0.0。

    验证方法：
      seq_a = [x_0, ..., x_15,  x_16, ..., x_31]
      seq_b = [x_0, ..., x_15,  已篡改的未来字节 ]
    若因果掩码严密，则 seq_a 与 seq_b 在前 16 个位置的输出必须比特级完全一致。
    """
    model = _make_model()
    torch.manual_seed(101)
    seq_a = torch.randint(0, model.cfg.vocab_size, (2, 32))
    seq_b = seq_a.clone()

    cutoff = 15
    seq_b[:, cutoff + 1 :] = (seq_b[:, cutoff + 1 :] + 37) % model.cfg.vocab_size

    logits_a, _ = model(seq_a)
    logits_b, _ = model(seq_b)

    max_diff = (logits_a[:, : cutoff + 1, :] - logits_b[:, : cutoff + 1, :]).abs().max().item()
    assert max_diff == 0.0, f"Future tokens leaked into positions 0..{cutoff}: max_diff={max_diff}"

    # 反向健全检查：被篡改的未来位置确实应该发生变化（防止模型变成常函数）
    future_diff = (logits_a[:, cutoff + 1 :, :] - logits_b[:, cutoff + 1 :, :]).abs().max().item()
    assert future_diff > 1e-3


@torch.no_grad()
def test_batch_independence() -> None:
    """【不变量 2 · 批次独立性】同一 batch 内互换第 0 条与第 1 条句子，输出必须严格对应互换。

    如果在 LayerNorm 归一化轴、reshape 或广播时误把 batch 维混进去，这个测试会立刻抓出来。
    """
    model = _make_model()
    torch.manual_seed(202)
    batch = torch.randint(0, model.cfg.vocab_size, (2, 24))
    swapped = batch[[1, 0]]

    out_orig, _ = model(batch)
    out_swapped, _ = model(swapped)

    max_diff = (out_orig[[1, 0]] - out_swapped).abs().max().item()
    assert max_diff < 1e-6, f"Cross-sample interference detected: max_diff={max_diff}"


@pytest.mark.parametrize("max_new_tokens", [64, 256])
@torch.no_grad()
def test_kv_cache_numerical_equivalence(max_new_tokens: int) -> None:
    """【不变量 3 · KV Cache 数值等价】增量缓存生成 64 / 256 步，每步 logits 必须贴合全量重算。

    注意：不能只看“生成的文字差不多”，而必须直接比对每一步 256 维 logits 的最大绝对误差（FP32 < 1e-5）。
    """
    model = _make_model(max_seq_len=512)
    torch.manual_seed(303)
    prompt = torch.randint(0, model.cfg.vocab_size, (2, 16))

    toks_ref, logits_ref = model.generate_without_cache(
        prompt, max_new_tokens=max_new_tokens, return_step_logits=True
    )
    toks_kv, logits_kv, cache = model.generate_with_cache(
        prompt, max_new_tokens=max_new_tokens, return_step_logits=True
    )

    assert torch.equal(toks_ref, toks_kv), "Greedy token sequences diverged between full and cached paths"
    max_abs_err = max((a - b).abs().max().item() for a, b in zip(logits_ref, logits_kv, strict=True))
    assert max_abs_err < 1e-5, f"Step logits diverged: max_abs_err={max_abs_err:.3e}"
    assert cache is not None
    # 缓存里装的是所有进入过 forward 的字：提示词 (16) + 后续 (max_new_tokens - 1) 个增量输入
    assert cache.seq_len == prompt.shape[1] + max_new_tokens - 1


@torch.no_grad()
def test_chunked_prefill_equivalence() -> None:
    """【不变量 4 · 分块 Prefill 等价性】把 24 字拆成 9 + 8 + 7 三段依次输入，结果等价于一次算完。

    现代推理引擎（vLLM / SGLang）的 Chunked Prefill 依赖的就是这条性质：
    当 past_kv 非空且本次新输入 T > 1 时，因果掩码的 query 位置必须加上 past_len 偏移。
    """
    model = _make_model()
    torch.manual_seed(404)
    tokens = torch.randint(0, model.cfg.vocab_size, (2, 24))

    logits_full, _ = model(tokens, use_cache=False)

    logits_c1, cache = model(tokens[:, :9], past_kv=None, use_cache=True)
    logits_c2, cache = model(tokens[:, 9:17], past_kv=cache, use_cache=True)
    logits_c3, cache = model(tokens[:, 17:], past_kv=cache, use_cache=True)
    logits_chunked = torch.cat([logits_c1, logits_c2, logits_c3], dim=1)

    max_diff = (logits_full - logits_chunked).abs().max().item()
    assert max_diff < 1e-5, f"Chunked prefill diverged from full prefill: max_diff={max_diff:.3e}"
    assert cache is not None and cache.seq_len == 24


@torch.no_grad()
def test_missing_position_offset_breaks_equivalence() -> None:
    """【反面教材 5 · 漏传位置偏移】Decode 时若误把第 16 号新字当成位置 0 查表，输出立刻跑偏。"""
    model = _make_model()
    torch.manual_seed(505)
    tokens = torch.randint(0, model.cfg.vocab_size, (1, 17))

    logits_full, _ = model(tokens)
    _, cache = model(tokens[:, :16], use_cache=True)

    logits_correct, _ = model(tokens[:, 16:17], past_kv=cache, use_cache=True)
    logits_buggy, _ = model(tokens[:, 16:17], past_kv=cache, use_cache=True, pos_offset=0)

    err_correct = (logits_full[:, -1, :] - logits_correct[:, -1, :]).abs().max().item()
    err_buggy = (logits_full[:, -1, :] - logits_buggy[:, -1, :]).abs().max().item()

    assert err_correct < 1e-5
    assert err_buggy > 1e-3 and err_buggy > err_correct * 1000, (
        f"Expected buggy pos_offset=0 to break logits, got err_correct={err_correct:.3e}, err_buggy={err_buggy:.3e}"
    )


@pytest.mark.parametrize("n_heads", [2, 4, 8])
@torch.no_grad()
def test_kv_cache_memory_accounting(n_heads: int) -> None:
    """【不变量 6 · 缓存字节账】实际张量字节数必须逐字节等于公式 2 * L * B * S * H * D * b。"""
    batch_size = 2
    seq_len = 48
    model = _make_model(n_heads=n_heads, n_layers=3, d_model=64)
    tokens = torch.randint(0, model.cfg.vocab_size, (batch_size, seq_len))

    _, cache = model(tokens, use_cache=True)
    assert cache is not None
    assert cache.actual_bytes() == model.cfg.theoretical_kv_bytes(batch_size, seq_len, torch.float32)
