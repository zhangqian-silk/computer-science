from __future__ import annotations

import torch
import torch.nn.functional as F

from training_memory_roofline import (
    HardwareSpec,
    TransformerSpec,
    analyze_gemm_roofline,
    estimate_training_memory,
    measured_static_state_bytes,
    run_checkpointing_equivalence,
    run_grad_accum_equivalence,
)
from training_memory_roofline.accounting import TinyStackModel


def test_mixed_precision_static_is_16_phi() -> None:
    """混合精度 AdamW 静态常驻状态（2Φ+2Φ+4Φ+8Φ）必须精确等于 16Φ 字节。"""
    spec = TransformerSpec(name="7B", params=7_000_000_000, n_layers=32, d_model=4096, n_heads=32)
    mb = estimate_training_memory(spec, batch_size=1, seq_len=1024, mixed_precision=True)
    assert mb.static_bytes == 16 * spec.params


def test_flash_attention_and_checkpointing_reduce_activations() -> None:
    """长序列下 FlashAttention 与 Activation Checkpointing 必须逐级压低激活显存且不改变静态账。"""
    spec = TransformerSpec(name="8B", params=8_000_000_000, n_layers=32, d_model=4096, n_heads=32)
    base = estimate_training_memory(spec, batch_size=1, seq_len=8192, flash_attention=False, activation_checkpointing=False)
    flash = estimate_training_memory(spec, batch_size=1, seq_len=8192, flash_attention=True, activation_checkpointing=False)
    ckpt = estimate_training_memory(spec, batch_size=1, seq_len=8192, flash_attention=True, activation_checkpointing=True)

    assert base.static_bytes == flash.static_bytes == ckpt.static_bytes
    assert flash.activations_bytes < base.activations_bytes * 0.55
    assert ckpt.activations_bytes < flash.activations_bytes * 0.1


def test_roofline_distinguishes_gemm_and_gemv() -> None:
    """大批量 GEMM 应落入算力受限区，单请求 Decode GEMV 应落入深度带宽受限区。"""
    hw = HardwareSpec(name="A100", peak_tflops=312.0, hbm_bandwidth_gb_s=2039.0)
    gemm = analyze_gemm_roofline(m=4096, n=4096, k=4096, elem_bytes=2, hw=hw)
    gemv = analyze_gemm_roofline(m=1, n=4096, k=4096, elem_bytes=2, hw=hw)

    assert gemm.bound == "compute-bound"
    assert gemv.bound == "memory-bound"
    assert gemv.arithmetic_intensity < 1.1


def test_measured_fp32_static_bytes_matches_16_phi() -> None:
    """PyTorch 真实模型权重 + 梯度 + AdamW(m, v) 张量字节总数必须严格等于 16Φ。"""
    model = TinyStackModel(n_layers=3, d_model=32, d_ff=128, vocab_size=64)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 64, (2, 8))
    y = torch.randint(0, 64, (2, 8))
    F.cross_entropy(model(x).view(-1, 64), y.view(-1)).backward()
    opt.step()

    phi = sum(p.numel() for p in model.parameters())
    stats = measured_static_state_bytes(model, opt)
    assert stats["weights_bytes"] == 4 * phi
    assert stats["grads_bytes"] == 4 * phi
    assert stats["optimizer_bytes"] == 8 * phi
    assert stats["total_static_bytes"] == 16 * phi


def test_gradient_accumulation_numerical_equivalence() -> None:
    """拆成 4 步微批次梯度累积必须与整批前反向产生数学等价的梯度与更新后权重。"""
    max_grad_diff, max_param_diff = run_grad_accum_equivalence(global_batch=8, accum_steps=4)
    assert max_grad_diff < 1e-5
    assert max_param_diff < 1e-5


def test_activation_checkpointing_numerical_equivalence() -> None:
    """激活重计算必须与标准前反向给出严格等价的输出与梯度。"""
    max_out_diff, max_grad_diff = run_checkpointing_equivalence()
    assert max_out_diff == 0.0
    assert max_grad_diff < 1e-6
