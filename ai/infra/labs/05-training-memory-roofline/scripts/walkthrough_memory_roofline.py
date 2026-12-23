"""Lab 2 单步透视演示：打印 7B 四块显存账、Roofline 拐点判定与梯度累积/重算实测对账。"""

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


def _gb(num_bytes: int) -> str:
    return f"{num_bytes / 1e9:.2f} GB"


def main() -> None:
    print("============================================================")
    print("第 1 站：Llama-3 8B 规格单卡训练四块显存账（B=1, T=4096）")
    print("============================================================")
    llama8b = TransformerSpec(name="8B", params=8_000_000_000, n_layers=32, d_model=4096, n_heads=32)
    for label, flash, ckpt in [
        ("BF16 标准注意力（无重算）", False, False),
        ("BF16 + FlashAttention", True, False),
        ("BF16 + FlashAttention + 重算", True, True),
    ]:
        mb = estimate_training_memory(llama8b, batch_size=1, seq_len=4096, flash_attention=flash, activation_checkpointing=ckpt)
        print(
            f"  {label:<28} | 静态={_gb(mb.static_bytes)} | 激活={_gb(mb.activations_bytes)} | 合计={_gb(mb.total_bytes)}"
        )

    print("\n============================================================")
    print("第 2 站：Roofline 拐点与 GEMM vs GEMV 算术强度跳崖（A100 80GB 参考）")
    print("============================================================")
    a100 = HardwareSpec(name="A100-80GB-BF16", peak_tflops=312.0, hbm_bandwidth_gb_s=2039.0)
    print(f"硬件拐点 I_ridge = π / β = {a100.ridge_point:.1f} FLOPs/Byte")
    for label, m in [
        ("训练大批量 GEMM (M=4096)", 4096),
        ("小批量 Prefill  (M=256)", 256),
        ("单请求 Decode   (M=1, GEMV)", 1),
    ]:
        rep = analyze_gemm_roofline(m=m, n=4096, k=4096, elem_bytes=2, hw=a100)
        print(
            f"  {label:<28} | I={rep.arithmetic_intensity:7.1f} F/B | {rep.bound:<13} | 上界={rep.attainable_tflops:6.1f} TFLOPs/s"
        )

    print("\n============================================================")
    print("第 3 站：PyTorch 实测对账（16Φ 静态账 + 梯度累积 + 激活重算）")
    print("============================================================")
    model = TinyStackModel(n_layers=4, d_model=64, d_ff=256, vocab_size=64)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 64, (2, 16))
    y = torch.randint(0, 64, (2, 16))
    F.cross_entropy(model(x).view(-1, 64), y.view(-1)).backward()
    opt.step()
    stats = measured_static_state_bytes(model, opt)
    phi = sum(p.numel() for p in model.parameters())
    print(f"Tiny 模型参数量 Φ={phi:,} | 理论 FP32 静态 16Φ={16 * phi:,} B | 实测={stats['total_static_bytes']:,} B")

    g_diff, p_diff = run_grad_accum_equivalence(global_batch=8, accum_steps=4)
    print(f"梯度累积 (B=8 vs 4×2)   ：max_grad_diff={g_diff:.3e}, max_param_diff={p_diff:.3e}")

    o_diff, cg_diff = run_checkpointing_equivalence()
    print(f"激活重计算 (Std vs Ckpt)：max_out_diff={o_diff:.3e},  max_grad_diff={cg_diff:.3e}")


if __name__ == "__main__":
    main()
