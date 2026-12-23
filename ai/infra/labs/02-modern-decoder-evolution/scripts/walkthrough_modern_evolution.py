"""单步透视演示：逐项量化观察现代 Decoder 升级带来的 Infra 收益。"""

from __future__ import annotations

import torch

from modern_decoder_evolution import ModernConfig, ModernDecoderLM, RotaryEmbedding, apply_rope


def main() -> None:
    torch.manual_seed(42)
    print("=" * 72)
    print("Lab 02 · 现代 Decoder 演进对照演示（RMSNorm / RoPE / GQA / SwiGLU / MoE）")
    print("=" * 72)

    # 1. RoPE 相对位置内积不变性
    rope = RotaryEmbedding(head_dim=32, max_seq_len=256)
    q = torch.randn(1, 1, 1, 32)
    k = torch.randn(1, 1, 1, 32)
    cos_m, sin_m = rope.get_cos_sin(start_pos=5, seq_len=1, device=q.device, dtype=q.dtype)
    cos_n, sin_n = rope.get_cos_sin(start_pos=17, seq_len=1, device=q.device, dtype=q.dtype)
    score_1 = (apply_rope(q, cos_m, sin_m) * apply_rope(k, cos_n, sin_n)).sum().item()

    cos_m2, sin_m2 = rope.get_cos_sin(start_pos=105, seq_len=1, device=q.device, dtype=q.dtype)
    cos_n2, sin_n2 = rope.get_cos_sin(start_pos=117, seq_len=1, device=q.device, dtype=q.dtype)
    score_2 = (apply_rope(q, cos_m2, sin_m2) * apply_rope(k, cos_n2, sin_n2)).sum().item()
    print(f"\n[1] RoPE 相对位置不变性 (pos 5 vs 17 平移 +100 -> 105 vs 117):")
    print(f"    dot(5,17) = {score_1:.6f}, dot(105,117) = {score_2:.6f}, |diff| = {abs(score_1 - score_2):.2e}")

    # 2. MHA -> GQA -> MQA 的 KV Cache 体积对比与数值等价验证
    prompt = torch.tensor([[104, 105, 33, 32, 65, 73]], dtype=torch.long)  # "hi! AI"
    print(f"\n[2] 注意力头共享压缩对比（L=4, d=128, H=4, D=32, S=16, FP32）:")
    print(f"    {'模式':<10} {'H_kv':>4} {'分组G':>5} {'实测 KV (B)':>12} {'理论 KV (B)':>12} {'压缩比':>8} {'增量误差':>10}")
    mha_bytes = None
    for name, n_kv in [("MHA", 4), ("GQA", 2), ("MQA", 1)]:
        cfg = ModernConfig(n_layers=4, d_model=128, n_heads=4, n_kv_heads=n_kv, d_ff=352)
        model = ModernDecoderLM(cfg).eval()
        toks_ref, logits_ref = model.generate_without_cache(prompt, max_new_tokens=10, return_step_logits=True)
        toks_kv, logits_kv, cache = model.generate_with_cache(prompt, max_new_tokens=10, return_step_logits=True)
        assert cache is not None and torch.equal(toks_ref, toks_kv)
        max_err = max((a - b).abs().max().item() for a, b in zip(logits_ref, logits_kv, strict=True))
        actual = cache.actual_bytes()
        theory = cfg.theoretical_kv_bytes(batch_size=1, seq_len=cache.seq_len, dtype=torch.float32)
        if mha_bytes is None:
            mha_bytes = actual
        print(
            f"    {name:<10} {n_kv:>4} {cfg.kv_group_size:>5} "
            f"{actual:>12,} {theory:>12,} {mha_bytes / actual:>7.1f}x {max_err:>10.2e}"
        )

    # 3. 经典两层 GELU vs SwiGLU 参数守恒 + 稀疏 MoE 显存/激活参数分裂
    dense_cfg = ModernConfig(n_layers=4, d_model=128, n_heads=4, n_kv_heads=2, d_ff=352, use_moe=False)
    moe_cfg = ModernConfig(
        n_layers=4, d_model=128, n_heads=4, n_kv_heads=2, use_moe=True, n_experts=4, top_k=2, moe_d_ff=256
    )
    classic_single_ffn = 2 * 128 * 512
    swiglu_single_ffn = 3 * 128 * 352
    print(f"\n[3] 单层 FFN 参数守恒：经典 GELU(4d=512) = {classic_single_ffn:,} vs SwiGLU(352) = {swiglu_single_ffn:,}")

    dense_acct = dense_cfg.parameter_accounting()
    moe_acct = moe_cfg.parameter_accounting()
    print(f"\n[4] 稠密 SwiGLU vs 稀疏 MoE（4 专家 Top-2）显存与激活算力分裂:")
    print(
        f"    稠密 SwiGLU : 总参数 = {dense_acct['total_params']:,}, "
        f"激活参数 = {dense_acct['active_params']:,} ({dense_acct['active_ratio_pct']:.1f}%)"
    )
    print(
        f"    稀疏 MoE    : 总参数 = {moe_acct['total_params']:,}, "
        f"激活参数 = {moe_acct['active_params']:,} ({moe_acct['active_ratio_pct']:.1f}%)"
    )

    moe_model = ModernDecoderLM(moe_cfg).eval()
    sample_batch = torch.randint(0, 256, (2, 12))
    with torch.no_grad():
        moe_model(sample_batch)
    first_block_counts = moe_model.blocks[0].ffn.last_expert_counts
    print(f"    Layer 0 对 24 个词元 Top-2 路由计数（共 48 次专家调用）: {first_block_counts}")


if __name__ == "__main__":
    main()
