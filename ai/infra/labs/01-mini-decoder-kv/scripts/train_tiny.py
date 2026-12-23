"""最小字节级训练闭环（基础版）：验证端到端梯度收敛与训练后 KV Cache 续写一致性。

==============================================================================
自回归语言模型是怎么训练的？（两句话讲透）
==============================================================================
1. 右移 1 位构造训练样本 (x, y) —— “用前面所有字预测下一个字”：
   假设原始文本片段是 "hello!"（6 个字节）：
     输入 x = ['h', 'e', 'l', 'l', 'o']   （位置 0..4）
     标签 y = ['e', 'l', 'l', 'o', '!']   （位置 1..5，恰好是 x 整体右移 1 格）

   一次并行前向传播，模型同时做出 5 个预测任务（靠因果掩码防偷看）：
     - 看到 "h"     -> 预测 'e'
     - 看到 "he"    -> 预测 'l'
     - 看到 "hel"   -> 预测 'l'
     - 看到 "hell"  -> 预测 'o'
     - 看到 "hello" -> 预测 '!'

2. 交叉熵损失（Cross-Entropy Loss）：
     P(y_true) = softmax(logits)[y_true]
     Loss      = -ln( P(y_true) )

   直觉校验：
     - 刚随机初始化时，模型瞎猜 256 个字节，每个概率约 1/256：
         Loss ≈ -ln(1 / 256) = ln(256) ≈ 5.545  （看脚本第 1 步输出几乎精确等于这个数！）
     - 随着梯度下降更新参数，正确字节的概率越来越接近 1.0，Loss 逐步趋近 0。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from mini_decoder_kv import MiniDecoderLM, ModelConfig, select_device, sync_device

DEFAULT_CORPUS = (
    "Causal masking guarantees that historical K and V vectors never change as new tokens arrive.\n"
    "Prefill runs matrix-matrix multiplication (GEMM) across the full prompt in parallel.\n"
    "Decode runs matrix-vector multiplication (GEMV) for one new token and scans the entire KV cache.\n"
    "Standard Multi-Head Attention gives each head its own K and V cache slots.\n"
    "LayerNorm, positional embeddings, MHA, and a two-layer GELU FFN form the classic Decoder backbone.\n"
) * 32


def load_corpus_bytes(text_file: Path | None) -> torch.Tensor:
    """将文本按 UTF-8 编成 0~255 的一维整数序列（兼容中英文与任意 Unicode）。"""
    text = text_file.read_text(encoding="utf-8") if text_file is not None else DEFAULT_CORPUS
    raw = text.encode("utf-8")
    if len(raw) < 128:
        raise ValueError("Corpus must contain at least 128 UTF-8 bytes.")
    return torch.tensor(list(raw), dtype=torch.long)


def sample_batch(
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """随机切出 batch_size 段长度为 seq_len 的连续字节，并右移 1 位得到预测目标 y。"""
    starts = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([data[i : i + seq_len] for i in starts]).to(device)          # [B, T]
    y = torch.stack([data[i + 1 : i + 1 + seq_len] for i in starts]).to(device)  # [B, T]
    return x, y


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline MiniDecoderLM on byte-level text and verify KV Cache decoding.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--text-file", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = select_device(args.device)
    data = load_corpus_bytes(args.text_file)

    cfg = ModelConfig(
        vocab_size=256,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_seq_len=max(256, args.seq_len * 2),
    )
    model = MiniDecoderLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    print(
        f"Device: {device} | Params: {n_params:,} | "
        f"Config: L={cfg.n_layers}, d={cfg.d_model}, n_heads={cfg.n_heads}, d_ff={cfg.d_ff}"
    )

    model.train()
    sync_device(device)
    t0 = time.perf_counter()
    first_loss: float | None = None
    last_loss = 0.0

    # 标准训练四步循环：前向算损失 -> 清空旧梯度 -> 反向传播求梯度 -> 优化器更新参数
    for step in range(1, args.steps + 1):
        x, y = sample_batch(data, args.batch_size, args.seq_len, device)
        logits, _ = model(x)  # 训练时一次并行算完所有位置，不需要 KV Cache

        # 将 [B, T, 256] 展平为 [B*T, 256]，与 [B*T] 的真实下一字节计算平均交叉熵损失
        loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.view(-1))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # 梯度裁剪：把全局梯度范数上限限制在 1.0，防止偶发大梯度把权重打飞
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        last_loss = loss.item()
        if first_loss is None:
            first_loss = last_loss

        if step == 1 or step % 20 == 0 or step == args.steps:
            sync_device(device)
            elapsed = time.perf_counter() - t0
            tok_per_s = (step * args.batch_size * args.seq_len) / max(elapsed, 1e-6)
            print(f"step {step:4d}/{args.steps} | loss={last_loss:.4f} | {tok_per_s:,.0f} tok/s")

    # 训练结束后，用学到的非随机权重再次核对：无 Cache 与 KV Cache 续写必须逐字完全一致
    model.eval()
    prompt_text = "Prefill runs matrix-matrix "
    prompt_ids = torch.tensor([list(prompt_text.encode("utf-8"))], dtype=torch.long, device=device)

    out_ref, logits_ref = model.generate_without_cache(prompt_ids, max_new_tokens=48, return_step_logits=True)
    out_kv, logits_kv, _ = model.generate_with_cache(prompt_ids, max_new_tokens=48, return_step_logits=True)

    max_err = max((a - b).abs().max().item() for a, b in zip(logits_ref, logits_kv, strict=True))
    exact_match = torch.equal(out_ref, out_kv)
    decoded = bytes(out_kv[0].tolist()).decode("utf-8", errors="replace")

    print("\n--- Post-training Generation Verification ---")
    print(f"Loss drop: {first_loss:.4f} -> {last_loss:.4f}")
    print(f"Exact token match (No-Cache vs KV-Cache): {exact_match} | max logits diff: {max_err:.3e}")
    print(f"Sample output:\n{decoded}")

    if not exact_match or max_err >= 1e-4:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
