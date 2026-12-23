"""基准脚本（基础版）：实测无 Cache 全量重算 vs KV Cache 增量推理的耗时曲线与字节账。

测量方法要点（同样适用于后续在 Mac M5 Pro MPS 与云端 CUDA GPU 上压测）：
  1. 先对账再计时：在计时循环外先核对两种路径每一步 logits 的最大绝对误差与 KV 字节账，
     确保加速不是以“算错结果”为代价换来的。
  2. 预热 + 中位数：先空跑 1 次 Warmup（触发算子缓存与内存池分配），再测多次取中位数消除偶发抖动。
  3. 异步设备同步：CUDA / Apple MPS 的核函数默认异步发射，计时起止点必须调用 sync_device()，
     否则测到的只是 CPU 发指令的微秒开销，而非真实计算耗时。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform
import statistics
import time

import torch

from mini_decoder_kv import MiniDecoderLM, ModelConfig, select_device, sync_device

DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass
class BenchRow:
    prompt_len: int
    gen_len: int
    no_cache_ms: float
    kv_cache_ms: float
    speedup: float
    no_cache_ms_per_tok: float
    kv_cache_ms_per_tok: float
    max_logits_diff: float
    exact_token_match: bool
    actual_kv_bytes: int
    theoretical_kv_bytes: int


def _median_ms(fn, repeats: int, device: torch.device) -> float:
    """执行 1 次预热 + repeats 次同步计时，返回中位数耗时（毫秒）。"""
    fn()
    sync_device(device)
    samples: list[float] = []
    for _ in range(repeats):
        sync_device(device)
        t0 = time.perf_counter()
        fn()
        sync_device(device)
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


@torch.no_grad()
def benchmark_length(
    model: MiniDecoderLM,
    prompt_len: int,
    gen_len: int,
    repeats: int,
    device: torch.device,
    dtype: torch.dtype,
) -> BenchRow:
    torch.manual_seed(1234)
    prompt = torch.randint(0, model.cfg.vocab_size, (1, prompt_len), device=device)

    # 1. 计时外先做数值对账与字节账核对
    toks_ref, logits_ref = model.generate_without_cache(prompt, gen_len, return_step_logits=True)
    toks_kv, logits_kv, cache = model.generate_with_cache(prompt, gen_len, return_step_logits=True)
    assert cache is not None

    max_diff = max((a.float() - b.float()).abs().max().item() for a, b in zip(logits_ref, logits_kv, strict=True))
    exact_match = bool(torch.equal(toks_ref, toks_kv))
    actual_bytes = cache.actual_bytes()
    theoretical_bytes = model.cfg.theoretical_kv_bytes(
        batch_size=1, seq_len=prompt_len + gen_len - 1, dtype=dtype
    )

    # 2. 分别测量两种生成路径的中位数耗时（关闭 logits 记录以测纯推理开销）
    no_cache_ms = _median_ms(lambda: model.generate_without_cache(prompt, gen_len), repeats, device)
    kv_cache_ms = _median_ms(lambda: model.generate_with_cache(prompt, gen_len), repeats, device)

    return BenchRow(
        prompt_len=prompt_len,
        gen_len=gen_len,
        no_cache_ms=no_cache_ms,
        kv_cache_ms=kv_cache_ms,
        speedup=no_cache_ms / max(kv_cache_ms, 1e-9),
        no_cache_ms_per_tok=no_cache_ms / gen_len,
        kv_cache_ms_per_tok=kv_cache_ms / gen_len,
        max_logits_diff=max_diff,
        exact_token_match=exact_match,
        actual_kv_bytes=actual_bytes,
        theoretical_kv_bytes=theoretical_bytes,
    )


def format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MiB"
    return f"{num_bytes / 1024:.1f} KiB"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark No-Cache vs KV-Cache decoding (baseline MHA).")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--dtype", default="float32", choices=list(DTYPE_MAP))
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--gen-lens", default="64,128,256,512")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--d-ff", type=int, default=1024)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    device = select_device(args.device)
    dtype = DTYPE_MAP[args.dtype]
    gen_lens = [int(item.strip()) for item in args.gen_lens.split(",") if item.strip()]
    max_needed = args.prompt_len + max(gen_lens) + 16

    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=256,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_seq_len=max_needed,
    )
    model = MiniDecoderLM(cfg).to(device=device, dtype=dtype)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    print(
        f"Host: {platform.system()} {platform.machine()} | PyTorch {torch.__version__} | "
        f"Device: {device} | Dtype: {args.dtype}"
    )
    print(
        f"Model: {n_params:,} params "
        f"(L={cfg.n_layers}, d={cfg.d_model}, n_heads={cfg.n_heads}, D={cfg.head_dim}, d_ff={cfg.d_ff})\n"
    )

    print("| 生成长度 | 无 Cache (ms) | KV Cache (ms) | 加速比 | Max Logits Diff | 实际 KV 体积 | 理论公式核对 |", flush=True)
    print("| ---: | ---: | ---: | ---: | ---: | ---: | :---: |", flush=True)
    rows: list[BenchRow] = []
    for gen_len in gen_lens:
        row = benchmark_length(model, args.prompt_len, gen_len, args.repeats, device, dtype)
        rows.append(row)
        match_flag = "相等" if row.actual_kv_bytes == row.theoretical_kv_bytes else "不等"
        print(
            f"| {row.gen_len} | {row.no_cache_ms:.1f} | {row.kv_cache_ms:.1f} | "
            f"{row.speedup:.2f}x | {row.max_logits_diff:.2e} | "
            f"{format_bytes(row.actual_kv_bytes)} | {match_flag} |",
            flush=True,
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "device": str(device),
                "dtype": args.dtype,
                "params": n_params,
                "config": asdict(cfg),
            },
            "results": [asdict(row) for row in rows],
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved benchmark JSON to {args.json_out}")


if __name__ == "__main__":
    main()
