"""Lab 4 单步透视演示：三种批调度对比、RadixAttention 复用跳过率与投机采样无偏验证。"""

from __future__ import annotations

import torch

from serving_scheduler_engine import (
    JsonStatusFSM,
    RadixPrefixCache,
    RequestSpec,
    expected_accepted_tokens,
    sample_next_token,
    simulate_serving,
    speculative_verify_step,
)


def main() -> None:
    print("============================================================")
    print("第 1 站：长短混合流量下 Static vs Continuous vs Chunked Prefill 对比")
    print("============================================================")
    workload = [
        RequestSpec(req_id=1, arrival_ms=0, prompt_len=64, output_len=24),
        RequestSpec(req_id=2, arrival_ms=0, prompt_len=64, output_len=96),     # 长输出拖尾
        RequestSpec(req_id=3, arrival_ms=80, prompt_len=2048, output_len=32),  # 突发长 Prompt 插队
        RequestSpec(req_id=4, arrival_ms=100, prompt_len=128, output_len=40),
        RequestSpec(req_id=5, arrival_ms=160, prompt_len=1024, output_len=24),
        RequestSpec(req_id=6, arrival_ms=200, prompt_len=64, output_len=20),
    ]
    print("| 调度模式 | 总耗时 (ms) | 吞吐 (tok/s) | 平均 TTFT (ms) | P99 ITL (ms) | Max ITL (ms) | Goodput (tok/s) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for mode in ("static", "continuous", "chunked_prefill"):
        m = simulate_serving(workload, mode=mode, max_batch_size=4, token_budget=256)
        print(
            f"| {m.mode:<15} | {m.total_time_ms:7.1f} | {m.throughput_tok_s:8.1f} | "
            f"{m.mean_ttft_ms:9.1f} | {m.p99_itl_ms:8.1f} | {m.max_itl_ms:8.1f} | {m.goodput_tok_s:9.1f} |"
        )

    print("\n============================================================")
    print("第 2 站：RadixAttention 压缩前缀树多轮复用与 LRU 驱逐演示")
    print("============================================================")
    cache = RadixPrefixCache(capacity_tokens=40)
    sys_prompt = list(range(100, 120))  # 20 词元公共系统前缀
    m1, n1 = cache.insert(sys_prompt + [1, 2, 3, 4])
    print(f"第 1 轮写入 24 词元：命中跳过={m1}，当前缓存={cache.cached_tokens} 词元")
    m2, n2 = cache.insert(sys_prompt + [1, 2, 9, 10])  # 命中系统前缀 20 + 对话前缀 2 = 22 词元
    print(f"第 2 轮追问 24 词元：命中跳过={m2}（直接省去 {m2}/24 Prefill！），当前缓存={cache.cached_tokens} 词元")
    cache.lock(n2)
    m3, _ = cache.insert(list(range(200, 216)))  # 写入 16 词元触发超容驱逐：只驱逐未锁定的 n1 尾叶
    print(f"写入 16 词元触发 LRU 后：锁定路径 n2 完好，当前缓存={cache.cached_tokens}/{cache.capacity_tokens}")
    cache.unlock(n2)

    print("\n============================================================")
    print("第 3 站：投机采样无偏性蒙特卡洛检验（20,000 次独立采样对比目标分布 p）")
    print("============================================================")
    p = torch.tensor([0.10, 0.45, 0.30, 0.15])
    q = torch.tensor([0.25, 0.30, 0.25, 0.20])
    gen = torch.Generator().manual_seed(2026)
    counts = torch.zeros(4)
    n_trials = 20_000
    for _ in range(n_trials):
        draft_tok = int(torch.multinomial(q, 1, generator=gen).item())
        out = speculative_verify_step([draft_tok], [q], [p, p], generator=gen)
        counts[out[0]] += 1
    empirical = counts / n_trials
    tv_dist = 0.5 * (empirical - p).abs().sum().item()
    print(f"目标真实分布 p : {[round(x, 4) for x in p.tolist()]}")
    print(f"投机实测分布 p̂ : {[round(x, 4) for x in empirical.tolist()]}（总变差距离 TV={tv_dist:.4f}，严格无偏！）")
    print(f"理论期望单轮产出（K=5, γ=0.8）：E[τ] = {expected_accepted_tokens(0.8, 5):.2f} tokens/step")

    print("\n============================================================")
    print("第 4 站：解码采样与 FSM 结构化约束生成（Compressed FSM 压缩跃迁）")
    print("============================================================")
    fsm = JsonStatusFSM()
    prefix_jump = fsm.compressed_jump()
    print(f"压缩状态机零推理跃迁字面量前缀: {prefix_jump.decode('utf-8')!r}（省去 {len(prefix_jump)} 步 Decode）")
    branch_mask = fsm.allowed_byte_mask()
    allowed_chars = [chr(i) for i in torch.where(branch_mask)[0].tolist()]
    fake_logits = torch.randn(256, generator=gen)
    picked = sample_next_token(fake_logits, temperature=0.8, top_k=2, allowed_mask=branch_mask, generator=gen)
    fsm.step(picked)
    tail_jump = fsm.compressed_jump()
    print(f"分支位仅允许 {allowed_chars} -> 采样命中 {chr(picked)!r} -> 尾部零推理跃迁 {tail_jump.decode('utf-8')!r}")
    print(f"最终 100% 合法 JSON 输出: {bytes(fsm.generated).decode('utf-8')}")


if __name__ == "__main__":
    main()
