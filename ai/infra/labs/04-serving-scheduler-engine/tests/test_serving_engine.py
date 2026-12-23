from __future__ import annotations

import torch

from serving_scheduler_engine import (
    JsonStatusFSM,
    RadixPrefixCache,
    RequestSpec,
    apply_temperature_topk_topp,
    expected_accepted_tokens,
    sample_next_token,
    simulate_serving,
    speculative_verify_step,
)


def test_chunked_prefill_cuts_itl_spike_vs_continuous() -> None:
    """突发长 Prompt 插入时，Chunked Prefill 的最大 ITL 尖刺必须显著低于纯 Continuous Batching。"""
    workload = [
        RequestSpec(1, arrival_ms=0, prompt_len=64, output_len=50),
        RequestSpec(2, arrival_ms=50, prompt_len=2048, output_len=16),
    ]
    cont = simulate_serving(workload, mode="continuous", token_budget=256)
    chunked = simulate_serving(workload, mode="chunked_prefill", token_budget=256)

    assert cont.completed == chunked.completed == 2
    assert chunked.max_itl_ms < cont.max_itl_ms * 0.4


def test_continuous_beats_static_on_mixed_output_lengths() -> None:
    """长短输出混排时，Continuous Batching 吞吐与耗时应显著优于 Static Batching。"""
    workload = [
        RequestSpec(1, arrival_ms=0, prompt_len=32, output_len=10),
        RequestSpec(2, arrival_ms=0, prompt_len=32, output_len=120),
        RequestSpec(3, arrival_ms=20, prompt_len=32, output_len=12),
        RequestSpec(4, arrival_ms=20, prompt_len=32, output_len=12),
        RequestSpec(5, arrival_ms=40, prompt_len=32, output_len=12),
    ]
    static = simulate_serving(workload, mode="static", max_batch_size=2)
    cont = simulate_serving(workload, mode="continuous", max_batch_size=2)
    assert cont.throughput_tok_s > static.throughput_tok_s * 1.2


def test_kv_pressure_triggers_preemption_and_recovers_all_requests() -> None:
    """在极紧 KV 显存预算下，调度器应正确触发抢占重算并最终完成全部请求。"""
    workload = [
        RequestSpec(1, arrival_ms=0, prompt_len=40, output_len=30),
        RequestSpec(2, arrival_ms=0, prompt_len=40, output_len=30),
        RequestSpec(3, arrival_ms=0, prompt_len=40, output_len=30),
    ]
    m = simulate_serving(workload, mode="chunked_prefill", max_batch_size=3, token_budget=64, max_kv_tokens=110)
    assert m.completed == 3
    assert m.preemptions >= 1


def test_radix_cache_split_lock_and_lru_eviction() -> None:
    """验证 RadixPrefixCache 边分裂、前缀精确命中、活跃路径锁定不被驱逐与 LRU 回收。"""
    cache = RadixPrefixCache(capacity_tokens=20)
    h1, n1 = cache.insert([1, 2, 3, 4, 5, 6, 7, 8])
    assert h1 == 0 and cache.cached_tokens == 8

    # 共享前 4 个词元：触发边分裂，命中 4，新增 4（总计 12）
    h2, n2 = cache.insert([1, 2, 3, 4, 9, 10, 11, 12])
    assert h2 == 4 and cache.cached_tokens == 12

    # 锁定 n2，再插入 12 个无关词元（总需 24 > 20），应只驱逐未锁定的 n1 尾叶（长度 4）
    cache.lock(n2)
    h3, _ = cache.insert(list(range(100, 112)))
    assert h3 == 0
    assert cache.cached_tokens <= 20
    # 锁定路径 n2 依然 100% 完整命中
    matched_n2, _ = cache.match_prefix([1, 2, 3, 4, 9, 10, 11, 12])
    assert matched_n2 == 8
    cache.unlock(n2)


def test_speculative_decoding_is_mathematically_unbiased() -> None:
    """蒙特卡洛统计检验：投机拒绝采样输出分布必须与目标模型分布 p 严格一致。"""
    p = torch.tensor([0.12, 0.48, 0.25, 0.15])
    q = torch.tensor([0.35, 0.20, 0.30, 0.15])
    gen = torch.Generator().manual_seed(99)
    counts = torch.zeros(4)
    n_trials = 15_000
    for _ in range(n_trials):
        tok = int(torch.multinomial(q, 1, generator=gen).item())
        out = speculative_verify_step([tok], [q], [p, p], generator=gen)
        counts[out[0]] += 1
    empirical = counts / n_trials
    assert (empirical - p).abs().max().item() < 0.015
    assert abs(expected_accepted_tokens(0.5, 3) - 1.875) < 1e-9


def test_sampling_topk_topp_and_constrained_fsm() -> None:
    # 1. 验证 Top-k / Top-p 严格截断低概率尾部
    logits = torch.tensor([10.0, 2.0, -1.0, -5.0, -8.0])
    filtered = apply_temperature_topk_topp(logits, temperature=1.0, top_k=2, top_p=0.9)
    assert torch.isfinite(filtered[0])
    assert torch.isinf(filtered[2]) and filtered[2] < 0

    # 2. 验证 FSM 即使面对极端误导性 logits，也严格保证输出合法 JSON
    gen = torch.Generator().manual_seed(99)
    for prefer_true in (True, False):
        fsm = JsonStatusFSM()
        assert fsm.compressed_jump() == b'{"ok":'
        mask = fsm.allowed_byte_mask()
        # 故意把非法字节 'X' 设成极高分，验证掩码 100% 阻断
        adversarial_logits = torch.full((256,), -10.0)
        adversarial_logits[ord("X")] = 1000.0
        adversarial_logits[ord("t" if prefer_true else "f")] = 5.0
        picked = sample_next_token(adversarial_logits, temperature=0.0, allowed_mask=mask, generator=gen)
        fsm.step(picked)
        fsm.compressed_jump()
        assert fsm.is_done
        expected = b'{"ok":true}' if prefer_true else b'{"ok":false}'
        assert bytes(fsm.generated) == expected
