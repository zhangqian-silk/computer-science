"""Lab 4 模块 A：迷你在线推理调度器（Static / Continuous / Chunked Prefill + 抢占）。

用同一套简洁时间模型对照三种主流批调度范式：
  单轮迭代耗时模型：step_ms = base_overhead_ms + ms_per_token * batched_tokens
  - Static Batching     : 整批按最长输出对齐，短请求完成后空跑占槽，新请求必须等整批清空；
  - Continuous Batching : 迭代级即时插队，但新请求长 Prefill 完整占满整轮，拉高同批 Decode 的 ITL 尖刺；
  - Chunked Prefill     : 将长 Prefill 按每轮 token 预算 (token_budget) 切片与 Decode 混批，锁死最大单步 ITL；
  - KV 显存压力与抢占   : 当活跃请求总词元超出 max_kv_tokens 时，驱逐最新入队请求回等待队列（Recomputation）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import statistics


@dataclass(frozen=True)
class RequestSpec:
    req_id: int
    arrival_ms: float
    prompt_len: int
    output_len: int


@dataclass
class _ReqState:
    spec: RequestSpec
    prefilled: int = 0
    generated: int = 0
    first_token_ms: float | None = None
    finish_ms: float | None = None
    last_token_ms: float | None = None
    itls: list[float] = field(default_factory=list)
    preemptions: int = 0

    @property
    def total_kv(self) -> int:
        return self.prefilled + self.generated

    @property
    def done(self) -> bool:
        return self.generated >= self.spec.output_len


@dataclass(frozen=True)
class ServingMetrics:
    mode: str
    completed: int
    total_time_ms: float
    throughput_tok_s: float
    mean_ttft_ms: float
    p99_itl_ms: float
    max_itl_ms: float
    goodput_tok_s: float
    preemptions: int


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def simulate_serving(
    requests: list[RequestSpec],
    mode: str,
    max_batch_size: int = 4,
    token_budget: int = 256,
    max_kv_tokens: int = 8192,
    base_step_ms: float = 12.0,
    ms_per_token: float = 0.08,
    ttft_slo_ms: float = 500.0,
    tpot_slo_ms: float = 40.0,
) -> ServingMetrics:
    """在固定请求到达轨迹上模拟三种调度器并输出 TTFT / P99 ITL / Goodput 指标。"""
    if mode not in {"static", "continuous", "chunked_prefill"}:
        raise ValueError(f"Unsupported mode: {mode}")

    pending = sorted((_ReqState(r) for r in requests), key=lambda s: (s.spec.arrival_ms, s.spec.req_id))
    waiting: list[_ReqState] = []
    running: list[_ReqState] = []
    finished: list[_ReqState] = []

    now = 0.0
    total_preemptions = 0

    def _admit_arrivals() -> None:
        while pending and pending[0].spec.arrival_ms <= now:
            waiting.append(pending.pop(0))

    def _active_kv() -> int:
        return sum(r.total_kv for r in running)

    while pending or waiting or running:
        _admit_arrivals()
        if not waiting and not running and pending:
            now = pending[0].spec.arrival_ms
            _admit_arrivals()

        if mode == "static":
            # 静态批处理：仅在当前整批全部结束后才拉入下一批
            if not running and waiting:
                while waiting and len(running) < max_batch_size:
                    cand = waiting[0]
                    if running and _active_kv() + cand.spec.prompt_len + cand.spec.output_len > max_kv_tokens:
                        break
                    running.append(waiting.pop(0))
            if not running:
                break

            # 静态批第一轮做全量 Prefill，随后同步 Decode 直到最长输出完成
            needs_prefill = [r for r in running if r.prefilled < r.spec.prompt_len]
            if needs_prefill:
                batch_toks = sum(r.spec.prompt_len for r in needs_prefill)
                now += base_step_ms + ms_per_token * batch_toks
                for r in needs_prefill:
                    r.prefilled = r.spec.prompt_len
                    r.generated = 1
                    r.first_token_ms = now
                    r.last_token_ms = now
                    if r.done:
                        r.finish_ms = now
            else:
                # 短请求虽然 done，但在静态批里仍占槽空跑直到整批结束
                now += base_step_ms + ms_per_token * len(running)
                for r in running:
                    if not r.done:
                        r.generated += 1
                        assert r.last_token_ms is not None
                        r.itls.append(now - r.last_token_ms)
                        r.last_token_ms = now
                        if r.done:
                            r.finish_ms = now
            if all(r.done for r in running):
                finished.extend(running)
                running.clear()
            continue

        # Continuous Batching 与 Chunked Prefill：每轮先尝试准入，再检查 KV 压力决定是否抢占
        while waiting and len(running) < max_batch_size:
            cand = waiting[0]
            first_chunk = cand.spec.prompt_len if mode == "continuous" else min(cand.spec.prompt_len, token_budget)
            if _active_kv() + first_chunk <= max_kv_tokens:
                running.append(waiting.pop(0))
            else:
                break

        # 显存压力抢占（Recomputation）：活跃 Decode 每步增长 1 token，超限时逐出最新入队请求
        while len(running) > 1 and _active_kv() + len(running) > max_kv_tokens:
            victim = running.pop()
            victim.prefilled = 0
            victim.generated = 0
            victim.first_token_ms = None
            victim.last_token_ms = None
            victim.itls.clear()
            victim.preemptions += 1
            total_preemptions += 1
            waiting.insert(0, victim)

        if mode == "continuous":
            # 连续批处理：尚未 Prefill 的请求必须一口气跑完整个 Prompt，阻塞同批 Decode
            prefill_reqs = [r for r in running if r.prefilled < r.spec.prompt_len]
            decode_reqs = [r for r in running if r.prefilled >= r.spec.prompt_len and not r.done]
            step_toks = sum(r.spec.prompt_len - r.prefilled for r in prefill_reqs) + len(decode_reqs)
            now += base_step_ms + ms_per_token * step_toks

            for r in prefill_reqs:
                r.prefilled = r.spec.prompt_len
                r.generated += 1
                r.first_token_ms = now
                r.last_token_ms = now
            for r in decode_reqs:
                r.generated += 1
                assert r.last_token_ms is not None
                r.itls.append(now - r.last_token_ms)
                r.last_token_ms = now
        else:
            # Chunked Prefill：优先保障全部活跃 Decode（每条仅占 1 token），剩余 token_budget 分给 Prefill 切片
            decode_reqs = [r for r in running if r.prefilled >= r.spec.prompt_len and not r.done]
            prefill_reqs = [r for r in running if r.prefilled < r.spec.prompt_len]

            budget_left = max(1, token_budget - len(decode_reqs))
            prefill_plan: list[tuple[_ReqState, int]] = []
            for r in prefill_reqs:
                if budget_left <= 0:
                    break
                take = min(r.spec.prompt_len - r.prefilled, budget_left)
                prefill_plan.append((r, take))
                budget_left -= take

            step_toks = len(decode_reqs) + sum(take for _, take in prefill_plan)
            now += base_step_ms + ms_per_token * step_toks

            for r in decode_reqs:
                r.generated += 1
                assert r.last_token_ms is not None
                r.itls.append(now - r.last_token_ms)
                r.last_token_ms = now
            for r, take in prefill_plan:
                r.prefilled += take
                if r.prefilled >= r.spec.prompt_len:
                    r.generated += 1
                    r.first_token_ms = now
                    r.last_token_ms = now

        # 即时清理已完结请求并释放其 KV
        still_running: list[_ReqState] = []
        for r in running:
            if r.done:
                r.finish_ms = now
                finished.append(r)
            else:
                still_running.append(r)
        running = still_running

    ttfts = [r.first_token_ms - r.spec.arrival_ms for r in finished if r.first_token_ms is not None]
    all_itls = [itl for r in finished for itl in r.itls]
    total_out = sum(r.spec.output_len for r in finished)
    span_s = max(now / 1000.0, 1e-6)

    good_out = 0
    for r in finished:
        assert r.first_token_ms is not None
        req_ttft = r.first_token_ms - r.spec.arrival_ms
        req_tpot = statistics.mean(r.itls) if r.itls else 0.0
        if req_ttft <= ttft_slo_ms and req_tpot <= tpot_slo_ms:
            good_out += r.spec.output_len

    return ServingMetrics(
        mode=mode,
        completed=len(finished),
        total_time_ms=now,
        throughput_tok_s=total_out / span_s,
        mean_ttft_ms=statistics.mean(ttfts) if ttfts else 0.0,
        p99_itl_ms=_percentile(all_itls, 99.0),
        max_itl_ms=max(all_itls) if all_itls else 0.0,
        goodput_tok_s=good_out / span_s,
        preemptions=total_preemptions,
    )
