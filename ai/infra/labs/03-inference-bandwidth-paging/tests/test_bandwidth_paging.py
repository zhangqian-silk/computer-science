from __future__ import annotations

import random

import torch

from inference_bandwidth_paging import (
    PagedKVAllocator,
    PagedKVPool,
    critical_batch_size,
    decode_tokens_per_sec_ceiling,
    dequantize_groupwise,
    effective_bits_per_weight,
    paged_attention_single_query,
    quantize_groupwise,
    smoothquant_migrate,
)


def test_bandwidth_ceiling_and_effective_bits() -> None:
    """权重压低 3.5× 时，带宽受限区单请求生成极速应同步提升 3.5×。"""
    t_fp16 = decode_tokens_per_sec_ceiling(200.0, weight_bytes=14e9)
    t_4bit = decode_tokens_per_sec_ceiling(200.0, weight_bytes=4e9)
    assert abs((t_4bit / t_fp16) - 3.5) < 1e-6
    assert abs(effective_bits_per_weight(4, 128) - 4.125) < 1e-9
    assert critical_batch_size(312.0, 2039.0, 2.0) > 150.0


def test_smoothquant_is_exact_and_reduces_w8a8_outlier_error() -> None:
    """SmoothQuant 缩放本身数学严格等价，且在 100× 激活离群值下大幅降低 W8A8 量化误差。"""
    torch.manual_seed(42)
    x = torch.randn(32, 128)
    x[:, 5] *= 100.0
    w = torch.randn(128, 64) * 0.1
    y_ref = x @ w

    xs, ws, _ = smoothquant_migrate(x, w, alpha=0.5)
    assert (y_ref - xs @ ws).abs().max().item() < 1e-4

    y_naive = dequantize_groupwise(quantize_groupwise(x, 8, 128)) @ dequantize_groupwise(
        quantize_groupwise(w.T, 8, 128)
    ).T
    y_smooth = dequantize_groupwise(quantize_groupwise(xs, 8, 128)) @ dequantize_groupwise(
        quantize_groupwise(ws.T, 8, 128)
    ).T
    assert (y_ref - y_smooth).abs().mean().item() < (y_ref - y_naive).abs().mean().item() * 0.35


def test_paged_attention_matches_dense_and_isolates_cow() -> None:
    """验证离散物理块间接寻址与连续注意力数值等价，且 Fork 后写入触发 COW 不污染源序列。"""
    torch.manual_seed(7)
    pool = PagedKVPool(num_blocks=12, block_size=4, n_kv_heads=2, head_dim=8)
    alloc = PagedKVAllocator(num_blocks=12, block_size=4, pool=pool)

    assert alloc.allocate_sequence(1, prompt_len=6)
    k1 = torch.randn(2, 6, 8)
    v1 = torch.randn(2, 6, 8)
    alloc.write_prompt_kv(1, k1, v1)

    alloc.fork_sequence(1, 2)
    old_tail = alloc.sequences[1].block_table[-1]
    assert alloc.refcount[old_tail] == 2

    k_new2, v_new2 = torch.randn(2, 8), torch.randn(2, 8)
    assert alloc.append_token(2, k_new2, v_new2)
    # COW 触发：序列 2 获得新尾块，原尾块引用计数降回 1
    assert alloc.sequences[2].block_table[-1] != old_tail
    assert alloc.sequences[1].block_table[-1] == old_tail
    assert alloc.refcount[old_tail] == 1

    # 对账序列 1（未被污染）与序列 2（包含新 token）的 PagedAttention 输出
    q = torch.randn(2, 8)
    out1_paged = paged_attention_single_query(q, pool, alloc.sequences[1].block_table, 6)
    out1_dense = torch.einsum("hs,hsd->hd", torch.softmax(torch.einsum("hd,hsd->hs", q, k1) * 8**-0.5, -1), v1)
    assert (out1_paged - out1_dense).abs().max().item() < 1e-6

    k2 = torch.cat([k1, k_new2[:, None, :]], dim=1)
    v2 = torch.cat([v1, v_new2[:, None, :]], dim=1)
    out2_paged = paged_attention_single_query(q, pool, alloc.sequences[2].block_table, 7)
    out2_dense = torch.einsum("hs,hsd->hd", torch.softmax(torch.einsum("hd,hsd->hs", q, k2) * 8**-0.5, -1), v2)
    assert (out2_paged - out2_dense).abs().max().item() < 1e-6

    # 幂等释放与回收验证
    alloc.release_sequence(2)
    alloc.release_sequence(2)  # 重复释放不崩溃、不双倍回收
    alloc.release_sequence(1)
    alloc.assert_invariants()
    assert len(alloc.free_blocks) == 12


def test_paged_allocator_randomized_stress_invariants() -> None:
    """500 步随机故障注入压力测试（准入/追加/分叉/释放/OOM），每步断言块数守恒与原子性。"""
    rng = random.Random(2026)
    alloc = PagedKVAllocator(num_blocks=20, block_size=4)
    next_id = 1

    for _ in range(500):
        op = rng.choices(["admit", "append", "fork", "release"], weights=[3, 5, 2, 3])[0]
        if op == "admit":
            before_free = len(alloc.free_blocks)
            ok = alloc.allocate_sequence(next_id, prompt_len=rng.randint(1, 14))
            if ok:
                next_id += 1
            else:
                # OOM 原子拒绝：不能泄露哪怕 1 个块
                assert len(alloc.free_blocks) == before_free
        elif op == "append" and alloc.sequences:
            sid = rng.choice(list(alloc.sequences))
            alloc.append_token(sid)
        elif op == "fork" and alloc.sequences:
            src = rng.choice(list(alloc.sequences))
            alloc.fork_sequence(src, next_id)
            next_id += 1
        elif op == "release" and alloc.sequences:
            sid = rng.choice(list(alloc.sequences))
            alloc.release_sequence(sid)
            alloc.release_sequence(sid)  # 顺便测试幂等性
        alloc.assert_invariants()

    for sid in list(alloc.sequences):
        alloc.release_sequence(sid)
    alloc.assert_invariants()
    assert len(alloc.free_blocks) == 20
