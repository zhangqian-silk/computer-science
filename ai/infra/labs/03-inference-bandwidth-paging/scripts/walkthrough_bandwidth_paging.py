"""Lab 3 单步透视演示：带宽上界、SmoothQuant 离群值压降、PagedAttention 碎片与等价对账。"""

from __future__ import annotations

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


def main() -> None:
    print("============================================================")
    print("第 1 站：单请求 Decode 带宽物理上界与临界批大小 B*")
    print("============================================================")
    bw = 200.0  # 例如 200 GB/s 级别桌面/统一内存设备有效带宽
    fp16_ceiling = decode_tokens_per_sec_ceiling(bw, weight_bytes=14e9)
    int4_ceiling = decode_tokens_per_sec_ceiling(bw, weight_bytes=4e9)
    print(f"7B 权重在 β=200 GB/s 下：FP16(14GB) 上界={fp16_ceiling:.1f} tok/s | 4-bit(4GB) 上界={int4_ceiling:.1f} tok/s")
    print(f"4-bit 分组量化 (g=128) 有效位宽 = {effective_bits_per_weight(4, 128):.3f} bit")
    print(f"A100-80GB (312 TF, 2039 GB/s) BF16 临界批大小 B* = {critical_batch_size(312.0, 2039.0, 2.0):.1f}")

    print("\n============================================================")
    print("第 2 站：SmoothQuant 压制 100× 激活离群值（W8A8 误差对比）")
    print("============================================================")
    torch.manual_seed(0)
    x = torch.randn(32, 128)
    x[:, 3] *= 100.0   # 模拟大模型典型的固定通道激活离群值
    x[:, 17] *= 80.0
    w = torch.randn(128, 64) * 0.1
    y_ref = x @ w

    # 朴素整张量 W8A8 量化
    y_naive = dequantize_groupwise(quantize_groupwise(x, bits=8, group_size=128)) @ dequantize_groupwise(
        quantize_groupwise(w.T, bits=8, group_size=128)
    ).T
    # SmoothQuant 平滑后再量化
    xs, ws, _ = smoothquant_migrate(x, w, alpha=0.5)
    y_smooth = dequantize_groupwise(quantize_groupwise(xs, bits=8, group_size=128)) @ dequantize_groupwise(
        quantize_groupwise(ws.T, bits=8, group_size=128)
    ).T
    err_naive = (y_ref - y_naive).abs().mean().item()
    err_smooth = (y_ref - y_smooth).abs().mean().item()
    print(f"朴素 W8A8 平均绝对误差       : {err_naive:.4f}")
    print(f"SmoothQuant W8A8 平均绝对误差: {err_smooth:.4f}（误差压降 {err_naive / max(err_smooth, 1e-9):.1f}×）")

    print("\n============================================================")
    print("第 3 站：PagedAttention 离散块池读写 + Fork 写时复制 + 数值等价对账")
    print("============================================================")
    pool = PagedKVPool(num_blocks=16, block_size=4, n_kv_heads=2, head_dim=8)
    alloc = PagedKVAllocator(num_blocks=16, block_size=4, pool=pool)
    assert alloc.allocate_sequence(seq_id=1, prompt_len=6)
    k_prompt = torch.randn(2, 6, 8)
    v_prompt = torch.randn(2, 6, 8)
    alloc.write_prompt_kv(1, k_prompt, v_prompt)

    # Fork 出子序列 2：此时块 0 与尾块 1 均零拷贝共享（ref=2）
    alloc.fork_sequence(src_seq_id=1, dst_seq_id=2)
    print(f"Fork 后块表：seq1={alloc.sequences[1].block_table}, seq2={alloc.sequences[2].block_table}")

    # 仅给 seq2 追加 1 个新词元 -> 触发尾块 Copy-on-Write，seq1 历史数据丝毫不受污染
    k_new2, v_new2 = torch.randn(2, 8), torch.randn(2, 8)
    assert alloc.append_token(2, k_new2, v_new2)
    print(f"seq2 写入触发 COW 后块表：seq1={alloc.sequences[1].block_table}, seq2={alloc.sequences[2].block_table}")

    q = torch.randn(2, 8)
    out_paged = paged_attention_single_query(q, pool, alloc.sequences[2].block_table, alloc.sequences[2].num_tokens)
    k_dense = torch.cat([k_prompt, k_new2[:, None, :]], dim=1)
    v_dense = torch.cat([v_prompt, v_new2[:, None, :]], dim=1)
    weights = torch.softmax(torch.einsum("hd,hsd->hs", q, k_dense) * (8**-0.5), dim=-1)
    out_dense = torch.einsum("hs,hsd->hd", weights, v_dense)
    print(f"PagedAttention vs 连续标准 Attention 最大绝对误差 = {(out_paged - out_dense).abs().max().item():.3e}")
    alloc.assert_invariants()
    print("全部物理块不变量检查通过！")


if __name__ == "__main__":
    main()
