from __future__ import annotations

from distributed_parallelism import (
    algbw_to_busbw_allreduce,
    pipeline_bubble_ratio,
    run_gloo_ddp_vs_single_rank,
    run_megatron_tp_ffn_equivalence,
    zero_stage_memory_and_comm,
)


def test_zero_stage_memory_and_busbw_formulas() -> None:
    """核对 ZeRO-1/2/3 在 8 卡下的静态显存单调递减与 Ring AllReduce busbw 公式。"""
    reports = {r.stage: r for r in zero_stage_memory_and_comm(params_phi=1_000_000, dp_size=8)}
    assert reports["DDP"].static_bytes_per_gpu == 16_000_000
    assert reports["ZeRO-1"].static_bytes_per_gpu == 5_500_000
    assert reports["ZeRO-2"].static_bytes_per_gpu == 3_750_000
    assert reports["ZeRO-3/FSDP"].static_bytes_per_gpu == 2_000_000
    assert abs(algbw_to_busbw_allreduce(100.0, 8) - 175.0) < 1e-6


def test_pipeline_bubble_shrinks_with_microbatches_and_interleaving() -> None:
    """增大微批次数 M 或开启 Interleaved 虚拟分段 v 应严格压低流水线气泡率。"""
    b_small = pipeline_bubble_ratio(num_stages=4, num_microbatches=4, virtual_chunks=1)
    b_large = pipeline_bubble_ratio(num_stages=4, num_microbatches=16, virtual_chunks=1)
    b_inter = pipeline_bubble_ratio(num_stages=4, num_microbatches=16, virtual_chunks=2)
    assert b_inter < b_large < b_small < 0.5


def test_megatron_tp_ffn_matches_single_gpu_forward_and_backward() -> None:
    """Megatron-LM 列切 + 行切张量并行 FFN 前向输出与全部梯度必须与单卡严格等价。"""
    for tp_size in (2, 4):
        out_diff, grad_diff = run_megatron_tp_ffn_equivalence(tp_size=tp_size)
        assert out_diff < 1e-6
        assert grad_diff < 1e-6


def test_real_multiprocess_gloo_ddp_matches_single_rank() -> None:
    """真实 2 进程 torch.distributed Gloo DDP 梯度 AllReduce 更新必须与单卡等价。"""
    max_weight_diff = run_gloo_ddp_vs_single_rank(world_size=2)
    assert max_weight_diff < 1e-6
