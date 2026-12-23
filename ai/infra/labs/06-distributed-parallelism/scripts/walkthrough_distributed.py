"""Lab 5 单步透视演示：ZeRO 三级显存账、1F1B 气泡率、Megatron TP 与真实多进程 Gloo DDP 对账。"""

from __future__ import annotations

from distributed_parallelism import (
    algbw_to_busbw_allreduce,
    pipeline_bubble_ratio,
    run_gloo_ddp_vs_single_rank,
    run_megatron_tp_ffn_equivalence,
    zero_stage_memory_and_comm,
)


def main() -> None:
    print("============================================================")
    print("第 1 站：70B 模型在 8 卡 DP 下的 ZeRO-1/2/3 单卡静态显存与通信量")
    print("============================================================")
    for rep in zero_stage_memory_and_comm(params_phi=70_000_000_000, dp_size=8):
        print(
            f"  {rep.stage:<12} | 单卡静态显存 = {rep.static_bytes_per_gpu / 1e9:6.1f} GB | 每步通信量 = {rep.comm_volume_in_phi:.1f}Φ"
        )
    print(f"Ring AllReduce 8 卡换算：algbw=100 GB/s -> busbw={algbw_to_busbw_allreduce(100.0, 8):.1f} GB/s")

    print("\n============================================================")
    print("第 2 站：流水线并行（PP=4）1F1B 与 Interleaved 气泡率对比")
    print("============================================================")
    for m, v in [(4, 1), (16, 1), (16, 2), (32, 2)]:
        b = pipeline_bubble_ratio(num_stages=4, num_microbatches=m, virtual_chunks=v)
        print(f"  P=4, M={m:2d}, 虚拟分段 v={v} -> 气泡率 = {b * 100:5.1f}%")

    print("\n============================================================")
    print("第 3 站：Megatron-LM 2 路张量并行 FFN 前向/反向数值等价性对账")
    print("============================================================")
    out_diff, grad_diff = run_megatron_tp_ffn_equivalence(tp_size=2)
    print(f"TP=2 vs 单卡 FFN：max_out_diff={out_diff:.3e}, max_grad_diff={grad_diff:.3e}")

    print("\n============================================================")
    print("第 4 站：真实 2 进程 torch.distributed (Gloo) DDP vs 单卡等价性")
    print("============================================================")
    ddp_diff = run_gloo_ddp_vs_single_rank(world_size=2)
    print(f"2 进程 Gloo DDP 更新后权重最大绝对误差 = {ddp_diff:.3e}")


if __name__ == "__main__":
    main()
