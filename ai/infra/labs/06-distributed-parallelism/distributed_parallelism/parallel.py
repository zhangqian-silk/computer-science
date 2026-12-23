"""Lab 5 核心实现：集合通信带宽、ZeRO 分片账、Megatron-LM TP 等价性与多进程 Gloo DDP 验证。

==============================================================================
核心分布式公式速查
==============================================================================
1. Ring AllReduce 总线带宽换算（P 卡）：
     busbw = algbw * 2 * (P - 1) / P

2. ZeRO-1 / 2 / 3 单卡静态显存（混合精度 16Φ 字节，跨 N_d 卡）：
     DDP    : 16Φ                     (通信量 2Φ)
     ZeRO-1 : 4Φ + 12Φ / N_d          (通信量 2Φ)
     ZeRO-2 : 2Φ + 14Φ / N_d          (通信量 2Φ)
     ZeRO-3 : 16Φ / N_d               (通信量 3Φ)

3. Megatron-LM 2 路张量并行 FFN 代数恒等式：
     Y = GELU(X @ [A_1, A_2]) @ [B_1; B_2] = GELU(X @ A_1) @ B_1 + GELU(X @ A_2) @ B_2
   列切 A 后每卡本地算 GELU（零通信），行切 B 相乘后只需 1 次 AllReduce 求和。

4. 1F1B / Interleaved 1F1B 流水线气泡率（P 阶段、M 微批次、v 虚拟分段）：
     Bubble = (P - 1) / (v * M + P - 1)
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F


def algbw_to_busbw_allreduce(algbw_gb_s: float, world_size: int) -> float:
    """将 Ring AllReduce 算法带宽换算为底层互联总线带宽 busbw。"""
    return algbw_gb_s * (2.0 * (world_size - 1) / world_size)


def pipeline_bubble_ratio(num_stages: int, num_microbatches: int, virtual_chunks: int = 1) -> float:
    """1F1B / Interleaved 1F1B 流水线气泡率：(P - 1) / (v * M + P - 1)。"""
    return (num_stages - 1) / (virtual_chunks * num_microbatches + num_stages - 1)


@dataclass(frozen=True)
class ZeroStageReport:
    stage: str
    static_bytes_per_gpu: float
    comm_volume_in_phi: float


def zero_stage_memory_and_comm(params_phi: int, dp_size: int) -> list[ZeroStageReport]:
    """核算 DDP 与 ZeRO-1/2/3 在混合精度 16Φ 口径下的单卡静态显存与相对通信量。"""
    return [
        ZeroStageReport("DDP", 16.0 * params_phi, 2.0),
        ZeroStageReport("ZeRO-1", (4.0 + 12.0 / dp_size) * params_phi, 2.0),
        ZeroStageReport("ZeRO-2", (2.0 + 14.0 / dp_size) * params_phi, 2.0),
        ZeroStageReport("ZeRO-3/FSDP", (16.0 / dp_size) * params_phi, 3.0),
    ]


def run_megatron_tp_ffn_equivalence(
    batch_size: int = 4,
    seq_len: int = 12,
    d_model: int = 32,
    d_ff: int = 128,
    tp_size: int = 2,
) -> tuple[float, float]:
    """验证 Megatron-LM 列切 + 行切张量并行 FFN 与单卡完整 FFN 前向/反向严格等价。"""
    assert d_ff % tp_size == 0
    torch.manual_seed(7)

    # 单卡参考 FFN（无 bias 简化展示矩阵分块恒等式）
    w1_full = nn.Parameter(torch.randn(d_model, d_ff) * 0.05)
    w2_full = nn.Parameter(torch.randn(d_ff, d_model) * 0.05)
    x_full = torch.randn(batch_size, seq_len, d_model, requires_grad=True)
    y_full = F.gelu(x_full @ w1_full) @ w2_full
    grad_out = torch.randn_like(y_full)
    y_full.backward(grad_out)

    # TP 分片版：w1 按列切分（dim=1），w2 按行切分（dim=0）
    w1_shards = [nn.Parameter(s.detach().clone()) for s in w1_full.detach().chunk(tp_size, dim=1)]
    w2_shards = [nn.Parameter(s.detach().clone()) for s in w2_full.detach().chunk(tp_size, dim=0)]
    x_tp = x_full.detach().clone().requires_grad_(True)

    # 每张卡各自本地算完 GELU(X @ A_r) @ B_r，最后做 1 次 AllReduce 求和
    partials = [F.gelu(x_tp @ w1_r) @ w2_r for w1_r, w2_r in zip(w1_shards, w2_shards, strict=True)]
    y_tp = sum(partials[1:], partials[0])
    y_tp.backward(grad_out)

    max_out_diff = (y_full.detach() - y_tp.detach()).abs().max().item()
    w1_grad_tp = torch.cat([w.grad for w in w1_shards], dim=1)
    w2_grad_tp = torch.cat([w.grad for w in w2_shards], dim=0)
    max_grad_diff = max(
        (w1_full.grad - w1_grad_tp).abs().max().item(),
        (w2_full.grad - w2_grad_tp).abs().max().item(),
        (x_full.grad - x_tp.grad).abs().max().item(),
    )
    return max_out_diff, max_grad_diff


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _TinyNet(nn.Module):
    def __init__(self, d_in: int = 16, d_hid: int = 32, d_out: int = 8) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


def _ddp_worker(rank: int, world_size: int, port: int, init_state: dict, x_all: torch.Tensor, y_all: torch.Tensor, out_queue: mp.Queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        model = _TinyNet()
        model.load_state_dict(init_state)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)

        # 按 rank 切分全局批次（每个 rank 算一半样本）
        chunk = x_all.shape[0] // world_size
        x_local = x_all[rank * chunk : (rank + 1) * chunk]
        y_local = y_all[rank * chunk : (rank + 1) * chunk]

        opt.zero_grad()
        loss = F.mse_loss(model(x_local), y_local)
        loss.backward()

        # DDP 核心：对每个参数的本地梯度执行 AllReduce 求平均
        for p in model.parameters():
            assert p.grad is not None
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(world_size)

        opt.step()

        if rank == 0:
            # 转为普通 Python 列表回传，规避 Linux/macOS 下子进程退出后 Tensor 共享内存 fd 失效问题
            out_queue.put({k: v.detach().cpu().tolist() for k, v in model.state_dict().items()})
    finally:
        dist.destroy_process_group()


def run_gloo_ddp_vs_single_rank(world_size: int = 2) -> float:
    """拉起真实多进程 Gloo DDP，与单进程同全局批次更新后的全部权重逐元素比对。"""
    torch.manual_seed(123)
    ref_model = _TinyNet()
    init_state = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}

    x_all = torch.randn(world_size * 4, 16)
    y_all = torch.randn(world_size * 4, 8)

    # 单卡完整全局批次基线
    ref_opt = torch.optim.SGD(ref_model.parameters(), lr=0.1)
    ref_opt.zero_grad()
    F.mse_loss(ref_model(x_all), y_all).backward()
    ref_opt.step()

    # 多进程 Gloo DDP
    port = _find_free_port()
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    mp.spawn(
        _ddp_worker,
        args=(world_size, port, init_state, x_all, y_all, queue),
        nprocs=world_size,
        join=True,
    )
    ddp_state = {k: torch.tensor(v) for k, v in queue.get(timeout=30).items()}

    return max(
        (ref_model.state_dict()[k] - ddp_state[k]).abs().max().item()
        for k in init_state
    )
