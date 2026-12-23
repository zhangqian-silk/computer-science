"""Lab 2 核心实现：单卡训练四块显存账、Roofline 算术强度与减压机制数值等价验证。

==============================================================================
核心第一性公式速查
==============================================================================
1. 混合精度 AdamW 静态常驻状态（参数量 Φ）：
     weights (BF16: 2Φ) + grads (BF16: 2Φ) + master_weights (FP32: 4Φ)
     + adam_m (FP32: 4Φ) + adam_v (FP32: 4Φ) = 16Φ 字节
   纯 FP32 AdamW 静态状态：
     weights (4Φ) + grads (4Φ) + adam_m (4Φ) + adam_v (4Φ) = 16Φ 字节（无低精度副本）

2. Transformer 无重算前向激活估算（Megatron-LM 选择性重算论文精确系数）：
     M_act ≈ L * B * T * d_model * (34 + 5 * n_heads * T / d_model)  [BF16 字节]
   - 短序列区由 34 对应的线性项 O(L*B*T*d) 主导；
   - 长序列区由 5*n_heads*T/d 对应的二次注意力项 O(L*B*n_heads*T^2) 主导。

3. Roofline 性能上界与矩阵乘算术强度：
     I_ridge = π / β                         (硬件拐点，单位 FLOPs/Byte)
     I_gemm  = 2*M*N*K / (b * (MK + KN + MN))
     P(I)    = min(π, β * I)
   - 当 I < I_ridge 时处于显存带宽受限区（Memory-bound）；
   - 当 I >= I_ridge 时处于算力受限区（Compute-bound）。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class TransformerSpec:
    """用于显存账核算的稠密 Transformer 规格。"""

    name: str
    params: int            # 总参数量 Φ
    n_layers: int          # 层数 L
    d_model: int           # 隐藏宽度 d
    n_heads: int           # Query 头数 H


@dataclass(frozen=True)
class MemoryBreakdown:
    weights_bytes: int
    grads_bytes: int
    master_weights_bytes: int
    optimizer_bytes: int
    activations_bytes: int

    @property
    def static_bytes(self) -> int:
        return self.weights_bytes + self.grads_bytes + self.master_weights_bytes + self.optimizer_bytes

    @property
    def total_bytes(self) -> int:
        return self.static_bytes + self.activations_bytes


def estimate_training_memory(
    spec: TransformerSpec,
    batch_size: int,
    seq_len: int,
    mixed_precision: bool = True,
    activation_checkpointing: bool = False,
    flash_attention: bool = False,
) -> MemoryBreakdown:
    """按公式拆解单卡 AdamW 训练的四块显存账（单位：字节）。"""
    phi = spec.params
    if mixed_precision:
        # BF16 计算权重 + BF16 梯度 + FP32 主权重 + FP32 一二阶动量 = 16Φ
        weights_b = 2 * phi
        grads_b = 2 * phi
        master_b = 4 * phi
        opt_b = 8 * phi
        act_elem_bytes = 2
    else:
        # 纯 FP32：权重 + 梯度 + AdamW m/v = 16Φ
        weights_b = 4 * phi
        grads_b = 4 * phi
        master_b = 0
        opt_b = 8 * phi
        act_elem_bytes = 4

    # 激活估算：
    # - 开启全块激活重计算时，每层仅保留块入口张量 [B, T, d_model]
    # - 开启 FlashAttention 时，消除 5*n_heads*T/d_model 对应的 O(T^2) 注意力矩阵落盘
    scale_vs_bf16 = act_elem_bytes / 2.0
    if activation_checkpointing:
        act_b = int(spec.n_layers * batch_size * seq_len * spec.d_model * act_elem_bytes)
    else:
        linear_part = 34.0
        quad_part = 0.0 if flash_attention else (5.0 * spec.n_heads * seq_len / spec.d_model)
        act_b = int(spec.n_layers * batch_size * seq_len * spec.d_model * (linear_part + quad_part) * scale_vs_bf16)

    return MemoryBreakdown(
        weights_bytes=weights_b,
        grads_bytes=grads_b,
        master_weights_bytes=master_b,
        optimizer_bytes=opt_b,
        activations_bytes=act_b,
    )


@dataclass(frozen=True)
class HardwareSpec:
    """简化硬件 Roofline 参数。"""

    name: str
    peak_tflops: float        # 峰值算力 π (TFLOPs/s)
    hbm_bandwidth_gb_s: float # 有效显存带宽 β (GB/s)

    @property
    def ridge_point(self) -> float:
        """拐点算术强度 I_ridge = π / β (FLOPs/Byte)。

        单位换算：1 TFLOP/s = 1000 GFLOP/s，因此 (TFLOPs/s * 1000) / (GB/s) = FLOPs/Byte。
        """
        return (self.peak_tflops * 1000.0) / self.hbm_bandwidth_gb_s


@dataclass(frozen=True)
class RooflineReport:
    flops: int
    hbm_bytes: int
    arithmetic_intensity: float
    ridge_point: float
    bound: str                    # "memory-bound" 或 "compute-bound"
    attainable_tflops: float
    min_time_ms: float


def analyze_gemm_roofline(
    m: int,
    n: int,
    k: int,
    elem_bytes: int,
    hw: HardwareSpec,
) -> RooflineReport:
    """计算矩阵乘 [M, K] @ [K, N] -> [M, N] 的算术强度与 Roofline 性能上界。"""
    flops = 2 * m * n * k
    hbm_bytes = elem_bytes * (m * k + k * n + m * n)
    ai = flops / max(hbm_bytes, 1)
    ridge = hw.ridge_point
    bound = "compute-bound" if ai >= ridge else "memory-bound"
    # P(I) = min(π, β * I)，注意 β (GB/s) * I (FLOPs/Byte) / 1000 = TFLOPs/s
    attainable_tflops = min(hw.peak_tflops, (hw.hbm_bandwidth_gb_s * ai) / 1000.0)
    min_time_ms = (flops / (attainable_tflops * 1e12)) * 1000.0
    return RooflineReport(
        flops=flops,
        hbm_bytes=hbm_bytes,
        arithmetic_intensity=ai,
        ridge_point=ridge,
        bound=bound,
        attainable_tflops=attainable_tflops,
        min_time_ms=min_time_ms,
    )


class TinyMLPBlock(nn.Module):
    """用于演示梯度累积与激活重计算的极简残差块（与 Transformer FFN 结构一致）。"""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


class TinyStackModel(nn.Module):
    def __init__(self, n_layers: int = 4, d_model: int = 64, d_ff: int = 256, vocab_size: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([TinyMLPBlock(d_model, d_ff) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, ids: torch.Tensor, use_checkpoint: bool = False) -> torch.Tensor:
        x = self.emb(ids)
        for block in self.blocks:
            if use_checkpoint:
                # 激活重计算：前向只保留块入口 x，反向到达本块时重新执行一次 block(x)
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.head(x)


def measured_static_state_bytes(model: nn.Module, optimizer: torch.optim.AdamW) -> dict[str, int]:
    """实测 PyTorch 模型参数、梯度与 AdamW 优化器状态张量的真实占用字节数。"""
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    grad_bytes = sum(p.grad.numel() * p.grad.element_size() for p in model.parameters() if p.grad is not None)
    opt_bytes = 0
    for state in optimizer.state.values():
        for val in state.values():
            if isinstance(val, torch.Tensor) and val.ndim > 0:
                opt_bytes += val.numel() * val.element_size()
    return {
        "weights_bytes": param_bytes,
        "grads_bytes": grad_bytes,
        "optimizer_bytes": opt_bytes,
        "total_static_bytes": param_bytes + grad_bytes + opt_bytes,
    }


def run_grad_accum_equivalence(
    global_batch: int = 8,
    accum_steps: int = 4,
    seq_len: int = 16,
) -> tuple[float, float]:
    """验证“一次性大批量 B”与“拆成 a 个微批量 B/a 梯度累积”的梯度与更新后权重严格等价。

    关键细节：每个微批次的损失必须除以 accum_steps，才能使累加后的平均梯度等于整批平均梯度。
    """
    assert global_batch % accum_steps == 0
    micro_batch = global_batch // accum_steps

    torch.manual_seed(0)
    m_full = TinyStackModel()
    m_acc = TinyStackModel()
    m_acc.load_state_dict(m_full.state_dict())

    # 注：这里用较大的 eps=1e-4，避免未命中词表行的 1e-10 级浮点归约噪声被 AdamW 的 g/(|g|+1e-8) 放大
    opt_full = torch.optim.AdamW(m_full.parameters(), lr=1e-2, eps=1e-4)
    opt_acc = torch.optim.AdamW(m_acc.parameters(), lr=1e-2, eps=1e-4)

    x = torch.randint(0, 64, (global_batch, seq_len))
    y = torch.randint(0, 64, (global_batch, seq_len))

    # 路径 A：一次性大批量前反向
    opt_full.zero_grad()
    loss_full = F.cross_entropy(m_full(x).view(-1, 64), y.view(-1))
    loss_full.backward()

    # 路径 B：拆成 accum_steps 个微批次依次累积梯度
    opt_acc.zero_grad()
    for i in range(accum_steps):
        xb = x[i * micro_batch : (i + 1) * micro_batch]
        yb = y[i * micro_batch : (i + 1) * micro_batch]
        loss_micro = F.cross_entropy(m_acc(xb).view(-1, 64), yb.view(-1)) / accum_steps
        loss_micro.backward()

    max_grad_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_full.parameters(), m_acc.parameters(), strict=True)
    )

    opt_full.step()
    opt_acc.step()
    max_param_diff = max(
        (p1 - p2).abs().max().item()
        for p1, p2 in zip(m_full.parameters(), m_acc.parameters(), strict=True)
    )
    return max_grad_diff, max_param_diff


def run_checkpointing_equivalence(batch_size: int = 4, seq_len: int = 16) -> tuple[float, float]:
    """验证开启 Activation Checkpointing 后，输出 logits 与全部梯度与标准反向完全等价。"""
    torch.manual_seed(1)
    m_std = TinyStackModel()
    m_ckpt = TinyStackModel()
    m_ckpt.load_state_dict(m_std.state_dict())

    x = torch.randint(0, 64, (batch_size, seq_len))
    y = torch.randint(0, 64, (batch_size, seq_len))

    out_std = m_std(x, use_checkpoint=False)
    F.cross_entropy(out_std.view(-1, 64), y.view(-1)).backward()

    out_ckpt = m_ckpt(x, use_checkpoint=True)
    F.cross_entropy(out_ckpt.view(-1, 64), y.view(-1)).backward()

    max_out_diff = (out_std - out_ckpt).abs().max().item()
    max_grad_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_std.parameters(), m_ckpt.parameters(), strict=True)
    )
    return max_out_diff, max_grad_diff
