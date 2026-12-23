"""Lab 6 模块 A：HBM 流量账、分块 Online Softmax 与分块 FlashAttention 精确算法。

==============================================================================
Online Softmax / FlashAttention 核心递推公式（单次扫描，零 [T, T] 落盘）
==============================================================================
已知前若干块累加得到的状态 (m_old, l_old, O_old)，当新一块分数 S_blk 进入片上 SRAM：
  1. m_blk = max(S_blk)
     P̃_blk = exp(S_blk - m_blk)
     l_blk = sum(P̃_blk)
  2. m_new = max(m_old, m_blk)
     alpha = exp(m_old - m_new)
     beta  = exp(m_blk - m_new)
  3. l_new = alpha * l_old + beta * l_blk
     O_new = (alpha * l_old * O_old + beta * (P̃_blk @ V_blk)) / l_new

与“各块分别 Softmax 后直接拼接”的反例对比：
  反例中每个块各自归一化为和 1，丢失了跨块最大值基准，结果完全错误；
  Online Softmax 通过 alpha = exp(m_old - m_new) 实时重缩放旧状态，与全量 Softmax 严格等价。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class HBMTrafficComparison:
    rows: int
    cols: int
    elem_bytes: int
    unfused_bytes: int
    fused_bytes: int
    traffic_reduction: float


def compare_softmax_hbm_traffic(rows: int, cols: int, elem_bytes: int = 2) -> HBMTrafficComparison:
    """估算未融合逐算子 Softmax 与片上融合 Fused Softmax 的总 HBM 读写字节数。

    未融合路径（典型 4 趟全张量读写：max 读 1 -> sub+exp 读 1 写 1 -> sum 读 1 -> div 读 1 写 1）：
      约 4 次读 + 2 次写 = 6 × (rows * cols * elem_bytes)（保底至少 4×）
    融合路径（一次加载至 SRAM 算完一次写回）：
      严格 1 次读 + 1 次写 = 2 × (rows * cols * elem_bytes)
    """
    tensor_bytes = rows * cols * elem_bytes
    unfused_bytes = 6 * tensor_bytes
    fused_bytes = 2 * tensor_bytes
    return HBMTrafficComparison(
        rows=rows,
        cols=cols,
        elem_bytes=elem_bytes,
        unfused_bytes=unfused_bytes,
        fused_bytes=fused_bytes,
        traffic_reduction=unfused_bytes / fused_bytes,
    )


def naive_broken_tiled_softmax(x: torch.Tensor, block_size: int = 16) -> torch.Tensor:
    """【反面教材】错误地对每个分块各自做局部 Softmax 再拼接——每块和均为 1，整体完全失真！"""
    chunks = []
    for start in range(0, x.shape[-1], block_size):
        blk = x[..., start : start + block_size]
        chunks.append(torch.softmax(blk, dim=-1))
    return torch.cat(chunks, dim=-1)


def online_softmax_tiled(x: torch.Tensor, block_size: int = 16) -> torch.Tensor:
    """分块 Online Softmax：第一遍逐块递推求全局 (m, l)（不保存中间大表），第二遍归一化输出。

    支持任意非 2 的幂列宽（如 7, 31, 33, 127, 4097）及极端数值幅值（±1000 防溢出）。
    """
    x_fp32 = x.float()
    n_cols = x_fp32.shape[-1]

    m = torch.full(x_fp32.shape[:-1] + (1,), float("-inf"), dtype=torch.float32, device=x.device)
    l = torch.zeros(x_fp32.shape[:-1] + (1,), dtype=torch.float32, device=x.device)

    for start in range(0, n_cols, block_size):
        blk = x_fp32[..., start : start + block_size]
        m_blk = blk.amax(dim=-1, keepdim=True)
        m_new = torch.maximum(m, m_blk)
        # 利用 exp(m_old - m_new) 对历史分母做重缩放，保证全局归一化基准统一
        l = l * torch.exp(m - m_new) + torch.exp(blk - m_new).sum(dim=-1, keepdim=True)
        m = m_new

    out = torch.empty_like(x_fp32)
    for start in range(0, n_cols, block_size):
        end = min(start + block_size, n_cols)
        out[..., start:end] = torch.exp(x_fp32[..., start:end] - m) / l
    return out.to(x.dtype)


def tiled_flash_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_q: int = 16,
    block_kv: int = 16,
    causal: bool = True,
) -> torch.Tensor:
    """分块 IO 感知前向注意力（FlashAttention 精确数学核心，纯 PyTorch 教学版）。

    Args:
        q, k, v  : [B, H, T, D]
        block_q  : Query 分块高 B_r（模拟载入 SRAM 的 Q 块大小）
        block_kv : Key/Value 分块宽 B_c（模拟流式载入 SRAM 的 K/V 块大小）
        causal   : 是否施加自回归上三角因果掩码

    注意：全程绝不分配 [B, H, T, T] 的完整分数或权重矩阵，任何时刻局部块仅占 [B, H, B_r, B_c]！
    """
    bsz, n_heads, seq_len, head_dim = q.shape
    scale = head_dim**-0.5

    q_fp32 = q.float()
    k_fp32 = k.float()
    v_fp32 = v.float()
    out = torch.zeros_like(q_fp32)

    for q_start in range(0, seq_len, block_q):
        q_end = min(q_start + block_q, seq_len)
        q_blk = q_fp32[:, :, q_start:q_end, :]  # [B, H, B_r, D]
        br = q_end - q_start

        # 片上寄存器状态：每行一个运行最大值 m、分母 l 与输出累加器 acc
        m_i = torch.full((bsz, n_heads, br, 1), float("-inf"), device=q.device)
        l_i = torch.zeros((bsz, n_heads, br, 1), device=q.device)
        acc = torch.zeros((bsz, n_heads, br, head_dim), device=q.device)

        kv_limit = q_end if causal else seq_len
        for kv_start in range(0, kv_limit, block_kv):
            kv_end = min(kv_start + block_kv, kv_limit)
            k_blk = k_fp32[:, :, kv_start:kv_end, :]  # [B, H, B_c, D]
            v_blk = v_fp32[:, :, kv_start:kv_end, :]

            scores = torch.matmul(q_blk, k_blk.transpose(-2, -1)) * scale  # 仅 [B, H, B_r, B_c]
            if causal and kv_end > q_start:
                q_pos = torch.arange(q_start, q_end, device=q.device)[:, None]
                k_pos = torch.arange(kv_start, kv_end, device=q.device)[None, :]
                scores = scores.masked_fill((k_pos > q_pos)[None, None, :, :], float("-inf"))

            m_blk = scores.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m_i, m_blk)

            # 注意避免 -inf - (-inf) = NaN（全被遮蔽的局部块不会发生于下三角，但防御性用 where 保洁）
            alpha = torch.where(torch.isneginf(m_new), torch.zeros_like(m_new), torch.exp(m_i - m_new))
            p_tilde = torch.where(torch.isneginf(scores), torch.zeros_like(scores), torch.exp(scores - m_new))
            l_blk = p_tilde.sum(dim=-1, keepdim=True)

            l_new = alpha * l_i + l_blk
            acc = acc * alpha + torch.matmul(p_tilde, v_blk)
            m_i = m_new
            l_i = l_new

        out[:, :, q_start:q_end, :] = acc / l_i

    return out.to(q.dtype)
