"""Lab 4 模块 C：分布严格无偏的投机采样（Speculative Decoding）验证实现。

==============================================================================
无偏拒绝采样定理（Leviathan et al., ICML 2023）
==============================================================================
给定目标分布 p 与草稿分布 q，草稿采样 x ~ q：
  1. 以概率 min(1, p(x) / q(x)) 接受 x；
  2. 若拒绝，则从残差分布 p'(z) = normalize(max(0, p(z) - q(z))) 中重新采样。
可严格证明：任意候选词元 z 被最终采样的概率恒等于目标概率 p(z)！

期望单轮产出词元数公式（草稿步数 K、平均接受率 γ）：
  E[τ] = (1 - γ^(K + 1)) / (1 - γ)
"""

from __future__ import annotations

import torch


def expected_accepted_tokens(gamma: float, k_steps: int) -> float:
    """几何级数求和公式：E[τ] = (1 - γ^(K+1)) / (1 - γ)。"""
    if abs(1.0 - gamma) < 1e-9:
        return float(k_steps + 1)
    return (1.0 - gamma ** (k_steps + 1)) / (1.0 - gamma)


def speculative_verify_step(
    draft_tokens: list[int],
    q_probs: list[torch.Tensor],
    p_probs: list[torch.Tensor],
    generator: torch.Generator | None = None,
) -> list[int]:
    """执行单轮无偏投机验证，返回本轮净采纳的精确词元列表（长度介于 1 到 K+1）。

    Args:
        draft_tokens : 草稿模型串行猜出的 K 个词元 [x̃_1, ..., x̃_K]
        q_probs      : 对应的 K 个草稿概率分布 [q_1, ..., q_K]
        p_probs      : 目标大模型一次前向并行算出的 K+1 个目标分布 [p_1, ..., p_{K+1}]
    """
    k_steps = len(draft_tokens)
    assert len(q_probs) == k_steps and len(p_probs) == k_steps + 1
    accepted: list[int] = []

    for i in range(k_steps):
        tok = draft_tokens[i]
        p_i = p_probs[i]
        q_i = q_probs[i]
        accept_prob = min(1.0, (p_i[tok] / q_i[tok].clamp(min=1e-12)).item())
        u = torch.rand((), generator=generator).item()
        if u < accept_prob:
            accepted.append(tok)
        else:
            # 拒绝草稿：从修正残差分布 norm(max(0, p - q)) 中重采样并立刻终止本轮
            residual = torch.clamp(p_i - q_i, min=0.0)
            residual = residual / residual.sum()
            resampled = int(torch.multinomial(residual, num_samples=1, generator=generator).item())
            accepted.append(resampled)
            return accepted

    # 若全部 K 个草稿均被接受，免费附赠目标模型算出的第 K+1 位采样结果
    bonus = int(torch.multinomial(p_probs[k_steps], num_samples=1, generator=generator).item())
    accepted.append(bonus)
    return accepted
