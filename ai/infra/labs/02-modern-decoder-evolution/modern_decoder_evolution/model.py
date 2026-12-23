"""Lab 02 · 现代 Decoder 的 Infra 演进（基于 Lab 01 增量叠加 RMSNorm / RoPE / GQA / SwiGLU / MoE）。

==============================================================================
一、全系列统一符号表（与 Lab 01 一致，新增 H_kv / E / k）
==============================================================================
  B       : batch_size，并发序列数
  T       : 本次 forward 输入长度（Prefill 时 T = S_in，Decode 时 T = 1）
  S_past  : KV Cache 中已缓存的历史长度
  S_total : 拼接后的总长度 S_past + T
  L       : n_layers，Transformer 层数
  d       : d_model，单字隐藏维度
  H       : n_heads，查询（Query）头数
  H_kv    : n_kv_heads，键值（Key/Value）头数，满足 H % H_kv == 0；分组倍数 G = H / H_kv
  D       : head_dim，单头维度，满足 d = H * D（RoPE 要求 D 为偶数）
  d_ff    : 前馈中间宽度（SwiGLU 有 3 块矩阵，常取约 8d/3 并对齐 32/64/128 倍数）
  V       : vocab_size，词表大小（沿用 UTF-8 单字节 V = 256）
  E / k   : 稀疏 MoE 总专家数 E 与单词元激活专家数 Top-k

==============================================================================
二、相比 Lab 01 经典骨架的 4+1 处定点演进
==============================================================================
  1. LayerNorm   -> RMSNorm      : 省去均值归约与偏置项，减少访存与规约开销
  2. pos_emb     -> RoPE         : 删除固定长度位置表，在每层注意力对 q/k 施加二维旋转
                                   （关键顺序：先按 start_pos 旋转，再写入 KV Cache！）
  3. MHA         -> GQA          : K/V 仅投影 H_kv 个头并按 [B, H_kv, S, D] 紧凑存储，
                                   KV 显存与 Decode 带宽直降 G = H / H_kv 倍
  4. GELU FFN    -> SwiGLU       : 三矩阵门控前馈 (SiLU(x W_gate) * (x W_up)) W_down
  5. 可选稠密FFN -> 稀疏 MoE     : 总显存按全部 E 个专家计，单步算力仅按 Top-k 激活专家计
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# 单层缓存类型：(K_cache, V_cache)，形状严格按 H_kv 压缩保存：[B, H_kv, S_past, D]
LayerKV = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class ModernConfig:
    vocab_size: int = 256
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2          # GQA：每 2 个 Q 头共享 1 组 KV 头，KV Cache 直降 2×
    d_ff: int = 352              # SwiGLU 三矩阵参数守恒宽度（约 8/3 * 128 ≈ 341，向上对齐 32 倍数）
    rope_base: float = 10000.0
    max_seq_len: int = 1024      # 预计算 cos/sin 缓存表长度（不再是模型权重结构硬上限）
    rms_eps: float = 1e-6
    use_moe: bool = False
    n_experts: int = 4
    top_k: int = 2
    moe_d_ff: int = 128          # 每个稀疏专家的中间宽度

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")
        if self.n_kv_heads <= 0 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        if self.use_moe and not (1 <= self.top_k <= self.n_experts):
            raise ValueError(f"top_k ({self.top_k}) must be in [1, n_experts ({self.n_experts})]")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_group_size(self) -> int:
        return self.n_heads // self.n_kv_heads

    def theoretical_kv_bytes(self, batch_size: int, seq_len: int, dtype: torch.dtype) -> int:
        """GQA KV Cache 理论字节数公式：

            M_KV = 2 * L * B * S * H_kv * D * b

        与经典 MHA（H_kv = H）相比，显存与每步 Decode 带宽严格缩减为 H_kv / H。
        """
        element_size = torch.empty((), dtype=dtype).element_size()
        return 2 * self.n_layers * batch_size * seq_len * self.n_kv_heads * self.head_dim * element_size

    def parameter_accounting(self) -> dict[str, int]:
        """区分总参数量（决定显存驻留）与单 token 激活参数量（决定单步算力）。"""
        d = self.d_model
        emb_and_head = 2 * self.vocab_size * d
        final_norm = d

        # 单层 Attention：W_q (d*d) + W_k (d*H_kv*D) + W_v (d*H_kv*D) + W_o (d*d) + 2*RMSNorm
        kv_width = self.n_kv_heads * self.head_dim
        attn_params = 2 * d * d + 2 * d * kv_width + 2 * d

        if self.use_moe:
            router_params = d * self.n_experts
            one_expert_params = 3 * d * self.moe_d_ff
            ffn_total = router_params + self.n_experts * one_expert_params
            ffn_active = router_params + self.top_k * one_expert_params
        else:
            ffn_total = 3 * d * self.d_ff
            ffn_active = ffn_total

        total = emb_and_head + final_norm + self.n_layers * (attn_params + ffn_total)
        active = emb_and_head + final_norm + self.n_layers * (attn_params + ffn_active)
        return {
            "total_params": total,
            "active_params": active,
            "active_ratio_pct": round(100.0 * active / total, 2),
        }


class RMSNorm(nn.Module):
    """Pre-RMSNorm：省去均值中心化与偏置项，仅按均方根缩放。

    公式：
        RMSNorm(x) = x / sqrt(mean(x^2) + eps) * gamma
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class RotaryEmbedding(nn.Module):
    """旋转位置编码（RoPE）的 cos/sin 频率表。

    对每一对相邻维度 (2j, 2j+1)，角频率为：
        theta_j = base^(-2j / D)
    在位置 m 处旋转角度 m * theta_j，保证 (R_m q)^T (R_n k) 仅依赖相对距离 (n - m)。
    """

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq.to(device))  # [S, D/2]
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def get_cos_sin(
        self,
        start_pos: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        need_len = start_pos + seq_len
        if need_len > self.cos_cached.shape[0] or self.cos_cached.device != device:
            self._build_cache(max(need_len, self.cos_cached.shape[0]), device=device)
        cos = self.cos_cached[start_pos:need_len].to(dtype=dtype)
        sin = self.sin_cached[start_pos:need_len].to(dtype=dtype)
        return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """对 [B, H_or_Hkv, T, D] 张量的最后维按两两配对执行二维旋转。"""
    # cos, sin: [T, D/2] -> [1, 1, T, D/2] 以便广播到所有 batch 和头
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def repeat_kv(x: torch.Tensor, repeats: int) -> torch.Tensor:
    """仅在算注意力分数前，将 [B, H_kv, S, D] 逻辑展开为 [B, H_kv * repeats, S, D]。

    切记：绝不可把 repeat_kv 之后的大张量写回 KV Cache，否则 GQA 省显存收益归零。
    """
    if repeats == 1:
        return x
    bsz, n_kv_heads, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bsz, n_kv_heads, repeats, seq_len, head_dim)
        .reshape(bsz, n_kv_heads * repeats, seq_len, head_dim)
    )


class ModernKVCache:
    """按 GQA 压缩形态持久化的多层 KV Cache，每层形状严格为 [B, H_kv, S_past, D]。"""

    def __init__(self, layers: list[LayerKV]) -> None:
        self.layers = layers

    @property
    def seq_len(self) -> int:
        return 0 if not self.layers else int(self.layers[0][0].shape[2])

    def actual_bytes(self) -> int:
        return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in self.layers)


class ModernGQAAttention(nn.Module):
    """现代因果分组查询注意力（GQA + RoPE + 紧凑 KV Cache）。"""

    def __init__(self, cfg: ModernConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.kv_group_size = cfg.kv_group_size

        self.w_q = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.w_k = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.w_v = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.w_o = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)

    def _split_heads(self, x: torch.Tensor, num_heads: int) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: LayerKV | None = None,
    ) -> tuple[torch.Tensor, LayerKV]:
        bsz, seq_len, _ = x.shape
        q = self._split_heads(self.w_q(x), self.n_heads)        # [B, H, T, D]
        k = self._split_heads(self.w_k(x), self.n_kv_heads)     # [B, H_kv, T, D]
        v = self._split_heads(self.w_v(x), self.n_kv_heads)     # [B, H_kv, T, D]

        # 关键顺序 1：先对当前步的 q 和 k 施加 RoPE 旋转，再写入缓存
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # 关键顺序 2：严格按 [B, H_kv, S_total, D] 紧凑拼接并作为 next_kv 保存
        past_len = 0 if past_kv is None else int(past_kv[0].shape[2])
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        next_kv: LayerKV = (k, v)

        # 关键顺序 3：仅在算注意力打分前，把 H_kv 逻辑广播成 H 个头
        k_exp = repeat_kv(k, self.kv_group_size)                # [B, H, S_total, D]
        v_exp = repeat_kv(v, self.kv_group_size)                # [B, H, S_total, D]

        scale = self.head_dim ** -0.5
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * scale

        if seq_len > 1:
            total_len = past_len + seq_len
            q_pos = torch.arange(past_len, total_len, device=x.device)[:, None]
            k_pos = torch.arange(0, total_len, device=x.device)[None, :]
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        out = torch.matmul(weights, v_exp)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.w_o(out), next_kv


class SwiGLUFeedForward(nn.Module):
    """三矩阵门控前馈网络 SwiGLU：

        SwiGLU(x) = (SiLU(x @ W_gate) * (x @ W_up)) @ W_down
    """

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class SparseMoEFeedForward(nn.Module):
    """稀疏混合专家前馈网络（Top-k MoE）：演示总显存驻留 vs 单步激活算力分裂。"""

    def __init__(self, d_model: int, moe_d_ff: int, n_experts: int, top_k: int) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLUFeedForward(d_model, moe_d_ff) for _ in range(n_experts)])
        self.last_expert_counts: list[int] = [0] * n_experts

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        flat_x = x.reshape(-1, d_model)                         # [N, d]，N = B * T
        router_logits = self.router(flat_x)                     # [N, E]
        topk_logits, topk_idx = torch.topk(router_logits, k=self.top_k, dim=-1)
        topk_weights = F.softmax(topk_logits, dim=-1)           # [N, k]，行和严格等于 1

        out = torch.zeros_like(flat_x)
        counts = [0] * self.n_experts
        for expert_id, expert in enumerate(self.experts):
            # 找出所有把当前专家选进 Top-k 的 token 下标及对应槽位
            token_idx, slot_idx = torch.where(topk_idx == expert_id)
            counts[expert_id] = int(token_idx.numel())
            if token_idx.numel() == 0:
                continue
            expert_out = expert(flat_x[token_idx])
            gate = topk_weights[token_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, token_idx, expert_out * gate)

        self.last_expert_counts = counts
        return out.view(bsz, seq_len, d_model)


class ModernDecoderBlock(nn.Module):
    """单层现代 Decoder 块：Pre-RMSNorm + GQA(RoPE) + SwiGLU / Sparse MoE。"""

    def __init__(self, cfg: ModernConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.attn = ModernGQAAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        if cfg.use_moe:
            self.ffn: nn.Module = SparseMoEFeedForward(
                cfg.d_model, cfg.moe_d_ff, cfg.n_experts, cfg.top_k
            )
        else:
            self.ffn = SwiGLUFeedForward(cfg.d_model, cfg.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: LayerKV | None = None,
    ) -> tuple[torch.Tensor, LayerKV]:
        attn_out, next_kv = self.attn(self.attn_norm(x), cos=cos, sin=sin, past_kv=past_kv)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, next_kv


class ModernDecoderLM(nn.Module):
    """现代自回归语言模型：移除入口 pos_emb，统一由 RoPE + GQA + RMSNorm + SwiGLU/MoE 驱动。"""

    def __init__(self, cfg: ModernConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, base=cfg.rope_base)
        self.blocks = nn.ModuleList([ModernDecoderBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_kv: ModernKVCache | None = None,
        use_cache: bool = False,
        pos_offset: int | None = None,
    ) -> tuple[torch.Tensor, ModernKVCache | None]:
        _, seq_len = input_ids.shape
        start_pos = (0 if past_kv is None else past_kv.seq_len) if pos_offset is None else pos_offset

        x = self.tok_emb(input_ids)
        cos, sin = self.rope.get_cos_sin(start_pos, seq_len, device=x.device, dtype=x.dtype)

        next_layers: list[LayerKV] = []
        for idx, block in enumerate(self.blocks):
            layer_past = None if past_kv is None else past_kv.layers[idx]
            x, layer_next = block(x, cos=cos, sin=sin, past_kv=layer_past)
            if use_cache:
                next_layers.append(layer_next)

        logits = self.lm_head(self.final_norm(x))
        return logits, (ModernKVCache(next_layers) if use_cache else None)

    @torch.no_grad()
    def generate_without_cache(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        return_step_logits: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        tokens = prompt_ids.clone()
        step_logits: list[torch.Tensor] = []
        for _ in range(max_new_tokens):
            logits, _ = self.forward(tokens, past_kv=None, use_cache=False)
            last_logits = logits[:, -1, :]
            if return_step_logits:
                step_logits.append(last_logits.detach().clone())
            next_token = last_logits.argmax(dim=-1, keepdim=True)
            tokens = torch.cat([tokens, next_token], dim=1)
        return tokens, step_logits

    @torch.no_grad()
    def generate_with_cache(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        return_step_logits: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor], ModernKVCache | None]:
        tokens = prompt_ids.clone()
        step_logits: list[torch.Tensor] = []
        if max_new_tokens <= 0:
            return tokens, step_logits, None

        logits, cache = self.forward(prompt_ids, past_kv=None, use_cache=True)
        last_logits = logits[:, -1, :]
        if return_step_logits:
            step_logits.append(last_logits.detach().clone())
        next_token = last_logits.argmax(dim=-1, keepdim=True)
        tokens = torch.cat([tokens, next_token], dim=1)

        for _ in range(max_new_tokens - 1):
            logits, cache = self.forward(next_token, past_kv=cache, use_cache=True)
            last_logits = logits[:, -1, :]
            if return_step_logits:
                step_logits.append(last_logits.detach().clone())
            next_token = last_logits.argmax(dim=-1, keepdim=True)
            tokens = torch.cat([tokens, next_token], dim=1)

        return tokens, step_logits, cache
