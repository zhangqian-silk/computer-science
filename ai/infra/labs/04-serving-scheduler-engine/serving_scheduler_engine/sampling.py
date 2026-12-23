"""解码采样与结构化约束输出（Temperature / Top-k / Top-p + 有限状态机词表掩码）。

对应文档：在线推理调度与引擎架构 -> 「解码采样与结构化约束输出」
"""

from __future__ import annotations

import torch


def apply_temperature_topk_topp(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    allowed_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """对单步打分张量 logits ([V] 或 [B, V]) 依次施加约束掩码、温度缩放、Top-k 与 Top-p 截断。

    说明：
      1. 约束解码掩码（allowed_mask）必须在采样前直接将非法词元置为 -inf，
         保证后续无论温度或 Top-k/Top-p 如何设置，非法词元概率严格为 0。
      2. 若 top_p 过滤导致整行无候选，强制保留概率最高的 1 个合法词元防全 -inf NaN。
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    out = logits.clone().float()
    if allowed_mask is not None:
        if not allowed_mask.any():
            raise ValueError("allowed_mask must allow at least one token")
        out = out.masked_fill(~allowed_mask, float("-inf"))

    out = out / temperature

    if top_k is not None and 0 < top_k < out.shape[-1]:
        kth_vals = torch.topk(out, k=top_k, dim=-1).values[..., -1, None]
        out = out.masked_fill(out < kth_vals, float("-inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(out, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        # 去掉累积概率超过 top_p 之后的尾部，但始终保留排序第 0 位（最高分合法词元）
        remove_mask = cum_probs > top_p
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        out = torch.full_like(out, float("-inf"))
        out.scatter_(dim=-1, index=sorted_idx, src=sorted_logits)

    return out


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    allowed_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """从单条序列的 [V] 维 logits 中采样下一个词元 ID（temperature=0 走确定性贪心）。"""
    if temperature == 0.0:
        masked = logits.clone().float()
        if allowed_mask is not None:
            if not allowed_mask.any():
                raise ValueError("allowed_mask must allow at least one token")
            masked = masked.masked_fill(~allowed_mask, float("-inf"))
        return int(masked.argmax(dim=-1).item())

    filtered = apply_temperature_topk_topp(
        logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        allowed_mask=allowed_mask,
    )
    probs = torch.softmax(filtered, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


class JsonStatusFSM:
    """极简字节级有限状态机（FSM）：强制生成合法 JSON 对象 `{"ok":true}` 或 `{"ok":false}`。

    同时演示 SGLang Compressed FSM 的核心思想：
      - 确定性字面量前缀 `{"ok":` 与后缀 `}` 无需逐字符分支，可由 `compressed_jump()` 一步跃迁；
      - 仅在真正分支位（`t` vs `f`）向模型发出 2 候选允许掩码，其余全部 254 个字节置为 -inf。
    """

    PREFIX = b'{"ok":'
    TRUE_BODY = b"true"
    FALSE_BODY = b"false"
    SUFFIX = b"}"

    def __init__(self) -> None:
        self.generated = bytearray()

    @property
    def is_done(self) -> bool:
        return bytes(self.generated) in (
            self.PREFIX + self.TRUE_BODY + self.SUFFIX,
            self.PREFIX + self.FALSE_BODY + self.SUFFIX,
        )

    def allowed_byte_mask(self, vocab_size: int = 256) -> torch.Tensor:
        """返回当前状态合法的字节布尔掩码 [vocab_size]。"""
        mask = torch.zeros(vocab_size, dtype=torch.bool)
        cur = bytes(self.generated)
        candidates = (
            self.PREFIX + self.TRUE_BODY + self.SUFFIX,
            self.PREFIX + self.FALSE_BODY + self.SUFFIX,
        )
        for target in candidates:
            if target.startswith(cur) and len(cur) < len(target):
                mask[target[len(cur)]] = True
        return mask

    def step(self, byte_id: int) -> None:
        mask = self.allowed_byte_mask()
        if not mask[byte_id]:
            raise ValueError(f"Byte {byte_id!r} violates FSM grammar at prefix {bytes(self.generated)!r}")
        self.generated.append(byte_id)

    def compressed_jump(self) -> bytes:
        """若接下来连续多个字节唯一确定（无分支），一次性压缩跃迁（Compressed FSM 思想）。"""
        jumped = bytearray()
        while not self.is_done:
            mask = self.allowed_byte_mask()
            allowed = torch.where(mask)[0]
            if allowed.numel() != 1:
                break
            b_id = int(allowed[0].item())
            self.generated.append(b_id)
            jumped.append(b_id)
        return bytes(jumped)
