"""单步透视演示（基础版）：用 3 个字符 ("hi!") 和极小维度看清每一步张量与缓存变化。"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from mini_decoder_kv import MiniDecoderLM, ModelConfig


def _fmt_vec(vec: torch.Tensor) -> str:
    return "[" + ", ".join(f"{v:+.3f}" for v in vec.tolist()) + "]"


@torch.no_grad()
def main() -> None:
    torch.manual_seed(7)
    cfg = ModelConfig(
        vocab_size=256,
        d_model=8,      # 每个字用 8 个小数表示
        n_layers=1,     # 只有 1 层
        n_heads=2,      # 标准多头：2 个头，每头 4 维
        d_ff=32,        # 经典两层前馈中间宽度 4 * d_model
        max_seq_len=32,
    )
    model = MiniDecoderLM(cfg)
    model.eval()

    prompt = "hi!"
    prompt_ids = torch.tensor([list(prompt.encode("utf-8"))], dtype=torch.long)  # [1, 3]
    labels = list(prompt)

    print("============================================================")
    print("第 1 站：字符 -> 字节 ID -> 两张查表相加（字向量 + 位置向量）")
    print("============================================================")
    print(f"原始输入: {prompt!r}")
    print(f"字节 ID : {prompt_ids.tolist()[0]}  (形状 {list(prompt_ids.shape)} = [batch=1, seq=3])")

    tok_vec = model.tok_emb(prompt_ids)                              # [1, 3, 8]
    pos_vec = model.pos_emb(torch.arange(3))[None, :, :]             # [1, 3, 8]
    x = tok_vec + pos_vec
    print(f"相加结果: 形状 {list(x.shape)} = [batch=1, seq=3, d_model=8]")
    for idx, ch in enumerate(labels):
        print(f"  位置 {idx} ({ch!r}, id={prompt_ids[0, idx].item():3d}) 字+位置 -> {_fmt_vec(x[0, idx])}")

    print("\n============================================================")
    print("第 2 站：Prefill（一次送入 3 个字，标准多头注意力 + 写初始缓存）")
    print("============================================================")
    block = model.blocks[0]
    attn = block.attn
    h = block.attn_norm(x)

    q = attn._split_heads(attn.w_q(h))  # [1, 2, 3, 4]
    k = attn._split_heads(attn.w_k(h))  # [1, 2, 3, 4]
    v = attn._split_heads(attn.w_v(h))  # [1, 2, 3, 4]
    print(f"标准 MHA 形状: Q={list(q.shape)}, K={list(k.shape)}, V={list(v.shape)} (2个头，各自独享 K/V)")

    scores = torch.matmul(q, k.transpose(-2, -1)) * attn.scale
    q_pos = torch.arange(3)[:, None]
    k_pos = torch.arange(3)[None, :]
    scores = scores.masked_fill((k_pos > q_pos)[None, None, :, :], float("-inf"))
    probs = F.softmax(scores, dim=-1)  # [1, 2, 3, 3]

    print("\nHead 0 的 3x3 注意力权重（行=当前字，列=回看的历史字；上三角严格为 0）：")
    print("         " + "  ".join(f"看 {ch!r:>3}" for ch in labels))
    for i, ch in enumerate(labels):
        row = "  ".join(f"{probs[0, 0, i, j].item():6.3f}" for j in range(3))
        print(f"  字 {ch!r} : {row}")

    logits_prefill, cache = model(prompt_ids, past_kv=None, use_cache=True)
    assert cache is not None
    next_id = logits_prefill[:, -1, :].argmax(dim=-1, keepdim=True)
    print(f"\nPrefill 完成，KV Cache 写入完成：已缓存 {cache.seq_len} 格，占用 {cache.actual_bytes()} 字节")
    print(f"理论公式 2*L*B*S*n_heads*head_dim*b = 2*1*1*3*2*4*4 = {cfg.theoretical_kv_bytes(1, 3, torch.float32)} 字节")
    print(f"由最后位置 '!' 预测出的下一个字节 ID: {next_id.item()} (未训练模型随机输出)")

    print("\n============================================================")
    print("第 3 站：Decode 第 1 步（只喂 1 个新字）—— 无 Cache vs 有 KV Cache")
    print("============================================================")
    full_4 = torch.cat([prompt_ids, next_id], dim=1)  # [1, 4]
    logits_full, _ = model(full_4, past_kv=None, use_cache=False)
    logits_inc, cache_4 = model(next_id, past_kv=cache, use_cache=True)
    assert cache_4 is not None

    print(f"无 Cache 路径：输入形状 {list(full_4.shape)} -> 被迫把前 3 个字 + 1 个新字全部重算一遍")
    print(f"KV Cache 路径：输入形状 {list(next_id.shape)} -> 只查位置表 pos_emb[3]，只算这 1 个新字")
    print(f"缓存变化     ：格数 {cache.seq_len} -> {cache_4.seq_len}，字节数 {cache.actual_bytes()} -> {cache_4.actual_bytes()} 字节")

    # 查看新字对 4 格历史的注意力分布
    x_new = model.tok_emb(next_id) + model.pos_emb(torch.tensor([3]))[None, :, :]
    h_new = block.attn_norm(x_new)
    q_new = attn._split_heads(attn.w_q(h_new))
    k_new = attn._split_heads(attn.w_k(h_new))
    k_all = torch.cat([cache.layers[0][0], k_new], dim=2)
    probs_new = F.softmax(torch.matmul(q_new, k_all.transpose(-2, -1)) * attn.scale, dim=-1)
    all_labels = labels + [f"#{next_id.item()}"]
    row_str = "  ".join(f"{lbl}:{probs_new[0, 0, 0, j].item():.3f}" for j, lbl in enumerate(all_labels))
    print(f"新字 Head 0 对 4 格历史的注意力分布：{row_str}")

    diff_ok = (logits_full[:, -1, :] - logits_inc[:, -1, :]).abs().max().item()
    print(f"【数值对账】无 Cache vs 有 KV Cache 最大 logits 误差 = {diff_ok:.3e}（数学完全等价）")

    print("\n============================================================")
    print("第 4 站：反面教材 —— 如果 Decode 时忘了传位置偏移（误查 pos_emb[0]）")
    print("============================================================")
    logits_buggy, _ = model(next_id, past_kv=cache, use_cache=True, pos_offset=0)
    diff_buggy = (logits_full[:, -1, :] - logits_buggy[:, -1, :]).abs().max().item()
    print(f"正常路径误差 (pos_offset=3): {diff_ok:.3e}")
    print(f"漏传偏移误差 (pos_offset=0): {diff_buggy:.3e}（位置错了，输出立刻跑偏）")


if __name__ == "__main__":
    main()
