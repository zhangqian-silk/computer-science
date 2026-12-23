"""Lab 3 模块 B：PagedAttention 分页 KV 分配器（含 COW）与离散块池间接寻址核。

==============================================================================
虚拟内存分页映射到 KV Cache（对照操作系统页表）
==============================================================================
  逻辑序列位置 p  ──►  logical_block = p // block_size
                       slot_offset   = p %  block_size
                       physical_bid  = block_table[logical_block]
                       真实槽位      = k_pool[physical_bid, :, slot_offset, :]

四大硬不变量（任何并发准入、分叉 COW、释放、OOM 都绝不可破坏）：
  1. 块数守恒   : len(free_blocks) + active_unique_blocks == num_blocks
  2. 原子准入   : 剩余块不足时整笔拒绝，绝不产生部分分配泄漏
  3. 写时复制   : 写入 refcount > 1 的共享尾块前必须拷贝到新块并隔离
  4. 幂等释放   : 仅当 refcount 降至 0 时归还 free_blocks，重复 release 无副作用
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch
import torch.nn.functional as F


@dataclass
class SequenceState:
    seq_id: int
    num_tokens: int = 0
    block_table: list[int] = field(default_factory=list)


class PagedKVPool:
    """单层物理 KV 块池：形状 [num_blocks, n_kv_heads, block_size, head_dim]。"""

    def __init__(self, num_blocks: int, block_size: int, n_kv_heads: int, head_dim: int) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.k_pool = torch.zeros(num_blocks, n_kv_heads, block_size, head_dim)
        self.v_pool = torch.zeros(num_blocks, n_kv_heads, block_size, head_dim)

    def write_slot(self, physical_bid: int, slot: int, k_vec: torch.Tensor, v_vec: torch.Tensor) -> None:
        """向指定物理块的第 slot 格写入单个 token 的 (k, v)，形状 [n_kv_heads, head_dim]。"""
        self.k_pool[physical_bid, :, slot, :] = k_vec
        self.v_pool[physical_bid, :, slot, :] = v_vec

    def copy_block(self, src_bid: int, dst_bid: int) -> None:
        """写时复制（Copy-on-Write）时拷贝整块 KV 内容。"""
        self.k_pool[dst_bid].copy_(self.k_pool[src_bid])
        self.v_pool[dst_bid].copy_(self.v_pool[src_bid])


class PagedKVAllocator:
    """管理物理块池、引用计数、原子分配、Fork 零拷贝共享与写时复制的分配器。"""

    def __init__(self, num_blocks: int, block_size: int, pool: PagedKVPool | None = None) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.pool = pool
        self.free_blocks: list[int] = list(range(num_blocks - 1, -1, -1))
        self.refcount: dict[int, int] = {bid: 0 for bid in range(num_blocks)}
        self.sequences: dict[int, SequenceState] = {}

    def assert_invariants(self) -> None:
        """随时可调用的自检守卫：验证总块数守恒、无重复空闲块、无负引用。"""
        free_set = set(self.free_blocks)
        assert len(free_set) == len(self.free_blocks), "Duplicate block id found in free_blocks!"
        active_blocks = {bid for bid, ref in self.refcount.items() if ref > 0}
        assert all(ref >= 0 for ref in self.refcount.values()), "Negative refcount detected!"
        assert free_set.isdisjoint(active_blocks), "Block simultaneously free and active!"
        assert len(free_set) + len(active_blocks) == self.num_blocks, "Total block conservation violated!"

    def allocate_sequence(self, seq_id: int, prompt_len: int) -> bool:
        """为新序列原子分配容纳 prompt_len 个词元所需的物理块。"""
        if seq_id in self.sequences:
            raise ValueError(f"Sequence {seq_id} already exists")
        needed = math.ceil(prompt_len / self.block_size) if prompt_len > 0 else 0
        if len(self.free_blocks) < needed:
            return False  # 原子准入失败：不修改任何状态

        table: list[int] = []
        for _ in range(needed):
            bid = self.free_blocks.pop()
            self.refcount[bid] = 1
            table.append(bid)
        self.sequences[seq_id] = SequenceState(seq_id=seq_id, num_tokens=prompt_len, block_table=table)
        return True

    def fork_sequence(self, src_seq_id: int, dst_seq_id: int) -> None:
        """零拷贝分叉：目标序列直接复用源序列全部物理块，仅递增引用计数。"""
        if dst_seq_id in self.sequences:
            raise ValueError(f"Sequence {dst_seq_id} already exists")
        src = self.sequences[src_seq_id]
        for bid in src.block_table:
            self.refcount[bid] += 1
        self.sequences[dst_seq_id] = SequenceState(
            seq_id=dst_seq_id,
            num_tokens=src.num_tokens,
            block_table=list(src.block_table),
        )

    def append_token(
        self,
        seq_id: int,
        k_vec: torch.Tensor | None = None,
        v_vec: torch.Tensor | None = None,
    ) -> bool:
        """为序列追加 1 个新词元槽位；若跨入新块或命中共享尾块则按需分配/触发 COW。"""
        seq = self.sequences[seq_id]
        pos = seq.num_tokens
        slot = pos % self.block_size

        if slot == 0:
            # 刚填满上一块（或序列为空），需要申请 1 个全新物理块
            if not self.free_blocks:
                return False
            new_bid = self.free_blocks.pop()
            self.refcount[new_bid] = 1
            seq.block_table.append(new_bid)
            target_bid = new_bid
        else:
            # 写入当前尾块前，先检查是否被其他序列共享（COW 隔离保护）
            tail_bid = seq.block_table[-1]
            if self.refcount[tail_bid] > 1:
                if not self.free_blocks:
                    return False
                new_bid = self.free_blocks.pop()
                if self.pool is not None:
                    self.pool.copy_block(src_bid=tail_bid, dst_bid=new_bid)
                self.refcount[tail_bid] -= 1
                self.refcount[new_bid] = 1
                seq.block_table[-1] = new_bid
                target_bid = new_bid
            else:
                target_bid = tail_bid

        if self.pool is not None and k_vec is not None and v_vec is not None:
            self.pool.write_slot(target_bid, slot, k_vec, v_vec)

        seq.num_tokens += 1
        return True

    def write_prompt_kv(self, seq_id: int, k_seq: torch.Tensor, v_seq: torch.Tensor) -> None:
        """将连续提示词张量 [n_kv_heads, S, head_dim] 按块表写入物理块池。"""
        assert self.pool is not None
        seq = self.sequences[seq_id]
        assert k_seq.shape[1] == seq.num_tokens
        for pos in range(seq.num_tokens):
            bid = seq.block_table[pos // self.block_size]
            slot = pos % self.block_size
            self.pool.write_slot(bid, slot, k_seq[:, pos, :], v_seq[:, pos, :])

    def release_sequence(self, seq_id: int) -> None:
        """幂等释放：递减每块引用计数，仅当归零时还回空闲链表。"""
        seq = self.sequences.pop(seq_id, None)
        if seq is None:
            return
        while seq.block_table:
            bid = seq.block_table.pop()
            self.refcount[bid] -= 1
            if self.refcount[bid] == 0:
                self.free_blocks.append(bid)

    def internal_fragmentation_ratio(self) -> float:
        """计算当前活跃序列在已占物理槽位中的内部碎片占比。"""
        if not self.sequences:
            return 0.0
        total_tokens = sum(s.num_tokens for s in self.sequences.values())
        unique_active_blocks = sum(1 for ref in self.refcount.values() if ref > 0)
        capacity = unique_active_blocks * self.block_size
        if capacity == 0:
            return 0.0
        return max(0.0, (capacity - total_tokens) / capacity)


@torch.no_grad()
def paged_attention_single_query(
    q: torch.Tensor,
    pool: PagedKVPool,
    block_table: list[int],
    seq_len: int,
) -> torch.Tensor:
    """按块表间接寻址执行单步 Decode 注意力，验证其与连续存储标准注意力的数学等价性。

    Args:
        q           : 当前新词元查询向量 [n_kv_heads, head_dim]
        pool        : 物理 KV 块池
        block_table : 该序列的逻辑块 -> 物理块映射表
        seq_len     : 该序列当前总长度 S
    """
    scale = pool.head_dim**-0.5
    # 通过块表逐位置收集离散物理块中的 K、V（生产 GPU 核在片上直接按块表加载，无需显式拼接拷贝）
    ks = []
    vs = []
    for pos in range(seq_len):
        bid = block_table[pos // pool.block_size]
        slot = pos % pool.block_size
        ks.append(pool.k_pool[bid, :, slot, :])
        vs.append(pool.v_pool[bid, :, slot, :])
    k_mat = torch.stack(ks, dim=1)  # [n_kv_heads, S, head_dim]
    v_mat = torch.stack(vs, dim=1)

    scores = torch.einsum("hd,hsd->hs", q, k_mat) * scale
    weights = F.softmax(scores, dim=-1)
    return torch.einsum("hs,hsd->hd", weights, v_mat)
