"""Lab 4 模块 B：SGLang RadixAttention 压缩前缀树缓存（RadixPrefixCache）。

核心数据结构与不变量：
  - 每个节点承载一段词元切片 key: tuple[int, ...]（对应这段前缀已算好的 KV 槽位）；
  - 新请求到来时从根节点向下匹配最长公共前缀，若落在某条边中间则先分裂（Split）该节点；
  - 正在运行中的请求对整条祖先路径加锁（lock_ref > 0），确保活跃 KV 绝不被驱逐；
  - 显存紧张时，仅驱逐 lock_ref == 0 的叶子节点，按 last_access 最早者（LRU）逐个回收。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class _RadixNode:
    key: tuple[int, ...] = ()
    parent: _RadixNode | None = None
    children: dict[int, _RadixNode] = field(default_factory=dict)
    lock_ref: int = 0
    last_access: int = 0


def _common_prefix_len(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


class RadixPrefixCache:
    """支持最长前缀命中、边分裂、活跃引用锁定与 LRU 叶节点驱逐的压缩前缀树。"""

    def __init__(self, capacity_tokens: int) -> None:
        self.capacity_tokens = capacity_tokens
        self.root = _RadixNode()
        self.cached_tokens = 0
        self._tick = 0

    def _touch_path(self, node: _RadixNode) -> None:
        self._tick += 1
        cur: _RadixNode | None = node
        while cur is not None:
            cur.last_access = self._tick
            cur = cur.parent

    def _split_node(self, node: _RadixNode, split_len: int) -> _RadixNode:
        """将边 key 拆为前缀 key[:split_len] 与后缀 key[split_len:] 两个父子节点。"""
        assert node.parent is not None
        prefix_key = node.key[:split_len]
        suffix_key = node.key[split_len:]

        mid = _RadixNode(
            key=prefix_key,
            parent=node.parent,
            children={suffix_key[0]: node},
            lock_ref=node.lock_ref,
            last_access=node.last_access,
        )
        node.parent.children[prefix_key[0]] = mid
        node.parent = mid
        node.key = suffix_key
        return mid

    def match_prefix(self, tokens: list[int] | tuple[int, ...]) -> tuple[int, _RadixNode]:
        """沿前缀树匹配最长公共前缀，返回 (命中词元数, 命中末节点)。"""
        seq = tuple(tokens)
        cur = self.root
        matched = 0

        while matched < len(seq):
            first_tok = seq[matched]
            child = cur.children.get(first_tok)
            if child is None:
                break
            rem = seq[matched:]
            cpl = _common_prefix_len(child.key, rem)
            if cpl == len(child.key):
                cur = child
                matched += cpl
            else:
                # 落在边中间：分裂节点以精确锚定最长公共前缀
                cur = self._split_node(child, cpl)
                matched += cpl
                break

        self._touch_path(cur)
        return matched, cur

    def insert(self, tokens: list[int] | tuple[int, ...]) -> tuple[int, _RadixNode]:
        """将完整序列写入前缀树，返回 (本次复用的命中词元数, 对应末节点)。"""
        seq = tuple(tokens)
        matched, node = self.match_prefix(seq)
        remaining = seq[matched:]
        if remaining:
            # 写入前如超容量则先按 LRU 驱逐未锁定的叶节点
            need = self.cached_tokens + len(remaining) - self.capacity_tokens
            if need > 0:
                self.evict(need)
            self._tick += 1
            leaf = _RadixNode(key=remaining, parent=node, last_access=self._tick)
            node.children[remaining[0]] = leaf
            self.cached_tokens += len(remaining)
            node = leaf
        self._touch_path(node)
        return matched, node

    def lock(self, node: _RadixNode) -> None:
        """为活跃请求锁定从 node 到根的整条路径，防止计算期间被驱逐。"""
        cur: _RadixNode | None = node
        while cur is not None and cur is not self.root:
            cur.lock_ref += 1
            cur = cur.parent

    def unlock(self, node: _RadixNode) -> None:
        """请求结束后解除路径锁定，允许其留作冷缓存等待复用或 LRU 驱逐。"""
        cur: _RadixNode | None = node
        while cur is not None and cur is not self.root:
            assert cur.lock_ref > 0, "Unlock called more times than lock!"
            cur.lock_ref -= 1
            cur = cur.parent

    def evict(self, tokens_needed: int) -> int:
        """按 LRU 顺序逐个驱逐 lock_ref == 0 的叶子节点，返回实际释放的词元数。"""
        evicted = 0
        while evicted < tokens_needed:
            leaves: list[_RadixNode] = []
            stack = list(self.root.children.values())
            while stack:
                n = stack.pop()
                if not n.children:
                    if n.lock_ref == 0:
                        leaves.append(n)
                else:
                    stack.extend(n.children.values())
            if not leaves:
                break
            victim = min(leaves, key=lambda n: n.last_access)
            assert victim.parent is not None
            del victim.parent.children[victim.key[0]]
            victim.parent = None
            evicted += len(victim.key)
            self.cached_tokens -= len(victim.key)
        return evicted
