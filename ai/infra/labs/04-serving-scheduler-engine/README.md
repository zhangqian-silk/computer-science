# Lab 04 · 在线推理调度、RadixAttention、投机采样与约束解码

- **对应文档**：[在线推理调度与引擎架构：批处理、PD 分离与投机采样](../../serving-scheduling-and-engines.md)
- **前置 Lab**：`03-inference-bandwidth-paging`

## 推荐代码阅读顺序（3 步）

1. 单步演示：`scripts/walkthrough_serving.py`
2. 核心实现：`serving_scheduler_engine/scheduler.py` → `radix_cache.py` → `speculative.py` → `sampling.py`
3. 调度、无偏性与约束解码测试：`tests/test_serving_engine.py`

## 验证内容

1. **三种批调度同流量对照**：固定到达轨迹，实测对比 `Static Batching`、`Continuous Batching` 与 `Chunked Prefill` 的总吞吐、TTFT、P99 / Max ITL 尖刺、Goodput 与 KV 压力抢占恢复。
2. **RadixAttention 压缩前缀树缓存**：实现边分裂、最长公共前缀复用、活跃路径引用锁（防运行期误驱逐）与 LRU 叶节点回收。
3. **投机采样无偏性验证**：实现拒绝采样 + 残差分布重采样 $\operatorname{normalize}(\max(0, p - q))$，通过大规模蒙特卡洛采样验证最终输出分布与目标分布严格无偏。
4. **解码采样与结构化约束解码**：实现 Temperature / Top-k / Top-p 采样与 `JsonStatusFSM` 压缩有限状态机，验证在误导性 logits 下依然 100% 输出合法 JSON。

## 快速运行

```bash
cd ai/infra/labs/04-serving-scheduler-engine
uv sync
uv run python scripts/walkthrough_serving.py
uv run pytest -v
```
