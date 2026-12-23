# Lab 06 · 分布式训练与 5D 并行

- **对应文档**：[分布式训练与并行策略：通信原语、ZeRO 与 5D 并行](../../distributed-training-parallelism.md)
- **前置 Lab**：`05-training-memory-roofline`

## 推荐代码阅读顺序（3 步）

1. 单步演示：`scripts/walkthrough_distributed.py`
2. 核心实现：`distributed_parallelism/parallel.py`
3. 多进程 Gloo DDP 与 Megatron TP 数值等价测试：`tests/test_distributed.py`

## 验证内容

1. **ZeRO-1/2/3 与 Ring AllReduce 核算**：验证 8 卡下三级分片单卡静态显存缩减与 `algbw -> busbw` 换算。
2. **1F1B 流水线气泡公式**：验证增大微批次数 $M$ 与交错虚拟分段 $v$ 对气泡率的定量压缩。
3. **Megatron-LM 张量并行（TP=2/4）数值等价**：验证 FFN 列切 + 行切（仅末尾 1 次归约）的前向输出与反向梯度和单卡基线误差 $< 10^{-6}$。
4. **真实多进程 Gloo DDP 等价性**：单机 CPU 直接拉起 2 进程 `torch.distributed`（Gloo 后端）完成真实 `all_reduce` 梯度平均与参数更新，核对权重与单卡同等全局批次误差 $< 10^{-6}$（多卡 GPU 环境将 `backend` 切为 `nccl` 即可复用）。

## 快速运行

```bash
cd ai/infra/labs/06-distributed-parallelism
uv sync
uv run python scripts/walkthrough_distributed.py
uv run pytest -v
```
