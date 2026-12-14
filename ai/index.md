# 人工智能

本知识库按工程抽象边界将 AI 体系收敛为三个正交层级：**Model** 解决「表示、计算机制、模型架构与能力评估」，**Infra** 解决「算力、显存带宽、通信并行与在线调度」，**Agent** 解决「如何把无状态模型与上下文、工具、记忆和控制流组装成可靠系统」。

<LearningRoadmap />

首次系统学习建议从 Model 层的分类与训练基础切入；已有基础则直接按目标层级与阅读路线进入，遇到前置缺口再回溯对应专题。

---

## 三层架构

| 层级 | 核心问题 | 涵盖范围 | 入口 |
| --- | --- | --- | --- |
| **[Model](./model/index.md)** | 对象怎样表示、机制如何组织、架构怎样演进、能力如何评测 | 基础 · 表示 · 机制 · 架构 · 评估 | [进入 Model](./model/index.md) |
| **[Infra](./infra/mini-transformer-and-kv-cache.md)** | GPU、显存带宽、通信并行与在线调度如何把模型变成可运行系统 | KV Cache · Roofline · 量化分页 · 引擎调度 · 5D 并行 · Triton 算子 | [最小 Decoder 与 KV Cache](./infra/mini-transformer-and-kv-cache.md) |
| **[Agent](./agent/paradigms.md)** | 如何把模型调用、工具技能、上下文供给与权限边界组成可执行系统 | 执行范式 · 模型接口 · Prompt · 工具与 Skills · 上下文/压缩/记忆/知识库 · 扩展与工程接入 | [Agent 执行范式](./agent/paradigms.md) |

---

## 常用阅读路线

### 语言模型主线（Model）

[NLP 方法演化](./model/foundations/nlp-history.md) → [N-gram](./model/architecture/n-gram.md) → [NPLM](./model/architecture/nplm.md) → [RNN](./model/architecture/rnn.md) → [LSTM](./model/architecture/lstm.md) → [Seq2Seq](./model/architecture/seq2seq.md) → [Transformer](./model/architecture/transformer.md) → [BERT](./model/architecture/bert.md) / [GPT](./model/architecture/gpt.md)

关注上下文如何从固定窗口、递归状态演化为全局交互，以及训练目标如何从任务专用转向预训练。

### 表示与检索主线（Model）

[Embedding](./model/representation/embedding.md) → [word2vec](./model/representation/word2vec.md) → [文本嵌入](./model/representation/text-embedding.md) → [向量检索](./model/representation/vector-retrieval.md) → [检索评估](./model/evaluation/retrieval-evaluation.md)

将「向量是什么」「向量如何学到」「向量怎样部署」「系统怎样验收」分开理清。

### 推理与训练系统主线（Infra）

- **推理引擎**：[Tokenization](./model/representation/tokenization.md) → [Transformer](./model/architecture/transformer.md) → [Tensor 与内存](./model/foundations/tensor-and-memory.md) → [最小 Decoder 与 KV Cache](./infra/mini-transformer-and-kv-cache.md) → [推理带宽、量化与分页 KV](./infra/inference-bandwidth-and-kv-paging.md) → [在线推理调度与引擎架构](./infra/serving-scheduling-and-engines.md) → [GPU 执行模型与 Triton 算子](./infra/gpu-and-triton-kernels.md)
- **分布式训练**：[神经网络训练基础](./model/foundations/neural-network-basics.md) → [数值计算](./model/foundations/numerical-computing.md) → [单卡训练显存与 Roofline](./infra/training-memory-and-roofline.md) → [分布式训练与 5D 并行](./infra/distributed-training-parallelism.md) → [GPU 执行模型与 Triton 算子](./infra/gpu-and-triton-kernels.md)

### Agent 工程主线（Agent）

[执行范式](./agent/paradigms.md) → [模型调用接口](./agent/model.md) → [Prompt 工程](./agent/prompt-engineering.md) → [工具调用机制](./agent/tool-mechanics.md) → [Skills](./agent/skills.md) → [上下文工程](./agent/context-engineering.md) → [上下文压缩](./agent/compression.md) → [记忆系统](./agent/memory.md) → [领域知识库](./agent/knowledge.md) → [扩展机制](./agent/extensions.md) → [工程接入](./agent/integration.md)

把外部证据、语言生成和真实动作拆分为独立接口：检索到文档不代表回答忠实，模型发出工具调用请求也不代表动作已获授权或执行成功。

---

## 阅读约定

- 完整模型由表示、机制、训练目标和推理接口共同定义；
- 指标必须结合数据集、切分方式和任务边界解读，单个分数不构成完整结论；
- 渐近复杂度只刻画主导项，实际耗时仍取决于批量大小、硬件带宽、算子融合与内存访问模式；
- 交互实验用于隔离单个机制或成本关系，正文负责补齐假设、版本与适用边界。
