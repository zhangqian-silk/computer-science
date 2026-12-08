# Model

本分区聚焦大语言模型与表征学习本身，沿「基础 → 表示 → 机制 → 架构 → 评估」五个子域递进展开：解释原始数据如何进入向量空间、内部计算机制如何组织信息与参数、各类模型架构如何演化，以及能力主张如何通过严谨评测落地为证据。

---

## 子域划分

| 子域 | 核心问题 | 起点 |
| --- | --- | --- |
| [基础](./foundations/index.md) | 数学符号、训练闭环、Tensor 内存布局与数值稳定性 | [数学与符号约定](./foundations/math-notation.md) |
| [表示](./representation/index.md) | 离散对象如何切分、编码为连续向量并支撑检索与多模态对齐 | [Tokenization](./representation/tokenization.md) |
| [机制](./mechanism/index.md) | Attention、位置编码、长上下文扩展、归一化、MoE 与 LoRA 的计算规则 | [Attention](./mechanism/attention.md) |
| [架构](./architecture/index.md) | 从 N-gram、RNN、Seq2Seq 到 Transformer、BERT/GPT 与状态空间模型的演进 | [模型地图](./architecture/index.md) |
| [评估](./evaluation/index.md) | 语言概率、表示几何、检索、生成与长上下文能力的度量口径与边界 | [评估设计](./evaluation/index.md) |

---

## 与 Infra、Agent 的边界

- **向下衔接 [Infra](../infra/mini-transformer-and-kv-cache.md)**：本分区停留在数学定义、张量形状与渐近复杂度层面；算力利用率、显存带宽、分页 KV、并行通信与 GPU 算子实现归入 Infra 层。
- **向上衔接 [Agent](../agent/paradigms.md)**：本分区将模型视为条件概率生成与表征模块；围绕模型构建的调用接口、上下文工程、工具执行与权限管控归入 Agent 层。
