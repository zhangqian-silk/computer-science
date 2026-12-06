# Agent 领域补充

通用写作、证据与展示规范以仓库根 `AGENTS.md` 为准；本文件只记录 `ai/agent/` 的专题结构、独立发布约定与排版复用。

## 独立成篇与关联概念边界

- 本目录文档均按「可独立发表的技术博客」编写，正文不写站内前置依赖或「详见某篇」式互链；网站阅读顺序由 `.vitepress/config.mts` 中的侧边栏显式排定。
- 涉及相邻概念时不做生硬的「禁止重复」，也不设固定字数或句数上限，以单篇读者的实际理解需要为准：交代该概念与本篇主问题直接相关的接口、机制和约束，但不展开该概念自身的内部实现全貌。
- 例子服务于机制或判据，不强求每篇套用贯穿案例：讲同一对象的逐步构造或改写时适合一案到底（如 `prompt-engineering.md`）；讲架构光谱、协议或系统边界时以机制定义、结构图与对比表为主干，仅在关键易混节点点到为止举精准短例。末尾尽量落到可速查的现象对策表或按工程代价递增的选型顺序。

## 规划目录与命名

文件保持平铺在 `ai/agent/`，不重复添加 `agent-` 前缀；按网站展示顺序规划为五组：

| 分组 | 文件名 | 专题定位 |
| --- | --- | --- |
| 范式与调用底座 | `paradigms.md` | 执行范式与控制流光谱 |
| 范式与调用底座 | `model.md` | 模型调用接口与生成约束（后续吸收 `model-internals.md` 调用侧要点） |
| 范式与调用底座 | `prompt-engineering.md` | Prompt 工程（已定稿风格母本） |
| 上下文与信息供给 | `context-engineering.md` | 上下文工程与工作集治理 |
| 上下文与信息供给 | `compression.md` | 上下文压缩策略与缓存博弈 |
| 上下文与信息供给 | `memory.md` | 记忆系统（跨会话建模、写链路与召回） |
| 上下文与信息供给 | `knowledge.md` | 领域知识库（RAG 与非 RAG 路线选型） |
| 能力、工具与管控 | `tool-mechanics.md` | 工具调用机制、契约与协议 |
| 能力、工具与管控 | `core-tools.md` | 基础工具原语与代码执行能力（规划新增） |
| 能力、工具与管控 | `skills.md` | Skills 按需加载的过程性知识 |
| 能力、工具与管控 | `extensions.md` | 扩展机制：Hook 与 Middleware |
| 运行时与协作 | `harness.md` | Harness 与运行时工程（规划新增） |
| 运行时与协作 | `integration.md` | 工程接入（宿主协议、审批与隔离） |
| 运行时与协作 | `multi-agent.md` | 多 Agent 协作与交接契约（规划新增） |
| 评估与演进 | `evaluation.md` | 评估、可观测性与持续进化（规划新增） |

## 排版与样式复用

- 新写或重写的专题统一在 frontmatter 声明 `pageClass: cs-article`，直接复用 `.vitepress/theme/styles/components/article.css` 提供的静态原语（`.cs-table-wrap` / `.cs-line-table`、`figure.cs-fig`、`.cs-pair`、`.cs-spec`、`.cs-annot` / `.cs-seg`、`ol.cs-steps`、`.cs-facts`），不在单篇内联大段 `<style>`。
- 涉及具体产品（Claude Code、Codex、OpenAI / Anthropic API、MCP Server 等）仅用于说明设计分歧或提供一手源码佐证，并注明核对日期，不在正文铺设全行业参数速查表。
