# Computer Science

以第一性原理与工程约束为主线的计算机科学知识库，基于精简 VitePress 与静态语义 SVG 构建。

- 在线站点：<https://zhangqian-silk.github.io/computer-science/>
- 写作、绘图与验证规范：[`AGENTS.md`](./AGENTS.md)
- 贡献与提交流程：[`CONTRIBUTING.md`](./CONTRIBUTING.md)

## 内容分区

| 分区 | 目录 | 覆盖范围 |
| --- | --- | --- |
| AI | `ai/` | Model、Infra（含 7 套可运行实验 `ai/infra/labs/`）与 Agent |
| 计算机基础 | `fundamentals/` | 操作系统、计算机网络、编译与链接、数据结构与算法、缓存与通用基础 |
| 编程语言 | `language/` | Go 运行时、类型系统、控制流与标准库 |
| 中间件 | `middleware/` | Redis、MySQL、消息队列、MongoDB 与 ZooKeeper |
| 分布式系统 | `distributed/` | 分布式理论、共识协议、分布式锁、分片、ID 与调度 |
| 系统设计 | `system_design/` | 可扩展架构方法论、高可用与安全机制、规则引擎与业务专题 |

## 本地开发与校验

需要 Node.js ≥ 20：

```bash
npm ci
npm run docs:dev      # 本地预览
npm run check         # 设计系统 token 与 7 套主题浅/深色对比度校验
npm run docs:build    # 构建静态站点
```
