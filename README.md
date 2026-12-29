# Computer Science

以第一性原理与工程约束为主线的个人计算机科学知识库，基于精简 VitePress 与静态语义 SVG 构建，主题分区随持续整理动态演进（当前目录与阅读顺序以 `.vitepress/config.mts` 和在线站点为准）。

- 在线站点：<https://zhangqian-silk.github.io/computer-science/>
- 写作、绘图与验证规范：[`AGENTS.md`](./AGENTS.md)
- 贡献与提交流程：[`CONTRIBUTING.md`](./CONTRIBUTING.md)

## 本地开发与校验

需要 Node.js ≥ 20：

```bash
npm ci
npm run docs:dev      # 本地预览
npm run check         # 设计系统 token 与 7 套主题浅/深色对比度校验
npm run docs:build    # 构建静态站点
```
