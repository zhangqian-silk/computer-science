# 贡献指南

写作、绘图、样式与验证要求统一见仓库根目录 [`AGENTS.md`](./AGENTS.md)；本文件只维护贡献与提交流程。

## 贡献流程

1. 确定变更范围，遵循 `AGENTS.md` 中的目录边界与 kebab-case 命名规范。
2. 完成正文或样式改动后，依次执行母语朗读复核、`npm run check`、`npm run docs:build` 与 `git diff --check`；涉及样式或 SVG 改动时补齐真实浏览器浅/深色与 390px 窄屏验收。
3. 提交前检查 diff，确认无无关文件或临时截图混入。AI 辅助贡献遵循同一流程，不维护独立规范。

## 提交规范

使用 [Conventional Commits](https://www.conventionalcommits.org/) 格式：

```text
<type>(<scope>): <description>

[optional body]

[optional footer]
```

常用类型：`docs`（文档）、`feat`（功能）、`fix`（修复）、`refactor`（重构）、`style`（样式）、`test`（测试）、`chore`（构建与工具）。

### 示例

```text
docs(fundamentals/network): rewrite TCP guide with semantic SVGs and RFC citations

- restructure around connection lifecycle, reliability, and congestion control
- replace legacy screenshots with multi-role semantic SVGs
- replace secondary blog links with RFC 9293 and RFC 5681 citations
```
