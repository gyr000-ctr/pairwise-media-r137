# waterrefract

## 题面（可直接粘贴）

水折射（法线扰动 + 斯涅尔折射 + 深度衰减）。约束：必须按水面法线与视线求折射方向并用斯涅尔定律，折射角与解析式 ≤1e-9；折射方向必须向量化（长度 1，≤1e-9）；折射强度必须随深度单调衰减（可测）；折射后屏幕偏移不超过解析上界（≤1e-12）；1 万次求值不超过 500 ms；非法折射率与非法法线可区分报错。 工作目录为仓库内的 waterrefract/。 验收：cd waterrefract && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd waterrefract && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
