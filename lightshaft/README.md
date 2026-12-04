# lightshaft

## 题面（可直接粘贴）

光柱（屏幕空间径向模糊 + 遮挡采样 + 强度归一）。约束：必须沿光轴做径向采样并做遮挡测试加权，采样权重和为 1（≤1e-12）；遮挡样本必须被剔除且剔除比例可测；采样数增加时光柱噪声单调下降（可测）；光源在屏幕外时光柱强度为 0（可测）；1 万次查询不超过 500 ms；非法采样数与非法光轴可区分报错。 工作目录为仓库内的 lightshaft/。 验收：cd lightshaft && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd lightshaft && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
