# terrainpaint

## 题面（可直接粘贴）

地形绘制（分层权重图 + 压实重采样）。约束：必须用多层权重图按归一化权重混合，每像素权重和为 1（≤1e-12）；绘制笔刷后必须只重采样受影响瓦片（瓦片数少于总数，可测）；权重压实后零权重层必须被剔除且剩余层序不变（可测）；恒定笔刷不改变总权重（≤1e-12）；1 万像素不超过 700 ms；非法层数与非法笔刷半径可区分报错。 工作目录为仓库内的 terrainpaint/。 验收：cd terrainpaint && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd terrainpaint && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
