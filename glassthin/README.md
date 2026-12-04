# glassthin

## 题面（可直接粘贴）

薄玻璃（双面折射近似 + 菲涅尔 + 色散）。约束：必须用薄壁近似做双面折射并通过菲涅尔混合反射与透射，菲涅尔反射率与解析式 ≤1e-9 且反射加透射为 1（≤1e-12）；色散必须按波长分开折射且偏离单调（可测）；垂直入射时反射率最小（可测）；1 万次求值不超过 500 ms；非法折射率与非法波长可区分报错。 工作目录为仓库内的 glassthin/。 验收：cd glassthin && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd glassthin && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
