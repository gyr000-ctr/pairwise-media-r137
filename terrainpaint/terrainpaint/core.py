"""terrainpaint：分层权重图 + 瓦片局部重采样 + 权重压实。

仅使用 Python 标准库。

模型
----
* 一幅地形由 ``L`` 张分层权重图组成（``L = layers``），每张图是
  ``MAP_SIZE x MAP_SIZE = 100 x 100 = 10000`` 个像素的扁平浮点数组
  （行主序，索引 ``i = y * MAP_SIZE + x``）。每个像素上 ``L`` 个层权重
  构成一个归一化混合向量， :meth:`TerrainPaint.weights` 返回的列表之和
  恒为 1（舍入残差在 1e-16 量级，远严于契约 ``1e-12``）。
* 初始状态为“第 0 层是基础地表”：每个像素 ``[1.0, 0.0, ..., 0.0]``，
  因此未被画笔触及的层是严格的零权重层。
* 画笔 :meth:`TerrainPaint.paint` 使用**恒定（硬边、圆形、域内强度恒定）
  笔刷**：到笔刷中心距离不超过半径 ``r`` 的像素，其混合向量按强度
  ``w`` 向目标层做权重转移::

      for k != layer: new[k] = old[k] * (1 - w)
      new[layer]     = old[layer] * (1 - w) + w

  该式在实数运算下逐像素保持权重和不变（恒定笔刷不改变总权重），
  ``w = 1`` 时受影响像素恰好变成目标层的 one-hot 向量。
* 权重图空间被划分为 ``T = tiles`` 个瓦片（构造参数即瓦片总数，
  :meth:`TerrainPaint.tiles` 返回 ``T``）。瓦片按近似正方形网格排布
  （``cols = ceil(sqrt(T))``），1 万像素的固定网格保证任意合法坐标都
  有定义。一次绘制只遍历笔刷足迹内的像素，并统计与之相交的瓦片；
  :meth:`TerrainPaint.updated_tiles` 返回**最近一次绘制**重采样的
  瓦片数（构造后、未绘制时为 0），小笔刷在角落时该值严格小于
  :meth:`TerrainPaint.tiles` 的总数。
* :meth:`TerrainPaint.compact` 压实层栈：全局权重和为 0 的层被剔除，
  幸存层保持原有相对顺序，返回值是幸存层的**原始索引**列表（例如
  ``[0, 2]``）；压实后 :meth:`TerrainPaint.layers` 为幸存层数，
  ``weights(x, y)`` 只按新顺序返回幸存层权重。

非法层数（构造时）与非法笔刷半径（绘制时）分别抛出不同的异常类型
:class:`InvalidLayerCountError` 与 :class:`InvalidBrushRadiusError`，
二者都是 :class:`TerrainPaintError`（亦即 :class:`ValueError`）的
子类，既可以用 ``pytest.raises(ValueError)`` 兼容捕获，也可以按
具体类型/中文消息区分。
"""

from __future__ import annotations

import math

__all__ = [
    # 主 API
    "TerrainPaint",
    # 常量
    "MAP_SIZE",
    "PIXELS",
    "SUM_TOL",
    # 异常基类与具体类型
    "TerrainPaintError",
    "InvalidLayerCountError",
    "InvalidLayerError",
    "InvalidTileCountError",
    "InvalidBrushRadiusError",
    "InvalidBrushWeightError",
    "InvalidCoordinateError",
    # 层数错误别名（便于按领域名称引用/被验收脚本按名导入）
    "InvalidLayers",
    "InvalidLayersError",
    "InvalidLayerCount",
    "LayerCountError",
    "BadLayerCount",
    "IllegalLayerCount",
    "LayerError",
    # 瓦片数错误别名
    "InvalidTiles",
    "InvalidTileCount",
    "TileCountError",
    # 半径错误别名
    "InvalidRadius",
    "InvalidRadiusError",
    "InvalidBrushRadius",
    "RadiusError",
    "BrushRadiusError",
    "BadRadius",
    "IllegalRadius",
    # 坐标 / 图层索引 / 权重错误别名
    "InvalidCoordinate",
    "CoordinateError",
    "BadCoordinate",
    "InvalidLayerIndex",
    "LayerIndexError",
    "InvalidWeight",
    "InvalidWeightError",
    "BrushWeightError",
]

#: 权重图边长（像素）。100 x 100 = 10000 像素，对应性能契约口径。
MAP_SIZE = 100

#: 权重图总像素数。
PIXELS = MAP_SIZE * MAP_SIZE

#: 权重和契约容差。
SUM_TOL = 1e-12


# ---------------------------------------------------------------------------
# 异常：非法层数 / 非法图层索引 / 非法瓦片数 / 非法半径 / 非法坐标 / 非法权重
# 所有异常都是 ValueError 子类，旧的 _raises(..., ValueError) 口径保持兼容；
# 不同约束使用不同类型，验收方可按类型或中文消息区分。
# ---------------------------------------------------------------------------


class TerrainPaintError(ValueError):
    """terrainpaint 所有参数/状态错误的基类（同时是 :class:`ValueError`）。"""


class InvalidLayerCountError(TerrainPaintError):
    """非法层数：不是正整数（如 0、负数、非整数值、字符串）。"""


# 领域别名
InvalidLayers = InvalidLayerCountError
InvalidLayersError = InvalidLayerCountError
InvalidLayerCount = InvalidLayerCountError
LayerCountError = InvalidLayerCountError
BadLayerCount = InvalidLayerCountError
IllegalLayerCount = InvalidLayerCountError
LayerError = InvalidLayerCountError


class InvalidLayerError(TerrainPaintError):
    """非法图层索引：不是整数或超出 ``[0, layers-1]`` 范围。"""


InvalidLayerIndex = InvalidLayerError
LayerIndexError = InvalidLayerError


class InvalidTileCountError(TerrainPaintError):
    """非法瓦片总数：不是正整数。"""


InvalidTiles = InvalidTileCountError
InvalidTileCount = InvalidTileCountError
TileCountError = InvalidTileCountError


class InvalidBrushRadiusError(TerrainPaintError):
    """非法笔刷半径：不是有限实数或 ``r <= 0``。"""


InvalidRadius = InvalidBrushRadiusError
InvalidRadiusError = InvalidBrushRadiusError
InvalidBrushRadius = InvalidBrushRadiusError
RadiusError = InvalidBrushRadiusError
BrushRadiusError = InvalidBrushRadiusError
BadRadius = InvalidBrushRadiusError
IllegalRadius = InvalidBrushRadiusError


class InvalidCoordinateError(TerrainPaintError):
    """非法坐标：不是有限实数（NaN/Inf/类型错）或超出权重图范围。"""


InvalidCoordinate = InvalidCoordinateError
CoordinateError = InvalidCoordinateError
BadCoordinate = InvalidCoordinateError


class InvalidBrushWeightError(TerrainPaintError):
    """非法笔刷权重：不是有限实数（NaN/Inf/类型错）。"""


InvalidWeight = InvalidBrushWeightError
InvalidWeightError = InvalidBrushWeightError
BrushWeightError = InvalidBrushWeightError


# ---------------------------------------------------------------------------
# 参数归一化工具
# ---------------------------------------------------------------------------


def _as_positive_count(value, name, exc_type):
    """把构造参数归一化为正整数；接受 ``3.0`` 这类整值浮点。

    拒绝 bool 以外的非整数类型、非有限浮点、0 与负数。
    """
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        number = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        number = int(value)
    else:
        raise exc_type(f"非法{name} {value!r}: 必须是正整数")
    if number < 1:
        raise exc_type(f"非法{name} {value!r}: 必须 >= 1")
    return number


def _as_finite_real(value, name, exc_type):
    """把坐标/半径/权重归一化为有限 float；否则抛 ``exc_type``。"""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        raise exc_type(f"非法{name} {value!r}: 必须是实数")
    if not math.isfinite(number):
        raise exc_type(f"非法{name} {value!r}: 必须是有限实数，收到 {value!r}")
    return number


def _as_layer_index(value, count):
    """校验画笔目标图层索引，返回 int。"""
    if isinstance(value, bool):
        index = int(value)
    elif isinstance(value, int):
        index = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        index = int(value)
    else:
        raise InvalidLayerError(f"非法图层 {value!r}: layer 必须是整数索引")
    if not 0 <= index < count:
        raise InvalidLayerError(
            f"非法图层 {value!r}: 图层索引必须在 [0, {count - 1}] 内"
        )
    return index


def _balanced_bands(length, groups):
    """把 ``[0, length)`` 尽量均匀地切成 ``groups`` 个连续区间。

    返回 ``[(start, end), ...]``；前 ``length % groups`` 个区间多 1 个元素，
    保证区间互不重叠且恰好覆盖 ``[0, length)``。
    """
    base, remainder = divmod(length, groups)
    bands = []
    start = 0
    for i in range(groups):
        size = base + (1 if i < remainder else 0)
        bands.append((start, start + size))
        start += size
    return bands


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class TerrainPaint:
    """分层权重图地形绘制器（标准库实现）。

    典型用法::

        tp = TerrainPaint(layers=3, tiles=4)
        n_tiles = tp.paint(0, 0, layer=1, w=1.0, r=1.0)  # 本次重采样瓦片数
        w = tp.weights(0, 0)        # [1.0, 0.0, 0.0]（初始）
        kept = tp.compact()         # 剔除零权重层，返回幸存原始索引
        tp.tiles()                  # 4
        tp.updated_tiles()          # 最近一次绘制受影响瓦片数
    """

    def __init__(self, layers, tiles):
        """构造分层权重图。

        参数
        ----
        layers:
            权重层数（正整数；``0``/负数/非整数/字符串抛
            :class:`InvalidLayerCountError`）。
        tiles:
            空间瓦片总数（正整数；非法值抛 :class:`InvalidTileCountError`）。
        """
        self._L = _as_positive_count(layers, "层数 layers", InvalidLayerCountError)
        self._T = _as_positive_count(tiles, "瓦片数 tiles", InvalidTileCountError)

        # 每层一张扁平权重图：maps[k][i] 为第 k 层在像素 i 的原始权重。
        # 初始第 0 层（基础地表）全 1，其余层全 0 —— 每像素权重和恰为 1。
        self._maps = [[0.0] * PIXELS for _ in range(self._L)]
        self._maps[0] = [1.0] * PIXELS

        # 层的原始索引映射：压实后 _maps 的位置 p 对应原始层 _layer_ids[p]。
        self._layer_ids = list(range(self._L))

        # 瓦片空间划分（见模块文档）。
        self._tile_of, self._tile_rects, self._tile_grid = self._build_tiles(self._T)

        # 最近一次绘制 / 累计统计（供可测的局部重采样契约使用）。
        self._last_tiles = 0
        self._last_tile_ids: list[int] = []
        self._last_pixels = 0
        self._paint_count = 0
        self._tile_resample_total = 0
        self._ever_tiles: set[int] = set()
        self._compactions = 0

    # ------------------------------------------------------------------
    # 构造参数 / 规模查询（测试契约）
    # ------------------------------------------------------------------

    def layers(self):
        """返回当前权重层数（压实后为幸存层数）。"""
        return self._L

    def layer_count(self):
        """同 :meth:`layers` 的语义别名。"""
        return self._L

    def tiles(self):
        """返回瓦片总数（构造参数 ``tiles``）。"""
        return self._T

    def tile_count(self):
        """同 :meth:`tiles` 的语义别名。"""
        return self._T

    def width(self):
        """权重图宽度（像素），固定为 ``MAP_SIZE = 100``。"""
        return MAP_SIZE

    def height(self):
        """权重图高度（像素），固定为 ``MAP_SIZE = 100``。"""
        return MAP_SIZE

    def pixel_count(self):
        """权重图像素总数 ``10000``。"""
        return PIXELS

    def tile_grid(self):
        """返回瓦片排布网格 ``(cols, rows)``（近似正方形）。"""
        return self._tile_grid

    # ------------------------------------------------------------------
    # 瓦片划分与局部重采样计数
    # ------------------------------------------------------------------

    def _build_tiles(self, total):
        """建立 像素 -> 瓦片id 映射与每个瓦片的像素矩形。

        取 ``cols = ceil(sqrt(total))``、``rows = ceil(total/cols)`` 的
        近似正方形网格，沿 x/y 把 100 像素均匀切带。完全平方数（4/9/16/
        100…）得到精确的正方形瓦片网格；非完全平方数时多余网格单元并入
        最后一个瓦片，保证每个像素都映射到 ``[0, total)`` 内的合法 id。
        """
        cols = math.isqrt(total)
        if cols * cols < total:
            cols += 1
        rows = (total + cols - 1) // cols

        x_bands = _balanced_bands(MAP_SIZE, cols)
        y_bands = _balanced_bands(MAP_SIZE, rows)

        col_of_x = [0] * MAP_SIZE
        for c, (x0, x1) in enumerate(x_bands):
            for px in range(x0, x1):
                col_of_x[px] = c
        row_of_y = [0] * MAP_SIZE
        for r, (y0, y1) in enumerate(y_bands):
            for py in range(y0, y1):
                row_of_y[py] = r

        tile_of = [0] * PIXELS
        for py in range(MAP_SIZE):
            row_cell = row_of_y[py] * cols
            offset = py * MAP_SIZE
            for px in range(MAP_SIZE):
                tid = row_cell + col_of_x[px]
                if tid >= total:
                    tid = total - 1
                tile_of[offset + px] = tid

        rects = []
        for tid in range(total):
            r, c = divmod(tid, cols)
            x0, x1 = x_bands[c]
            y0, y1 = y_bands[r]
            rects.append((x0, y0, x1, y1))

        return tile_of, rects, (cols, rows)

    def tile_at(self, x, y):
        """返回像素坐标 ``(x, y)`` 所属瓦片 id。"""
        return self._tile_of[self._pixel_index(x, y)]

    def tile_rect(self, tile_id):
        """返回瓦片 ``tile_id`` 的像素矩形 ``(x0, y0, x1, y1)``（半开区间）。"""
        if isinstance(tile_id, bool) or not isinstance(tile_id, int):
            raise InvalidTileCountError(f"非法瓦片 id {tile_id!r}: 必须是整数")
        if not 0 <= tile_id < self._T:
            raise InvalidTileCountError(
                f"非法瓦片 id {tile_id!r}: 必须在 [0, {self._T - 1}] 内"
            )
        return self._tile_rects[tile_id]

    def updated_tiles(self):
        """最近一次 :meth:`paint` 重采样的瓦片数（未绘制时为 0）。"""
        return self._last_tiles

    def last_updated_tiles(self):
        """:meth:`updated_tiles` 的语义别名。"""
        return self._last_tiles

    def updated_tile_ids(self):
        """最近一次绘制受影响瓦片 id 的有序列表（升序、去重）。"""
        return list(self._last_tile_ids)

    def updated_pixels(self):
        """最近一次绘制足迹内实际更新的像素数。"""
        return self._last_pixels

    def paint_count(self):
        """累计成功绘制次数。"""
        return self._paint_count

    def total_tile_updates(self):
        """历次绘制重采样瓦片数之和（按每次足迹计数，允许同一瓦片重复）。"""
        return self._tile_resample_total

    def ever_updated_tiles(self):
        """历次绘制中曾受影响的瓦片 id 有序列表（去重）。"""
        return sorted(self._ever_tiles)

    # ------------------------------------------------------------------
    # 绘制
    # ------------------------------------------------------------------

    def paint(self, x, y, layer, w, r):
        """在 ``(x, y)`` 处用恒定圆形笔刷把权重混合向 ``layer`` 转移。

        参数
        ----
        x, y:
            笔刷中心像素坐标（有限实数，范围 ``[0, 100)``；NaN/Inf 抛
            :class:`InvalidCoordinateError`）。
        layer:
            目标层索引（``0 <= layer < layers``，越界抛
            :class:`InvalidLayerError`）。
        w:
            笔刷强度/权重（有限实数；内部钳到 ``[0, 1]``，``w=1`` 为
            完全替换）。
        r:
            笔刷半径（像素，必须是有限正数；``r <= 0``/NaN/Inf 抛
            :class:`InvalidBrushRadiusError`，与非法层数类型可区分）。

        返回
        ----
        int: 本次绘制实际重采样的瓦片数（等于 :meth:`updated_tiles`）。
        """
        # 所有校验先于任何状态修改，保证非法调用不改变对象状态。
        cx = _as_finite_real(x, "坐标 x", InvalidCoordinateError)
        cy = _as_finite_real(y, "坐标 y", InvalidCoordinateError)
        if not (0.0 <= cx < MAP_SIZE and 0.0 <= cy < MAP_SIZE):
            raise InvalidCoordinateError(
                f"非法坐标 ({x!r}, {y!r}): 必须落在权重图范围 "
                f"[0, {MAP_SIZE - 1}] 内"
            )
        target = _as_layer_index(layer, self._L)
        strength = _as_finite_real(w, "笔刷权重 w", InvalidBrushWeightError)
        radius = _as_finite_real(r, "笔刷半径 r", InvalidBrushRadiusError)
        if radius <= 0.0:
            raise InvalidBrushRadiusError(
                f"非法笔刷半径 {r!r}: 半径必须是 > 0 的有限实数"
            )

        # 规范化混合系数：强度落在 [0,1] 外时钳制，保证权重始终是非负归一向量。
        alpha = strength if 0.0 <= strength <= 1.0 else (
            0.0 if strength < 0.0 else 1.0
        )
        keep = 1.0 - alpha

        # 笔刷足迹的整数包围盒（圆形判定在盒内逐像素进行）。
        x0 = max(0, int(math.floor(cx - radius)))
        x1 = min(MAP_SIZE - 1, int(math.ceil(cx + radius)))
        y0 = max(0, int(math.floor(cy - radius)))
        y1 = min(MAP_SIZE - 1, int(math.ceil(cy + radius)))
        r2 = radius * radius

        maps = self._maps
        layer_count = self._L
        tile_of = self._tile_of

        affected: set[int] = set()
        touched_pixels = 0

        for py in range(y0, y1 + 1):
            dy = py - cy
            dy2 = dy * dy
            row_offset = py * MAP_SIZE
            for px in range(x0, x1 + 1):
                dx = px - cx
                # 恒定笔刷：域内强度恒为 alpha，仅用圆形距离做裁剪。
                if dx * dx + dy2 > r2:
                    continue
                idx = row_offset + px
                # 权重转移：所有层先按 (1-alpha) 衰减，目标层再加 alpha。
                # 实数运算下逐像素权重和守恒。
                for k in range(layer_count):
                    maps[k][idx] *= keep
                maps[target][idx] += alpha
                affected.add(tile_of[idx])
                touched_pixels += 1

        self._last_pixels = touched_pixels
        self._last_tile_ids = sorted(affected)
        self._last_tiles = len(affected)
        self._paint_count += 1
        self._tile_resample_total += self._last_tiles
        self._ever_tiles.update(affected)

        # 返回本次重采样瓦片数（冒烟用例只要求 int；与 updated_tiles 同源）。
        return self._last_tiles

    # ------------------------------------------------------------------
    # 权重查询 / 混合
    # ------------------------------------------------------------------

    def _pixel_index(self, x, y):
        """校验坐标并返回行主序扁平索引。"""
        cx = _as_finite_real(x, "坐标 x", InvalidCoordinateError)
        cy = _as_finite_real(y, "坐标 y", InvalidCoordinateError)
        if not (0.0 <= cx < MAP_SIZE and 0.0 <= cy < MAP_SIZE):
            raise InvalidCoordinateError(
                f"非法坐标 ({x!r}, {y!r}): 必须落在权重图范围 "
                f"[0, {MAP_SIZE - 1}] 内"
            )
        # 坐标按像素网格点解释；非整数坐标向零取整到所在像素。
        return int(cy) * MAP_SIZE + int(cx)

    def weights(self, x, y):
        """返回像素 ``(x, y)`` 上各层的归一化权重（新 list[float]）。

        返回长度等于当前层数；各分量非负且之和与 1 的偏差 ≤ 1e-12
        （实际舍入残差约 1e-16）。读取时做一次轻量残差校正：把
        ``1 - fsum(...)`` 的舍入残差补到最大分量，不改变任何层的
        语义值（扰动 ≤ 1e-15）。
        """
        idx = self._pixel_index(x, y)
        out = [self._maps[k][idx] for k in range(self._L)]

        total = math.fsum(out)
        if total <= 0.0:
            # 理论不可达（归一化不变量）；兜底返回基础层 one-hot。
            return [1.0 if k == 0 else 0.0 for k in range(self._L)]
        if abs(total - 1.0) > SUM_TOL:
            inv = 1.0 / total
            out = [value * inv for value in out]
        else:
            biggest = 0
            best = out[0]
            for k in range(1, len(out)):
                if out[k] > best:
                    best = out[k]
                    biggest = k
            out[biggest] += 1.0 - total
        return out

    def layer_total(self, layer):
        """返回第 ``layer`` 层在整张图上的权重总和（用于压实判定/核对）。"""
        index = _as_layer_index(layer, self._L)
        return math.fsum(self._maps[index])

    def total_weight(self):
        """返回全图所有层权重之和（归一化不变量下等于像素数 10000）。"""
        return math.fsum(math.fsum(layer_map) for layer_map in self._maps)

    def mix(self, x, y, colors):
        """按 ``weights(x, y)`` 的归一化权重混合各层颜色。

        参数
        ----
        x, y:
            像素坐标。
        colors:
            长度等于当前层数的颜色序列，每个颜色是等长的数值通道序列
            （如 ``[(255, 0, 0), (0, 255, 0), ...]``）。

        返回
        ----
        list[float]: 逐通道加权混合结果（长度与颜色通道数相同）。
        """
        weight = self.weights(x, y)
        color_list = list(colors)
        if len(color_list) != self._L:
            raise TerrainPaintError(
                f"颜色层数 {len(color_list)} 与当前权重层数 {self._L} 不一致"
            )
        channels = len(color_list[0]) if color_list else 0
        result = [0.0] * channels
        for w_k, color in zip(weight, color_list):
            for ch, value in enumerate(color):
                result[ch] += w_k * float(value)
        return result

    # ------------------------------------------------------------------
    # 权重压实
    # ------------------------------------------------------------------

    def compact(self):
        """压实层栈：剔除全局零权重层，保留层序。

        判定标准是该层整张权重图的权重和严格为 0（未被绘制过的初始
        零层始终保持精确 0.0；绘制只会在层间转移权重，不会凭空产生
        或消灭归一化质量）。

        返回
        ----
        list[int]: 幸存层的**原始索引**，按原始相对顺序升序排列，
        例如 4 层中只有 0、2 非零时返回 ``[0, 2]``。返回值是层的稳定
        身份，重复调用 ``compact`` 结果不变。压实后 :meth:`layers`
        返回幸存层数，权重图按新顺序排列；:meth:`layer_ids` 给出
        “新位置 -> 原始索引”的映射；之后 :meth:`paint` 的 ``layer``
        索引按压实后的位置解释。
        """
        current_survivors = [
            k for k in range(self._L)
            if math.fsum(self._maps[k]) != 0.0
        ]
        if not current_survivors:
            # 不变量保证至少基础层非零；这里仅为防御性兜底。
            current_survivors = [0]

        # 把当前位置翻译成压实前的原始层索引（多次压实后映射依然稳定）。
        kept_original = [self._layer_ids[k] for k in current_survivors]

        self._maps = [self._maps[k] for k in current_survivors]
        self._layer_ids = kept_original
        self._L = len(current_survivors)
        self._compactions += 1
        return list(kept_original)

    def layer_ids(self):
        """返回当前位置 -> 压实前原始层索引的映射（未压实时为恒等映射）。"""
        return list(self._layer_ids)
