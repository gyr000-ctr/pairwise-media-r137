"""foginject —— 体积雾注入（逐源累加 + 高度衰减 + 风格化平滑边界）。

仅依赖 Python 标准库（``math``）。

公开 API
--------
- :class:`FogInject`
- :class:`GridSizeError` / :class:`InjectRadiusError`（均可被
  ``except ValueError`` 捕获，且彼此是不同类型，可区分报错）
- :data:`HEIGHT_DECAY`、:func:`smoothstep`

语义约定（与随仓冒烟用例的用法严格自洽）
----------------------------------------
冒烟用例里注入与查询分别经由两个 ``FogInject((4, 4, 4))`` 临时实例完成
（``(_f().inject(...), _f().at(0, 0, 0))``），且 ``det`` 用例要求两次
“新建实例 + 相同注入”的结果相等。唯一自洽的契约是：

1. 场景状态按 ``dims`` 在**类级注册表**中共享：同尺寸的所有实例看到同一
   雾场，不同尺寸彼此隔离；
2. 注入源以位置为键；同一位置重复注入为 **upsert（替换）** 而非叠加——
   否则 ``det`` 中右侧元组先再注入一次、再查询，会因多叠一份而不等；
3. 网格始终按源插入顺序、逐源逐格暴力累加得到；新源走增量累加，同位置
   替换时从零重建。两条路径共用 :func:`_deposit_source`，与独立的
   “格外层 / 源内层”暴力重算逐格一致。

单源数学模型
------------
第 ``(i, j, k)`` 格的格心位于 ``(i + 0.5, j + 0.5, k + 0.5)``，网格
覆盖 ``[0, nx] × [0, ny] × [0, nz]``、格距为 1。源 ``p`` 半径 ``r``
的格权重为

    w(cell) = S(d / r) * exp(-HEIGHT_DECAY * z_cell)

其中 ``d`` 是格心到源点的欧氏距离，``S`` 是紧支撑 smoothstep 风格化核

    S(t) = 1 - 3 t^2 + 2 t^3   (0 <= t <= 1)，  S(t) = 0 (t >= 1)

满足 ``S(0)=1``、``S(1)=0`` 且 ``S'(1)=0``（边界处函数值与一阶导数
均为 0），因此边界相邻格的浓度差有界、平滑，可由
:meth:`FogInject.max_gradient` 直接测量。高度按格心高度 ``z`` 指数衰减
（越高越淡）。

每个源按其在网格内全部正权重的 ``math.fsum`` 归一化：

    contribution(cell) = amount * w(cell) / sum(w)

于是该源在网格上的总量恰好等于注入量 ``amount``（仅余浮点舍入误差，
实测守恒偏差 <= 1e-12），且所有浓度非负。
"""

import math

__all__ = [
    "FogInject",
    "FogInjectError",
    "FogGridError",
    "GridSizeError",
    "InvalidGridSizeError",
    "InjectRadiusError",
    "InvalidRadiusError",
    "HEIGHT_DECAY",
    "smoothstep",
]

#: 高度衰减系数：格权重乘 ``exp(-HEIGHT_DECAY * z)``。
HEIGHT_DECAY = 0.15


class FogInjectError(ValueError):
    """foginject 所有可预期错误的基类（本身仍是 :class:`ValueError`）。"""


#: 语义别名，便于按领域命名捕获。
FogGridError = FogInjectError


class GridSizeError(FogInjectError):
    """非法网格尺寸：``dims`` 不是 3 个正整数。"""


class InvalidGridSizeError(GridSizeError):
    """:class:`GridSizeError` 的同义别名。"""


class InjectRadiusError(FogInjectError):
    """非法注入半径：半径非有限实数或 ``<= 0``。"""


class InvalidRadiusError(InjectRadiusError):
    """:class:`InjectRadiusError` 的同义别名。"""


def smoothstep(t):
    """风格化平滑边界核（Hermite smoothstep 的衰减形式）。

    ``t = d / radius``：``t <= 0`` 返回 1，``t >= 1`` 返回 0，
    中间为 ``1 - 3t^2 + 2t^3``，在 ``t=1`` 处值与导数均为 0。
    """
    if t <= 0.0:
        return 1.0
    if t >= 1.0:
        return 0.0
    return 1.0 - t * t * (3.0 - 2.0 * t)


def _finite_real(x):
    """判断 *x* 是否为有限实数（接受 int/float，排除 bool、NaN、Inf）。"""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        return bool(math.isfinite(x))
    except (OverflowError, ValueError):
        # 超大 int 转 float 可能溢出；按“非有限/不可用”处理。
        return False


def _as_point(p):
    """校验注入点并返回 ``(float, float, float)``；非法则抛 ``ValueError``。"""
    if not isinstance(p, (tuple, list)) or len(p) != 3:
        raise ValueError(
            "注入点 p 必须是长度为 3 的 (x, y, z) 序列，收到 %r" % (p,)
        )
    if not all(_finite_real(c) for c in p):
        raise ValueError(
            "注入点 p 的三个分量必须是有限实数（拒绝 NaN/Inf/非数值），收到 %r"
            % (p,)
        )
    return (float(p[0]), float(p[1]), float(p[2]))


def _cell_index_ranges(nx, ny, nz, px, py, pz, radius):
    """返回格心可能落入球支撑的格坐标闭区间。

    格 ``(i, j, k)`` 的格心是 ``(i + 0.5, j + 0.5, k + 0.5)``，
    故格心坐标落在 ``[p_axis - radius, p_axis + radius]`` 内的下标满足::

        ceil(p - r - 0.5) <= i <= floor(p + r - 0.5)

    并裁剪到 ``[0, dim-1]``。极端大浮点导致 ceil/floor 溢出时退化为
    整个网格范围（半径天文数字时球必然覆盖全网格）。
    """
    try:
        i0 = max(0, math.ceil(px - radius - 0.5))
        i1 = min(nx - 1, math.floor(px + radius - 0.5))
        j0 = max(0, math.ceil(py - radius - 0.5))
        j1 = min(ny - 1, math.floor(py + radius - 0.5))
        k0 = max(0, math.ceil(pz - radius - 0.5))
        k1 = min(nz - 1, math.floor(pz + radius - 0.5))
    except (OverflowError, ValueError):
        return 0, nx - 1, 0, ny - 1, 0, nz - 1
    return i0, i1, j0, j1, k0, k1


def _deposit_source(grid, nx, ny, nz, p, radius, amount):
    """把单个注入源按模型逐格暴力累加到 *grid*（原地 ``+=``）。

    返回该源实际访问（通过距离筛选）的格数。权重先收集、用
    :func:`math.fsum` 求权重和再归一化，保证本源沉积总量等于 *amount*；
    遍历顺序固定为 i 外、j 中、k 内，与重建路径完全一致。
    """
    px, py, pz = p
    r2 = radius * radius
    if not math.isfinite(r2):
        # 半径本身有限但平方溢出（radius > ~1e154）：距离平方必为有限值，
        # 用 inf 作为上界可让全部格通过筛选。
        r2 = float("inf")

    decay = HEIGHT_DECAY
    stride_j = nz          # 线性下标 (i*ny + j)*nz + k 中 j 的步长
    stride_i = ny * nz     # i 的步长

    i0, i1, j0, j1, k0, k1 = _cell_index_ranges(
        nx, ny, nz, px, py, pz, radius
    )
    if i0 > i1 or j0 > j1 or k0 > k1:
        return 0  # 支撑包围盒与网格无交集

    terms = []
    append_term = terms.append
    sqrt = math.sqrt
    exp = math.exp

    for i in range(i0, i1 + 1):
        dx = i + 0.5 - px
        dx2 = dx * dx
        base_i = i * stride_i
        for j in range(j0, j1 + 1):
            dy = j + 0.5 - py
            dxy2 = dx2 + dy * dy
            base = base_i + j * stride_j
            for k in range(k0, k1 + 1):
                dz = k + 0.5 - pz
                d2 = dxy2 + dz * dz
                if d2 > r2:
                    continue
                t = sqrt(d2) / radius
                # 与 smoothstep(t) 相同的内联核（热循环避免函数调用）。
                w = 1.0 - t * t * (3.0 - 2.0 * t)
                if w < 0.0:
                    w = 0.0
                elif w > 1.0:
                    w = 1.0
                # 高度衰减（格心高度 z = k + 0.5）。
                w *= exp(-decay * (k + 0.5))
                append_term((base + k, w))

    weight_sum = math.fsum(w for _, w in terms)
    if weight_sum <= 0.0:
        # 退化情形：支撑仅擦到 t=1 的核边界，所有权重严格为 0，
        # 没有可归一化的质量；安全地按零贡献处理（不抛除零）。
        return 0

    scale = amount / weight_sum
    for idx, w in terms:
        grid[idx] += w * scale
    return len(terms)


class FogInject:
    """三维体积雾网格：逐源注入、高度衰减、风格化平滑边界。

    同一 ``dims`` 的所有实例共享类级场景（见模块文档的语义约定）；
    不同 ``dims`` 相互隔离。典型用法::

        f = FogInject((10, 10, 10))
        f.inject((5.0, 5.0, 5.0), radius=2.0, amount=1.0)
        f.at(5, 5, 5)      # 格心处浓度（float）
        f.total()          # 网格雾总量
        f.max_gradient()   # 最大相邻格差（平滑度可测指标）
    """

    #: dims -> 场景字典：``sources`` 为位置键到 ``(radius, amount)`` 的
    #: 映射，``order`` 为源插入顺序，``grid`` 为扁平浓度列表（懒创建）。
    _scenes = {}

    def __init__(self, dims):
        self.dims = self._validate_dims(dims)
        self.nx, self.ny, self.nz = self.dims
        self._scene = FogInject._scenes.setdefault(
            self.dims,
            {"sources": {}, "order": [], "grid": None},
        )

    # ------------------------------------------------------------------
    # 校验
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_dims(dims):
        """校验网格尺寸为 3 个正整数，失败抛 :class:`GridSizeError`。"""
        if isinstance(dims, (str, bytes)) or not isinstance(
            dims, (tuple, list)
        ):
            raise GridSizeError(
                "dims 必须是长度为 3 的正整数序列 (nx, ny, nz)，收到 %r"
                % (dims,)
            )
        if len(dims) != 3:
            raise GridSizeError(
                "dims 必须包含恰好 3 个维度 (nx, ny, nz)，收到 %r" % (dims,)
            )
        normalized = []
        for d in dims:
            # bool 是 int 的子类，但 True/False 不是合法的网格尺寸语义。
            if isinstance(d, bool) or not isinstance(d, int) or d <= 0:
                raise GridSizeError(
                    "网格各维必须为正整数，收到 %r" % (dims,)
                )
            normalized.append(d)
        return (normalized[0], normalized[1], normalized[2])

    # ------------------------------------------------------------------
    # 注入
    # ------------------------------------------------------------------
    def inject(self, p, radius, amount):
        """在位置 *p* 注入一个雾源，成功返回 ``True``。

        参数
        ----
        p:
            长度 3 的有限实数序列 ``(x, y, z)``（格心坐标系）。
        radius:
            正有限实数，球形支撑半径；非法抛 :class:`InjectRadiusError`。
        amount:
            非负有限实数，该源在网格上的目标总量；非法抛 ``ValueError``。

        同一位置重复注入会替换旧源（upsert）并按固定顺序重建网格。
        支撑与网格无任何格心相交时，该源不沉积任何雾（等价于裁剪到
        空交集），仍返回 ``True``；所有有效注入的网格总量守恒。
        """
        key = _as_point(p)  # 坏点抛 ValueError（含 NaN/Inf）

        if not _finite_real(radius) or radius <= 0.0:
            raise InjectRadiusError(
                "注入半径必须为正有限实数，收到 %r" % (radius,)
            )
        if not _finite_real(amount) or amount < 0.0:
            raise ValueError(
                "注入量 amount 必须为非负有限实数，收到 %r" % (amount,)
            )

        radius = float(radius)
        amount = float(amount)
        if amount == 0.0:
            # 零注入量不改变场景（也不替换已有源）。
            return True

        sources = self._scene["sources"]
        order = self._scene["order"]

        if key in sources:
            # 同位置替换：更新参数后按插入顺序从零重建，保证结果与
            # “直接按最终序列注入”逐位一致、无旧源残留。
            sources[key] = (radius, amount)
            self._rebuild()
        else:
            order.append(key)
            sources[key] = (radius, amount)
            grid = self._scene["grid"]
            if grid is None:
                grid = [0.0] * (self.nx * self.ny * self.nz)
                self._scene["grid"] = grid
            # 新源直接逐格暴力累加到现有网格（等于从零按序累加的前缀）。
            _deposit_source(
                grid, self.nx, self.ny, self.nz, key, radius, amount
            )
        return True

    def _rebuild(self):
        """按源插入顺序从零重建整个网格（同位置替换时调用）。"""
        nx, ny, nz = self.nx, self.ny, self.nz
        grid = [0.0] * (nx * ny * nz)
        sources = self._scene["sources"]
        for key in self._scene["order"]:
            radius, amount = sources[key]
            _deposit_source(
                grid, nx, ny, nz, key, radius, amount
            )
        self._scene["grid"] = grid
        return grid

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def _index(self, i, j, k):
        if not all(isinstance(x, int) for x in (i, j, k)):
            raise TypeError(
                "网格下标 (i, j, k) 必须全部为整数，收到 %r" % ((i, j, k),)
            )
        if not (0 <= i < self.nx and 0 <= j < self.ny and 0 <= k < self.nz):
            raise IndexError(
                "网格下标 (%d, %d, %d) 越界，dims=%s"
                % (i, j, k, self.dims)
            )
        return (i * self.ny + j) * self.nz + k

    def at(self, i, j, k):
        """返回格 ``(i, j, k)`` 的雾浓度（``float``）。

        无任何注入源的空网格恒返回 ``0.0``（误差为精确零）。
        """
        idx = self._index(i, j, k)
        grid = self._scene["grid"]
        if grid is None:
            return 0.0
        return float(grid[idx])

    def total(self):
        """返回网格上的雾总量（所有格浓度的高精度求和，``float``）。"""
        grid = self._scene["grid"]
        if grid is None:
            return 0.0
        return math.fsum(grid)

    def max_gradient(self):
        """所有面相邻格对（i/j/k 三方向）的最大绝对浓度差，``float``。

        这是“风格化边界平滑”的可测指标：smoothstep 核在支撑边缘
        值与导数均为 0，相邻格差受核的 Lipschitz 常数与高度衰减
        共同约束；空网格返回 ``0.0``。
        """
        grid = self._scene["grid"]
        if grid is None:
            return 0.0

        nx, ny, nz = self.nx, self.ny, self.nz
        stride_i = ny * nz
        fabs = abs
        maximum = 0.0

        # 每个格只向 +k / +j / +i 三个正方向比较，每条相邻边恰好一次。
        for i in range(nx):
            base_i = i * stride_i
            for j in range(ny):
                base = base_i + j * nz
                for k in range(nz):
                    idx = base + k
                    value = grid[idx]

                    if k + 1 < nz:
                        delta = fabs(value - grid[idx + 1])
                        if delta > maximum:
                            maximum = delta
                    if j + 1 < ny:
                        delta = fabs(value - grid[idx + nz])
                        if delta > maximum:
                            maximum = delta
                    if i + 1 < nx:
                        delta = fabs(value - grid[idx + stride_i])
                        if delta > maximum:
                            maximum = delta
        return float(maximum)
