"""屏幕空间光柱（light shaft）核心实现，仅使用 Python 标准库。

模型
----
屏幕空间径向模糊 + 深度遮挡 + 权重归一：

1. 光源位置 ``p`` 是归一化屏幕坐标 ``(x, y)``（``[0, 1]^2``）。光轴定义为
   从光源指向屏幕中心 ``(0.5, 0.5)`` 的方向；光源恰好位于中心时取竖直
   向下作为退化光轴。
2. 沿光轴做 ``N`` 个分层（stratified）径向采样：第 ``i`` 层的径向参数
   ``u_i = (i + jitter_i) / N``，其中 ``jitter_i`` 是固定种子 LCG 产生的
   确定性分层抖动（``[0, 1)``）。采样距离覆盖光源沿光轴到屏幕边界的最大
   可达距离 ``reach``，因此所有采样点都落在屏幕内。
3. 每个采样点对深度缓冲做最近邻遮挡测试：深度缓冲值越大越远，远平面为
   ``1.0``；若采样点处场景深度明显小于远平面，说明该射线样本被场景遮挡，
   样本被剔除（权重不计入结果），并计入剔除统计。
4. ``N`` 个采样权重为均匀权重，末项做累加补偿，使权重列表的内置求和
   严格等于 ``1.0``（误差为 0，满足 ``<= 1e-12``）。光柱强度即未被遮挡
   样本的权重之和，天然归一到 ``[0, 1]``。

确定性
------
抖动来自纯整数 LCG（不触碰 ``random`` 全局状态），同一输入（含 ``seed``）
的查询结果逐位一致。``noise_curve`` 用高采样数稠密参考解度量各采样数下
的聚合 RMSE，可测地验证噪声随采样数单调下降。
"""

import math

__all__ = [
    "LightShaftError",
    "InvalidSamplesError",
    "InvalidAxisError",
    "InvalidDepthError",
    "LightShaft",
]

#: 远平面深度：光射线样本位于最远深度，场景深度小于该值即构成遮挡。
_FAR_DEPTH = 1.0
#: 遮挡判定容差，吸收深度量化与浮点误差。
_OCCLUSION_EPS = 1e-9

#: Numerical Recipes 32 位 LCG 常数。
_LCG_MULTIPLIER = 1664525
_LCG_INCREMENT = 1013904223
_U32_MASK = 0xFFFFFFFF
_INV_U32 = 1.0 / 4294967296.0  # 2 ** -32


class LightShaftError(ValueError):
    """光柱模块所有输入错误的公共基类（本身是 :class:`ValueError`）。"""


class InvalidSamplesError(LightShaftError):
    """非法采样数：必须是正整数（拒绝 bool、浮点、0 与负数）。"""


class InvalidAxisError(LightShaftError):
    """非法光轴/光源位置：必须是含 2 个有限实数分量的序列。"""


class InvalidDepthError(LightShaftError):
    """非法深度缓冲：必须是非空、矩形、元素为有限实数的二维序列。"""


def _is_finite_real(value):
    """判断 ``value`` 是否为可用的有限实数（排除 bool 与 NaN/Inf）。"""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        # 任意精度整数本身有限；过大的整数在转 float 时由调用方兜底。
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _validate_sample_count(count):
    """校验采样数，返回规范化后的 ``int``。"""
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise InvalidSamplesError(
            "采样数必须为正整数，得到 %r（类型 %s）"
            % (count, type(count).__name__)
        )
    return count


def _nearest_depth(depth, rows, cols, x, y):
    """最近邻采样深度缓冲；``(x, y)`` 为归一化屏幕坐标，自动钳制到边缘。"""
    if x <= 0.0:
        ix = 0
    elif x >= 1.0:
        ix = cols - 1
    else:
        ix = int(x * cols)
        if ix >= cols:  # 浮点舍入可能使 x*cols 恰好等于 cols
            ix = cols - 1

    if y <= 0.0:
        iy = 0
    elif y >= 1.0:
        iy = rows - 1
    else:
        iy = int(y * rows)
        if iy >= rows:
            iy = rows - 1

    return depth[iy][ix]


class LightShaft:
    """屏幕空间径向光柱估计器。

    Parameters
    ----------
    samples:
        沿光轴的径向采样数 ``N``，必须为正整数。

    Examples
    --------
    >>> shaft = LightShaft(16)
    >>> depth = [[1.0] * 8 for _ in range(8)]
    >>> isinstance(shaft.intensity((0.3, 0.3), depth), float)
    True
    """

    def __init__(self, samples):
        self._n = _validate_sample_count(samples)
        self._weights = self._build_weights(self._n)

        # 最近一次 intensity 查询的剔除统计。
        self._culled_ratio = 0.0
        self._culled_count = 0
        self._visible_count = 0

        # 深度缓冲校验缓存：渲染循环中同一缓冲会被大量光源查询复用，
        # 缓存 ``(缓冲对象强引用, 行数, 列数)`` 以跳过逐单元重复校验。
        self._depth_cache = None

    # ------------------------------------------------------------------ 构造
    @staticmethod
    def _build_weights(n):
        """构造长度 ``n``、元素均为 float 的权重列表。

        均匀权重 ``1/n``；最后一项用 ``1 - sum(前 n-1 项)`` 补偿累加
        误差。由 Sterbenz 引理（前 n-1 项之和位于 ``[0.5, 2]``），
        补偿后按原顺序内置求和严格等于 ``1.0``。
        """
        unit = 1.0 / n
        weights = [unit] * n
        weights[n - 1] = 1.0 - sum(weights[: n - 1])
        return weights

    # -------------------------------------------------------------- 公开 API
    def samples(self):
        """返回径向采样数。"""
        return self._n

    def weights(self):
        """返回采样权重列表的**副本**；权重和严格为 ``1.0``。"""
        return list(self._weights)

    def culled_ratio(self):
        """最近一次查询中被遮挡剔除样本占比（``culled_count / samples``）。

        屏幕外光源不产生采样，该值定义为 ``0.0``。
        """
        return self._culled_ratio

    def culled_count(self):
        """最近一次查询被遮挡剔除的样本数。"""
        return self._culled_count

    def visible_count(self):
        """最近一次查询通过遮挡测试（未被剔除）的样本数。"""
        return self._visible_count

    # ------------------------------------------------------------- 输入校验
    @staticmethod
    def _validate_axis(p):
        """校验光源位置（光轴端点），返回 ``(x, y)`` 浮点元组。"""
        if not isinstance(p, (tuple, list)) or len(p) != 2:
            raise InvalidAxisError(
                "光轴光源位置必须是含 2 个分量的 (x, y) 序列，得到 %r"
                % (p,)
            )
        x, y = p
        if not (_is_finite_real(x) and _is_finite_real(y)):
            raise InvalidAxisError(
                "光轴分量必须是有限实数，得到 (%r, %r)" % (x, y)
            )
        try:
            fx = float(x)
            fy = float(y)
        except (OverflowError, ValueError, TypeError):
            raise InvalidAxisError(
                "光轴分量无法转换为有限浮点数，得到 (%r, %r)" % (x, y)
            )
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise InvalidAxisError(
                "光轴分量必须是有限实数，得到 (%r, %r)" % (x, y)
            )
        return fx, fy

    def _validate_depth(self, depth):
        """校验深度缓冲，返回 ``(rows, cols)``。

        同一缓冲对象重复查询时走缓存快路径（仅做廉价的矩形结构检查）；
        对象更换或结构被改坏时回退到完整校验。
        """
        cache = self._depth_cache
        if cache is not None:
            cached_obj, rows, cols = cache
            if depth is cached_obj and len(depth) == rows:
                if all(
                    isinstance(row, (list, tuple)) and len(row) == cols
                    for row in depth
                ):
                    return rows, cols
                # 同一对象但结构已被改坏：落到完整校验并抛出明确错误。

        rows, cols = self._check_depth_shape(depth)
        self._check_depth_values(depth)
        self._depth_cache = (depth, rows, cols)
        return rows, cols

    @staticmethod
    def _check_depth_shape(depth):
        """结构检查：非空二维、每行非空、各行等长（矩形）。"""
        if not isinstance(depth, (list, tuple)) or len(depth) == 0:
            raise InvalidDepthError(
                "深度缓冲必须是非空的二维序列，得到 %r" % (depth,)
            )
        cols = None
        for row in depth:
            if not isinstance(row, (list, tuple)) or len(row) == 0:
                raise InvalidDepthError(
                    "深度缓冲的每一行必须是非空序列，发现 %r" % (row,)
                )
            if cols is None:
                cols = len(row)
            elif len(row) != cols:
                raise InvalidDepthError(
                    "深度缓冲必须是矩形：第 %d 行长度为 %d，与首行 %d 不一致"
                    % (len(depth) - 1, len(row), cols)
                )
        return len(depth), cols

    @staticmethod
    def _check_depth_values(depth):
        """内容检查：所有深度元素必须是有限实数（同时排除 NaN 与 Inf）。"""
        # 常见快路径：全部是内置 float 时用两次 C 级扫描即可。
        if all(type(value) is float for row in depth for value in row):
            for row in depth:
                for value in row:
                    if not math.isfinite(value):
                        raise InvalidDepthError(
                            "深度值必须为有限实数，发现 %r" % (value,)
                        )
            return

        for row in depth:
            for value in row:
                if not _is_finite_real(value):
                    raise InvalidDepthError(
                        "深度值必须为有限实数，发现 %r（类型 %s）"
                        % (value, type(value).__name__)
                    )

    # ------------------------------------------------------------- 光轴几何
    @staticmethod
    def _optical_axis(px, py):
        """光轴单位向量：光源 -> 屏幕中心；光源在中心时退化为 (0, 1)。"""
        dx = 0.5 - px
        dy = 0.5 - py
        length = math.hypot(dx, dy)
        if length < 1e-12:
            return 0.0, 1.0
        return dx / length, dy / length

    @staticmethod
    def _reach(px, py, ax, ay):
        """沿光轴方向在离开 ``[0, 1] × [0, 1]`` 屏幕前可行进的最大距离。"""
        if ax > 0.0:
            rx = (1.0 - px) / ax
        elif ax < 0.0:
            rx = -px / ax
        else:
            rx = math.inf

        if ay > 0.0:
            ry = (1.0 - py) / ay
        elif ay < 0.0:
            ry = -py / ay
        else:
            ry = math.inf

        return min(rx, ry)

    # --------------------------------------------------------------- 主查询
    def intensity(self, p, depth, seed=1):
        """计算光源 ``p`` 在深度缓冲 ``depth`` 下的归一化光柱强度。

        Parameters
        ----------
        p:
            光源的归一化屏幕坐标 ``(x, y)``。落在屏幕 ``[0, 1]^2`` 之外
            （含 ``(9, 9)`` 之类的屏外坐标）时直接返回 ``0.0``，且不产生
            任何采样与剔除计数。
        depth:
            矩形二维深度缓冲，深度越大越远，远平面约定为 ``1.0``。
        seed:
            分层抖动种子；相同 ``(p, depth, seed)`` 的结果完全确定。

        Returns
        -------
        float
            归一化光柱强度，恒在 ``[0.0, 1.0]``。
        """
        px, py = self._validate_axis(p)
        rows, cols = self._validate_depth(depth)

        # 光源在屏幕外：屏幕空间不存在光柱，强度为 0，采样统计清零。
        if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
            self._culled_ratio = 0.0
            self._culled_count = 0
            self._visible_count = 0
            return 0.0

        ax, ay = self._optical_axis(px, py)
        reach = self._reach(px, py, ax, ay)

        n = self._n
        weights = self._weights
        state = int(seed) & _U32_MASK

        visible = 0
        strength = 0.0
        for i in range(n):
            # 确定性分层抖动（LCG 前向迭代，与预生成抖动序列逐位一致）。
            state = (state * _LCG_MULTIPLIER + _LCG_INCREMENT) & _U32_MASK
            jitter = state * _INV_U32

            # 沿光轴的分层径向采样参数：第 i 层占 [i/n, (i+1)/n)。
            u = (i + jitter) / n
            distance = u * reach
            x = px + ax * distance
            y = py + ay * distance

            scene_depth = _nearest_depth(depth, rows, cols, x, y)

            # 遮挡测试加权：场景比远平面近 -> 该样本被剔除，权重不计入。
            if scene_depth < _FAR_DEPTH - _OCCLUSION_EPS:
                continue

            visible += 1
            strength += weights[i]

        culled = n - visible
        self._visible_count = visible
        self._culled_count = culled
        # 与 culled_count() / samples() 使用完全相同的除法，保证逐位相等。
        self._culled_ratio = culled / n

        # 权重和已严格为 1；这里的夹取仅作浮点边界保险。
        if strength < 0.0:
            return 0.0
        if strength > 1.0:
            return 1.0
        return strength

    # ----------------------------------------------------------- 噪声可测性
    @staticmethod
    def _default_noise_positions():
        """32 个确定性散布的屏内光源位置（覆盖不同光轴朝向与区域）。"""
        return [
            (
                0.08 + 0.84 * ((i * 7) % 31) / 30.0,
                0.08 + 0.84 * ((i * 13) % 29) / 28.0,
            )
            for i in range(32)
        ]

    def noise_curve(self, depth, sample_counts, positions=None,
                     seed=1, reference_samples=2048):
        """测量不同采样数下的估计噪声，返回 ``[(N, rmse), ...]``。

        对每个 ``N``，在一组光源位置上运行 :meth:`intensity`，并与一个
        高采样数（默认 2048）的稠密分层参考解逐位置比较，返回聚合 RMSE。
        分层蒙特卡洛的方差随采样数增加而下降，因此按递增 ``N`` 得到的
        RMSE 曲线可用于可测地验证“采样数增加、噪声单调下降”。

        两次相同参数的调用结果完全相等（确定性）。
        """
        self._validate_depth(depth)
        ref_n = _validate_sample_count(reference_samples)

        if positions is None:
            positions = self._default_noise_positions()
        positions = list(positions)
        if not positions:
            raise InvalidAxisError("noise_curve 的光源位置集合不能为空")

        reference = LightShaft(ref_n)
        references = [
            reference.intensity(p, depth, seed=seed) for p in positions
        ]

        curve = []
        for count in sample_counts:
            n = _validate_sample_count(count)
            estimator = LightShaft(n)
            squared_error = 0.0
            for p, reference_value in zip(positions, references):
                estimate = estimator.intensity(p, depth, seed=seed)
                delta = estimate - reference_value
                squared_error += delta * delta
            rmse = math.sqrt(squared_error / len(positions))
            curve.append((n, rmse))
        return curve
