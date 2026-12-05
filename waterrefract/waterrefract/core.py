"""waterrefract 核心 API（仅使用 Python 标准库）。

物理模型
========
视线 ``v`` 从空气（折射率 1.0）射入水中（折射率 ``ior`` ≈ 1.33），
水面法线为 ``n``（约定指向空气一侧，反向法线等价处理）。

- :meth:`WaterRefract.refract` 按斯涅尔定律
  ``sin(theta_t) = sin(theta_i) / ior`` 求折射方向（向量化、单位长度）。
- :meth:`WaterRefract.total_internal` 判断光从水中射向空气时是否发生
  全反射（TIR），判据为 ``cos^2(theta_i) < 1 - 1/ior^2``。
- :meth:`WaterRefract.offset` 给出屏幕空间偏移：折射光线到达水底
  （深度 ``depth``）的水平位移，再乘 Beer–Lambert 式深度衰减
  ``exp(-depth / depth_scale)``。

错误体系
========
所有错误均继承自 :class:`WaterRefractError`（同时是 :class:`ValueError`），
非法折射率/衰减尺度与非法方向可区分：

- :class:`InvalidIOR`        —— 折射率非法
- :class:`InvalidDepthScale` —— 深度衰减尺度非法
- :class:`InvalidVector`     —— 视线/法线为零向量、含 NaN/Inf
- :class:`InvalidDepth`      —— 深度非法
- :class:`TotalInternalReflection` —— 折射遭遇全反射
"""

import math

__all__ = [
    "WaterRefract",
    "WaterRefractError",
    "InvalidIOR",
    "InvalidDepthScale",
    "InvalidVector",
    "InvalidDepth",
    "TotalInternalReflection",
]


class WaterRefractError(ValueError):
    """本模块所有错误的基类（同时是 ValueError）。"""


class InvalidIOR(WaterRefractError):
    """折射率非法。"""


class InvalidDepthScale(WaterRefractError):
    """深度衰减尺度非法。"""


class InvalidVector(WaterRefractError):
    """方向向量非法（零向量或含 NaN/Inf）。"""


class InvalidDepth(WaterRefractError):
    """深度非法。"""


class TotalInternalReflection(WaterRefractError):
    """折射遭遇全反射，不存在透射方向。"""


def _checked_vec(v):
    """校验三维向量并以元组返回；非法时抛 InvalidVector。"""
    try:
        x, y, z = v
    except (TypeError, ValueError):
        raise InvalidVector("方向必须是含 3 个分量的向量: %r" % (v,))
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise InvalidVector("方向分量必须均为有限实数: %r" % (v,))
    return (float(x), float(y), float(z))


def _unit(v, what):
    """校验并归一化三维向量，非法（含零向量）时抛 InvalidVector。"""
    x, y, z = _checked_vec(v)
    length = math.sqrt(x * x + y * y + z * z)
    if length == 0.0:
        raise InvalidVector("%s 不能为零向量" % what)
    inv = 1.0 / length
    return (x * inv, y * inv, z * inv)


class WaterRefract:
    """水折射计算器（法线扰动 + 斯涅尔折射 + 深度衰减）。

    Parameters
    ----------
    ior : float
        水的折射率，必须为大于 1 的有限实数。
    depth_scale : float
        深度衰减尺度，必须为正的有限实数；折射强度按
        ``exp(-depth / depth_scale)`` 随深度单调衰减。
    """

    def __init__(self, ior, depth_scale):
        if not isinstance(ior, (int, float)) or not math.isfinite(ior) or ior <= 1.0:
            raise InvalidIOR("折射率 ior 必须为大于 1 的有限实数: %r" % (ior,))
        if (
            not isinstance(depth_scale, (int, float))
            or not math.isfinite(depth_scale)
            or depth_scale <= 0.0
        ):
            raise InvalidDepthScale(
                "深度衰减尺度 depth_scale 必须为正的有限实数: %r" % (depth_scale,)
            )
        self.ior = float(ior)
        self.depth_scale = float(depth_scale)

    # ------------------------------------------------------------------
    # 斯涅尔折射
    # ------------------------------------------------------------------
    def refract(self, v, n):
        """按水面法线与视线求折射方向。

        视线 ``v`` 由空气（折射率 1.0）射入折射率为 ``ior`` 的水中，
        法线 ``n`` 约定指向空气一侧（传入反向法线结果一致）。

        折射方向的向量化推导（斯涅尔定律 ``sin(theta_t)=sin(theta_i)/ior``）::

            eta = 1 / ior
            c   = -dot(v_hat, n_hat)          # 入射角余弦
            k   = 1 - eta^2 * (1 - c^2)       # 折射方向法线分量平方
            t   = eta * v + (eta * c - sqrt(k)) * n

        Returns
        -------
        tuple[float, float, float]
            单位长度的折射方向向量。

        Raises
        ------
        InvalidVector
            视线或法线为零向量、含 NaN/Inf。
        TotalInternalReflection
            斯涅尔方程无解（全反射）。
        """
        v_hat = _unit(v, "视线 v")
        n_hat = _unit(n, "法线 n")

        # 法线统一指向与视线相反的一侧，使 c = -dot(v, n) >= 0；
        # 这样调用方传入反向法线也能得到正确结果。
        dot_vn = v_hat[0] * n_hat[0] + v_hat[1] * n_hat[1] + v_hat[2] * n_hat[2]
        if dot_vn > 0.0:
            n_hat = (-n_hat[0], -n_hat[1], -n_hat[2])
            dot_vn = -dot_vn
        c = -dot_vn

        eta = 1.0 / self.ior
        k = 1.0 - eta * eta * (1.0 - c * c)
        if k < 0.0:
            raise TotalInternalReflection(
                "发生全反射: cos(theta_i)=%.12g, 临界余弦=%.12g"
                % (c, math.sqrt(1.0 - eta * eta))
            )
        factor = eta * c - math.sqrt(k)
        tx = eta * v_hat[0] + factor * n_hat[0]
        ty = eta * v_hat[1] + factor * n_hat[1]
        tz = eta * v_hat[2] + factor * n_hat[2]

        # 数值兜底：保证返回向量长度严格为 1（误差 ≤ 1e-9）。
        inv_len = 1.0 / math.sqrt(tx * tx + ty * ty + tz * tz)
        return (tx * inv_len, ty * inv_len, tz * inv_len)

    def total_internal(self, v, n):
        """判断光从水中射向空气是否发生全反射。

        斯涅尔临界角判据::

            sin(theta_i) > 1 / ior
            <=> cos^2(theta_i) < 1 - 1/ior^2

        Parameters
        ----------
        v, n : 三维向量
            水中的视线方向与水面法线（取入射夹角，与朝向无关）。

        Returns
        -------
        bool
            发生全反射返回 ``True``，否则 ``False``。
        """
        v_hat = _unit(v, "视线 v")
        n_hat = _unit(n, "法线 n")
        cos_i = abs(
            v_hat[0] * n_hat[0]
            + v_hat[1] * n_hat[1]
            + v_hat[2] * n_hat[2]
        )
        eta = 1.0 / self.ior
        return cos_i * cos_i < 1.0 - eta * eta

    # ------------------------------------------------------------------
    # 屏幕空间偏移 + 深度衰减
    # ------------------------------------------------------------------
    def offset(self, v, n, depth):
        """折射后的屏幕空间偏移（含深度衰减）。

        折射光线到达深度 ``depth`` 处的水底时，水平位移为
        ``depth * tan(theta_t)``（解析几何上界，本实现永不超过它）；
        再乘 Beer–Lambert 式深度衰减 ``exp(-depth / depth_scale)``，
        使折射强度随深度单调衰减（在衰减主导区间可测）。

        Returns
        -------
        tuple[float, float]
            屏幕空间 ``(offset_x, offset_y)``，方向取折射方向的
            水平分量方向。
        """
        if not isinstance(depth, (int, float)) or not math.isfinite(depth) or depth < 0.0:
            raise InvalidDepth("深度 depth 必须为非负有限实数: %r" % (depth,))

        tx, ty, tz = self.refract(v, n)
        horizontal = math.sqrt(tx * tx + ty * ty)
        # |tz| = cos(theta_t)，horizontal = sin(theta_t)，
        # 故 horizontal / |tz| = tan(theta_t)；
        # tz == 0 仅在掠入射极限出现，此时用 tan(theta_t) 的解析上界兜底。
        tan_t = (
            horizontal / abs(tz)
            if tz != 0.0
            else math.sqrt(self.ior * self.ior - 1.0)
        )

        attenuation = math.exp(-float(depth) / self.depth_scale)
        magnitude = float(depth) * tan_t * attenuation

        if horizontal == 0.0:
            return (0.0, 0.0)
        sx = tx / horizontal
        sy = ty / horizontal
        return (magnitude * sx, magnitude * sy)
