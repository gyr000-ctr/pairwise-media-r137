"""glassthin 核心 API：薄壁双面折射 + 菲涅尔混合 + 波长色散（仅标准库）。

物理约定
--------
* 环境介质为空气（n1 = 1.0），玻璃在参考波长 550 nm 处的折射率为
  构造参数 ``ior``（要求严格大于 1）。
* 色散采用以 550 nm 为中心的 Cauchy 形式：

      n(lambda) = ior + dispersion * (1/lambda_um**2 - 1/0.55**2)

  其中 ``lambda_um`` 是以微米计的波长。``dispersion >= 0`` 对应正常色散：
  波长越短、折射率越大、折射偏折越强，因此色散角随波长严格单调。
* 薄壁近似：玻璃板两表面平行、间距趋于零。光线在前表面由空气折射进入
  玻璃，在后表面再次折射回空气；两次斯涅尔折射使用互为倒数的折射率比
  与平行（朝向相反）的法线，代数上互相抵消，出射方向与入射方向一致
  （无横向位移）。色散只改变玻璃内部的折射角，这正是薄壁近似的必然结果；
  波长相关的可测信号由 :meth:`dispersion_angle` 与 :meth:`ior_at` 给出。
* 菲涅尔：非偏振光取 s/p 两个偏振反射率的算术平均；无吸收界面的透射率
  恒为 ``T = 1 - R``，因此 ``R + T`` 在浮点精度内严格为 1。
"""

import math

__all__ = [
    "GlassThinError",
    "InvalidIORError",
    "InvalidDispersionError",
    "InvalidWavelengthError",
    "InvalidCosineError",
    "InvalidVectorError",
    "REF_LAMBDA_NM",
    "REFERENCE_INCIDENCE_DEG",
    "GlassThin",
]

#: 色散模型的参考波长（nm），此处 n(REF_LAMBDA_NM) == ior。
REF_LAMBDA_NM = 550.0
_REF_LAMBDA_UM = REF_LAMBDA_NM / 1000.0
_INV_REF_LAMBDA_UM_SQ = 1.0 / (_REF_LAMBDA_UM * _REF_LAMBDA_UM)

#: 色散角的固定参考入射角（度）：同一入射角下比较不同波长的偏折。
REFERENCE_INCIDENCE_DEG = 45.0
_REFERENCE_INCIDENCE_RAD = math.radians(REFERENCE_INCIDENCE_DEG)

#: 波长的物理下界（nm）：仅用于极端输入的数值保护。
_MIN_POSITIVE_LAMBDA_NM = 1e-6


class GlassThinError(ValueError):
    """glassthin 所有参数错误的基类（同时是 :class:`ValueError`）。"""


class InvalidIORError(GlassThinError):
    """非法折射率：非有限实数或不满足 ``ior > 1``（玻璃须密于空气）。"""


class InvalidDispersionError(GlassThinError):
    """非法色散系数：非有限实数或为负值，或色散模型给出 n <= 1。"""


class InvalidWavelengthError(GlassThinError):
    """非法波长：非数值、非有限值、非正或超出可计算范围（单位 nm）。"""


class InvalidCosineError(GlassThinError):
    """非法入射余弦：非有限实数或绝对值超出 ``[0, 1]`` / ``[-1, 1]``。"""


class InvalidVectorError(GlassThinError):
    """非法方向/法线向量：不是三元序列、含非有限分量或为零向量。"""


def _is_real_number(value):
    """整数或浮点（排除 bool，因为 bool 是 int 子类但语义上不是数值参数）。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_wavelength(lambda_nm):
    """校验波长（nm），返回有限的 float 波长。

    题面只把 ``<= 0`` 与非有限值视为非法，因此这里不限制可见光波段，
    任何正的有限波长都允许参与色散计算。
    """
    if not _is_real_number(lambda_nm):
        raise InvalidWavelengthError(
            "invalid wavelength lambda_nm: expected a real number of nm, "
            "got %r" % (lambda_nm,)
        )
    value = float(lambda_nm)
    if not math.isfinite(value):
        raise InvalidWavelengthError(
            "invalid wavelength lambda_nm: %r is not finite" % (lambda_nm,)
        )
    if value <= 0.0:
        raise InvalidWavelengthError(
            "invalid wavelength lambda_nm: %r nm must be > 0" % (lambda_nm,)
        )
    if value < _MIN_POSITIVE_LAMBDA_NM:
        raise InvalidWavelengthError(
            "invalid wavelength lambda_nm: %r nm is too small for the Cauchy "
            "model" % (lambda_nm,)
        )
    return value


def _check_vector(vec, name):
    """把三元向量校验并转换为 ``[float, float, float]``。"""
    if isinstance(vec, (str, bytes, bytearray)):
        raise InvalidVectorError(
            "invalid %s: expected a 3-element sequence, got %r" % (name, vec)
        )
    try:
        items = list(vec)
    except TypeError:
        raise InvalidVectorError(
            "invalid %s: expected a 3-element sequence, got %r" % (name, vec)
        ) from None
    if len(items) != 3:
        raise InvalidVectorError(
            "invalid %s: expected 3 components, got %d" % (name, len(items))
        )
    coords = []
    for component in items:
        if not _is_real_number(component):
            raise InvalidVectorError(
                "invalid %s: component %r is not a real number" % (name, component)
            )
        value = float(component)
        if not math.isfinite(value):
            raise InvalidVectorError(
                "invalid %s: component %r is not finite" % (name, component)
            )
        coords.append(value)
    return coords


def _normalize(coords, name):
    """归一化为单位元组；零向量抛 :class:`InvalidVectorError`。"""
    x, y, z = coords
    length = math.sqrt(x * x + y * y + z * z)
    if length <= 0.0:
        raise InvalidVectorError("invalid %s: zero-length vector" % name)
    inv = 1.0 / length
    return (x * inv, y * inv, z * inv)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _orient_normal(direction, normal):
    """把法线翻转到迎着入射光线的一侧。

    约定斯涅尔公式中的法线与入射方向夹角余弦为负（法线指向入射介质一侧）；
    调用方传入的法线朝向任意，这里统一规整。返回 ``(direction, oriented_normal,
    cos_i)``，其中 ``cos_i = -dot(d, N) >= 0``。
    """
    dot = _dot(direction, normal)
    if dot > 0.0:
        normal = (-normal[0], -normal[1], -normal[2])
        dot = -dot
    cos_i = -dot
    if cos_i > 1.0:
        cos_i = 1.0
    elif cos_i < 0.0:
        cos_i = 0.0
    return direction, normal, cos_i


def _snell_refract(direction, normal, eta):
    """矢量形式斯涅尔折射（GLSL 风格）。

    ``eta = n_incident / n_transmitted``；法线朝向会被自动规整。
    返回单位折射方向。发生全反射（``sin^2 theta_t > 1``）时抛
    :class:`InvalidCosineError`。
    """
    direction, normal, cos_i = _orient_normal(direction, normal)
    sin2_i = 1.0 - cos_i * cos_i
    sin2_t = eta * eta * sin2_i
    if sin2_t > 1.0 + 1e-15:
        raise InvalidCosineError(
            "total internal reflection: sin^2(theta_t)=%.12g > 1" % sin2_t
        )
    # 边界（含浮点往复误差）夹紧到掠射出射。
    if sin2_t > 1.0:
        sin2_t = 1.0
    cos_t = math.sqrt(max(0.0, 1.0 - sin2_t))
    # refract = eta*I + (eta*cos_i - cos_t)*N
    scale = eta * cos_i - cos_t
    return (
        eta * direction[0] + scale * normal[0],
        eta * direction[1] + scale * normal[1],
        eta * direction[2] + scale * normal[2],
    )


def _reflect_direction(direction, normal):
    """矢量反射 ``R = I - 2 (I·N) N``（法线朝向任意，结果一致）。"""
    direction, normal, _cos_i = _orient_normal(direction, normal)
    dot = _dot(direction, normal)  # <= 0
    factor = 2.0 * dot
    return (
        direction[0] - factor * normal[0],
        direction[1] - factor * normal[1],
        direction[2] - factor * normal[2],
    )


class GlassThin:
    """薄玻璃板：薄壁双面折射 + 菲涅尔反射/透射混合 + 波长色散。

    参数
    ----
    ior:
        550 nm 参考波长下的折射率，必须是有限实数且 ``ior > 1.0``
        （玻璃相对于空气）。非法时抛 :class:`InvalidIORError`。
    dispersion:
        Cauchy 色散系数，必须是有限实数且 ``>= 0``（0 表示无色散）。
        非法时抛 :class:`InvalidDispersionError`。
    """

    def __init__(self, ior, dispersion):
        if not _is_real_number(ior):
            raise InvalidIORError(
                "invalid refractive index ior: expected a real number, got %r"
                % (ior,)
            )
        ior_value = float(ior)
        if not math.isfinite(ior_value) or ior_value <= 1.0:
            raise InvalidIORError(
                "invalid refractive index ior=%r: must be a finite real > 1.0 "
                "(glass is denser than air)" % (ior,)
            )
        if not _is_real_number(dispersion):
            raise InvalidDispersionError(
                "invalid dispersion: expected a real number, got %r"
                % (dispersion,)
            )
        dispersion_value = float(dispersion)
        if not math.isfinite(dispersion_value) or dispersion_value < 0.0:
            raise InvalidDispersionError(
                "invalid dispersion=%r: must be a finite real >= 0" % (dispersion,)
            )
        self._ior = ior_value
        self._dispersion = dispersion_value

    # ------------------------------------------------------------------ 属性
    @property
    def ior(self):
        """参考波长（550 nm）处的折射率。"""
        return self._ior

    @property
    def dispersion(self):
        """Cauchy 色散系数。"""
        return self._dispersion

    # ------------------------------------------------------------------ 色散
    def ior_at(self, lambda_nm):
        """返回波长 ``lambda_nm``（nm）处的折射率 ``n(lambda)``。

        正常色散（``dispersion > 0``）下该值随波长严格单调递减；
        ``lambda_nm == 550`` 时恰好等于构造参数 ``ior``。
        """
        lam = _check_wavelength(lambda_nm)
        # 用 (1000/lam)^2 计算 1/lambda_um^2，避免极端波长下中间量溢出。
        inv_lam_um_sq = (1000.0 / lam) * (1000.0 / lam)
        if not math.isfinite(inv_lam_um_sq):
            raise InvalidWavelengthError(
                "invalid wavelength lambda_nm=%r: Cauchy term overflows" % (lam,)
            )
        value = self._ior + self._dispersion * (
            inv_lam_um_sq - _INV_REF_LAMBDA_UM_SQ
        )
        if not math.isfinite(value) or value <= 1.0:
            raise InvalidDispersionError(
                "dispersion model yields invalid refractive index %r at %g nm "
                "(ior=%r, dispersion=%r)"
                % (value, lam, self._ior, self._dispersion)
            )
        return float(value)

    #: 语义别名：按波长取折射率。
    refractive_index = ior_at
    n_at = ior_at

    def dispersion_angle(self, lambda_nm, unit="deg"):
        """固定 45° 参考入射角下，该波长的折射偏折角。

        偏折角定义为 ``delta(lambda) = theta_i - theta_t(lambda)``，其中
        ``theta_t = asin(sin(theta_i) / n(lambda))`` 来自前表面斯涅尔定律。
        正常色散下短波 n 大、``theta_t`` 小、偏折大，故返回值随波长严格
        单调递减（可测）。

        ``unit="deg"``（默认）返回角度制 float；``unit="rad"`` 返回弧度制。
        """
        lam = _check_wavelength(lambda_nm)
        if unit not in ("deg", "rad"):
            raise InvalidCosineError(
                "invalid unit=%r: expected 'deg' or 'rad'" % (unit,)
            )
        n = self.ior_at(lam)
        sin_t = math.sin(_REFERENCE_INCIDENCE_RAD) / n
        theta_t = math.asin(min(1.0, max(-1.0, sin_t)))
        delta = _REFERENCE_INCIDENCE_RAD - theta_t
        if unit == "deg":
            return math.degrees(delta)
        return float(delta)

    # ------------------------------------------------------------------ 菲涅尔
    def _reflectance_components(self, cos_i, n):
        """非偏振菲涅尔反射率分量 ``(R_s, R_p, R)``（空气 n1=1 -> 玻璃 n2=n）。

        使用 ``a = 1/n`` 的等价稳定形式，避免极大 n 时 ``n*n`` 溢出：

        * ``R_s = ((a cos_i - cos_t) / (a cos_i + cos_t))**2``
        * ``R_p = ((cos_i - a cos_t) / (cos_i + a cos_t))**2``
        * ``R = (R_s + R_p) / 2``
        """
        cos_i = abs(float(cos_i))
        if cos_i > 1.0:
            cos_i = 1.0
        a = 1.0 / n
        sin2_t = a * a * (1.0 - cos_i * cos_i)
        cos_t = math.sqrt(max(0.0, 1.0 - sin2_t))
        rs_amp = (a * cos_i - cos_t) / (a * cos_i + cos_t)
        rp_amp = (cos_i - a * cos_t) / (cos_i + a * cos_t)
        r_s = rs_amp * rs_amp
        r_p = rp_amp * rp_amp
        return r_s, r_p, 0.5 * (r_s + r_p)

    def fresnel(self, cos_i, lambda_nm=None):
        """非偏振光的菲涅尔反射率 ``R``（float，``0 <= R <= 1``）。

        ``cos_i`` 为入射方向与表面法线夹角的余弦，物理定义域 ``[0, 1]``；
        也接受 ``[-1, 1]``（负号仅表示法线朝向，内部取绝对值）。非有限值或
        越界抛 :class:`InvalidCosineError`（NaN 同样报错）。

        ``lambda_nm`` 给定时使用该波长的色散折射率；缺省使用 550 nm 参考
        折射率 ``self.ior``，因此与构造参数的解析菲涅尔公式严格对应。
        透射率由 :meth:`transmittance` 给出且恒为 ``1 - R``。
        """
        if not _is_real_number(cos_i):
            raise InvalidCosineError(
                "invalid cos_i: expected a real number, got %r" % (cos_i,)
            )
        cos_value = float(cos_i)
        if not math.isfinite(cos_value) or abs(cos_value) > 1.0:
            raise InvalidCosineError(
                "invalid cos_i=%r: must be finite and within [-1, 1]" % (cos_i,)
            )
        if lambda_nm is None:
            n = self._ior
        else:
            n = self.ior_at(lambda_nm)
        _r_s, _r_p, reflectance = self._reflectance_components(cos_value, n)
        if reflectance < 0.0:
            reflectance = 0.0
        elif reflectance > 1.0:
            reflectance = 1.0
        return float(reflectance)

    def fresnel_components(self, cos_i, lambda_nm=None):
        """返回 ``(R_s, R_p, R)`` 三个 float（s/p 偏振与非偏振平均）。"""
        if not _is_real_number(cos_i):
            raise InvalidCosineError(
                "invalid cos_i: expected a real number, got %r" % (cos_i,)
            )
        cos_value = float(cos_i)
        if not math.isfinite(cos_value) or abs(cos_value) > 1.0:
            raise InvalidCosineError(
                "invalid cos_i=%r: must be finite and within [-1, 1]" % (cos_i,)
            )
        n = self._ior if lambda_nm is None else self.ior_at(lambda_nm)
        r_s, r_p, r = self._reflectance_components(cos_value, n)
        return float(r_s), float(r_p), float(min(1.0, max(0.0, r)))

    def transmittance(self, cos_i, lambda_nm=None):
        """菲涅尔透射率 ``T = 1 - R``（无吸收界面，能量守恒）。"""
        return 1.0 - self.fresnel(cos_i, lambda_nm)

    #: 语义别名。
    transmission = transmittance

    # ------------------------------------------------------------------ 追踪
    def reflect(self, v, n):
        """返回光线在表面的镜面反射方向（单位三元元组）。

        ``v`` 为入射方向、``n`` 为表面法线，均会被校验并归一化，法线朝向
        任意。
        """
        direction = _normalize(_check_vector(v, "direction"), "direction")
        normal = _normalize(_check_vector(n, "normal"), "normal")
        return _reflect_direction(direction, normal)

    def trace(self, v, n, lambda_nm):
        """追踪光线穿过薄玻璃板，返回**出射透射方向**（单位三元元组）。

        流程（薄壁近似下显式做双面折射）：

        1. 校验并归一化入射方向 ``v`` 与法线 ``n``，把法线规整到迎光侧；
        2. 按波长取玻璃折射率 ``n_lambda``（色散按波长分开）；
        3. 前表面空气→玻璃：斯涅尔折射，``eta = 1/n_lambda``；
        4. 后表面玻璃→空气：法线取前表面法线的反向（两表面平行），
           ``eta = n_lambda``，再次斯涅尔折射；
        5. 归一化消除浮点漂移后返回。

        由于两表面平行且两侧都是空气，两次折射严格互逆，出射方向与入射
        方向一致（薄壁忽略横向位移）；波长只改变玻璃内部的折射角。
        菲涅尔反射/透射权重见 :meth:`fresnel` / :meth:`transmittance`，
        以及 :meth:`trace_full` 的混合结果。
        """
        # 波长先校验，保证非法波长抛出可区分的 InvalidWavelengthError。
        lam = _check_wavelength(lambda_nm)
        direction = _normalize(_check_vector(v, "direction"), "direction")
        normal = _normalize(_check_vector(n, "normal"), "normal")

        direction, normal, cos_i = _orient_normal(direction, normal)
        n_glass = self.ior_at(lam)

        # 第一面（前表面）：空气 -> 玻璃。
        inside = _snell_refract(direction, normal, 1.0 / n_glass)
        # 第二面（后表面）：玻璃 -> 空气；后表面外法线与前表面相反。
        back_normal = (-normal[0], -normal[1], -normal[2])
        outgoing = _snell_refract(inside, back_normal, n_glass)

        return _normalize(outgoing, "trace outgoing direction")

    def trace_full(self, v, n, lambda_nm):
        """薄玻璃的完整菲涅尔混合追踪结果。

        返回 ``(reflected, transmitted, reflectance, transmittance)``：

        * ``reflected``：前表面的镜面反射方向（单位三元元组）；
        * ``transmitted``：经双面折射后的出射方向（与 :meth:`trace` 相同）；
        * ``reflectance`` / ``transmittance``：该波长、该入射角下的菲涅尔
          权重 ``R`` 与 ``T = 1 - R``，二者之和为 1。

        渲染混合时可按 ``R * reflected + T * transmitted`` 加权。
        """
        lam = _check_wavelength(lambda_nm)
        direction = _normalize(_check_vector(v, "direction"), "direction")
        normal = _normalize(_check_vector(n, "normal"), "normal")

        direction, normal, cos_i = _orient_normal(direction, normal)
        n_glass = self.ior_at(lam)

        reflected = _reflect_direction(direction, normal)
        inside = _snell_refract(direction, normal, 1.0 / n_glass)
        back_normal = (-normal[0], -normal[1], -normal[2])
        outgoing = _normalize(
            _snell_refract(inside, back_normal, n_glass), "trace outgoing"
        )
        r_s, r_p, reflectance = self._reflectance_components(cos_i, n_glass)
        reflectance = min(1.0, max(0.0, reflectance))
        transmittance = 1.0 - reflectance
        return reflected, outgoing, float(reflectance), float(transmittance)
