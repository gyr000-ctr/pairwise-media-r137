"""glassthin 题面可测约束的规格测试（在 15 个冒烟用例之外锁定数值语义）。

运行：``cd glassthin && python -m pytest tests -q``
仅依赖 pytest 与 Python 标准库；被测包 ``glassthin`` 本身也只用标准库。

``tests/test_core.py`` 是随基线提供的 15 个冒烟用例；本文件锁定题面
给出的量化约束：

1. 菲涅尔反射率与解析公式一致（误差 <= 1e-9）；
2. 反射率 + 透射率 == 1（误差 <= 1e-12）；
3. 垂直入射（cos_i = 1）反射率全局最小，R 随 cos_i 单调；
4. 色散按波长分开折射，色散角/折射率随波长严格单调且分离可测；
5. 1 万次求值在 500 ms 内完成；
6. 非法折射率、非法色散、非法波长抛出**不同类型**的 ValueError 子类；
7. 薄壁双面折射：出射方向为单位向量且与入射方向一致（平行面互逆）。
"""

import math
import time

import pytest

import glassthin
from glassthin import (
    GlassThin,
    GlassThinError,
    InvalidIORError,
    InvalidDispersionError,
    InvalidWavelengthError,
    InvalidCosineError,
    InvalidVectorError,
)


def analytic_R(cos_i, ior):
    """空气(n1=1) -> 玻璃(n2=ior) 的非偏振菲涅尔反射率（独立解析式）。"""
    ci = min(1.0, max(0.0, float(cos_i)))
    sin_i = math.sqrt(max(0.0, 1.0 - ci * ci))
    sin_t = sin_i / ior
    cos_t = math.sqrt(max(0.0, 1.0 - sin_t * sin_t))
    rs = (ci - ior * cos_t) / (ci + ior * cos_t)
    rp = (ior * ci - cos_t) / (ior * ci + cos_t)
    return 0.5 * (rs * rs + rp * rp)


@pytest.fixture
def g():
    return GlassThin(1.5, 0.02)


# ---------------------------------------------------------------- 菲涅尔精度
@pytest.mark.parametrize("ior", [1.01, 1.33, 1.5, 1.52, 2.0, 3.0])
@pytest.mark.parametrize("k", list(range(0, 101, 5)))
def test_fresnel_matches_analytic_within_1e9(ior, k):
    gt = GlassThin(ior, 0.0)
    cos_i = k / 100.0
    got = gt.fresnel(cos_i)
    assert isinstance(got, float)
    assert 0.0 <= got <= 1.0
    assert abs(got - analytic_R(cos_i, ior)) <= 1e-9


def test_fresnel_components_match_analytic(g):
    for cos_i in (0.0, 0.05, 0.3, 0.5, 0.7, 0.9, 1.0):
        rs, rp, r = g.fresnel_components(cos_i)
        sin_i = math.sqrt(1.0 - cos_i * cos_i)
        sin_t = sin_i / 1.5
        cos_t = math.sqrt(1.0 - sin_t * sin_t)
        ref_rs = ((cos_i - 1.5 * cos_t) / (cos_i + 1.5 * cos_t)) ** 2
        ref_rp = ((1.5 * cos_i - cos_t) / (1.5 * cos_i + cos_t)) ** 2
        assert abs(rs - ref_rs) <= 1e-9
        assert abs(rp - ref_rp) <= 1e-9
        assert abs(r - 0.5 * (ref_rs + ref_rp)) <= 1e-9


def test_fresnel_negative_cosine_is_orientation_independent(g):
    assert g.fresnel(-0.5) == g.fresnel(0.5)


# ---------------------------------------------------------------- 能量守恒
@pytest.mark.parametrize("k", range(0, 201))
def test_reflection_plus_transmission_is_one(g, k):
    cos_i = k / 200.0
    r = g.fresnel(cos_i)
    t = g.transmittance(cos_i)
    assert abs(r + t - 1.0) <= 1e-12
    assert t == 1.0 - r
    full = g.trace_full((0.4, 0.0, -1.0), (0.0, 0.0, 1.0), 550.0)
    assert abs(full[2] + full[3] - 1.0) <= 1e-12


# ---------------------------------------------------------------- 垂直入射最小
def test_normal_incidence_has_minimum_reflectance(g):
    r_normal = g.fresnel(1.0)
    grid = [g.fresnel(k / 2000.0) for k in range(2001)]
    assert all(r_normal <= r + 1e-15 for r in grid)
    # R 随 cos_i 增大（趋近垂直）单调不增
    assert all(grid[i + 1] <= grid[i] + 1e-15 for i in range(len(grid) - 1))
    assert r_normal == pytest.approx(0.04, abs=1e-15)
    assert g.fresnel(1.0) <= g.fresnel(0.3)


# ---------------------------------------------------------------- 色散单调
def test_ior_monotonic_decreases_with_wavelength(g):
    lams = list(range(380, 781, 10))
    ns = [g.ior_at(float(lam)) for lam in lams]
    assert all(ns[i + 1] < ns[i] for i in range(len(ns) - 1))
    assert g.ior_at(550.0) == pytest.approx(1.5, abs=1e-15)
    assert g.ior_at(400.0) > g.ior_at(700.0)


def test_dispersion_angle_monotonic_and_measurable(g):
    lams = [400.0, 450.0, 500.0, 550.0, 600.0, 650.0, 700.0]
    angles = [g.dispersion_angle(lam) for lam in lams]
    assert all(isinstance(a, float) for a in angles)
    assert all(angles[i + 1] < angles[i] for i in range(len(angles) - 1))
    assert g.dispersion_angle(400.0) != g.dispersion_angle(700.0)
    spread = g.dispersion_angle(400.0) - g.dispersion_angle(700.0)
    assert spread > 0.5  # 400/700 nm 间约 1.68°，分离可测
    assert g.dispersion_angle(500.0, unit="rad") == pytest.approx(
        math.radians(g.dispersion_angle(500.0)), abs=1e-15
    )


def test_dispersion_strength_scales_separation():
    spread = lambda d: (  # noqa: E731
        GlassThin(1.5, d).dispersion_angle(400.0)
        - GlassThin(1.5, d).dispersion_angle(700.0)
    )
    assert spread(0.0) == 0.0          # 无色散系数 -> 无波长分离
    assert 0.0 < spread(0.02) < spread(0.10)


def test_trace_uses_wavelength_specific_index(g):
    # 同一斜入射，trace_full 的菲涅尔权重必须按该波长的 n(lambda) 计算，
    # 证明折射/混合是按波长分开求值的。
    v = (0.4, 0.0, -1.0)
    n = (0.0, 0.0, 1.0)
    cos_i = 1.0 / math.sqrt(1.0 + 0.4 ** 2)
    for lam in (400.0, 550.0, 700.0):
        r_expected = g.fresnel(cos_i, lam)
        full = g.trace_full(v, n, lam)
        assert full[2] == pytest.approx(r_expected, abs=1e-15)
        # 薄壁双面折射后出射方向仍是入射方向（平行面互逆）
        out = g.trace(v, n, lam)
        assert abs(math.sqrt(sum(c * c for c in out)) - 1.0) < 1e-12
        assert max(abs(out[i] - c / math.sqrt(1.16)) for i, c in enumerate(v)) < 1e-12


# ---------------------------------------------------------------- 追踪契约
@pytest.mark.parametrize(
    "v,n,lam",
    [
        ((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 550.0),
        ((0.4, 0.0, -1.0), (0.0, 0.0, 1.0), 550.0),
        ((0.3, 0.2, -1.0), (0.1, 0.2, 1.0), 400.0),
        ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 700.0),
        ((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), 500.0),
    ],
)
def test_trace_returns_unit_canceled_direction(g, v, n, lam):
    out = g.trace(v, n, lam)
    assert isinstance(out, tuple) and len(out) == 3
    assert all(isinstance(c, float) for c in out)
    assert abs(math.sqrt(sum(c * c for c in out)) - 1.0) < 1e-12
    vlen = math.sqrt(sum(c * c for c in v))
    expected = tuple(c / vlen for c in v)
    assert max(abs(out[i] - expected[i]) for i in range(3)) < 1e-12


def test_trace_deterministic(g):
    a = g.trace((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 500.0)
    b = g.trace((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 500.0)
    assert a == b


def test_reflect_normal_incidence(g):
    r = g.reflect((0.0, 0.0, -1.0), (0.0, 0.0, 1.0))
    assert r == pytest.approx((0.0, 0.0, 1.0), abs=1e-15)


# ---------------------------------------------------------------- 报错可区分
def test_bad_ior_raises_distinct_error():
    for bad in (0.9, 1.0, -1.5, float("nan"), float("inf")):
        with pytest.raises(InvalidIORError):
            GlassThin(bad, 0.02)
    assert issubclass(InvalidIORError, GlassThinError)
    assert issubclass(InvalidIORError, ValueError)


def test_bad_dispersion_raises_distinct_error(g):
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(InvalidDispersionError):
            GlassThin(1.5, bad)


def test_bad_wavelength_raises_distinct_error(g):
    for bad in (0.0, -400.0, float("nan"), float("inf")):
        with pytest.raises(InvalidWavelengthError):
            g.trace((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), bad)
        with pytest.raises(InvalidWavelengthError):
            g.dispersion_angle(bad)


def test_error_types_are_distinct_and_messages_differ():
    with pytest.raises(InvalidIORError) as ei:
        GlassThin(0.9, 0.02)
    with pytest.raises(InvalidWavelengthError) as ew:
        GlassThin(1.5, 0.02).trace((0, 0, -1), (0, 0, 1), 0.0)
    assert type(ei.value) is not type(ew.value)
    assert InvalidIORError is not InvalidWavelengthError
    assert "ior" in str(ei.value).lower()
    assert "wavelength" in str(ew.value).lower()


def test_bad_cosine_and_vector_errors(g):
    with pytest.raises(InvalidCosineError):
        g.fresnel(float("nan"))
    with pytest.raises(InvalidCosineError):
        g.fresnel(1.5)
    with pytest.raises(InvalidVectorError):
        g.trace((0.0, 0.0, -1.0), (0.0, 0.0, 0.0), 550.0)
    with pytest.raises(InvalidVectorError):
        g.trace((0.0, 0.0), (0.0, 0.0, 1.0), 550.0)
    with pytest.raises(InvalidVectorError):
        g.trace((float("nan"), 0.0, -1.0), (0.0, 0.0, 1.0), 550.0)


def test_package_exports_error_classes():
    for name in (
        "GlassThin", "GlassThinError", "InvalidIORError",
        "InvalidDispersionError", "InvalidWavelengthError",
        "InvalidCosineError", "InvalidVectorError",
    ):
        assert hasattr(glassthin, name)


# ---------------------------------------------------------------- 性能预算
def test_10k_trace_under_500ms(g):
    vectors = [
        (0.3 + 0.4 * (k % 7) / 7.0, 0.2 * (k % 5) / 5.0, -1.0)
        for k in range(10000)
    ]
    wavelengths = [400.0 + 300.0 * (k % 13) / 13.0 for k in range(10000)]
    t0 = time.perf_counter()
    for k in range(10000):
        g.trace(vectors[k], (0.0, 0.0, 1.0), wavelengths[k])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 500.0, "10k trace took %.1f ms" % elapsed_ms


def test_10k_fresnel_under_500ms(g):
    t0 = time.perf_counter()
    for k in range(10000):
        g.fresnel(0.1 + 0.8 * (k % 100) / 100.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 500.0, "10k fresnel took %.1f ms" % elapsed_ms
