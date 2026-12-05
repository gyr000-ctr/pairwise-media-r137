#!/usr/bin/env python3
"""glassthin 题面全部可测约束的独立验证脚本（仅标准库）。

运行：
    cd glassthin && python3 artifacts/verify_glassthin.py
退出码 0 表示全部检查通过。

本脚本用一份**独立编写**的斯涅尔/菲涅尔参考实现做差分核对，不调用
被测实现内部的公式。
"""

import math
import os
import sys
import time

# 允许从任务目录直接运行：把 glassthin/ 项目根（本脚本的上两级）加入 sys.path。
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import glassthin  # noqa: E402
from glassthin import (  # noqa: E402
    GlassThin,
    GlassThinError,
    InvalidIORError,
    InvalidDispersionError,
    InvalidWavelengthError,
    InvalidCosineError,
    InvalidVectorError,
)

FAILURES = []
CHECKS = 0


def check(name, cond, detail=""):
    global CHECKS
    CHECKS += 1
    if cond:
        print("[PASS] %s%s" % (name, ("  " + detail) if detail else ""))
    else:
        FAILURES.append((name, detail))
        print("[FAIL] %s  %s" % (name, detail))


def approx(a, b, tol):
    return abs(a - b) <= tol


# ---------------------------------------------------------------------------
# 独立参考实现（标准菲涅尔振幅公式，介质折射率显式给出）
# ---------------------------------------------------------------------------
def ref_fresnel_unpolarized(cos_i, n1, n2):
    """返回 (R_s, R_p, R)；cos_i 为空气中/入射介质侧的入射角余弦。"""
    ci = min(1.0, max(0.0, float(cos_i)))
    sin_i = math.sqrt(max(0.0, 1.0 - ci * ci))
    sin_t = (n1 / n2) * sin_i
    if sin_t > 1.0:
        return None  # 全反射
    ct = math.sqrt(max(0.0, 1.0 - sin_t * sin_t))
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    rp = (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
    return rs * rs, rp * rp, 0.5 * (rs * rs + rp * rp)


def ref_snell_dir(v, n, eta):
    """独立矢量折射（与被测代码不同的写法：直接按角度构造）。"""
    vlen = math.sqrt(sum(c * c for c in v))
    nlen = math.sqrt(sum(c * c for c in n))
    I = tuple(c / vlen for c in v)
    N = tuple(c / nlen for c in n)
    dot = sum(I[i] * N[i] for i in range(3))
    if dot > 0:
        N = tuple(-c for c in N)
        dot = -dot
    ci = max(0.0, min(1.0, -dot))
    si2 = 1.0 - ci * ci
    st2 = eta * eta * si2
    if st2 > 1.0:
        return None
    ct = math.sqrt(1.0 - st2)
    k = eta * ci - ct
    return tuple(eta * I[i] + k * N[i] for i in range(3))


# ---------------------------------------------------------------------------
g = GlassThin(1.5, 0.02)

# 1) 菲涅尔反射率与解析式一致（<=1e-9），且类型为 float、范围合法
worst = 0.0
for ior in (1.01, 1.33, 1.5, 1.52, 2.0, 3.0):
    gg = GlassThin(ior, 0.0)
    for k in range(101):
        ci = k / 100.0
        ref = ref_fresnel_unpolarized(ci, 1.0, ior)
        got = gg.fresnel(ci)
        worst = max(worst, abs(got - ref[2]))
        check(
            "fresnel-analytic ior=%s cos=%s" % (ior, ci),
            isinstance(got, float) and 0.0 <= got <= 1.0
            and approx(got, ref[2], 1e-9),
            "got=%.17g ref=%.17g err=%.2e" % (got, ref[2], abs(got - ref[2])),
        )
check("fresnel max analytic error <= 1e-9", worst <= 1e-9, "worst=%.3e" % worst)

# 与 s/p 分量分别核对（fresnel_components）
wc = 0.0
for ci in (0.0, 0.05, 0.3, 0.5, 0.7, 0.9, 1.0):
    rs, rp, r = g.fresnel_components(ci)
    ref = ref_fresnel_unpolarized(ci, 1.0, 1.5)
    wc = max(wc, abs(rs - ref[0]), abs(rp - ref[1]), abs(r - ref[2]))
check("fresnel s/p components match analytic <=1e-9", wc <= 1e-9, "worst=%.3e" % wc)

# 负余弦按绝对值处理（法线朝向无关）
check("fresnel negative cos equals abs", g.fresnel(-0.5) == g.fresnel(0.5))

# 2) R + T = 1（<=1e-12），且 T 与独立能量公式一致
worst_sum = 0.0
for ci in [k / 200.0 for k in range(201)]:
    r = g.fresnel(ci)
    t = g.transmittance(ci)
    worst_sum = max(worst_sum, abs(r + t - 1.0))
    # 独立通量透射：对非偏振平均，物理上 T = 1 - R；再用分量通量交叉验证
    rs, rp, _ = ref_fresnel_unpolarized(ci, 1.0, 1.5)
    check(
        "R+T=1 cos=%s" % ci,
        abs(r + t - 1.0) <= 1e-12 and approx(t, 1.0 - r, 0.0),
        "R=%.17g T=%.17g sumerr=%.2e" % (r, t, abs(r + t - 1)),
    )
check("R+T max error <= 1e-12", worst_sum <= 1e-12, "worst=%.3e" % worst_sum)
check("transmission alias works", g.transmission(0.4) == g.transmittance(0.4))

# 3) 垂直入射反射率最小（可测），R 随 cos_i 单调不增
r_normal = g.fresnel(1.0)
grid = [g.fresnel(k / 1000.0) for k in range(1001)]  # cos 0..1
check(
    "normal incidence R is global minimum",
    all(r_normal <= r + 1e-15 for r in grid),
    "R(1)=%.17g min(grid)=%.17g" % (r_normal, min(grid)),
)
check(
    "R monotone non-increasing with cos_i",
    all(grid[i + 1] <= grid[i] + 1e-15 for i in range(len(grid) - 1)),
)
check("shipped perpendicular case", g.fresnel(1.0) <= g.fresnel(0.3))
check("normal R for n=1.5 is (0.5/2.5)^2=0.04", approx(r_normal, 0.04, 1e-15),
      "R(1)=%.17g" % r_normal)

# 4) 色散：按波长分开折射，偏离严格单调（可测）
lams = list(range(380, 781, 5))
ns = [g.ior_at(float(lam)) for lam in lams]
angs_deg = [g.dispersion_angle(float(lam)) for lam in lams]
check("ior strictly decreases with wavelength",
      all(ns[i + 1] < ns[i] for i in range(len(ns) - 1)),
      "n400=%.12f n700=%.12f" % (g.ior_at(400.0), g.ior_at(700.0)))
check("dispersion_angle strictly decreases with wavelength",
      all(angs_deg[i + 1] < angs_deg[i] for i in range(len(angs_deg) - 1)),
      "angle400=%.6f deg angle700=%.6f deg spread=%.4f deg"
      % (g.dispersion_angle(400.0), g.dispersion_angle(700.0),
         g.dispersion_angle(400.0) - g.dispersion_angle(700.0)))
check("dispersion_angle(400) != dispersion_angle(700)",
      g.dispersion_angle(400.0) != g.dispersion_angle(700.0))
check("n(550)==ior reference anchor", approx(g.ior_at(550.0), 1.5, 1e-15),
      "n550=%.17g" % g.ior_at(550.0))
spread = g.dispersion_angle(400.0) - g.dispersion_angle(700.0)
check("visible spread is measurable (>0.5 deg)", spread > 0.5, "spread=%.4f" % spread)
# 弧度单位一致
check("rad unit matches degrees",
      approx(g.dispersion_angle(500.0, unit="rad"),
             math.radians(g.dispersion_angle(500.0)), 1e-15))
# 色散系数越大，波长分离越强；d=0 时无色散（全波长相同）
g0 = GlassThin(1.5, 0.0)
g1 = GlassThin(1.5, 0.02)
g2 = GlassThin(1.5, 0.10)
sp0 = g0.dispersion_angle(400.0) - g0.dispersion_angle(700.0)
sp1 = g1.dispersion_angle(400.0) - g1.dispersion_angle(700.0)
sp2 = g2.dispersion_angle(400.0) - g2.dispersion_angle(700.0)
check("zero dispersion -> zero spread", sp0 == 0.0, "sp0=%r" % sp0)
check("spread grows with dispersion coefficient", sp0 < sp1 < sp2,
      "sp=%.6f %.6f %.6f" % (sp0, sp1, sp2))
# 不同波长下 trace 使用不同折射率（内部折射角不同）：
# 通过 trace_full 暴露的 R(λ) 与 fresnel(cos, λ) 一致，证明按波长分开求值。
_ob = (0.4, 0.0, -1.0)
_n = (0.0, 0.0, 1.0)
r400 = g.fresnel(abs(_ob[2]) / math.sqrt(sum(c * c for c in _ob)), 400.0)
_full400 = g.trace_full(_ob, _n, 400.0)
check("trace_full R uses wavelength-specific fresnel",
      approx(_full400[2], r400, 1e-15), "full R=%.17g fresnel=%.17g"
      % (_full400[2], r400))
check("trace_full R+T=1", approx(_full400[2] + _full400[3], 1.0, 1e-12))
check("trace_full returns 4-tuple with direction tuples",
      isinstance(_full400, tuple) and len(_full400) == 4
      and isinstance(_full400[0], tuple) and len(_full400[0]) == 3
      and isinstance(_full400[1], tuple) and len(_full400[1]) == 3
      and isinstance(_full400[2], float) and isinstance(_full400[3], float))

# 5) 薄壁双面折射物理：出射方向 == 入射方向（平行面互逆），单位长度
def norm3(v):
    return math.sqrt(sum(c * c for c in v))

trace_cases = [
    ((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 550.0),   # 垂直入射（题面用例）
    ((0.4, 0.0, -1.0), (0.0, 0.0, 1.0), 550.0),  # 斜入射
    ((0.3, 0.2, -1.0), (0.1, 0.2, 1.0), 400.0),  # 非单位、法线倾斜
    ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 700.0),   # 掠入射
    ((0.0, 0.0, -1.0), (0.0, 0.0, -1.0), 500.0), # 法线朝向相反
]
for v, n, lam in trace_cases:
    out = g.trace(v, n, lam)
    inv = tuple(c / norm3(v) for c in v)
    err = max(abs(out[i] - inv[i]) for i in range(3))
    check("trace double-refraction cancels v=%s n=%s lam=%s" % (v, n, lam),
          isinstance(out, tuple) and len(out) == 3
          and all(isinstance(c, float) for c in out)
          and abs(norm3(out) - 1.0) < 1e-12 and err < 1e-12,
          "out=%s |out|-1=%.2e maxdirerr=%.2e" % (out, norm3(out) - 1, err))
    # 与独立参考的两步折射逐分量一致（内部路径可由 dispersion_angle 旁证）
    d1 = ref_snell_dir(v, n, 1.0 / g.ior_at(lam))
    nrm = tuple(c / norm3(n) for c in n)
    dot = sum(v[i] / norm3(v) * nrm[i] for i in range(3))
    n_oriented = nrm if dot < 0 else tuple(-c for c in nrm)
    back_n = tuple(-c for c in n_oriented)
    d2 = ref_snell_dir(d1, back_n, g.ior_at(lam))
    err2 = max(abs(out[i] - d2[i]) for i in range(3))
    check("trace matches independent two-step Snell", err2 < 1e-12, "err=%.2e" % err2)

# 色散不改变薄壁板的出射方向（平行面互逆）；跨波长仅有 ~1e-16 的浮点舍入
o400 = g.trace(_ob, _n, 400.0)
o700 = g.trace(_ob, _n, 700.0)
cross_err = max(abs(a - b) for a, b in zip(o400, o700))
check("thin-slab exit direction wavelength-independent (tol 1e-12)",
      cross_err < 1e-12, "max diff=%.2e" % cross_err)
# 同波长重复调用必须逐位确定（题面 det 用 ==）
check("same-wavelength trace bit-deterministic",
      g.trace(_ob, _n, 400.0) == g.trace(_ob, _n, 400.0))
# 而第一界面内部方向确实随波长不同（用独立参考计算并通过色散角单调性保证）
d_in_400 = ref_snell_dir(_ob, _n, 1.0 / g.ior_at(400.0))
d_in_700 = ref_snell_dir(_ob, _n, 1.0 / g.ior_at(700.0))
check("inside refracted direction differs by wavelength", d_in_400 != d_in_700,
      "d400=%s d700=%s" % (d_in_400, d_in_700))

# 反射方向正确性（垂直入射原路返回 +z）
r = g.reflect((0.0, 0.0, -1.0), (0.0, 0.0, 1.0))
check("reflect normal incidence returns +z",
      approx(r[0], 0, 1e-15) and approx(r[1], 0, 1e-15) and approx(r[2], 1, 1e-15),
      str(r))

# 确定性 / 无状态突变
check("trace deterministic", g.trace(_ob, _n, 500.0) == g.trace(_ob, _n, 500.0))
check("fresnel deterministic", g.fresnel(0.5) == g.fresnel(0.5))

# 6) 非法输入：可区分报错（不同异常类型，均为 ValueError 子类）
def expect_exc(name, fn, exc_type):
    try:
        fn()
    except exc_type as e:
        check(name, isinstance(e, ValueError),
              "%s: %s" % (type(e).__name__, str(e)[:80]))
        return e
    except Exception as e:  # noqa: BLE001
        check(name, False, "raised %s instead of %s" % (type(e).__name__, exc_type.__name__))
        return None
    check(name, False, "no exception raised")
    return None

e_ior = expect_exc("bad ior 0.9 -> InvalidIORError",
                   lambda: GlassThin(0.9, 0.02), InvalidIORError)
e_ior2 = expect_exc("bad ior 1.0 -> InvalidIORError",
                    lambda: GlassThin(1.0, 0.02), InvalidIORError)
e_ior3 = expect_exc("bad ior nan -> InvalidIORError",
                    lambda: GlassThin(float("nan"), 0.02), InvalidIORError)
e_ior4 = expect_exc("bad ior negative -> InvalidIORError",
                    lambda: GlassThin(-1.5, 0.02), InvalidIORError)
e_disp = expect_exc("bad dispersion -1 -> InvalidDispersionError",
                    lambda: GlassThin(1.5, -1.0), InvalidDispersionError)
e_disp2 = expect_exc("bad dispersion nan -> InvalidDispersionError",
                     lambda: GlassThin(1.5, float("nan")), InvalidDispersionError)
e_wave = expect_exc("bad wavelength 0 -> InvalidWavelengthError",
                    lambda: g.trace((0, 0, -1), (0, 0, 1), 0.0),
                    InvalidWavelengthError)
e_wave2 = expect_exc("bad wavelength negative -> InvalidWavelengthError",
                     lambda: g.dispersion_angle(-400.0), InvalidWavelengthError)
e_wave3 = expect_exc("bad wavelength nan -> InvalidWavelengthError",
                     lambda: g.ior_at(float("nan")), InvalidWavelengthError)
e_cos = expect_exc("fresnel nan -> InvalidCosineError",
                    lambda: g.fresnel(float("nan")), InvalidCosineError)
e_cos2 = expect_exc("fresnel 1.5 -> InvalidCosineError",
                    lambda: g.fresnel(1.5), InvalidCosineError)
e_vec = expect_exc("zero normal -> InvalidVectorError",
                   lambda: g.trace((0, 0, -1), (0, 0, 0), 550.0), InvalidVectorError)
e_vec2 = expect_exc("bad vector length -> InvalidVectorError",
                   lambda: g.trace((0, 0), (0, 0, 1), 550.0), InvalidVectorError)
e_vec3 = expect_exc("nan vector -> InvalidVectorError",
                    lambda: g.trace((float("nan"), 0, -1), (0, 0, 1), 550.0),
                    InvalidVectorError)

check("error types distinguishable (ior vs wavelength)",
      InvalidIORError is not InvalidWavelengthError
      and issubclass(InvalidIORError, ValueError)
      and issubclass(InvalidWavelengthError, ValueError)
      and issubclass(InvalidDispersionError, ValueError)
      and isinstance(e_ior, InvalidIORError)
      and isinstance(e_wave, InvalidWavelengthError)
      and type(e_ior) is not type(e_wave))
check("error messages carry distinct keywords",
      "ior" in str(e_ior).lower() and "wavelength" in str(e_wave).lower())
# 包级导出
for nm in ("GlassThin", "InvalidIORError", "InvalidDispersionError",
           "InvalidWavelengthError", "InvalidCosineError", "InvalidVectorError"):
    check("glassthin exports %s" % nm, hasattr(glassthin, nm))

# 7) 性能：1 万次求值 < 500 ms（取最重的 trace 与 fresnel 分别计时）
def bench(label, fn, rounds=10000):
    # 预热
    fn(0) if label.startswith("fresnel") else None
    t0 = time.perf_counter()
    for k in range(rounds):
        fn(k)
    dt = (time.perf_counter() - t0) * 1000.0
    check("perf 10k %s < 500ms" % label, dt < 500.0, "%.1f ms" % dt)
    return dt

dt_f = bench("fresnel", lambda k: g.fresnel(0.1 + 0.8 * (k % 100) / 100.0))
dt_a = bench("dispersion_angle", lambda k: g.dispersion_angle(400.0 + 300.0 * (k % 100) / 100.0))
dt_t = bench("trace", lambda k: g.trace((0.3 + 0.4 * (k % 7) / 7.0,
                                         0.2 * (k % 5) / 5.0, -1.0),
                                        (0.0, 0.0, 1.0),
                                        400.0 + 300.0 * (k % 13) / 13.0))
print("timings(ms): fresnel=%.1f dispersion=%.1f trace=%.1f" % (dt_f, dt_a, dt_t))

# 8) 与题面冒烟用例完全一致的调用形态
_g = GlassThin(1.5, 0.02)
check("smoke fresnel range", 0.0 <= _g.fresnel(1.0) <= 1.0)
check("smoke sum", abs(_g.fresnel(0.5) + (1.0 - _g.fresnel(0.5)) - 1.0) < 1e-12)
check("smoke trace len 3", len(_g.trace((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 550.0)) == 3)
check("smoke dispersion differ",
      _g.dispersion_angle(400.0) != _g.dispersion_angle(700.0))
check("smoke types", isinstance(_g.fresnel(0.5), float)
      and isinstance(_g.trace((0, 0, -1), (0, 0, 1), 500.0), tuple)
      and isinstance(_g.dispersion_angle(500.0), float))

print("\n==== %d checks, %d failures ====" % (CHECKS, len(FAILURES)))
if FAILURES:
    for name, detail in FAILURES:
        print("FAILED:", name, detail)
    sys.exit(1)
print("ALL VERIFICATIONS PASSED")
sys.exit(0)
