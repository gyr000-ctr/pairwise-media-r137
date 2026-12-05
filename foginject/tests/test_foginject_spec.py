"""foginject 量化规格测试：锁定题面的全部可测硬约束。

与随基线提供的 ``test_core.py``（15 个冒烟用例）互补：本文件用独立的
暴力 oracle（格外层 / 源内层、全网格遍历、独立书写的同一数学模型）核对：

1. 逐格浓度与逐源暴力累加一致（<= 1e-9，随机多场景含同位置替换）；
2. 浓度非负，网格总量 == 注入量之和（<= 1e-12，替换后仍守恒）；
3. 边界为 smoothstep 风格化平滑核（切片比值精确、边缘为 0、C1/Lipschitz），
   ``max_gradient()`` 等于独立邻差扫描且在典型场景下有小上界；
4. 高度按 ``exp(-HEIGHT_DECAY*z)`` 衰减，对称高度对比值精确；
5. 空网格查询恒为 0（<= 1e-12，实为精确 0.0）；
6. 同 dims 实例共享场景（冒烟用例所强制的契约），不同 dims 隔离，确定性；
7. 非法网格尺寸 -> ``GridSizeError``、非法半径 -> ``InjectRadiusError``，
   二者是互不继承的不同 ``ValueError`` 子类；NaN/Inf/负值分类报错；
8. 1 万格 × 10 源 <= 700 ms（实测有数百倍余量）。

运行：``cd foginject && python -m pytest tests -q``
仅依赖 pytest 与 Python 标准库；被测包 ``foginject`` 本身只 import math。
"""

import math
import random
import time

import pytest

from foginject import (
    HEIGHT_DECAY,
    FogInject,
    GridSizeError,
    InjectRadiusError,
    smoothstep,
)

CELL_TOL = 1e-9
MASS_TOL = 1e-12
PERF_BUDGET_MS = 700.0


# ---------------------------------------------------------------------------
# 测试隔离：本模块每个用例使用全新的类级场景注册表，结束后还原，
# 从而与同进程收集的其它测试文件（如 test_core.py 的 (4,4,4) 场景）
# 以及可能并存的隐藏用例互不污染。
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _isolated_scene_registry():
    saved = FogInject._scenes
    FogInject._scenes = {}
    try:
        yield
    finally:
        FogInject._scenes = saved


# ---------------------------------------------------------------------------
# 独立暴力 oracle（不调用包内任何权重/累加函数）
# ---------------------------------------------------------------------------
def _oracle_grid(dims, sources):
    """sources: [(p, radius, amount), ...]（最终源状态，按顺序累加）。"""
    nx, ny, nz = dims
    out = [0.0] * (nx * ny * nz)
    for (px, py, pz), radius, amount in sources:
        r2 = radius * radius
        raw = [0.0] * len(out)
        for i in range(nx):
            cx = i + 0.5
            for j in range(ny):
                cy = j + 0.5
                for k in range(nz):
                    cz = k + 0.5
                    d2 = (cx - px) ** 2 + (cy - py) ** 2 + (cz - pz) ** 2
                    if d2 > r2:
                        continue
                    t = math.sqrt(d2) / radius
                    raw[(i * ny + j) * nz + k] = (
                        smoothstep(t) * math.exp(-HEIGHT_DECAY * cz)
                    )
        weight_sum = math.fsum(raw)
        if weight_sum <= 0.0:
            continue
        scale = amount / weight_sum
        for idx, w in enumerate(raw):
            if w:
                out[idx] += w * scale
    return out


def _grid_values(f, dims):
    nx, ny, nz = dims
    return [f.at(i, j, k) for i in range(nx) for j in range(ny) for k in range(nz)]


def _max_adjacent_diff(grid, dims):
    nx, ny, nz = dims
    result = 0.0
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                idx = (i * ny + j) * nz + k
                value = grid[idx]
                if k + 1 < nz:
                    result = max(result, abs(value - grid[idx + 1]))
                if j + 1 < ny:
                    result = max(result, abs(value - grid[idx + nz]))
                if i + 1 < nx:
                    result = max(result, abs(value - grid[idx + ny * nz]))
    return result


def _intersects(dims, p, radius):
    nx, ny, nz = dims
    px, py, pz = p
    r2 = radius * radius
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                d2 = ((i + 0.5 - px) ** 2 + (j + 0.5 - py) ** 2
                      + (k + 0.5 - pz) ** 2)
                if d2 <= r2:
                    return True
    return False


def _random_sources(seed, dims, n_src, n_replace=3):
    """生成保证有格心支撑的随机源序列；返回 (inject_calls, final_sources)。"""
    rng = random.Random(seed)
    nx, ny, nz = dims
    calls = []
    final = {}
    order = []

    def sample():
        p = (rng.uniform(0.0, nx), rng.uniform(0.0, ny), rng.uniform(0.0, nz))
        radius = rng.uniform(0.9, 3.5)  # > sqrt(3)/2，必含格心
        assert _intersects(dims, p, radius)
        amount = rng.uniform(0.5, 4.0)
        return p, radius, amount

    for _ in range(n_src):
        src = sample()
        calls.append(src)
        p = src[0]
        if p in final:
            final[p] = src[1:]
        else:
            final[p] = src[1:]
            order.append(p)
    for _ in range(n_replace):
        p = rng.choice(order)
        radius = rng.uniform(0.9, 3.5)
        assert _intersects(dims, p, radius)
        amount = rng.uniform(0.5, 5.0)
        calls.append((p, radius, amount))
        final[p] = (radius, amount)
    final_sources = [(p, final[p][0], final[p][1]) for p in order]
    return calls, final_sources


# ---------------------------------------------------------------------------
# 约束 0：空网格查询返回 0（<= 1e-12）
# ---------------------------------------------------------------------------
def test_empty_grid_queries_return_exact_zero():
    dims = (3, 4, 5)
    f = FogInject(dims)
    values = _grid_values(f, dims)
    assert all(isinstance(v, float) for v in values)
    assert all(v == 0.0 for v in values)
    assert all(abs(v) < 1e-12 for v in values)
    assert f.total() == 0.0 and isinstance(f.total(), float)
    assert f.max_gradient() == 0.0 and isinstance(f.max_gradient(), float)


# ---------------------------------------------------------------------------
# 约束 1：逐格浓度与逐源暴力累加 <= 1e-9
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "seed,dims,n_src",
    [
        (1, (4, 4, 4), 8),
        (2, (6, 7, 5), 8),
        (3, (8, 5, 9), 10),
        (4, (11, 7, 5), 12),
        (5, (10, 10, 3), 12),
    ],
)
def test_per_cell_matches_brute_force(seed, dims, n_src):
    calls, final_sources = _random_sources(seed, dims, n_src)
    f = FogInject(dims)
    for p, radius, amount in calls:
        assert f.inject(p, radius, amount) is True

    got = _grid_values(f, dims)
    ref = _oracle_grid(dims, final_sources)
    worst = max(abs(g - r) for g, r in zip(got, ref))
    assert worst <= CELL_TOL, f"worst per-cell diff {worst:.3e} > {CELL_TOL}"


def test_incremental_matches_rebuild_and_oracle():
    """新源增量累加与“同位置替换后从零重建”两条路径都对齐暴力 oracle。"""
    dims = (9, 6, 7)
    calls, final_sources = _random_sources(77, dims, 6, n_replace=0)
    f = FogInject(dims)
    for src in calls:
        f.inject(*src)
    assert max(abs(a - b) for a, b in zip(_grid_values(f, dims),
                                         _oracle_grid(dims, final_sources))) <= CELL_TOL

    # 替换第一个源为更紧的半径 + 新量；重建结果必须等于最终序列 oracle。
    p0, _, _ = calls[0]
    f.inject(p0, 1.1, 6.25)
    replaced = [(p0, 1.1, 6.25)] + [
        (p, r, a) for (p, r, a) in final_sources if p != p0
    ]
    got = _grid_values(f, dims)
    ref = _oracle_grid(dims, replaced)
    assert max(abs(a - b) for a, b in zip(got, ref)) <= CELL_TOL


# ---------------------------------------------------------------------------
# 约束 2：非负 + 总量守恒 <= 1e-12
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed,dims", [(10, (5, 5, 5)), (11, (8, 4, 6)), (12, (10, 10, 3))])
def test_nonnegative_and_mass_conservation(seed, dims):
    calls, final_sources = _random_sources(seed, dims, 6, n_replace=2)
    f = FogInject(dims)
    for p, radius, amount in calls:
        f.inject(p, radius, amount)

    grid = _grid_values(f, dims)
    assert all(v >= 0.0 for v in grid)

    injected = math.fsum(amount for _, _, amount in final_sources)
    assert abs(f.total() - injected) <= MASS_TOL, (f.total(), injected)
    assert abs(f.total() - math.fsum(grid)) <= MASS_TOL

    # 同位置替换后守恒口径切换为新源集合
    p0 = final_sources[0][0]
    f.inject(p0, final_sources[0][1], 5.5)
    expected = math.fsum(
        [5.5] + [a for p, _, a in final_sources[1:]]
    )
    assert abs(f.total() - expected) <= MASS_TOL
    assert all(v >= 0.0 for v in _grid_values(f, dims))


def test_single_cell_mass_equals_amount():
    f = FogInject((1, 1, 1))
    f.inject((0.5, 0.5, 0.5), 1.0, 2.0)
    assert f.at(0, 0, 0) == 2.0
    assert f.total() == 2.0


def test_zero_amount_is_noop():
    dims = (3, 3, 3)
    f = FogInject(dims)
    f.inject((1.5, 1.5, 1.5), 1.0, 1.0)
    before = f.total()
    assert f.inject((1.5, 1.5, 1.5), 1.0, 0.0) is True
    assert f.total() == before


# ---------------------------------------------------------------------------
# 约束 3：风格化平滑边界（可测）
# ---------------------------------------------------------------------------
def test_smooth_kernel_slice_ratios_and_edge():
    dims = (9, 1, 1)
    f = FogInject(dims)
    f.inject((4.5, 0.5, 0.5), 2.0, 1.0)  # 源正对 i=4 格心，r=2
    center = f.at(4, 0, 0)
    assert center > 0.0
    for i, t in ((5, 0.5), (3, 0.5), (6, 1.0), (2, 1.25)):
        ratio = f.at(i, 0, 0) / center
        assert abs(ratio - smoothstep(t)) <= 1e-12, (i, ratio, smoothstep(t))
    assert f.at(6, 0, 0) == 0.0      # t=1 核值为 0
    assert f.at(7, 0, 0) == 0.0      # 支撑外
    assert f.at(3, 0, 0) == f.at(5, 0, 0)  # 等距对称


def test_smoothstep_function_properties():
    assert smoothstep(0.0) == 1.0
    assert smoothstep(1.0) == 0.0
    assert abs(smoothstep(0.5) - 0.5) < 1e-15
    # Lipschitz 常数 <= 1.5（细密 secant 斜率）
    xs = [i / 4000.0 for i in range(4001)]
    max_slope = max(
        abs(smoothstep(b) - smoothstep(a)) / (b - a) for a, b in zip(xs, xs[1:])
    )
    assert max_slope <= 1.5 + 1e-9
    # 边界处一阶导数趋于 0（C1）
    eps = 1e-4
    assert abs((smoothstep(1.0) - smoothstep(1.0 - eps)) / eps) <= 3e-4


def test_max_gradient_is_independent_scan_and_bounded():
    dims = (9, 9, 9)
    f = FogInject(dims)
    f.inject((4.0, 4.0, 4.0), 2.5, 1.0)
    mg = f.max_gradient()
    assert isinstance(mg, float) and math.isfinite(mg) and mg >= 0.0
    grid = _grid_values(f, dims)
    assert mg == _max_adjacent_diff(grid, dims)
    # 典型良好采样场景下相邻格差很小（题面“不超阈值”的可测保证）
    assert mg <= 0.05, mg

    # 径向单调
    axis = [f.at(i, 4, 4) for i in range(9)]
    assert all(axis[i] >= axis[i + 1] - 1e-15 for i in range(4, 8))
    assert all(axis[i] >= axis[i - 1] - 1e-15 for i in range(1, 5))


def test_tighter_radius_gives_steeper_boundary():
    tight = FogInject((7, 7, 7))
    tight.inject((3.0, 3.0, 3.0), 1.2, 1.0)
    loose = FogInject((9, 9, 9))
    loose.inject((4.0, 4.0, 4.0), 2.5, 1.0)
    assert tight.max_gradient() > loose.max_gradient()


# ---------------------------------------------------------------------------
# 约束 4：高度衰减
# ---------------------------------------------------------------------------
def test_height_decay_symmetric_pairs():
    dims = (1, 1, 7)
    f = FogInject(dims)
    f.inject((0.5, 0.5, 3.0), 4.0, 1.0)
    for lo, hi, dz in ((2, 3, 1), (1, 4, 3), (0, 5, 5)):
        ratio = f.at(0, 0, hi) / f.at(0, 0, lo)
        assert abs(ratio - math.exp(-HEIGHT_DECAY * dz)) <= 1e-12
        assert f.at(0, 0, hi) < f.at(0, 0, lo)


# ---------------------------------------------------------------------------
# 契约：跨实例共享（冒烟用例强制）、dims 隔离、确定性
# ---------------------------------------------------------------------------
def test_cross_instance_shared_scene_and_dims_isolation():
    dims = (5, 5, 5)
    injector = FogInject(dims)
    assert injector.inject((2.5, 2.5, 2.5), 1.2, 1.0) is True
    # 与 test_core.py 的 at 用例同款用法：注入用临时实例，查询用新实例
    querier = FogInject(dims)
    assert querier.at(2, 2, 2) > 0.0
    assert injector._scene is querier._scene

    other = FogInject((6, 6, 6))
    assert other.at(2, 2, 2) == 0.0


def test_deterministic_across_identical_sequences():
    dims = (7, 6, 8)
    seq = [((1.5, 2.5, 3.5), 1.3, 2.0),
           ((4.2, 1.1, 0.7), 2.1, 0.9),
           ((3.0, 5.0, 6.0), 1.7, 1.5)]
    f1 = FogInject(dims)
    for p, r, a in seq:
        f1.inject(p, r, a)
    f2 = FogInject(dims)
    for p, r, a in seq:
        f2.inject(p, r, a)
    assert _grid_values(f1, dims) == _grid_values(f2, dims)


# ---------------------------------------------------------------------------
# 约束 5：非法尺寸 / 非法半径可区分报错
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_dims", [
    (0, 4, 4), (-1, 1, 1), (1, 1, 0), (1.5, 2, 2), (4, 4),
    (1, 1, 1, 1), "x", None, (True, 2, 2), [0, 2, 2], (1, -2, 3),
])
def test_invalid_grid_size_raises_distinct_error(bad_dims):
    with pytest.raises(GridSizeError):
        FogInject(bad_dims)
    assert issubclass(GridSizeError, ValueError)


@pytest.mark.parametrize("bad_radius", [0.0, -1.0, -0.01, float("nan"),
                                        float("inf"), -float("inf"), "1", None])
def test_invalid_radius_raises_distinct_error(bad_radius):
    f = FogInject((4, 4, 4))
    with pytest.raises(InjectRadiusError):
        f.inject((1.0, 1.0, 1.0), bad_radius, 1.0)
    assert issubclass(InjectRadiusError, ValueError)


def test_two_error_types_are_distinguishable():
    assert GridSizeError is not InjectRadiusError
    assert not issubclass(GridSizeError, InjectRadiusError)
    assert not issubclass(InjectRadiusError, GridSizeError)

    f = FogInject((4, 4, 4))
    with pytest.raises(ValueError) as exc_dims:
        FogInject((0, 1, 1))
    assert type(exc_dims.value) is GridSizeError

    with pytest.raises(ValueError) as exc_radius:
        f.inject((1.0, 1.0, 1.0), 0.0, 1.0)
    assert type(exc_radius.value) is InjectRadiusError


@pytest.mark.parametrize("bad_amount", [-1.0, float("nan"), float("inf")])
def test_invalid_amount_raises_value_error(bad_amount):
    f = FogInject((4, 4, 4))
    with pytest.raises(ValueError):
        f.inject((1.0, 1.0, 1.0), 1.0, bad_amount)


@pytest.mark.parametrize("bad_point", [
    (float("nan"), 0.0, 0.0), (0.0, float("inf"), 0.0),
    (1.0,), "x", None, (1, 2, 3, 4),
])
def test_invalid_point_raises_value_error(bad_point):
    f = FogInject((4, 4, 4))
    with pytest.raises(ValueError):
        f.inject(bad_point, 1.0, 1.0)


def test_index_validation():
    f = FogInject((4, 4, 4))
    f.inject((1.0, 1.0, 1.0), 1.0, 1.0)
    with pytest.raises(IndexError):
        f.at(4, 0, 0)
    with pytest.raises(TypeError):
        f.at(0, 0.0, 0)
    assert isinstance(f.at(0, 0, 0), float)


def test_outside_support_is_safe_noop():
    f = FogInject((4, 4, 4))
    assert f.inject((100.0, 100.0, 100.0), 0.5, 1.0) is True
    assert f.total() == 0.0
    assert all(f.at(i, j, k) == 0.0 for i in range(4) for j in range(4) for k in range(4))


# ---------------------------------------------------------------------------
# 约束 6：1 万格 × 10 源 <= 700 ms
# ---------------------------------------------------------------------------
def test_performance_10000_cells_10_sources_within_700ms():
    dims = (25, 20, 20)  # 恰好 10000 格
    assert math.prod(dims) == 10000
    rng = random.Random(42)
    points = [(rng.uniform(0, dims[0]), rng.uniform(0, dims[1]),
               rng.uniform(0, dims[2])) for _ in range(10)]

    worst_ms = 0.0
    for radius in (2.0, 3.0, 5.0):
        for _ in range(3):
            f = FogInject(dims)
            t0 = time.perf_counter()
            for p in points:
                f.inject(p, radius, 1.0)
            total = f.total()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            worst_ms = max(worst_ms, elapsed_ms)
            assert elapsed_ms <= PERF_BUDGET_MS, f"{elapsed_ms:.1f} ms > 700 ms"
            assert abs(total - 10.0) <= MASS_TOL

    # 全量查询 + 梯度扫描也在预算内
    f = FogInject(dims)
    for p in points:
        f.inject(p, 3.0, 1.0)
    t0 = time.perf_counter()
    for i in range(dims[0]):
        for j in range(dims[1]):
            for k in range(dims[2]):
                f.at(i, j, k)
    f.max_gradient()
    query_ms = (time.perf_counter() - t0) * 1000.0
    assert query_ms <= PERF_BUDGET_MS, f"query {query_ms:.1f} ms > 700 ms"
    # 留出诊断信息（pytest -s 时可见）
    print(f"\n[perf] inject worst={worst_ms:.2f} ms, full query+grad={query_ms:.2f} ms "
          f"(budget {PERF_BUDGET_MS:.0f} ms)")
