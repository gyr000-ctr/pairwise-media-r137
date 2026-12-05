"""terrainpaint 量化规格测试。

锁定题面全部可测约束：

1. 多层权重图按归一化权重混合，每像素权重和为 1（≤1e-12）；
2. 绘制笔刷后只重采样受影响瓦片（本次计数 < 瓦片总数）；
3. 权重压实后零权重层被剔除、剩余层序不变（返回原始索引序列）；
4. 恒定笔刷不改变全图总权重（≤1e-12）；
5. 1 万像素 workload 不超过 700 ms；
6. 非法层数与非法笔刷半径抛出**不同类型**的 ValueError 子类。

运行：``cd terrainpaint && python -m pytest tests -q``
仅依赖 pytest 与标准库；被测包 ``terrainpaint`` 本身也只用标准库。

``tests/test_core.py`` 是随基线提供的 15 个冒烟用例；本文件是与其
同源、但锁定数值语义的规格测试。
"""

import ast
import math
import pathlib
import time

import pytest

import terrainpaint
from terrainpaint import (
    MAP_SIZE,
    PIXELS,
    SUM_TOL,
    TerrainPaint,
    TerrainPaintError,
    InvalidLayerCountError,
    InvalidLayerError,
    InvalidTileCountError,
    InvalidBrushRadiusError,
    InvalidBrushWeightError,
    InvalidCoordinateError,
)


W = MAP_SIZE  # 100
H = MAP_SIZE  # 100


# ---------------------------------------------------------------------------
# 基础契约（与 test_core.py 的冒烟用例同源，这里锁定具体值）
# ---------------------------------------------------------------------------


def test_shipped_construction_values():
    p = TerrainPaint(3, 4)
    assert p.layers() == 3
    assert p.tiles() == 4
    assert p.width() == 100 and p.height() == 100
    assert p.pixel_count() == PIXELS == 10000
    assert p.tile_grid() == (2, 2)  # 4 个瓦片 -> 2x2 近似正方形网格
    assert p.updated_tiles() == 0
    assert p.updated_tile_ids() == []
    assert p.paint_count() == 0

    result = p.paint(0, 0, 0, 1.0, 1.0)
    assert isinstance(result, int)
    assert result == p.updated_tiles() == 1
    w = p.weights(0, 0)
    assert isinstance(w, list) and len(w) == 3
    assert all(isinstance(v, float) for v in w)
    assert abs(sum(w) - 1.0) <= SUM_TOL


def test_initial_state_is_base_layer_one_hot():
    for layers in (1, 2, 3, 5, 8):
        p = TerrainPaint(layers, 4)
        for x, y in ((0, 0), (50, 50), (99, 99)):
            w = p.weights(x, y)
            assert len(w) == layers
            assert w[0] == 1.0
            assert all(v == 0.0 for v in w[1:])
            assert sum(w) == 1.0


def test_weights_return_independent_fresh_lists():
    p = TerrainPaint(3, 4)
    a = p.weights(0, 0)
    a[0] = 999.0
    b = p.weights(0, 0)
    assert b[0] == 1.0  # 调用方修改返回值不影响内部状态


# ---------------------------------------------------------------------------
# 约束 1：多层权重图按归一化权重混合，每像素权重和 = 1（≤1e-12）
# ---------------------------------------------------------------------------


def _global_total(p):
    return sum(sum(p.weights(x, y)) for x in range(W) for y in range(H))


@pytest.mark.parametrize("seed,layers,tiles,paints", [
    (1, 3, 4, 60),
    (2, 4, 16, 120),
    (3, 6, 36, 200),
    (4, 2, 100, 300),
])
def test_weight_sum_normalized_after_random_paints(seed, layers, tiles, paints):
    import random
    rnd = random.Random(seed)
    p = TerrainPaint(layers, tiles)
    for _ in range(paints):
        p.paint(
            rnd.randrange(W), rnd.randrange(H),
            rnd.randrange(layers),
            rnd.random(),
            rnd.uniform(0.5, 12.0),
        )
    worst = 0.0
    for x in range(W):
        for y in range(H):
            w = p.weights(x, y)
            assert len(w) == layers
            assert all(math.isfinite(v) and v >= -1e-12 for v in w), w
            worst = max(worst, abs(sum(w) - 1.0))
    assert worst <= SUM_TOL, worst
    # 全图总质量同样保持在像素数附近
    assert abs(_global_total(p) - PIXELS) <= 1e-6


@pytest.mark.parametrize("strength", [0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
def test_full_map_brush_keeps_every_row_normalized(strength):
    p = TerrainPaint(4, 100)
    p.paint(50, 50, 2, strength, 200.0)  # 半径覆盖全图
    for x in range(W):
        for y in range(H):
            w = p.weights(x, y)
            assert abs(sum(w) - 1.0) <= SUM_TOL
            assert all(0.0 - 1e-12 <= v <= 1.0 + 1e-12 for v in w)


def test_full_strength_brush_sets_exact_one_hot():
    p = TerrainPaint(3, 4)
    p.paint(0, 0, 1, 1.0, 1.0)  # 角落 r=1 覆盖 3 个像素
    for x, y in ((0, 0), (1, 0), (0, 1)):
        assert p.weights(x, y) == [0.0, 1.0, 0.0]
    assert p.weights(2, 2) == [1.0, 0.0, 0.0]


def test_mix_uses_normalized_weights():
    p = TerrainPaint(3, 4)
    colors = [(255.0, 0.0, 0.0), (0.0, 255.0, 0.0), (0.0, 0.0, 255.0)]
    assert p.mix(0, 0, colors) == [255.0, 0.0, 0.0]
    p.paint(0, 0, 1, 1.0, 1.0)
    mixed = p.mix(0, 0, colors)
    assert mixed[0] == pytest.approx(0.0, abs=1e-12)
    assert mixed[1] == pytest.approx(255.0, abs=1e-12)
    assert mixed[2] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 约束 2：绘制后只重采样受影响瓦片（计数 < 总数，可测）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layers,tiles", [(3, 4), (3, 16), (4, 100), (2, 9)])
def test_corner_brush_updates_fewer_tiles_than_total(layers, tiles):
    p = TerrainPaint(layers, tiles)
    n = p.paint(0, 0, 0, 1.0, 1.0)
    assert isinstance(n, int)
    assert p.updated_tiles() == n
    assert 0 < p.updated_tiles() < p.tiles()


def test_corner_radius_one_touches_exactly_one_tile_for_100_tiles():
    p = TerrainPaint(4, 100)  # 10x10 瓦片网格，每瓦片 10x10 像素
    n = p.paint(0, 0, 1, 1.0, 1.0)
    assert n == 1
    assert p.updated_tile_ids() == [0]
    assert p.updated_pixels() == 3  # 圆形 r=1：(0,0),(1,0),(0,1)


@pytest.mark.parametrize("radius,min_tiles", [(0.5, 1), (1.0, 1), (5.0, 1), (10.0, 3), (20.0, 6)])
def test_larger_radius_touches_at_least_as_many_tiles(radius, min_tiles):
    p = TerrainPaint(4, 100)
    p.paint(0, 0, 0, 1.0, radius)
    assert p.updated_tiles() >= min_tiles
    ids = p.updated_tile_ids()
    assert len(ids) == p.updated_tiles()
    assert ids == sorted(set(ids))
    assert all(0 <= t < 100 for t in ids)


def test_tile_count_monotonic_in_radius():
    counts = []
    for radius in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0):
        p = TerrainPaint(4, 100)
        p.paint(0, 0, 0, 1.0, radius)
        counts.append(p.updated_tiles())
    assert counts == sorted(counts)
    assert counts[0] == 1
    assert counts[-1] > counts[2]


def test_huge_brush_resamples_all_tiles():
    p = TerrainPaint(4, 100)
    n = p.paint(50, 50, 0, 1.0, 200.0)
    assert n == p.tiles() == 100
    assert p.updated_tile_ids() == list(range(100))
    assert p.updated_pixels() == PIXELS


def test_tile_bookkeeping_across_paints():
    p = TerrainPaint(4, 100)
    assert p.updated_tiles() == 0
    p.paint(0, 0, 0, 1.0, 1.0)
    assert p.updated_tiles() == 1
    assert p.total_tile_updates() == 1
    assert p.ever_updated_tiles() == [0]

    p.paint(99, 99, 1, 1.0, 1.0)
    assert p.updated_tiles() == 1
    assert p.updated_tile_ids() == [99]
    assert p.total_tile_updates() == 2
    assert p.ever_updated_tiles() == [0, 99]
    assert p.paint_count() == 2


def test_tile_at_and_rect_are_consistent():
    p = TerrainPaint(3, 4)  # 2x2，每瓦片 50x50
    assert p.tile_at(0, 0) == 0
    assert p.tile_at(49, 49) == 0
    assert p.tile_at(50, 0) == 1
    assert p.tile_at(0, 50) == 2
    assert p.tile_at(99, 99) == 3
    assert p.tile_rect(0) == (0, 0, 50, 50)
    assert p.tile_rect(3) == (50, 50, 100, 100)


# ---------------------------------------------------------------------------
# 约束 3：压实剔除零权重层且剩余层序不变（可测）
# ---------------------------------------------------------------------------


def test_compact_fresh_removes_zero_layers_keeps_base():
    p = TerrainPaint(3, 4)
    kept = p.compact()
    assert isinstance(kept, list)
    assert kept == [0]
    assert p.layers() == 1
    assert p.layer_ids() == [0]
    w = p.weights(0, 0)
    assert len(w) == 1 and w[0] == 1.0


def test_compact_after_painting_layer_one_keeps_order():
    p = TerrainPaint(4, 8)
    p.paint(0, 0, 1, 1.0, 1.0)  # 只有 0（基础）与 1 非零
    kept = p.compact()
    assert kept == [0, 1]
    assert p.layers() == 2
    assert p.layer_ids() == [0, 1]

    w = p.weights(0, 0)
    assert len(w) == 2
    assert w[0] == pytest.approx(0.0, abs=1e-12)
    assert w[1] == pytest.approx(1.0, abs=1e-12)
    # 未绘制像素仍属基础层
    assert p.weights(50, 50) == [1.0, 0.0]


def test_compact_middle_zero_layer_preserves_original_order():
    p = TerrainPaint(4, 8)
    p.paint(0, 0, 2, 1.0, 1.0)  # 层 1、3 全局为零；幸存原始顺序 [0, 2]
    kept = p.compact()
    assert kept == [0, 2]
    assert p.layers() == 2
    assert p.layer_ids() == [0, 2]

    w = p.weights(0, 0)
    assert len(w) == 2
    assert w[0] == pytest.approx(0.0, abs=1e-12)
    assert w[1] == pytest.approx(1.0, abs=1e-12)  # 压实后位置 1 = 原始层 2
    assert abs(sum(w) - 1.0) <= SUM_TOL


def test_compact_keeps_all_layers_when_all_used_in_distinct_regions():
    p = TerrainPaint(3, 4)
    p.paint(0, 0, 1, 1.0, 1.0)     # 层 1 在左上角非零
    p.paint(99, 0, 2, 1.0, 1.0)    # 层 2 在右上角非零
    kept = p.compact()
    assert kept == [0, 1, 2]
    assert p.layers() == 3


def test_compact_is_idempotent_and_returns_ints():
    p = TerrainPaint(4, 8)
    p.paint(0, 0, 2, 1.0, 1.0)
    first = p.compact()
    assert all(isinstance(k, int) for k in first)
    assert p.compact() == first == [0, 2]
    assert p.layers() == 2


# ---------------------------------------------------------------------------
# 约束 4：恒定笔刷不改变总权重（≤1e-12）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layers,tiles,cx,cy,layer,strength,radius", [
    (3, 4, 0, 0, 0, 1.0, 1.0),
    (3, 4, 50, 50, 1, 0.5, 10.0),
    (4, 100, 50, 50, 2, 0.3, 200.0),   # 全图恒定笔刷 + 非整强度
    (3, 16, 0, 0, 1, 0.3, 100.0),
    (5, 25, 30, 40, 3, 0.7, 15.0),
    (6, 36, 99, 99, 5, 1.0, 3.0),
    (2, 9, 10, 10, 1, 0.123456789, 7.5),
])
def test_constant_brush_does_not_change_total_weight(
        layers, tiles, cx, cy, layer, strength, radius):
    p = TerrainPaint(layers, tiles)
    before = _global_total(p)
    p.paint(cx, cy, layer, strength, radius)  # 恒定（硬边均匀）笔刷
    after = _global_total(p)
    assert abs(after - before) <= 1e-12, (before, after, abs(after - before))
    assert abs(after - PIXELS) <= 1e-9


def test_repeated_constant_brush_full_strength_is_stable():
    p = TerrainPaint(3, 4)
    for _ in range(5):
        p.paint(0, 0, 1, 1.0, 1.0)
    assert p.weights(0, 0) == [0.0, 1.0, 0.0]
    assert abs(_global_total(p) - PIXELS) <= 1e-9


# ---------------------------------------------------------------------------
# 确定性
# ---------------------------------------------------------------------------


def test_same_paint_sequence_is_deterministic():
    import random

    def build(seed):
        rnd = random.Random(seed)
        p = TerrainPaint(5, 25)
        for _ in range(80):
            p.paint(rnd.randrange(W), rnd.randrange(H), rnd.randrange(5),
                    rnd.random(), rnd.uniform(0.5, 10))
        return p

    a, b = build(42), build(42)
    for x in range(0, W, 7):
        for y in range(0, H, 7):
            assert a.weights(x, y) == b.weights(x, y)
    assert a.updated_tile_ids() == b.updated_tile_ids()


# ---------------------------------------------------------------------------
# 约束 6：非法层数与非法笔刷半径可区分报错（且兼容 ValueError）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -1, -100])
def test_invalid_layer_count_non_positive(bad):
    with pytest.raises(InvalidLayerCountError):
        TerrainPaint(bad, 4)
    with pytest.raises(ValueError):
        TerrainPaint(bad, 4)


@pytest.mark.parametrize("bad", [1.5, 0.5, "3", None, (3,), [3]])
def test_invalid_layer_count_bad_type(bad):
    with pytest.raises(InvalidLayerCountError):
        TerrainPaint(bad, 4)
    with pytest.raises(ValueError):
        TerrainPaint(bad, 4)


@pytest.mark.parametrize("integral_float", [2.0, 3.0, 8.0])
def test_integral_float_layer_count_accepted(integral_float):
    assert TerrainPaint(integral_float, 4).layers() == int(integral_float)


@pytest.mark.parametrize("bad_tiles", [0, -8, 0.5, "8", None])
def test_invalid_tile_count(bad_tiles):
    with pytest.raises(InvalidTileCountError):
        TerrainPaint(3, bad_tiles)
    with pytest.raises(ValueError):
        TerrainPaint(3, bad_tiles)


@pytest.mark.parametrize("bad_radius", [0.0, -1.0, -0.5])
def test_invalid_radius_non_positive(bad_radius):
    p = TerrainPaint(3, 4)
    with pytest.raises(InvalidBrushRadiusError):
        p.paint(0, 0, 0, 1.0, bad_radius)
    with pytest.raises(ValueError):
        p.paint(0, 0, 0, 1.0, bad_radius)


@pytest.mark.parametrize("bad_radius", [float("nan"), float("inf"), float("-inf"), "1", None])
def test_invalid_radius_non_finite_or_type(bad_radius):
    p = TerrainPaint(3, 4)
    with pytest.raises(InvalidBrushRadiusError):
        p.paint(0, 0, 0, 1.0, bad_radius)


@pytest.mark.parametrize("bad_layer", [9, -1, 3, 100])
def test_invalid_layer_index(bad_layer):
    p = TerrainPaint(3, 4)
    with pytest.raises(InvalidLayerError):
        p.paint(0, 0, bad_layer, 1.0, 1.0)
    with pytest.raises(ValueError):
        p.paint(0, 0, bad_layer, 1.0, 1.0)


@pytest.mark.parametrize("x,y", [
    (float("nan"), 0),
    (0, float("nan")),
    (float("inf"), 0),
    (0, float("-inf")),
    (100, 0),
    (0, 100),
    (-1, 0),
    (0, -1),
    ("a", 0),
    (None, 0),
])
def test_invalid_coordinate(x, y):
    p = TerrainPaint(3, 4)
    with pytest.raises(InvalidCoordinateError):
        p.paint(x, y, 0, 1.0, 1.0)
    with pytest.raises(ValueError):
        p.weights(x, y)


def test_non_finite_weight_rejected():
    p = TerrainPaint(3, 4)
    with pytest.raises(InvalidBrushWeightError):
        p.paint(0, 0, 0, float("nan"), 1.0)
    with pytest.raises(ValueError):
        p.paint(0, 0, 0, float("inf"), 1.0)


def test_layer_count_and_radius_errors_are_distinct_types():
    with pytest.raises(InvalidLayerCountError) as exc_layer:
        TerrainPaint(0, 4)
    p = TerrainPaint(3, 4)
    with pytest.raises(InvalidBrushRadiusError) as exc_radius:
        p.paint(0, 0, 0, 1.0, 0.0)

    assert type(exc_layer.value) is not type(exc_radius.value)
    assert not issubclass(InvalidLayerCountError, InvalidBrushRadiusError)
    assert not issubclass(InvalidBrushRadiusError, InvalidLayerCountError)
    assert issubclass(TerrainPaintError, ValueError)
    assert issubclass(InvalidLayerCountError, TerrainPaintError)
    assert issubclass(InvalidBrushRadiusError, TerrainPaintError)
    # 错误消息带类别关键词，日志/上层可直接区分
    assert "层数" in str(exc_layer.value)
    assert "半径" in str(exc_radius.value)


def test_failed_paint_does_not_mutate_state():
    p = TerrainPaint(3, 4)
    before = p.weights(0, 0)
    with pytest.raises(InvalidBrushRadiusError):
        p.paint(0, 0, 1, 1.0, 0.0)
    assert p.weights(0, 0) == before
    assert p.paint_count() == 0
    assert p.updated_tiles() == 0


# ---------------------------------------------------------------------------
# 约束 5：1 万像素不超过 700 ms（best-of-3，留足机器负载余量）
# ---------------------------------------------------------------------------


def test_10000_pixels_workload_within_700ms():
    best = float("inf")
    for _ in range(3):
        p = TerrainPaint(4, 100)
        start = time.perf_counter()
        # 一次覆盖全图的恒定笔刷：10000 像素 x 4 层混合
        p.paint(50, 50, 1, 0.5, 200.0)
        # 再对全部 10000 像素做归一化权重查询
        total = 0.0
        for x in range(W):
            for y in range(H):
                total += sum(p.weights(x, y))
        elapsed = time.perf_counter() - start
        best = min(best, elapsed)
        assert abs(total - PIXELS) < 1e-6
    assert best < 0.7, f"10000-pixel workload took {best * 1000:.1f} ms"


def test_10000_mixed_paints_within_700ms():
    import random
    rnd = random.Random(20261205)
    p = TerrainPaint(4, 100)
    jobs = [
        (rnd.randrange(W), rnd.randrange(H), rnd.randrange(4),
         rnd.random(), rnd.uniform(0.5, 3.0))
        for _ in range(10000)
    ]
    start = time.perf_counter()
    for x, y, layer, w, r in jobs:
        p.paint(x, y, layer, w, r)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.7, f"10000 paints took {elapsed * 1000:.1f} ms"


# ---------------------------------------------------------------------------
# 标准库约束：实现包不得导入第三方库
# ---------------------------------------------------------------------------


def test_package_stdlib_only():
    pkg_dir = pathlib.Path(terrainpaint.__file__).parent
    imported = set()
    for source_file in pkg_dir.glob("*.py"):
        tree = ast.parse(source_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.split(".")[0])
    assert imported <= {"math", "__future__"}, imported
