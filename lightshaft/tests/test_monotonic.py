"""题面约束的完整验收测试（在 15 个基础用例之外补充可测约束）。

覆盖：权重和严格为 1、遮挡剔除计数/比例可测且自洽、全遮挡/全通透场景、
遮挡越强强度越低、噪声随采样数严格单调下降且确定性、屏外光源强度为 0
且零采样、1 万次查询性能预算、非法采样数/光轴/深度三类可区分异常、
确定性、取值范围与输入不被修改。
"""

import time

import pytest

import lightshaft
from lightshaft import (InvalidSamplesError, InvalidAxisError,
                        InvalidDepthError)


def _scene(seed=0, size=32, blocks=40):
    """确定性构造带遮挡块的深度缓冲：遮挡块深度 0.2，其余为远平面 1.0。"""
    state = (seed * 2654435761 + 12345) & 0xFFFFFFFF
    depth = [[1.0] * size for _ in range(size)]

    def rnd():
        nonlocal state
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        return state

    for _ in range(blocks):
        ox, oy = rnd() % size, rnd() % size
        s = 1 + rnd() % 3
        for dy in range(s):
            for dx in range(s):
                depth[(oy + dy) % size][(ox + dx) % size] = 0.2
    return depth


DEPTH = _scene()


# ---------------------------------------------------------------- 权重归一
def test_weights_sum_to_one_exactly():
    for n in (1, 2, 3, 7, 16, 31, 64, 127, 1000):
        w = lightshaft.LightShaft(n).weights()
        assert sum(w) == 1.0  # 精确成立，误差为 0（要求 <= 1e-12）
        assert all(isinstance(x, float) for x in w)


def test_weights_are_independent_copy():
    shaft = lightshaft.LightShaft(8)
    w = shaft.weights()
    w[0] = -999.0
    assert sum(shaft.weights()) == 1.0


# ---------------------------------------------------------------- 遮挡剔除
def test_culled_ratio_measurable_and_consistent():
    shaft = lightshaft.LightShaft(64)
    shaft.intensity((0.2, 0.15), DEPTH)
    ratio = shaft.culled_ratio()
    assert isinstance(ratio, float)
    assert 0.0 < ratio < 1.0  # 该场景光轴上既有遮挡也有空隙
    n = shaft.samples()
    assert shaft.culled_count() + shaft.visible_count() == n
    assert abs(ratio - shaft.culled_count() / n) < 1e-15


def test_fully_occluded_scene_gives_zero_intensity():
    near = [[0.1] * 8 for _ in range(8)]
    shaft = lightshaft.LightShaft(32)
    assert shaft.intensity((0.3, 0.3), near) == 0.0
    assert shaft.culled_ratio() == 1.0
    assert shaft.culled_count() == 32


def test_clear_scene_keeps_every_sample():
    far = [[1.0] * 8 for _ in range(8)]
    shaft = lightshaft.LightShaft(32)
    assert shaft.intensity((0.3, 0.3), far) == 1.0
    assert shaft.culled_ratio() == 0.0
    assert shaft.visible_count() == 32


def test_culled_samples_reduce_intensity():
    # 遮挡越强（近景块越多），强度越低。
    sparse = _scene(seed=1, blocks=10)
    dense = _scene(seed=1, blocks=160)
    s1 = lightshaft.LightShaft(64).intensity((0.5, 0.2), sparse)
    s2 = lightshaft.LightShaft(64).intensity((0.5, 0.2), dense)
    assert s2 < s1


# -------------------------------------------------------- 噪声随采样数下降
def test_noise_monotonically_decreases():
    shaft = lightshaft.LightShaft(16)
    counts = [8, 32, 128, 512]
    curve = shaft.noise_curve(DEPTH, counts)
    assert [n for n, _ in curve] == counts
    rmses = [rmse for _, rmse in curve]
    # 分层估计聚合 RMSE 随 N 增大严格下降。
    assert all(rmses[i + 1] < rmses[i] for i in range(len(rmses) - 1))
    # 高采样数时噪声应已很小。
    assert rmses[-1] < 0.05


def test_noise_curve_deterministic():
    a = lightshaft.LightShaft(16).noise_curve(DEPTH, [16, 64, 256])
    b = lightshaft.LightShaft(16).noise_curve(DEPTH, [16, 64, 256])
    assert a == b


# ---------------------------------------------------------------- 屏外光源
@pytest.mark.parametrize("p", [(-0.1, 0.5), (1.1, 0.5), (0.5, -0.2),
                               (9.0, 9.0), (0.5, 2.0)])
def test_offscreen_light_has_zero_intensity(p):
    shaft = lightshaft.LightShaft(16)
    assert shaft.intensity(p, DEPTH) == 0.0
    assert shaft.culled_count() == 0


# ---------------------------------------------------------------- 性能预算
def test_10k_queries_under_500ms():
    shaft = lightshaft.LightShaft(16)
    t0 = time.perf_counter()
    for k in range(10000):
        shaft.intensity((0.1 + 0.8 * (k % 7) / 7.0,
                         0.1 + 0.8 * (k % 5) / 5.0), DEPTH, seed=k)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 500.0, elapsed_ms


# ------------------------------------------------------- 非法输入可区分报错
def test_invalid_samples_vs_invalid_axis_are_distinct():
    with pytest.raises(InvalidSamplesError):
        lightshaft.LightShaft(0)
    with pytest.raises(InvalidSamplesError):
        lightshaft.LightShaft(-3)
    with pytest.raises(InvalidSamplesError):
        lightshaft.LightShaft(1.5)
    shaft = lightshaft.LightShaft(8)
    with pytest.raises(InvalidAxisError):
        shaft.intensity((0.5,), DEPTH)
    with pytest.raises(InvalidAxisError):
        shaft.intensity((0.5, 0.5, 0.5), DEPTH)
    with pytest.raises(InvalidAxisError):
        shaft.intensity((float("nan"), 0.5), DEPTH)
    with pytest.raises(InvalidAxisError):
        shaft.intensity(("x", 0.5), DEPTH)
    # 两类异常彼此不能互相捕获，且都是 ValueError 子类。
    assert issubclass(InvalidSamplesError, ValueError)
    assert issubclass(InvalidAxisError, ValueError)
    assert InvalidSamplesError is not InvalidAxisError


def test_invalid_depth_is_separate_error():
    shaft = lightshaft.LightShaft(8)
    with pytest.raises(InvalidDepthError):
        shaft.intensity((0.5, 0.5), [])
    with pytest.raises(InvalidDepthError):
        shaft.intensity((0.5, 0.5), [[1.0, 1.0], [1.0]])  # 非矩形
    with pytest.raises(InvalidDepthError):
        shaft.intensity((0.5, 0.5), [[1.0, float("nan")]])
    assert issubclass(InvalidDepthError, ValueError)
    assert InvalidDepthError is not InvalidSamplesError
    assert InvalidDepthError is not InvalidAxisError


# ---------------------------------------------------------------- 确定性等
def test_deterministic_queries():
    a = lightshaft.LightShaft(16).intensity((0.35, 0.25), DEPTH, seed=7)
    b = lightshaft.LightShaft(16).intensity((0.35, 0.25), DEPTH, seed=7)
    assert a == b
    c = lightshaft.LightShaft(16).intensity((0.35, 0.25), DEPTH, seed=8)
    assert isinstance(c, float)


def test_intensity_range_and_type():
    shaft = lightshaft.LightShaft(24)
    for p in [(0.0, 0.0), (1.0, 1.0), (0.5, 0.5), (0.23, 0.77)]:
        v = shaft.intensity(p, DEPTH)
        assert isinstance(v, float)
        assert 0.0 <= v <= 1.0


def test_does_not_mutate_inputs():
    depth = [row[:] for row in DEPTH]
    p = [0.4, 0.4]
    lightshaft.LightShaft(16).intensity(p, depth)
    assert depth == DEPTH
    assert p == [0.4, 0.4]
