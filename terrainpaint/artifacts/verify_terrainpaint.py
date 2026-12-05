#!/usr/bin/env python3
"""terrainpaint 独立约束验收脚本（仅使用 Python 标准库）。

运行方式（在 terrainpaint/ 目录下）::

    python artifacts/verify_terrainpaint.py

也可以从任意目录运行：脚本会自行把包目录加入 ``sys.path``。
退出码 0 表示全部约束通过，非 0 表示存在失败项。

本脚本不依赖 pytest：它用一个朴素参考模型（逐像素权重行 + 圆形恒定
笔刷 + 平衡瓦片网格）与被测实现做差分核对，并逐项打印
``[PASS]`` / ``[FAIL]``。
"""

from __future__ import annotations

import ast
import math
import os
import random
import sys
import time

# 平台可能在最小 locale / PYTHONIOENCODING 下非交互运行；本脚本输出含
# 中文，统一把标准输出/错误切到 UTF-8 并替换不可编码字符，避免打印阶段崩溃。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(HERE)
sys.path.insert(0, PROJECT_DIR)

import terrainpaint  # noqa: E402
from terrainpaint import (  # noqa: E402
    MAP_SIZE,
    PIXELS,
    TerrainPaint,
    TerrainPaintError,
    InvalidLayerCountError,
    InvalidBrushRadiusError,
    InvalidLayerError,
    InvalidCoordinateError,
)

W = H = MAP_SIZE
TOL = 1e-12

_failures: list[str] = []
_checks = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global _checks
    _checks += 1
    tag = "PASS" if condition else "FAIL"
    line = f"[{tag}] {name}"
    if detail:
        line += f"  -- {detail}"
    print(line, flush=True)
    if not condition:
        _failures.append(name)


def approx(a, b, tol=TOL):
    return abs(a - b) <= tol


# ---------------------------------------------------------------------------
# 朴素参考模型：与实现同语义，但用最直接的嵌套列表写法独立实现一遍
# ---------------------------------------------------------------------------


def balanced_bands(length, groups):
    base, rem = divmod(length, groups)
    bands, start = [], 0
    for i in range(groups):
        size = base + (1 if i < rem else 0)
        bands.append((start, start + size))
        start += size
    return bands


class RefTerrain:
    """逐像素保存归一化权重行的参考实现。"""

    def __init__(self, layers, tiles):
        self.L = layers
        self.T = tiles
        # rows[y][x] = [w0, ..., w_{L-1}]，初始基础层 one-hot
        self.rows = [[[0.0] * layers for _ in range(W)] for _ in range(H)]
        for y in range(H):
            for x in range(W):
                self.rows[y][x][0] = 1.0
        cols = math.isqrt(tiles)
        if cols * cols < tiles:
            cols += 1
        self.cols = cols
        self.rows_n = (tiles + cols - 1) // cols
        self.xb = balanced_bands(W, cols)
        self.yb = balanced_bands(H, self.rows_n)

    def tile_of(self, x, y):
        c = next(i for i, (a, b) in enumerate(self.xb) if a <= x < b)
        r = next(i for i, (a, b) in enumerate(self.yb) if a <= y < b)
        tid = r * self.cols + c
        return min(tid, self.T - 1)

    def paint(self, cx, cy, layer, w, r):
        alpha = min(1.0, max(0.0, float(w)))
        keep = 1.0 - alpha
        affected = set()
        x0 = max(0, int(math.floor(cx - r)))
        x1 = min(W - 1, int(math.ceil(cx + r)))
        y0 = max(0, int(math.floor(cy - r)))
        y1 = min(H - 1, int(math.ceil(cy + r)))
        r2 = r * r
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if (x - cx) ** 2 + (y - cy) ** 2 > r2:
                    continue
                row = self.rows[y][x]
                for k in range(self.L):
                    row[k] *= keep
                row[layer] += alpha
                affected.add(self.tile_of(x, y))
        return len(affected)

    def weights(self, x, y):
        return list(self.rows[y][x])


def main() -> int:
    print("=" * 78)
    print("terrainpaint 约束验收：归一化权重 / 瓦片局部重采样 / 压实保序 /")
    print("                  恒定笔刷守恒 / 性能 700ms / 报错可区分（仅标准库）")
    print("=" * 78)

    # ---- 0. 包与基础构造 -------------------------------------------------
    check("package exposes TerrainPaint", hasattr(terrainpaint, "TerrainPaint"))
    p = TerrainPaint(3, 4)
    check("constructor layers()==3 / tiles()==4",
          p.layers() == 3 and p.tiles() == 4,
          f"layers={p.layers()} tiles={p.tiles()}")
    check("map is 100x100 = 10000 pixels",
          p.width() == W and p.height() == H and p.pixel_count() == PIXELS == 10000)
    check("fresh updated_tiles()==0 and paint returns int",
          p.updated_tiles() == 0 and isinstance(p.paint(0, 0, 0, 1.0, 1.0), int))

    # ---- 1. 初始归一化 + 约束 1（权重和 = 1） ----------------------------
    w00 = TerrainPaint(3, 4).weights(0, 0)
    check("initial weights are base one-hot [1,0,0]",
          w00 == [1.0, 0.0, 0.0] and abs(sum(w00) - 1.0) <= TOL,
          f"w(0,0)={w00} sum={sum(w00)!r}")

    # ---- 2. 差分核对：随机绘制序列 vs 朴素参考模型 -----------------------
    rnd = random.Random(20261205)
    L, T = 5, 25
    impl = TerrainPaint(L, T)
    ref = RefTerrain(L, T)
    seq = []
    for _ in range(120):
        op = (rnd.randrange(W), rnd.randrange(H), rnd.randrange(L),
              rnd.random(), rnd.uniform(0.5, 14.0))
        seq.append(op)
        n_impl = impl.paint(*op)
        n_ref = ref.paint(*op)
        check(f"paint return matches reference tile count (op {len(seq)})",
              n_impl == n_ref, f"impl={n_impl} ref={n_ref}") if len(seq) <= 5 else None
    max_err = 0.0
    max_sum_err = 0.0
    for y in range(H):
        for x in range(W):
            wi = impl.weights(x, y)
            wr = ref.weights(x, y)
            max_err = max(max_err, max(abs(a - b) for a, b in zip(wi, wr)))
            max_sum_err = max(max_sum_err, abs(sum(wi) - 1.0))
            if not all(math.isfinite(v) and -1e-12 <= v <= 1.0 + 1e-12 for v in wi):
                check("all weights finite and in [0,1]", False, f"at ({x},{y}): {wi}")
                break
    check("random sequence weights match naive reference (<=1e-12)",
          max_err <= 1e-12, f"max abs diff={max_err:.3e}")
    check("every pixel weight sum == 1 (<=1e-12) after random paints",
          max_sum_err <= TOL, f"max |sum-1|={max_sum_err:.3e}")

    # ---- 3. 约束 2：只重采样受影响瓦片，计数 < 总数 ---------------------
    for layers, tiles in ((3, 4), (3, 16), (4, 100), (2, 9)):
        q = TerrainPaint(layers, tiles)
        n = q.paint(0, 0, 0, 1.0, 1.0)
        check(f"corner r=1 updates fewer tiles than total (L={layers},T={tiles})",
              0 < q.updated_tiles() < q.tiles() and n == q.updated_tiles(),
              f"updated={q.updated_tiles()} total={q.tiles()}")

    q = TerrainPaint(4, 100)
    n1 = q.paint(0, 0, 1, 1.0, 1.0)
    check("T=100 corner r=1 -> exactly tile 0 / 3 pixels",
          n1 == 1 and q.updated_tile_ids() == [0] and q.updated_pixels() == 3,
          f"n={n1} ids={q.updated_tile_ids()} px={q.updated_pixels()}")

    q = TerrainPaint(4, 100)
    nfull = q.paint(50, 50, 0, 1.0, 200.0)
    check("full-cover brush resamples every tile",
          nfull == 100 == q.tiles() and q.updated_tile_ids() == list(range(100))
          and q.updated_pixels() == PIXELS,
          f"n={nfull} pixels={q.updated_pixels()}")

    counts = []
    for radius in (0.5, 1.0, 5.0, 10.0, 20.0, 40.0, 80.0, 200.0):
        q = TerrainPaint(4, 100)
        q.paint(0, 0, 0, 1.0, radius)
        counts.append(q.updated_tiles())
    check("affected tile count is non-decreasing with radius",
          counts == sorted(counts) and counts[0] == 1 and counts[-1] == 100,
          f"counts={counts}")

    # 与独立瓦片模型逐次核对最近一次足迹集合
    q = TerrainPaint(4, 100)
    ref_tiles = RefTerrain(4, 100)
    for op in ((0, 0, 0, 1.0, 3.0), (99, 99, 1, 1.0, 2.0), (30, 40, 2, 0.8, 12.0)):
        q.paint(*op)
        ref_tiles.paint(*op)
        # 用参考模型重放同一画笔收集瓦片集合（RefTerrain.paint 已返回计数，
        # 这里通过其 tile_of 重新枚举足迹）
        cx, cy, _, _, r = op
        expect = set()
        for y in range(max(0, int(math.floor(cy - r))), min(H - 1, int(math.ceil(cy + r))) + 1):
            for x in range(max(0, int(math.floor(cx - r))), min(W - 1, int(math.ceil(cx + r))) + 1):
                if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                    expect.add(ref_tiles.tile_of(x, y))
        check("updated_tile_ids match independent tile geometry",
              q.updated_tile_ids() == sorted(expect),
              f"impl={q.updated_tile_ids()} ref={sorted(expect)}")

    # ---- 4. 约束 3：压实剔除零层且顺序不变 -----------------------------
    c = TerrainPaint(3, 4)
    kept = c.compact()
    check("fresh compact drops zero layers -> [0], layers()==1",
          kept == [0] and c.layers() == 1 and c.weights(0, 0) == [1.0],
          f"kept={kept}")

    c = TerrainPaint(4, 8)
    c.paint(0, 0, 1, 1.0, 1.0)
    kept = c.compact()
    check("compact after painting layer 1 -> [0,1], order kept",
          kept == [0, 1] and c.layers() == 2 and c.layer_ids() == [0, 1],
          f"kept={kept}")
    check("compacted weights correspond to original layers 0/1",
          approx(c.weights(0, 0)[0], 0.0) and approx(c.weights(0, 0)[1], 1.0)
          and c.weights(50, 50) == [1.0, 0.0],
          f"w(0,0)={c.weights(0,0)}")

    c = TerrainPaint(4, 8)
    c.paint(0, 0, 2, 1.0, 1.0)
    kept = c.compact()
    w00 = c.weights(0, 0)
    check("compact with middle zero layer -> [0,2] and new position 1 = original 2",
          kept == [0, 2] and c.layers() == 2 and c.layer_ids() == [0, 2]
          and approx(w00[0], 0.0) and approx(w00[1], 1.0)
          and abs(sum(w00) - 1.0) <= TOL,
          f"kept={kept} w(0,0)={w00}")
    check("compact is idempotent (stable original ids)",
          c.compact() == [0, 2] and c.layers() == 2)

    c = TerrainPaint(3, 4)
    c.paint(0, 0, 1, 1.0, 1.0)
    c.paint(99, 0, 2, 1.0, 1.0)
    check("compact keeps all layers when each is nonzero",
          c.compact() == [0, 1, 2] and c.layers() == 3)

    # ---- 5. 约束 4：恒定笔刷不改变总权重 -------------------------------
    def global_total(p):
        return sum(sum(p.weights(x, y)) for x in range(W) for y in range(H))

    cases = [
        (3, 4, 0, 0, 0, 1.0, 1.0),
        (3, 4, 50, 50, 1, 0.5, 10.0),
        (4, 100, 50, 50, 2, 0.3, 200.0),
        (3, 16, 0, 0, 1, 0.3, 100.0),
        (5, 25, 30, 40, 3, 0.7, 15.0),
        (2, 9, 10, 10, 1, 0.123456789, 7.5),
    ]
    worst_delta = 0.0
    for Lc, Tc, cx, cy, layer, w, r in cases:
        p = TerrainPaint(Lc, Tc)
        before = global_total(p)
        p.paint(cx, cy, layer, w, r)  # 恒定（硬边均匀）笔刷
        after = global_total(p)
        delta = abs(after - before)
        worst_delta = max(worst_delta, delta)
        check(f"constant brush total invariant L={Lc} w={w} r={r}",
              delta <= 1e-12 and approx(after, PIXELS, tol=1e-9),
              f"delta={delta:.3e} after={after:.6f}")
    check("worst total-weight delta across cases <= 1e-12",
          worst_delta <= 1e-12, f"worst={worst_delta:.3e}")

    # ---- 6. 约束 6：非法层数 / 非法半径可区分报错 -----------------------
    def expect_value_error(fn, label, exc_type=None):
        try:
            fn()
        except ValueError as exc:
            ok = True
            if exc_type is not None:
                ok = isinstance(exc, exc_type)
            print(f"[INFO] {label} -> {type(exc).__name__}: {str(exc)[:70]}", flush=True)
            check(label, ok, f"raised {type(exc).__name__}")
            return exc
        check(label, False, "no exception raised")
        return None

    e_layer = expect_value_error(lambda: TerrainPaint(0, 4),
                                 "invalid layer count 0 raises ValueError",
                                 InvalidLayerCountError)
    expect_value_error(lambda: TerrainPaint(-3, 4),
                       "invalid layer count -3 raises InvalidLayerCountError",
                       InvalidLayerCountError)
    expect_value_error(lambda: TerrainPaint(1.5, 4),
                       "invalid layer count 1.5 raises InvalidLayerCountError",
                       InvalidLayerCountError)
    expect_value_error(lambda: TerrainPaint("3", 4),
                       "invalid layer count str raises InvalidLayerCountError",
                       InvalidLayerCountError)
    expect_value_error(lambda: TerrainPaint(3, 0),
                       "invalid tile count 0 raises ValueError",
                       TerrainPaintError)

    bad = TerrainPaint(3, 4)
    e_radius = expect_value_error(lambda: bad.paint(0, 0, 0, 1.0, 0.0),
                                  "invalid radius 0 raises InvalidBrushRadiusError",
                                  InvalidBrushRadiusError)
    expect_value_error(lambda: bad.paint(0, 0, 0, 1.0, -2.0),
                       "invalid radius -2 raises InvalidBrushRadiusError",
                       InvalidBrushRadiusError)
    expect_value_error(lambda: bad.paint(0, 0, 0, 1.0, float("nan")),
                       "invalid radius nan raises InvalidBrushRadiusError",
                       InvalidBrushRadiusError)
    expect_value_error(lambda: bad.paint(0, 0, 9, 1.0, 1.0),
                       "invalid layer index 9 raises InvalidLayerError",
                       InvalidLayerError)
    expect_value_error(lambda: bad.paint(float("nan"), 0, 0, 1.0, 1.0),
                       "nan coordinate raises InvalidCoordinateError",
                       InvalidCoordinateError)

    check("layer-count and radius errors are distinct types",
          e_layer is not None and e_radius is not None
          and type(e_layer) is not type(e_radius)
          and not issubclass(InvalidLayerCountError, InvalidBrushRadiusError)
          and not issubclass(InvalidBrushRadiusError, InvalidLayerCountError)
          and isinstance(e_layer, ValueError) and isinstance(e_radius, ValueError),
          f"{type(e_layer).__name__} vs {type(e_radius).__name__}")
    check("error messages carry distinguishable keywords (层数 / 半径)",
          "层数" in str(e_layer) and "半径" in str(e_radius))

    # 非法调用不得修改状态
    p = TerrainPaint(3, 4)
    before = p.weights(0, 0)
    try:
        p.paint(0, 0, 1, 1.0, 0.0)
    except InvalidBrushRadiusError:
        pass
    check("failed paint leaves state untouched",
          p.weights(0, 0) == before and p.paint_count() == 0 and p.updated_tiles() == 0)

    # ---- 7. 约束 5：性能 1 万像素 <= 700 ms（best-of-3） ----------------
    best_ms = float("inf")
    for _ in range(3):
        p = TerrainPaint(4, 100)
        t0 = time.perf_counter()
        p.paint(50, 50, 1, 0.5, 200.0)
        acc = 0.0
        for x in range(W):
            for y in range(H):
                acc += sum(p.weights(x, y))
        best_ms = min(best_ms, (time.perf_counter() - t0) * 1000.0)
        assert abs(acc - PIXELS) < 1e-6
    check("10000-pixel workload best-of-3 <= 700 ms",
          best_ms < 700.0, f"best={best_ms:.1f} ms (limit 700 ms)")

    t0 = time.perf_counter()
    p = TerrainPaint(4, 100)
    rnd2 = random.Random(99)
    for _ in range(10000):
        p.paint(rnd2.randrange(W), rnd2.randrange(H), rnd2.randrange(4),
                rnd2.random(), rnd2.uniform(0.5, 3.0))
    paint10k_ms = (time.perf_counter() - t0) * 1000.0
    check("10000 mixed paints <= 700 ms",
          paint10k_ms < 700.0, f"{paint10k_ms:.1f} ms")

    # ---- 8. 标准库-only 静态检查 ---------------------------------------
    pkg_dir = os.path.dirname(terrainpaint.__file__)
    imported = set()
    for name in os.listdir(pkg_dir):
        if not name.endswith(".py"):
            continue
        tree = ast.parse(open(os.path.join(pkg_dir, name), encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.split(".")[0])
    check("implementation package imports stdlib only",
          imported <= {"math", "__future__"}, f"imports={sorted(imported)}")

    # ---- 汇总 -----------------------------------------------------------
    print("=" * 78)
    if _failures:
        print(f"合计 {_checks} 项检查，通过 {_checks - len(_failures)}，失败 {len(_failures)}：")
        for name in _failures:
            print(f"  FAIL: {name}")
        print("约束验收未通过。")
        return 1
    print(f"合计 {_checks} 项检查，全部通过（0 失败）。")
    print("全部约束验收通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
