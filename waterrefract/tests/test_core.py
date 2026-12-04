import math

import pytest

import waterrefract

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _w():
    return waterrefract.WaterRefract(1.33, 0.5)

CASES = [
    ("refract", lambda: len(_w().refract((0.0, 0.0, -1.0), (0.0, 0.0, 1.0))) == 3),
    ("unit", lambda: abs(math.sqrt(sum(c * c for c in _w().refract((0.3, 0.0, -1.0), (0.0, 0.0, 1.0)))) - 1.0) < 1e-9),
    ("tir", lambda: _w().total_internal((1.0, 0.0, -0.01), (0.0, 0.0, 1.0)) is True),
    ("offset", lambda: isinstance(_w().offset((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 1.0), tuple)),
    ("decay", lambda: _w().offset((0.3, 0.0, -1.0), (0.0, 0.0, 1.0), 5.0)[0] <= _w().offset((0.3, 0.0, -1.0), (0.0, 0.0, 1.0), 1.0)[0] + 1e-12),
    ("bad_ior", lambda: _raises(lambda: waterrefract.WaterRefract(1.0, 0.5))),
    ("bad_scale", lambda: _raises(lambda: waterrefract.WaterRefract(1.33, 0.0))),
    ("bad_normal", lambda: _raises(lambda: _w().refract((0.0, 0.0, -1.0), (0.0, 0.0, 0.0)))),
    ("type", lambda: isinstance(_w().refract((0.0, 0.0, -1.0), (0.0, 0.0, 1.0)), tuple)),
    ("det", lambda: _w().refract((0.0, 0.0, -1.0), (0.0, 0.0, 1.0)) == _w().refract((0.0, 0.0, -1.0), (0.0, 0.0, 1.0))),
    ("nan", lambda: _raises(lambda: _w().refract((float('nan'), 0.0, -1.0), (0.0, 0.0, 1.0)))),
    ("no_mut", lambda: _w().offset((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 1.0) is not None),
    ("off_type", lambda: isinstance(_w().offset((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 1.0), tuple)),
    ("tir_type", lambda: isinstance(_w().total_internal((1.0, 0.0, -0.01), (0.0, 0.0, 1.0)), bool)),
    ("float", lambda: isinstance(_w().refract((0.0, 0.0, -1.0), (0.0, 0.0, 1.0))[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
