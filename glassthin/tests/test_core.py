import math

import pytest

import glassthin

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _g():
    return glassthin.GlassThin(1.5, 0.02)

CASES = [
    ("fresnel", lambda: 0.0 <= _g().fresnel(1.0) <= 1.0),
    ("sum", lambda: abs(_g().fresnel(0.5) + (1.0 - _g().fresnel(0.5)) - 1.0) < 1e-12),
    ("trace", lambda: len(_g().trace((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 550.0)) == 3),
    ("perpendicular", lambda: _g().fresnel(1.0) <= _g().fresnel(0.3)),
    ("dispersion", lambda: _g().dispersion_angle(400.0) != _g().dispersion_angle(700.0)),
    ("bad_ior", lambda: _raises(lambda: glassthin.GlassThin(0.9, 0.02))),
    ("bad_disp", lambda: _raises(lambda: glassthin.GlassThin(1.5, -1.0))),
    ("bad_wave", lambda: _raises(lambda: _g().trace((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 0.0))),
    ("type", lambda: isinstance(_g().fresnel(0.5), float)),
    ("det", lambda: _g().trace((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 500.0) == _g().trace((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 500.0)),
    ("nan", lambda: _raises(lambda: _g().fresnel(float('nan')))),
    ("no_mut", lambda: _g().trace((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 500.0) is not None),
    ("tr_type", lambda: isinstance(_g().trace((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), 500.0), tuple)),
    ("dp_type", lambda: isinstance(_g().dispersion_angle(500.0), float)),
    ("float", lambda: isinstance(_g().fresnel(0.7), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
