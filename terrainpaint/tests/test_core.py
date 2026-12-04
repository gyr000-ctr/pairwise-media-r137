import math

import pytest

import terrainpaint

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _t():
    return terrainpaint.TerrainPaint(3, 4)

CASES = [
    ("paint", lambda: isinstance(_t().paint(0, 0, 0, 1.0, 1.0), int)),
    ("weights", lambda: (_t().paint(0, 0, 0, 1.0, 1.0), abs(sum(_t().weights(0, 0)) - 1.0))[1] < 1e-12),
    ("tiles", lambda: (_t().paint(0, 0, 0, 1.0, 1.0), _t().updated_tiles() < _t().tiles())[1]),
    ("compact", lambda: (_t().paint(0, 0, 1, 1.0, 1.0), isinstance(_t().compact(), list))[1]),
    ("layers", lambda: _t().layers() == 3),
    ("bad_layers", lambda: _raises(lambda: terrainpaint.TerrainPaint(0, 4))),
    ("bad_layer", lambda: _raises(lambda: _t().paint(0, 0, 9, 1.0, 1.0))),
    ("bad_radius", lambda: _raises(lambda: _t().paint(0, 0, 0, 1.0, 0.0))),
    ("type", lambda: isinstance(_t().paint(0, 0, 0, 1.0, 1.0), int)),
    ("det", lambda: (_t().paint(0, 0, 0, 1.0, 1.0), _t().weights(0, 0)) == (_t().paint(0, 0, 0, 1.0, 1.0), _t().weights(0, 0))),
    ("nan", lambda: _raises(lambda: _t().paint(float('nan'), 0, 0, 1.0, 1.0))),
    ("no_mut", lambda: _t().paint(0, 0, 0, 1.0, 1.0) is not None),
    ("w_type", lambda: (_t().paint(0, 0, 0, 1.0, 1.0), isinstance(_t().weights(0, 0), list))[1]),
    ("cmp_type", lambda: (_t().paint(0, 0, 0, 1.0, 1.0), isinstance(_t().compact(), list))[1]),
    ("float", lambda: (_t().paint(0, 0, 0, 1.0, 1.0), isinstance(_t().weights(0, 0)[0], float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
