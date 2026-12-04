import math

import pytest

import lightshaft

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

D = [[1.0] * 4 for _ in range(4)]


def _l():
    return lightshaft.LightShaft(16)

CASES = [
    ("weights", lambda: abs(sum(_l().weights()) - 1.0) < 1e-12),
    ("intensity", lambda: isinstance(_l().intensity((0.5, 0.5), D), float)),
    ("offscreen", lambda: _l().intensity((9.0, 9.0), D) == 0.0),
    ("culled", lambda: (_l().intensity((0.5, 0.5), D), isinstance(_l().culled_ratio(), float))[1]),
    ("samples", lambda: _l().samples() == 16),
    ("bad_samples", lambda: _raises(lambda: lightshaft.LightShaft(0))),
    ("bad_axis", lambda: _raises(lambda: _l().intensity((0.5,), D))),
    ("bad_depth", lambda: _raises(lambda: _l().intensity((0.5, 0.5), []))),
    ("type", lambda: isinstance(_l().intensity((0.5, 0.5), D), float)),
    ("det", lambda: _l().intensity((0.5, 0.5), D) == _l().intensity((0.5, 0.5), D)),
    ("nan", lambda: _raises(lambda: _l().intensity((float('nan'), 0.5), D))),
    ("no_mut", lambda: _l().intensity((0.1, 0.1), D) is not None),
    ("w_type", lambda: isinstance(_l().weights(), list)),
    ("cu_type", lambda: (_l().intensity((0.5, 0.5), D), isinstance(_l().culled_ratio(), float))[1]),
    ("float", lambda: isinstance(_l().weights()[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
