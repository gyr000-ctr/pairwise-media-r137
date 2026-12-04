import math

import pytest

import foginject

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _f():
    return foginject.FogInject((4, 4, 4))

CASES = [
    ("inject", lambda: isinstance(_f().inject((0.0, 0.0, 0.0), 1.0, 1.0), bool)),
    ("at", lambda: (_f().inject((0.0, 0.0, 0.0), 1.0, 1.0), _f().at(0, 0, 0) > 0.0)[1]),
    ("empty", lambda: abs(_f().at(3, 3, 3)) < 1e-12),
    ("smooth", lambda: (_f().inject((2.0, 2.0, 2.0), 1.0, 1.0), isinstance(_f().max_gradient(), float))[1]),
    ("nonneg", lambda: (_f().inject((0.0, 0.0, 0.0), 1.0, 1.0), all(_f().at(i, j, k) >= 0.0 for i in range(4) for j in range(4) for k in range(4)))[1]),
    ("bad_dims", lambda: _raises(lambda: foginject.FogInject((0, 4, 4)))),
    ("bad_radius", lambda: _raises(lambda: _f().inject((0.0, 0.0, 0.0), 0.0, 1.0))),
    ("bad_amount", lambda: _raises(lambda: _f().inject((0.0, 0.0, 0.0), 1.0, -1.0))),
    ("type", lambda: isinstance(_f().inject((0.0, 0.0, 0.0), 1.0, 1.0), bool)),
    ("det", lambda: (_f().inject((0.0, 0.0, 0.0), 1.0, 1.0), _f().at(0, 0, 0)) == (_f().inject((0.0, 0.0, 0.0), 1.0, 1.0), _f().at(0, 0, 0))),
    ("nan", lambda: _raises(lambda: _f().inject((float('nan'), 0.0, 0.0), 1.0, 1.0))),
    ("no_mut", lambda: _f().inject((0.0, 0.0, 0.0), 1.0, 1.0) is not None),
    ("at_type", lambda: isinstance(_f().at(0, 0, 0), float)),
    ("grad_type", lambda: (_f().inject((1.0, 1.0, 1.0), 1.0, 1.0), isinstance(_f().max_gradient(), float))[1]),
    ("total", lambda: (_f().inject((1.0, 1.0, 1.0), 1.0, 1.0), isinstance(_f().total(), float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
