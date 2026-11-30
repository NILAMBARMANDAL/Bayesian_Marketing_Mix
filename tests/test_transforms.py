import numpy as np

from src.transforms import geometric_adstock_numpy, hill_saturation_numpy


def test_adstock_zero_decay_is_identity():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    out = geometric_adstock_numpy(x, alpha=0.0, l_max=8)
    assert np.allclose(out, x)


def test_adstock_adds_carryover():
    x = np.array([10.0, 0.0, 0.0, 0.0])
    out = geometric_adstock_numpy(x, alpha=0.5, l_max=8)
    assert out[0] == 10.0
    assert out[1] == 5.0
    assert out[2] == 2.5
    assert out[3] == 1.25


def test_hill_saturation_bounds():
    x = np.array([0.0, 1e6])
    out = hill_saturation_numpy(x, K=100.0, S=1.5)
    assert out[0] == 0.0
    assert 0.99 < out[1] <= 1.0


def test_hill_saturation_half_point():
    out = hill_saturation_numpy(np.array([100.0]), K=100.0, S=2.0)
    assert np.isclose(out[0], 0.5, atol=1e-6)
