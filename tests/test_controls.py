"""Lot 7.3 : directions aléatoires de même norme, sur données synthétiques."""

import numpy as np
import pytest

from mood_steering.controls import layer_norms, random_direction_like


def _joy(layers=(8, 9, 10), n=64):
    rng = np.random.default_rng(123)
    return {il: (rng.standard_normal(n) * (il + 1)).astype(np.float32) for il in layers}


def test_same_norm_per_layer():
    joy = _joy()
    rand = random_direction_like(joy, seed=0)
    assert set(rand) == set(joy)
    for il, v in rand.items():
        assert v.dtype == np.float32
        assert v.shape == joy[il].shape
        assert np.linalg.norm(v) == pytest.approx(np.linalg.norm(joy[il]), rel=1e-6)


def test_same_seed_same_vector_and_stable_values():
    joy = _joy()
    a, b = random_direction_like(joy, 1), random_direction_like(joy, 1)
    for il in joy:
        assert np.array_equal(a[il], b[il])
    # la couche ne dépend pas des autres couches présentes
    only = random_direction_like({9: joy[9]}, 1)
    assert np.array_equal(only[9], a[9])


def test_different_seeds_low_cosine():
    joy = _joy(n=2560)
    a, b = random_direction_like(joy, 0), random_direction_like(joy, 1)
    for il in joy:
        cos = float(a[il] @ b[il] / (np.linalg.norm(a[il]) * np.linalg.norm(b[il])))
        assert abs(cos) < 0.1


def test_random_direction_unrelated_to_joy():
    joy = _joy(n=2560)
    rand = random_direction_like(joy, 0)
    for il in joy:
        cos = float(rand[il] @ joy[il] / (np.linalg.norm(rand[il]) * np.linalg.norm(joy[il])))
        assert abs(cos) < 0.1


def test_layers_have_different_draws():
    joy = {8: np.ones(32, np.float32), 9: np.ones(32, np.float32)}
    rand = random_direction_like(joy, 0)
    assert not np.array_equal(rand[8], rand[9])


def test_zero_layer_gives_zero_vector_and_bad_inputs():
    out = random_direction_like({8: np.zeros(8, np.float32)}, 0)
    assert np.array_equal(out[8], np.zeros(8, np.float32))
    with pytest.raises(ValueError, match="graine négative"):
        random_direction_like({8: np.ones(4)}, -1)
    with pytest.raises(ValueError, match="1D"):
        random_direction_like({8: np.ones((2, 2))}, 0)


def test_layer_norms():
    n = layer_norms({8: np.array([3.0, 4.0]), 9: np.zeros(2)})
    assert n == {8: 5.0, 9: 0.0}
