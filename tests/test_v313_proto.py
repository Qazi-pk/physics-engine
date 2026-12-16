"""3.13 prototype settings noisy_sums and noisy_groups: off by default; noisy sums found on noisy data."""
import inspect

import numpy as np

from physics_engine.sklearn_adapter import PIRRegressor
from physics_engine.discovery.noise_tolerant.vsum import v_sum


def test_off_by_default():
    p = inspect.signature(PIRRegressor.__init__).parameters
    assert p["noisy_sums"].default is False and p["noisy_groups"].default is False


def test_v_sum_noisy_two_terms():
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 5, (6000, 3))
    y = X[:, 0] * X[:, 1] ** 2 + 3 * X[:, 2] / X[:, 0]
    y = y + rng.normal(0, 0.01 * np.sqrt(np.mean(y ** 2)), len(y))
    res, sub = v_sum(X, y, ["a", "b", "c"])
    assert sub["decision"] == "accepted" and sub["K"] == 2
    assert "a*b**2" in res["expr"].replace(" ", "") and "c/a" in res["expr"].replace(" ", "")


def test_v_sum_rejects_pure_noise():
    rng = np.random.default_rng(1)
    X = rng.uniform(1, 5, (6000, 3))
    y = rng.normal(5, 1, 6000)
    res, sub = v_sum(X, y, ["a", "b", "c"])
    assert res is None
