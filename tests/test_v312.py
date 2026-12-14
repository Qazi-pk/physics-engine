"""Tests for the four 3.12 settings (sum_terms, dim_groups, root_merge, comp_nondegenerate).
Each is off by default; with all four off the output is that of 3.11.0."""
import inspect

import numpy as np
import pytest

from physics_engine.sklearn_adapter import PIRRegressor

NEW = ("sum_terms", "dim_groups", "root_merge", "comp_nondegenerate")


def _err(m, X, y):
    return float(np.max(np.abs(m.predict(X) - y)) / np.max(np.abs(y)))


def test_settings_off_by_default():
    p = inspect.signature(PIRRegressor.__init__).parameters
    for k in NEW:
        assert k in p and p[k].default is False


def test_sum_terms_two_monomials():
    rng = np.random.default_rng(1)
    X = rng.uniform(1, 5, (3000, 3))
    y = X[:, 0] * X[:, 1] ** 2 + 3 * X[:, 2] / X[:, 0]
    m = PIRRegressor(sum_terms=True).fit(X, y)
    assert m.final_source_ == "sum_terms"
    assert _err(m, X, y) < 1e-6


def test_sum_terms_off_does_not_run():
    rng = np.random.default_rng(1)
    X = rng.uniform(1, 5, (3000, 3))
    y = X[:, 0] * X[:, 1] ** 2 + 3 * X[:, 2] / X[:, 0]
    m = PIRRegressor().fit(X, y)
    assert m.final_source_ != "sum_terms"
    assert "sum_terms" not in m.gate_info_


def test_dim_groups_root_of_one_plus_group():
    rng = np.random.default_rng(2)
    X = rng.uniform(1, 3, (3000, 3))
    y = np.sqrt(1 + X[:, 0] ** 2 * X[:, 1] / X[:, 2] ** 2)
    m = PIRRegressor(gates="all", separability=True, dim_groups=True).fit(X, y)
    assert m.final_source_ == "dim_groups"
    assert _err(m, X, y) < 1e-6


def test_sum_terms_and_dim_groups_need_2000_rows():
    rng = np.random.default_rng(3)
    X = rng.uniform(1, 5, (500, 3))
    y = X[:, 0] * X[:, 1] ** 2 + 3 * X[:, 2] / X[:, 0]
    m = PIRRegressor(sum_terms=True, dim_groups=True).fit(X, y)
    assert m.final_source_ not in ("sum_terms", "dim_groups")


@pytest.mark.parametrize("on", [False, True])
def test_root_merge_output_form(on):
    rng = np.random.default_rng(4)
    X = rng.uniform(1, 3, (3000, 2))
    y = 2 * np.sqrt(X[:, 0]) * np.sqrt(X[:, 1])
    m = PIRRegressor(root_merge=on).fit(X, y)
    s = str(m.model()).replace(" ", "")
    assert _err(m, X, y) < 1e-6
    assert ("sqrt(x_0*x_1)" in s) == on
