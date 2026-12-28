"""Check both the warning and the response-unit conversion in the example."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
from scipy.linalg import hadamard

from alsgls import ALSGLS, simulate_sur

_example = Path(__file__).resolve().parents[1] / "examples" / "mixed_units.py"
fit_in_units = run_path(str(_example))["fit_in_units"]


def test_shared_floor_can_inflate_other_slope_errors():
    h = hadamard(64, dtype=float)
    x = [h[:, :2]] * 4
    y = 2 + 3 * h[:, 1, None] + h[:, 2:6] + 0.5 * h[:, 6, None]
    original = ALSGLS(rank=1, lam_B=0).fit(x, y)
    assert original.info_["floor_dominated"] == []
    with pytest.warns(RuntimeWarning, match=r"outcome columns \[0, 1, 2\]"):
        mixed = ALSGLS(rank=1, lam_B=0).fit(x, y * [1, 1, 1, 100_000])
    assert mixed.info_["converged"]
    assert mixed.info_["floor_dominated"] == [0, 1, 2]
    assert mixed.info_["d_floor_eff"] == pytest.approx(31.25)
    # Identical designs imply an OLS slope variance of 1.25 / (64 - 2).
    for method in ("kh", "plugin"):
        se = np.sqrt(np.diag(original.covariance(method)))[1::2]
        np.testing.assert_allclose(se, np.sqrt(1.25 / 62), rtol=1e-6)
        inflated = np.sqrt(np.diag(mixed.covariance(method)))[1::2]
        assert np.all(inflated[:3] > 4.9 * se[:3])


@pytest.mark.parametrize("method", ["kh", "plugin"])
@pytest.mark.parametrize("ridge", [0.0, 0.001])
def test_example_transforms_the_full_covariance(method, ridge):
    xs, y, _, _ = simulate_sur(N_tr=160, N_te=10, K=4, p=3, k=1, seed=17)
    xs[0] = xs[0][:, :2]
    base = ALSGLS(rank=1, lam_B=ridge).fit(xs, y)
    scale = np.array([0.25, 4, 1, 2**16])
    beta, cov = fit_in_units(xs, y * scale, scale, lam_B=ridge, method=method)
    expected = np.concatenate([b.ravel() for b in base.B_list_])
    restore = np.diag(np.repeat(scale, [2, 3, 3, 3]))
    np.testing.assert_allclose(beta, restore @ expected)
    np.testing.assert_allclose(cov, restore @ base.covariance(method) @ restore)


def test_invalid_divisors():
    with pytest.raises(ValueError, match="divisor"):
        fit_in_units([np.ones((3, 1))], np.ones((3, 1)), [0])
