"""Cross-check fitted coefficients and both covariance methods with stacked designs."""

import numpy as np
import pytest
from scipy.linalg import block_diag

from alsgls import ALSGLS, simulate_gls


@pytest.mark.parametrize(("ridge", "scale"), [(0, 1), (0.001, 0.01), (10, 1)])
def test_ridge_objective_and_residual(ridge, scale):
    g = np.random.default_rng(405)
    x = [np.column_stack([np.ones(60), g.normal(size=60)]) for _ in range(4)]
    y = (
        np.column_stack([a[:, 1] for a in x])
        + g.normal(size=(60, 4))
        + g.normal(size=(60, 1))
    )
    x = [a * scale for a in x]
    m = ALSGLS(rank=1, lam_B=ridge, cg_tol=1e-11).fit(x, y)
    z = block_diag(*x)
    w = np.kron(np.linalg.inv(m.F_ @ m.F_.T + np.diag(m.D_)), np.eye(len(y)))
    beta = np.concatenate(m.B_list_).ravel()
    penalty = m.info_["lam_B_eff"]
    lhs = z.T @ w @ z + penalty * np.eye(len(beta))
    rhs = z.T @ w @ y.T.ravel()
    np.testing.assert_allclose(beta, np.linalg.solve(lhs, rhs), rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(
        m.info_["cg"]["residual"], np.linalg.norm(lhs @ beta - rhs), atol=1e-10
    )
    trace = m.info_["objective_trace"]
    assert max(np.diff(trace)) <= 1e-10
    assert trace[-1] == pytest.approx(
        -m.score(x, y) + penalty * beta @ beta / (2 * len(y))
    )


@pytest.mark.parametrize("widths", [[2] * 4, [1, 2, 3, 4]])
@pytest.mark.parametrize("ridge", [0, 10])
def test_sampling_covariance_from_finite_differences(widths, ridge):
    n = 40
    x, y, *_ = simulate_gls(n, 5, widths, 1, seed=72)
    m = ALSGLS(rank=1, lam_B=ridge).fit(x, y)
    z = block_diag(*x)
    lam = m.info_["lam_B_eff"]
    theta = np.r_[m.F_.ravel(), m.D_]

    def covariance(t):
        return np.outer(t[:4], t[:4]) + np.diag(t[4:])

    def response_map(t):
        w = np.kron(np.linalg.inv(covariance(t)), np.eye(n))
        return np.linalg.solve(z.T @ w @ z + lam * np.eye(sum(widths)), z.T @ w)

    s = covariance(theta)
    d = np.sqrt(n / (n - np.array(widths)))
    noise = np.kron(s * np.outer(d, d), np.eye(n))
    a = response_map(theta)
    expected = a @ noise @ a.T
    np.testing.assert_allclose(m.covariance("plugin"), expected, rtol=1e-8, atol=1e-10)
    eps = 1e-5

    def diff(function):
        return np.array(
            [
                (function(theta + h) - function(theta - h)) / (2 * eps)
                for h in np.eye(8) * eps
            ]
        )

    ds = diff(covariance)
    da = diff(response_map)
    sinv = np.linalg.inv(s)
    info = np.array(
        [[n / 2 * np.trace(sinv @ left @ sinv @ right) for left in ds] for right in ds]
    )
    variance = np.linalg.inv(info)
    for i, left in enumerate(da):
        for j, right in enumerate(da):
            expected += variance[i, j] * (left @ noise @ right.T)
    np.testing.assert_allclose(m.covariance("kh"), expected, rtol=2e-6, atol=2e-8)
