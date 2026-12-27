"""Use a feasible exact factor covariance and an independent Gaussian score."""

import numpy as np
from scipy.stats import multivariate_normal

from alsgls import ALSGLS


def test_feasible_covariance_across_units():
    n = 80
    z = np.random.default_rng(5121).normal(size=(n, 4))
    q = np.linalg.qr(z - z.mean(0))[0] * np.sqrt(n)
    f = [0, 0.9, 0.9, 0.9]
    target = np.outer(f, f) + np.diag([1e-8, 0.19, 0.19, 0.19])
    y = q @ np.linalg.cholesky(target).T
    x = [np.ones((n, 1)) for _ in range(4)]
    m = ALSGLS(rank=1, lam_B=0).fit(x, y)
    assert np.isclose(
        m.score(x, y),
        multivariate_normal.logpdf(y, cov=target).mean(),
        atol=1e-7,
        rtol=0,
    )


def test_tiny_outcomes_score_actual_covariance():
    rng = np.random.default_rng(405)
    x = [np.column_stack([np.ones(60), rng.normal(size=60)]) for _ in range(4)]
    y = (
        np.column_stack([a[:, 1] for a in x])
        + rng.normal(size=(60, 4))
        + rng.normal(size=(60, 1))
    ) * 1e-7
    m = ALSGLS(rank=1, lam_B=0).fit(x, y)
    s = m.F_ @ m.F_.T + np.diag(m.D_)
    score = multivariate_normal.logpdf(y - m.predict(x), cov=s).mean()
    assert np.isclose(m.score(x, y), score, atol=1e-7, rtol=0)


def test_kh_keeps_informative_directions_at_extreme_scales():
    rng = np.random.default_rng(7)
    x = [rng.normal(size=(100, 2)) for _ in range(5)]
    y = rng.normal(size=(100, 5)) + rng.normal(size=(100, 1))
    ref = ALSGLS(rank=1).fit(x, y)
    for scale in (1e-9, 1e9):
        fit = ALSGLS(rank=1).fit(x, scale * y)
        np.testing.assert_allclose(
            fit.cov_params_ / scale**2, ref.cov_params_, atol=2e-8, rtol=2e-5
        )


def test_common_regressors_reuse_stationary_covariance():
    rng = np.random.default_rng(0)
    x = np.c_[np.ones(20), rng.normal(size=(20, 2))]
    y = x[:, 1:2] + np.sqrt(0.8) * rng.normal(size=(20, 1))
    y = y + np.sqrt(0.2) * rng.normal(size=(20, 4))
    fit = ALSGLS(rank=1, lam_B=0).fit([x] * 4, y)
    assert fit.info_["converged"]
    assert len(fit.info_["objective_trace"]) == 2
    np.testing.assert_allclose(
        np.hstack(fit.B_list_), np.linalg.lstsq(x, y, rcond=None)[0]
    )
