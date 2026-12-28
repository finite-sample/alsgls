"""The bootstrap's public se_plugin field must be the parent plug-in SE."""

import numpy as np
import pytest

from alsgls import ALSGLS, ALSGLSSystem, simulate_sur


@pytest.mark.parametrize("method", ["parametric", "residual", "wild"])
def test_bootstrap_parent_and_replicate_scale(method):
    x, y, *_ = simulate_sur(35, 10, 5, 3, 1, seed=4)
    system = {str(j): (y[:, j], a) for j, a in enumerate(x)}
    result = ALSGLSSystem(system, rank=1, lam_B=0).fit()
    for m in (result, result.estimator):
        bs = m.bootstrap(B=5, method=method, seed=20)
        expected = np.sqrt(np.diag(m.covariance("plugin")))
        np.testing.assert_allclose(bs.se_plugin, expected)


def test_one_draw_cannot_produce_a_standard_error():
    x, y, *_ = simulate_sur(35, 10, 5, 3, 1, seed=4)
    with pytest.raises(ValueError, match="at least two"):
        ALSGLS(rank=1).fit(x, y).bootstrap(B=1)


def test_first_bootstrap_statistic_against_stacked_gls():
    from scipy.linalg import block_diag

    from alsgls import als_gls

    n, p, k = 45, 2, 5
    x, y, *_ = simulate_sur(n, 10, k, p, 1, seed=9)
    model = ALSGLS(rank=1, lam_B=0).fit(x, y)
    draws = model.bootstrap(B=3, seed=29)
    rng = np.random.default_rng(np.random.SeedSequence(29).spawn(1)[0])
    errors = rng.standard_normal((n, 1)) @ model.F_.T
    errors += rng.standard_normal((n, k)) * np.sqrt(model.D_)
    simulated = model.predict(x) + errors
    beta, f, d, _, _ = als_gls(x, simulated, k=1, lam_B=0, init_D=model.D_)
    z = block_diag(*x)
    w = np.kron(np.linalg.inv(f @ f.T + np.diag(d)), np.eye(n))
    se = np.sqrt(np.diag(np.linalg.inv(z.T @ w @ z)) * n / (n - p))
    diff = np.concatenate(beta).ravel() - np.concatenate(model.B_list_).ravel()
    np.testing.assert_allclose(draws.tstats[0], diff / se, atol=1e-10)


def test_resampling_requires_residual_degrees_of_freedom():
    rng = np.random.default_rng(10)
    x = [np.eye(6) for _ in range(4)]
    y = rng.normal(size=(6, 4))
    model = ALSGLS(rank=1).fit(x, y)
    with pytest.raises(ValueError, match="df rescale"):
        model.bootstrap(B=2, method="wild", seed=2)
