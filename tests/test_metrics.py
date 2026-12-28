import numpy as np
import pytest

from alsgls.metrics import mse, nll_per_row


def test_nll_matches_explicit():
    rng = np.random.default_rng(0)
    N, K, k = 5, 4, 2
    R = rng.normal(size=(N, K))
    F = rng.normal(size=(K, k))
    D = rng.uniform(0.5, 1.5, size=K)

    nll_func = nll_per_row(R, F, D)

    Sigma = F @ F.T + np.diag(D)
    Sigma_inv = np.linalg.inv(Sigma)
    logdet = np.linalg.slogdet(Sigma)[1]
    quad = np.sum(R @ Sigma_inv * R)
    nll_explicit = 0.5 * (quad / N + logdet + K * np.log(2 * np.pi))

    assert np.allclose(nll_func, nll_explicit)


def test_mse_does_not_broadcast_over_rows():
    x = np.arange(4)
    with pytest.raises(ValueError, match="identical shapes"):
        mse(x, x[:, None])
