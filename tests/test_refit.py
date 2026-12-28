"""A second fit must agree with a new estimator after asking for uncertainty.

In the published 2.2.0 wheel, the default SE ratio was 0.1 instead of 1.
Keep the two controls separate so that shared input arrays cannot mask errors.
"""

import numpy as np
import pytest

from alsgls import ALSGLS, ALSGLSSystem, simulate_sur


@pytest.mark.parametrize("method", ["kh", "plugin"])
@pytest.mark.parametrize("scale", [10.0, 0.1])
def test_refit(method, scale):
    x, y, *_ = simulate_sur(45, 15, 6, 3, 1, seed=2)
    old = ALSGLS(rank=1).fit(x, y)
    old.covariance(method)
    old.fit(x, y * scale)
    fresh = ALSGLS(rank=1).fit([v.copy() for v in x], y * scale)
    np.testing.assert_allclose(old.predict(x), fresh.predict(x))
    np.testing.assert_allclose(old.covariance(method), fresh.covariance(method))
    for key in ["lower", "upper"]:
        np.testing.assert_allclose(
            old.predict_interval(x, return_type="confidence")[key],
            fresh.predict_interval(x, return_type="confidence")[key],
        )


def test_failed_refit_leaves_prior_fit_usable():
    x, y, *_ = simulate_sur(45, 15, 6, 3, 1, seed=2)
    m = ALSGLS(rank=1).fit(x, y)
    prev = m.cov_params_.copy()
    with pytest.raises(ValueError, match="rows"):
        m.fit(x, y[:-1])
    np.testing.assert_allclose(m.cov_params_, prev)


def test_input_mutation_and_cache_access():
    x, y, *_ = simulate_sur(45, 15, 6, 3, 1, seed=2)
    saved = [a.copy() for a in x]
    estimator = ALSGLS(rank=1).fit(x, y)
    system = ALSGLSSystem({str(j): (y[:, j], a) for j, a in enumerate(x)}, rank=1).fit()
    control = ALSGLS(rank=1).fit(saved, y.copy())
    x[0][:, 1] *= 10
    y[:] = 0
    for model in [estimator, system]:
        np.testing.assert_allclose(model.covariance(), control.covariance())
        with pytest.raises(ValueError, match="read-only"):
            model.covariance()[:] = 0
        np.testing.assert_allclose(
            model.bootstrap(4, "wild", 2).estimates,
            control.bootstrap(4, "wild", 2).estimates,
        )


def test_named_columns_cannot_change_order():
    pd = pytest.importorskip("pandas")
    x, y, *_ = simulate_sur(45, 15, 6, 3, 1, seed=2)
    frames = [pd.DataFrame(a, columns=["a", "b", "c"]) for a in x]
    changed = [a[["c", "b", "a"]] for a in frames]
    estimator = ALSGLS(rank=1).fit(frames, y)
    result = ALSGLSSystem(
        {str(j): (y[:, j], a) for j, a in enumerate(frames)}, rank=1
    ).fit()
    for method in (
        estimator.predict,
        estimator.predict_interval,
        result.predict,
        result.get_prediction,
    ):
        with pytest.raises(ValueError, match="names and order"):
            method(changed)
