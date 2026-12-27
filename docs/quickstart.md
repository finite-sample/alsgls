# Quick Start Guide

Install with `pip install alsgls`.

## Basic Usage

The high-level `alsgls.ALSGLS` estimator exposes a familiar scikit-learn
API. Under the hood it calls `alsgls.als_gls`, the alternating
least-squares solver for low-rank-plus-diagonal GLS.

### Simulating Data

First, let's generate some synthetic data using the built-in simulation functions:

```python
from alsgls import simulate_sur

# Generate Seemingly Unrelated Regressions data
Xs_train, Y_train, Xs_test, Y_test = simulate_sur(
    N_tr=240,  # Training observations
    N_te=120,  # Test observations
    K=60,  # Number of equations
    p=3,  # Regressors per equation
    k=4,  # Latent factor rank
)
```

### Fitting the Model

Fit the ALS model and inspect the diagnostic trace:

```python
from alsgls import ALSGLS

estimator = ALSGLS(rank="auto", max_sweeps=12)
estimator.fit(Xs_train, Y_train)
print(f"Chosen rank: {estimator.rank_}")
print(f"NLL trace: {estimator.info_['nll_trace']}")
```

The fitted estimator exposes

- `B_list_`: list of regression coefficient vectors for each equation,
- `F_`: factor loadings matrix `(K × rank_)`,
- `D_`: diagonal noise variances,
- `info_`: convergence diagnostics including the NLL trace and CG stats.

### Making Predictions

Use `alsgls.ALSGLS.predict` and `alsgls.ALSGLS.score` to evaluate on
held-out data. `score` returns the Gaussian log-likelihood per
observation (larger is better).

```python
Y_pred = estimator.predict(Xs_test)
test_score = estimator.score(Xs_test, Y_test)
print(f"Test NLL per observation: {-test_score:.4f}")
```

### Statsmodels-style System API

For named equations, use
`alsgls.ALSGLSSystem` with a dictionary mapping equation names to
`(y, X)` pairs:

```python
from alsgls import ALSGLSSystem

system = {f"eq{j}": (Y_train[:, j], Xs_train[j]) for j in range(Y_train.shape[1])}
sys_model = ALSGLSSystem(system, rank="auto")
sys_results = sys_model.fit()
print(sys_results.summary_dict())
```

The returned `alsgls.ALSGLSSystemResults` object stores the fitted
coefficients, residuals, and NLL trace, and provides `predict` and
`params_as_series` (optional pandas dependency) for easy comparisons with
classical SUR packages.

### Complete Example

Here's a complete working example, fitting and scoring on held-out data:

```python
from alsgls import simulate_sur, ALSGLS, mse

Xs_tr, Y_tr, Xs_te, Y_te = simulate_sur(N_tr=240, N_te=120, K=60, p=3, k=4)

als = ALSGLS(rank=4, max_sweeps=10)
als.fit(Xs_tr, Y_tr)
Y_pred = als.predict(Xs_te)

print(f"Test MSE: {mse(Y_te, Y_pred):.6f}")
print(f"Sweeps used: {len(als.info_['nll_trace']) - 1}")
```

## Defaults and troubleshooting

Compare `rank="auto"` with a small set of ranks chosen by BIC or
cross-validation. When the coefficients are the target, also compare to
separate OLS fits. A good joint density need not give the best slopes.

Check `info_["converged"]`. Inspect `info_["objective_trace"]` for the
penalized loss, `info_["cg"]` for the final coefficient solve and
`info_["sigma_steps"]` for the covariance optimizer. If the sweep limit binds,
increase `max_sweeps`. If the coefficient solve fails, check predictor
scaling and collinearity. Raising `lam_B` changes the estimator.

Read the [methods](formal_methods.md) or try the [examples](examples.md).
