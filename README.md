# alsgls: GLS for many equations with a low-rank covariance

[![PyPI version](https://img.shields.io/pypi/v/alsgls.svg)](https://pypi.org/project/alsgls/)
[![PyPI Downloads](https://static.pepy.tech/badge/alsgls)](https://pepy.tech/projects/alsgls)
[![Python](https://img.shields.io/badge/dynamic/toml?url=https://raw.githubusercontent.com/finite-sample/alsgls/main/pyproject.toml&query=$.project.requires-python&label=Python)](https://github.com/finite-sample/alsgls)
[![License](https://img.shields.io/badge/dynamic/toml?url=https://raw.githubusercontent.com/finite-sample/alsgls/main/pyproject.toml&query=$.project.license&label=License)](https://opensource.org/licenses/MIT)


When several regressions use the same observations, a surprise in one outcome
can help explain a surprise in another. For example, a shock to steel prices
can affect both machinery and construction. Generalized least squares (GLS)
uses those relationships to estimate the coefficients jointly.

For hundreds of equations, estimating every pairwise covariance can be
expensive and imprecise. `alsgls` models a few shared shocks plus independent
noise in each equation. This can improve coefficient estimates when the
predictors differ across equations and the shared shocks are strong.
With identical predictors, unpenalized GLS gives the same coefficients as
ordinary least squares (OLS). With weak correlations, estimating the weights
can make the estimates worse.

## Installation

Install the library from PyPI:

```bash
pip install alsgls
```

For local development, clone the repo and use an editable install:

```bash
pip install -e .
```

## Usage

Each design matrix has one row per observation. Column `j` of the response
matrix goes with design `Xs[j]`. Include a column of ones for an intercept.
Rows are matched by position. Labeled predictors must keep their training
names and order when you predict with a labeled matrix.

```python
from alsgls import ALSGLS, ALSGLSSystem, simulate_sur

Xs, Y, X_test, Y_test = simulate_sur(N_tr=240, N_te=120, K=6, p=3, k=1, seed=42)
est = ALSGLS(rank=1, lam_B=0).fit(Xs, Y)
print(est.info_["converged"])
print(est.predict(X_test)[:2])
print(est.score(X_test, Y_test))  # mean Gaussian log density per row

system = {f"eq{j}": (Y[:, j], x) for j, x in enumerate(Xs)}
results = ALSGLSSystem(system, rank=1, lam_B=0).fit()
print(results.summary())
```

## When does fitting the covariance help?

We simulated four equations with an intercept and two slopes each.
All errors have variance one and every pair has the correlation shown.
Each row of the table uses 400 independent datasets with fresh predictors.
The methods see the same data in each trial. Both GLS methods use rank one
and no ridge penalty. The oracle knows the true covariance.

The two error columns give mean squared slope error divided by OLS error.
A ratio of 0.30 means 70% less squared error. Coverage counts how often the
default nominal 95% interval included the first slope in the first equation.
All fits count, including those that missed a stopping criterion.

| Rows | Predictors | Correlation | Oracle / OLS | Fitted GLS / OLS | Covered / 400 | Unconverged |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 20 | Same | 0.8 | 1.000 | 1.000 | 374 | 5 |
| 20 | Different | 0.1 | 0.975 | 1.148 | 358 | 0 |
| 20 | Different | 0.8 | 0.263 | 0.303 | 358 | 0 |
| 100 | Same | 0.8 | 1.000 | 1.000 | 383 | 0 |
| 100 | Different | 0.1 | 0.976 | 0.998 | 379 | 1 |
| 100 | Different | 0.8 | 0.270 | 0.275 | 383 | 0 |

At 20 rows with different predictors, strong correlation cut error by about
70%. Weak correlation increased it by about 15%. The default interval covered
the truth in 89.5% of trials in both cases. More precise estimates can still
come with intervals that are too narrow.

Run `python benchmarks/compare_ols.py --redraw` from an installed source
checkout to reproduce the table and save one row per trial in `redraw.csv`.
Omit `--redraw` to hold the predictors fixed within each design. This writes
`study.csv`. The calculations assume independent rows.

## Rank selection and diagnostics

```python
for method in ("bic", "cv"):
    fit = ALSGLS(rank=method, rank_candidates=[1, 2], cv_random_state=42)
    fit.fit(Xs, Y)
    print(method, fit.rank_, fit.rank_selection_results_)
```

- `rank="auto"` uses a size heuristic. BIC trades likelihood against parameter
  count. Cross-validation minimizes average negative log likelihood per
  held-out row. Both exclude failed or unconverged candidates. Neither
  compares against independent OLS. Check that baseline separately.
- `lam_B` defaults to `0.001`. The penalty shrinks all coefficients, including
  intercepts. It scales inversely with the mean initial residual variance.
  Use `lam_B=0` for unpenalized estimation with full-rank designs.
- `d_floor` defaults to `1e-8` times that same variance. When individual
  variances approach this lower bound, try fewer factors and check sensitivity.
- Inspect `info_["converged"]`, `info_["cg"]` and `info_["sigma_steps"]`.
  `objective_trace` includes the penalty. `nll_trace` omits it.
  The default limit is 100 sweeps. A returned fit can miss its tolerance.

## Inference

`covariance("plugin")` holds the fitted weights fixed. The default
`covariance("kh")` adds a first-order adjustment for having estimated the
weights. Both treat the rank and effective penalty as fixed and leave
shrinkage bias uncorrected. Intervals are approximate and pointwise.

```python
boot = results.bootstrap(B=999, seed=42)
print(boot.converged.sum(), boot.B)
print(boot.conf_int()[:3])
```

The bootstrap refits the coefficients and covariance at the selected rank.
The observed and simulated t statistics both use plug-in standard errors.
All draws contribute. Investigate incomplete fits before relying on the
intervals. The default parametric draws assume independent Gaussian rows.

## Examples and computation

- `examples/real_data_fama_french.py` estimates residual correlations for
  49 industries using monthly data from Kenneth French’s Data Library.
  It requires the `pandas` extra.
- `benchmarks/compare_sur.py` compares factor GLS, statsmodels OLS and
  linearmodels SUR. Install `statsmodels` and `linearmodels` for this script.
  Optionally install `memray` and pass `--memory-backend memray` to measure
  the peak bytes tracked during a second fit and covariance extraction.
- `mem_mb_est_` counts only the stored loadings and diagonal in decimal MB.
  With 120 equations and three factors these arrays occupy 3,840 bytes.
  Fitting also requires residuals and singular vectors. Computing the
  default covariance can require considerably more memory.

See the [documentation](https://finite-sample.github.io/alsgls/) for the
derivations, assumptions and worked examples.
