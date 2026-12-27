# Examples

## Different predictors in each equation

```python
import numpy as np
from alsgls import ALSGLS, mse, simulate_gls

Xs, Y, X_test, Y_test = simulate_gls(160, 60, [2, 3, 1, 4], 1, seed=10)
model = ALSGLS(rank=1, lam_B=0).fit(Xs, Y)
ols = np.column_stack(
    [
        test @ np.linalg.lstsq(x, Y[:, j], rcond=None)[0]
        for j, (x, test) in enumerate(zip(Xs, X_test, strict=True))
    ]
)
print(model.info_["converged"])
print(mse(Y_test, ols), mse(Y_test, model.predict(X_test)))
print(model.score(X_test, Y_test))
```

The two mean squared errors compare predictions on the same rows. Lower
is better. The last number is the joint Gaussian log density per row.
Higher is better. It depends on the fitted covariance as well as the means.

## Interpreting the covariance

```python
sigma = model.F_ @ model.F_.T + np.diag(model.D_)
sd = np.sqrt(np.diag(sigma))
print(sigma / np.outer(sd, sd))
print(model.mem_mb_est_)  # storage of F and D in decimal MB
```

The industry [example](real_world_applications.md) applies this calculation
to 49 portfolios with identical predictors.

## Simulation benchmarks

Run these from a source checkout. The OLS comparison requires only the
package dependencies. It saves each trial in the current directory.

```bash
python benchmarks/compare_ols.py
python benchmarks/compare_ols.py --redraw
pip install statsmodels linearmodels memray
python benchmarks/compare_sur.py --K 5 --N 60 --p 2 --k 1 --memory-backend memray
```

The last script gives all methods the same training and held-out rows.
It compares unpenalized factor GLS at the generating rank, separate
statsmodels OLS regressions with diagonal residual covariance, and
linearmodels SUR with one GLS update and unrestricted covariance.
It reports coefficient root mean squared error and the same Gaussian
negative log likelihood per held-out row for all three methods. Lower
is better on both measures. A single random draw cannot establish which
method usually wins.

The timer covers fitting and extraction of coefficients and dense covariance.
Memray tracks peak live allocations during a separate run of that operation.
It excludes data generation, scoring and coefficient inference. The tracker
does not measure process resident memory. By default tracking is off.
