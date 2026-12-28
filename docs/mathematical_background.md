# Mathematical background

Suppose we measure $K$ outcomes on each of $N$ independent observations.
Equation $j$ has its own predictors $X_j$ and coefficients $\beta_j$.
We require the errors to have mean zero given the full set of predictors.
Outcomes on the same row may share a shock.

$$
y_j=X_j\beta_j+\varepsilon_j,\qquad
\Sigma=FF^T+\operatorname{diag}(d).
$$

Each row of $F$ describes one equation's exposure to $k$ shared shocks.
The positive entries of $d$ are the variances of equation-specific noise.
Two equations have larger positive covariance when their exposures point in
similar directions.

## Where the gain comes from

A large residual in one regression tells us something about the residuals in
the others. GLS uses this information by weighting the vector of residuals
with $\Sigma^{-1}$. With different predictors, the information can
distinguish variation due to a shared shock from variation due to a predictor.

When all equations use the same full-rank matrix $X$, the unpenalized
coefficient equations simplify to $X^T(Y-XB)\Sigma^{-1}=0$.
Multiply on the right by $\Sigma$ to recover the separate OLS equations.
Even strong residual correlations leave the slope estimates unchanged.

## Estimating the weights

Start with separate regressions. Fit a low-rank covariance to the residuals,
solve the weighted regressions and repeat. The Woodbury identity reduces
the inverse operation to diagonal scaling and a solve with $k$ rows and
columns. Estimating the weights can cost more precision than it saves,
especially with weak correlations and small samples. The [simulation](index.md)
compares the fitted estimator with OLS and GLS using known weights.

See [formal methods](formal_methods.md) for the penalized objective,
stopping rules, uncertainty estimates and assumptions.
