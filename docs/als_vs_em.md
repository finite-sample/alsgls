# Alternating estimation and EM

Both approaches can fit a system with a few shared shocks and independent
noise in each equation. They differ in what they update.

**Alternating estimation** solves the weighted regression at the current
covariance. It then fits a factor model to the residuals. At fixed diagonal
variances the loadings follow from a singular value decomposition. This
leaves one numerical optimization over the diagonal variances.

**Expectation maximization (EM)** treats the shared shocks as unobserved
variables. Its expectation step computes conditional moments of those shocks
given the residuals. Its maximization step updates parameters using those
moments. The speed of either algorithm depends on the data, starting point,
implementation and stopping criteria. Even with the same objective they can
stop at different solutions.

## Measuring memory

Both algorithms can use a compact covariance representation. At 120
equations and three factors, a full double-precision covariance matrix
occupies 115,200 bytes. The loadings and diagonal together occupy 3,840
bytes. One array of 300 rows of residuals already occupies 288,000 bytes.
Comparing the two representations tells us little about peak memory during
a fit. See [the methods](formal_methods.md) for inference allocations.

The package implements the alternating solver. For runnable comparisons
against separate OLS and unrestricted SUR, see [examples](examples.md).
