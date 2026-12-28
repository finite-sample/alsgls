# Formal Methods

This document provides rigorous mathematical foundations for the ALS-GLS algorithm.

## 1. Problem Setup

### Model Specification

Consider a system of K regression equations:

$$
y_j = X_j \beta_j + \varepsilon_j, \quad j = 1, \ldots, K
$$

Stacking row-wise across equations for each observation $i$:

$$
y_i = (y_{i1}, \ldots, y_{iK})^T \in \mathbb{R}^K
$$

Equation $j$ has a design $X_j$ with $N$ rows and $p_j$ columns.
Write $\hat Y=[X_1\beta_1,\ldots,X_K\beta_K]$ and $E=Y-\hat Y$.
For the coefficient calculation, stack columns of $Y$ end to end.
With $Z=\operatorname{blockdiag}(X_1,\ldots,X_K)$, the stacked mean
is $Z\beta$ and the error covariance is $\Sigma\otimes I_N$.

### Error Distribution

Errors follow a matrix-normal distribution:

$$
\text{vec}(E^T) \sim \mathcal{N}(0, I_N \otimes \Sigma)
$$

Equivalently, rows of $E$ are i.i.d.:

$$
\varepsilon_i \sim \mathcal{N}(0, \Sigma), \quad i = 1, \ldots, N
$$

### Low-Rank Covariance Structure

**Assumption (Factor Model):** The covariance admits a low-rank plus diagonal decomposition:

$$
\Sigma = F F^T + D
$$

where:
- $F \in \mathbb{R}^{K \times k}$: factor loadings matrix with $k \ll K$
- $D = \text{diag}(d_1, \ldots, d_K)$: diagonal idiosyncratic variances with $d_j > 0$

The factor representation stores $Kk+K$ numbers. An orthogonal rotation
of $F$ leaves the covariance unchanged, so a regular rank-$k$ model uses
$Kk+K-k(k-1)/2$ free covariance parameters. The count must fit within
$K(K+1)/2$. Passing that check alone does not establish identification.

## 2. Optimization Problem

### Negative Log-Likelihood

The NLL for the model is:

$$
\mathcal{L}(\beta, F, D) = \frac{N}{2} \left[ K \log(2\pi) + \log |\Sigma| + \text{tr}(\Sigma^{-1} S) \right]
$$

where $S = \frac{1}{N} \sum_{i=1}^N r_i r_i^T$ is the sample covariance of residuals $r_i = y_i - \hat y_i$.

**Per-observation NLL** (used in the code):

$$
\ell(\beta, F, D) = \frac{1}{2} \left[ K \log(2\pi) + \log |\Sigma| + \text{tr}(\Sigma^{-1} S) \right]
$$

### Equivalent Formulations

Using $R = Y - \hat{Y}$ as the $N \times K$ residual matrix:

$$
\text{tr}(\Sigma^{-1} S) = \frac{1}{N} \text{tr}(R^T R \Sigma^{-1}) = \frac{1}{N} \sum_{i,j} (R \Sigma^{-1})_{ij} R_{ij}
$$

---

## 3. Woodbury Matrix Identity

### Statement

For invertible $A$ and appropriately sized $U, C, V$:

$$
(A + UCV)^{-1} = A^{-1} - A^{-1} U (C^{-1} + V A^{-1} U)^{-1} V A^{-1}
$$

### Application to Factor Covariance

With $A = D$, $U = F$, $C = I_k$, $V = F^T$:

$$
\Sigma^{-1} = (FF^T + D)^{-1} = D^{-1} - D^{-1} F (I_k + F^T D^{-1} F)^{-1} F^T D^{-1}
$$

**Proof sketch:** Verify by direct multiplication $\Sigma \Sigma^{-1} = I_K$. □

### Computational Benefit

| Operation | Dense | Woodbury |
|-----------|-------|----------|
| Inversion | $O(K^3)$ | $O(k^3 + K k^2)$ |
| Storage | $O(K^2)$ | $O(Kk)$ |

---

## 4. Determinant Lemma

### Statement

$$
|\Sigma| = |FF^T + D| = |D| \cdot |I_k + F^T D^{-1} F|
$$

### Proof

Using the matrix determinant lemma for $|A + UCV| = |C| |A| |C^{-1} + VA^{-1}U|$:

$$
|FF^T + D| = |I_k|^{-1} |D| |I_k + F^T D^{-1} F| = |D| |I_k + F^T D^{-1} F|
$$

### Log-Determinant Computation

For numerical stability, compute via Cholesky factorization:

$$
\log |\Sigma| = \sum_{j=1}^K \log d_j + 2 \sum_{i=1}^k \log L_{ii}
$$

where $L$ is the Cholesky factor of $C = I_k + F^T D^{-1} F$.

---

## 5. Estimation

Write $v$ for the average across equations of the initial OLS residual
variances. The solver fixes $\lambda=\text{lam_B}/v$ and a lower bound
$d_{\min}=v\,\text{d_floor}$ before alternating. It uses $v=1$ if the
empirical scale vanishes. With positive $v$, multiplying every response by
$s$ multiplies the bound by $s^2$ and divides the penalty by $s^2$. A
change in just one equation changes both quantities for the entire system.
If the bound exceeds even the OLS residual mean square in another equation,
the model cannot represent that equation's OLS residual variance. The
solver warns for such equations when $N>p_j$.

To fit in prespecified modeling units, divide response $j$ by $s_j>0$.
Let $Q$ be diagonal with $s_j$ repeated once per coefficient of equation
$j$. Report $Q\hat\beta$ and $Q\widehat{\mathrm{Cov}}(\hat\beta)Q^T$
in the original units. This transforms the fit computed in modeling units,
including the choice of ridge penalty and floor made on that scale.

The objective per row is

$$
J = \ell + \frac{\lambda}{2N}\beta^T\beta.
$$

Let $W=\Sigma^{-1}\otimes I_N$, $G=Z^TWZ$, $H=(G+\lambda I)^{-1}$,
and $y=\operatorname{vec}(Y)$ in equation order. At fixed covariance,
the coefficient equations are

$$
(G+\lambda I)\beta=Z^TWy.
$$

Conjugate gradients use matrix products with $Z$ and $W$ without building
the stacked matrices. The solver accepts a new coefficient vector if the
change in the penalized quadratic is nonpositive. At fixed $\beta$ the
penalty is constant.

For residuals $R$ and fixed diagonal $D$, take the leading $k$ right singular
vectors $P$ of $R D^{-1/2}/\sqrt N$ with singular values $s_j$. The loadings

$$
F=D^{1/2}P\,\operatorname{diag}\left(\sqrt{\max(s_j^2-1,0)}\right)
$$

minimize the conditional negative log likelihood. Substituting this solution
leaves a numerical optimization over the log diagonal variances. L-BFGS-B
uses the partial derivative at the optimizing loadings,

$$
\frac{\partial\ell}{\partial\log d_j}
=\tfrac12 d_j [\Sigma^{-1}-\Sigma^{-1} S \Sigma^{-1}]_{jj}.
$$

The calculation standardizes each residual column by its own scale $a_j$,
the square root of the larger of $S_{jj}$ and $d_{\min}$. Equation $j$ then
has lower bound $d_{\min}/a_j^2$ on its standardized variance. The reported
likelihood and inverse both use the returned positive diagonal.

## 6. What convergence means

The covariance step compares the proposed loss with the loss immediately
after the coefficient step. Both acceptance checks therefore target the
same $J$. In exact arithmetic accepted updates cannot increase $J$. A
positive variance floor bounds the log determinant below, so a decreasing
sequence of objective values has a limit. This argument gives no guarantee
of a stationary parameter vector or a global optimum.

The stopping tolerance is `rel_tol` times
$\max(1,|J_{\rm previous}-K\log(v)/2|)$. The subtraction removes the
additive shift in the log likelihood when all responses change units.
The solver checks the change again after solving the coefficient equations
at the returned covariance. `info["converged"]` also requires successful
covariance optimization and a sufficiently small coefficient residual.
A fixed-rank fit returns its best iterate at the budget limit. Inspect
`sigma_steps` for optimizer messages and projected gradients, and `cg`
for the final residual norm. `objective_trace` records $J$ and `nll_trace`
records $\ell$.

## 7. Sampling variation

The following calculations assume independent rows, a correctly specified
conditional mean and a nonsingular penalized normal matrix. Treat the
selected rank and effective penalty as fixed. At fixed weights the
coefficient estimate is $Ay$ with $A=HZ^TW$. If response noise has
covariance $C$, its sampling covariance is $ACA^T$. When $C=W^{-1}$
this reduces to $HGH$. Only at zero ridge does this reduce further to $H$.

The plug-in estimate uses the fitted weights in $A$. To allow for fitting
the regressions it estimates the noise as
$C=(L\hat\Sigma L)\otimes I_N$ with
$L_{jj}=\sqrt{N/(N-p_j)}$. This degrees-of-freedom adjustment is an
approximation, particularly for ridge. With equal predictor counts it
multiplies the covariance by a common scalar. With unequal counts it changes
the noise matrix while preserving the weights that produced the estimate.

The default Kackar-Harville adjustment approximates the extra variability
from estimating those weights. For covariance parameters $\theta_i$ write
$S_i=\partial\Sigma/\partial\theta_i$ and $V_i=S_i\otimes I_N$. Differentiating
the linear map at fixed penalty gives

$$
A_i=-H Z^T W V_i W(I-ZA).
$$

With expected Gaussian information
$\mathcal I_{ij}=(N/2)\operatorname{tr}(\Sigma^{-1}S_i\Sigma^{-1}S_j)$,
the approximation adds

$$
\sum_{i,j}(\mathcal I^+)_{ij}\, A_i C A_j^T.
$$

The implementation rescales the derivative directions before taking a
generalized inverse on the estimable subspace. Directions that merely
rotate the factors leave $\Sigma$ unchanged. The formula measures local
sensitivity on centered errors. It omits changes in the shrinkage bias,
selection of the penalty and rank, and higher-order terms. The approximation
can be poor near a variance boundary.

Coefficient and pointwise prediction intervals use a Student t reference
with $NK-\sum_j p_j$ degrees of freedom. This reference is approximate.
A prediction interval for a new observation also includes the corresponding
fitted residual variance. None of these intervals allows for serial correlation.

### Bootstrap inference

Each draw refits coefficients, loadings and diagonal variances at the
selected rank. The parametric scheme draws Gaussian errors, the wild scheme
flips signs by row, and residual resampling draws entire residual rows.
All preserve the equation grouping and assume independent rows.
The bootstrap uses the same plug-in formula for the parent and every draw.
For each coefficient compute $t_b^*=(\hat\beta_b-\hat\beta)/s_b$.
The interval endpoints are $\hat\beta-q_{1-\alpha/2}s$ and
$\hat\beta-q_{\alpha/2}s$, where $q$ denotes quantiles of those simulated
statistics and $s$ is the parent plug-in standard error. The bootstrap
standard error `bse` is the spread of the refitted coefficients.
For a two-sided test against zero the p-value is
$(1+\#\{|t_b^*|\geq|\hat\beta/s|\})/(B+1)$.

In the four-equation Gaussian experiment in `tests/test_standard_errors.py`,
we ran 100 independent datasets of 20 rows with 99 parametric draws each.
The nominal 95% intervals for the first coefficient of each equation covered
the truth 89, 93, 94 and 92 times. The four zero coefficients saw 4, 2, 6
and 6 rejections at 5%. All parent fits and 9,881 of 9,900 draws converged.
Every draw was retained. With only 100 independent trials per coefficient,
a coverage rate near 95% has a simulation standard error of about two
percentage points. These results do not establish general calibration.

## 8. Storage and computation

The Woodbury representation stores $K(k+1)$ numbers. Applying the weights
also uses residual arrays of size $N K$. The reduced singular value
decomposition computes all $\min(N,K)$ singular vectors before truncation.
Inference can be much larger. With $r=K(k+1)$ covariance parameters, the
derivative array alone contains $rK^2$ numbers and the information matrix
contains $r^2$. At $K=120$ and $k=3$, these arrays use about 55.3 MB and
1.84 MB in double precision. Neither number measures peak memory.

## 9. Rank selection

The parameter-count bound is $(K-k)^2\ge K+k$. For eligible, converged fits
the reported criterion is

$$
\operatorname{BIC}(k)=2N\ell(k)+
\left[\sum_j p_j + Kk+K-k(k-1)/2\right]\log N.
$$

This uses the unpenalized likelihood at the returned coefficients. With
ridge or at a boundary, treat the parameter count as a model comparison
heuristic. Cross-validation averages held-out negative log likelihood with
weights proportional to fold size. A rank must converge on every fold.
The reported spread is a weighted standard deviation of fold means.

Overfitting the covariance can reduce precision. A misspecified covariance
can also distort intervals even when the conditional mean is right.
Compare against independent regressions on the outcome of interest.
The rank search begins at one factor and does not include that baseline.

## References

- Woodbury, M. A. (1950). Inverting modified matrices. Memorandum Report 42.
- Zellner, A. (1962). An efficient method of estimating seemingly unrelated regressions. JASA.
