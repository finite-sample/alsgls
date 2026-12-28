"""Alternating-least-squares solver for low-rank-plus-diagonal GLS."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy.optimize import minimize

from ._validation import _validate_convergence_params, _validate_gls_inputs
from .lsqr_gls import make_block_design_ops
from .metrics import nll_per_row
from .ops import (
    XB_from_Blist,
    apply_siginv_to_matrix,
    cg_solve,
    siginv_diag,
    stack_B_list,
    unstack_B_vec,
    woodbury_chol,
)

#: Iteration cap for the quasi-Newton Sigma step. It converges in about ten
#: iterations on every case measured; the cap exists so a pathological fit
#: cannot hang.
_SIGMA_MAX_ITER = 200

#: Relative decrease of the profile likelihood below which the Sigma step
#: stops. With a quasi-Newton step this is reached in a handful of iterations,
#: so it can be tight at no real cost.
_SIGMA_TOL = 1e-12


def _lawley_F(R: np.ndarray, D: np.ndarray, k: int) -> np.ndarray:
    """The maximizing ``F`` at fixed ``D``, in closed form.

    For ``S = R^T R / N`` and the top ``k`` eigenpairs ``(Theta, P)`` of
    ``D^{-1/2} S D^{-1/2}``, ``F = D^{1/2} P (Theta - I)^{1/2}`` (Lawley; see
    Lawley and Maxwell 1971, and eq. 8 of Fukasaku et al., arXiv:2402.08181).
    Those eigenvectors are the top ``k`` right singular vectors of
    ``R D^{-1/2} / sqrt(N)`` and the eigenvalues its squared singular values, so
    the step is taken from the ``(N, K)`` residual matrix and no ``K x K``
    covariance matrix is formed. This matches scikit-learn's LAPACK
    factor-analysis solver. R's ``factanal`` instead takes eigenvectors of
    the scaled correlation matrix.

    Args:
        R: Residual matrix, ``(N, K)``.
        D: Diagonal variances, length ``K``.
        k: Factor rank.

    Returns:
        The loadings, ``(K, k)``. Eigenvalues below 1 give zero columns.
    """
    N, K = R.shape
    root_D = np.sqrt(D)
    Z = R / root_D[None, :]
    Z /= np.sqrt(N)
    _, s, Vt = np.linalg.svd(Z, full_matrices=False)
    m = min(k, s.size)
    F = np.zeros((K, k))
    if m > 0:
        gain = np.sqrt(np.maximum(s[:m] ** 2 - 1.0, 0.0))
        F[:, :m] = (root_D[:, None] * Vt[:m].T) * gain[None, :]
    return F


def _sigma_step(
    R: np.ndarray,
    D: np.ndarray,
    k: int,
    d_floor_eff: float,
    *,
    max_iter: int = _SIGMA_MAX_ITER,
    tol: float = _SIGMA_TOL,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    """Fit ``Sigma = F F^T + diag(D)`` to residuals ``R`` by maximum likelihood.

    ``F`` has a closed form at fixed ``D`` (:func:`_lawley_F`), so the problem
    is concentrated to ``D`` alone and solved by L-BFGS-B on ``log D``, boxed
    between the floor and each equation's total residual variance. This is
    what R's ``factanal`` does, and for the reason it gives: alternating the
    two closed forms is a fixed-point iteration that crawls when a diagonal
    variance is small. Measured on bootstrap replicates at ``n = 20`` the
    alternation's per-fit cost had a median of 24 ms but a mean of 142 ms and
    a maximum of 598 ms (11,619 inner iterations); the quasi-Newton step's
    mean is 1.7 ms and its maximum 7 ms, and on the replicate where the
    alternation hit its cap it also found a likelihood 4.6e-4 nats/row better.

    The gradient is the envelope theorem: at the profile, ``F`` is optimal, so
    ``d nll / d D_j`` is the partial at fixed ``F``,
    ``0.5 [(Sigma^{-1})_jj - (Sigma^{-1} S Sigma^{-1})_jj]``, both of which the
    Woodbury kernels give without forming ``K x K``. Verified against finite
    differences to 3.7e-9.

    Args:
        R: Residual matrix, ``(N, K)``.
        D: Starting diagonal variances, length ``K``.
        k: Factor rank.
        d_floor_eff: Smallest permitted variance, already scaled to the data.
        max_iter: Iteration cap for the optimizer.
        tol: Relative decrease of the objective below which it stops.

    Returns:
        The loadings, variances, loss per row and optimizer diagnostics.
    """
    N, K = R.shape
    diag_S = np.sum(R**2, axis=0) / N

    # Solve on residuals standardized to unit variance, as factanal does on a
    # correlation matrix, and map back. diag(1/sd) Sigma diag(1/sd) is
    # (F/sd)(F/sd)^T + diag(D/sd^2), so the structure survives, and the
    # standardized problem is the same problem at every scale of Y. That is
    # what makes the fit scale-equivariant: the optimiser's stopping rules are
    # not scale-free (L-BFGS-B's ftol is relative to max(|f|, 1), and the NLL
    # shifts by K log s under Y -> sY), and on a flat likelihood a different
    # stopping point is a different local optimum.
    sd = np.sqrt(np.maximum(diag_S, d_floor_eff))
    Rs = R / sd[None, :]
    floor_s = d_floor_eff / sd**2
    log_lo = np.log(floor_s)
    # A unique variance cannot exceed the equation's total variance (1 after
    # standardizing); the tiny slack keeps the closed form off an exact
    # zero-loading corner.
    log_hi = np.full(K, np.log1p(1e-9))
    z0 = np.clip(np.log(np.asarray(D, dtype=float) / sd**2), log_lo, log_hi)

    def objective(z: np.ndarray) -> tuple[float, np.ndarray]:
        D_z = np.exp(z)
        F_z = _lawley_F(Rs, D_z, k)
        Dinv, C_chol = woodbury_chol(F_z, D_z)
        RSinv = apply_siginv_to_matrix(Rs, F_z, D_z, Dinv=Dinv, C_chol=C_chol)
        nll = 0.5 * (
            float(np.sum(RSinv * Rs)) / N
            + float(np.sum(np.log(D_z)))
            + 2.0 * float(np.sum(np.log(np.diag(C_chol))))
        )
        grad_D = 0.5 * (siginv_diag(F_z, Dinv, C_chol) - np.sum(RSinv**2, axis=0) / N)
        return nll, grad_D * D_z  # chain rule for log D

    res = minimize(
        objective,
        z0,
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(log_lo, log_hi, strict=True)),
        # Near a quadratic minimum the gradient scales with the square
        # root of the objective gap. A tighter test can exhaust the line
        # search on an unchanged warm start.
        options={"maxiter": max_iter, "ftol": tol, "gtol": np.sqrt(tol)},
    )
    # A warm start can be stationary to numerical precision while the line
    # search cannot resolve another decrease. Check the box constraints too.
    projected = res.x - np.clip(res.x - res.jac, log_lo, log_hi)
    grad_norm = float(np.max(np.abs(projected)))
    D_out = np.exp(res.x) * sd**2
    F_out = _lawley_F(R, D_out, k)
    return (
        F_out,
        D_out,
        float(nll_per_row(R, F_out, D_out)),
        {
            "iterations": int(res.nit),
            "success": bool(res.success),
            "projected_gradient": grad_norm,
            "message": str(res.message),
        },
    )


def als_gls(
    Xs: list[np.ndarray],
    Y: np.ndarray,
    k: int,
    lam_B: float = 1e-3,
    sweeps: int = 100,
    d_floor: float = 1e-8,
    cg_maxit: int = 800,
    cg_tol: float = 3e-7,
    *,
    rel_tol: float = 1e-6,
    init_D: np.ndarray | None = None,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, float, dict[str, Any]]:
    """Alternating GLS with a low-rank-plus-diagonal covariance.

    Alternates a matrix-free conjugate-gradient solve for the coefficients
    with numerical optimization of the profile likelihood for the diagonal
    variances. The loadings have a closed form at fixed diagonal variances.

    Args:
        Xs: One design matrix per equation, each ``(N, p_j)``. The equations may
            have different numbers of regressors.
        Y: Responses, ``(N, K)``, one column per equation.
        k: Rank of the latent factor block. The covariance is modeled as
            ``F F^T + D`` with ``F`` of shape ``(K, k)``, so ``k`` controls how
            much cross-equation dependence is shared; ``k << K`` is the point.
        lam_B: Ridge penalty on the coefficients ``beta``, expressed relative to
            the mean initial residual variance rather than in absolute units. An
            absolute penalty would make the fit depend on the units of ``Y``:
            ``X' Sigma^-1 X`` scales as ``1/s^2`` under ``Y -> sY`` while a fixed
            ``lam_B`` does not, so at ``lam_B = 1e-3`` scaling ``Y`` by ``1e4``
            moved every coefficient by 100%. Dividing by the variance scale makes
            the penalty transform correctly under common rescaling. Changing units
            for just one outcome can change the regularization for all equations.
        sweeps: Maximum number of alternating passes over ``beta`` and ``Sigma``.
        d_floor: Floor on each diagonal variance, as a fraction of the mean
            initial residual variance rather than an absolute variance, for the
            same reason ``lam_B`` is relative: the true ``D`` scales as ``s^2``
            under ``Y -> sY``, so an absolute floor binds on every entry once
            ``Y`` is small enough.
        cg_maxit: Iteration cap for the conjugate-gradient solve in the beta step.
        cg_tol: Relative residual tolerance for that solve.
        rel_tol: Relative decrease in the normalized penalized loss below which the
            sweeps stop early.
        init_D: Starting diagonal variances for the first Sigma step, length
            ``K``. Defaults to the residual variances of the initial fit. A
            bootstrap replicate passes the parent fit's ``D`` here: the
            replicate's answer is close to the parent's, so starting from it
            skips most of the inner alternation. Only ``D`` is needed, because
            the Sigma step recomputes ``F`` from ``D`` in closed form.

    Returns:
        Coefficients, loadings, diagonal variances, storage in MB for F and D
        and diagnostics. ``objective_trace`` includes the coefficient penalty.
        ``nll_trace`` and ``nll_beta_trace`` are unpenalized losses per row.
        ``cg`` describes the final coefficient solve. ``sigma_steps`` records
        the optimizer status at each covariance step. ``converged`` requires
        the outer stopping criterion and successful final solves.
        ``floor_dominated`` lists zero-based columns with more observations
        than predictors whose OLS residual mean square is below the shared
        variance floor ``d_floor_eff``.

    Raises:
        ValueError: If an argument is outside its domain, if ``Xs`` or ``Y``
            holds a non-finite entry, or if their shapes disagree.
        np.linalg.LinAlgError: If a Cholesky factorisation of the Woodbury
            core fails, which means the current Sigma is not positive definite.
    """
    # ----------------------------
    # Input validation
    # ----------------------------
    Xs, Y, k, lam_B = _validate_gls_inputs(Xs, Y, k, lam_B=lam_B)
    _validate_convergence_params(
        sweeps=sweeps, rel_tol=rel_tol, cg_maxit=cg_maxit, cg_tol=cg_tol
    )
    if (
        not isinstance(d_floor, (int, float))
        or isinstance(d_floor, bool)
        or not np.isfinite(d_floor)
        or d_floor <= 0
    ):
        raise ValueError(
            f"d_floor must be a positive finite number, got {d_floor}. "
            "Try d_floor=1e-8 (a fraction of the residual variance)."
        )
    d_floor = float(d_floor)
    N, K = Y.shape

    p_list = [X.shape[1] for X in Xs]

    # ----------------------------
    # Initialization
    # ----------------------------
    # The variance scale that d_floor and lam_B are expressed relative to. Fixed
    # once from the OLS residuals so it cannot drift between sweeps.
    ols_R = Y - XB_from_Blist(
        Xs,
        [np.linalg.lstsq(X, Y[:, [j]], rcond=None)[0] for j, X in enumerate(Xs)],
    )
    var_ref = float(np.mean(np.var(ols_R, axis=0)))
    if not np.isfinite(var_ref) or var_ref <= 0.0:
        var_ref = 1.0
    d_floor_eff = d_floor * var_ref
    lam_B_eff = lam_B / var_ref
    if d_floor_eff <= 0 or not np.isfinite(d_floor_eff + lam_B_eff):
        raise ValueError("Variance scale out of range. Rescale your responses.")

    # Per-equation ridge/OLS for B.
    #
    # This solve uses the nominal lam_B, not lam_B_eff. An OLS ridge objective
    # ||Y - XB||^2 + lam ||B||^2 scales uniformly under Y -> sY, so B -> sB for
    # any fixed lam; a GLS ridge (Y - XB)' Sigma^-1 (Y - XB) + lam ||B||^2 has a
    # dimensionless first term and needs lam -> lam / s^2. The two penalties
    # have the same relative strength when lam_ols = lam_gls * var_ref, and
    # lam_B_eff * var_ref is lam_B. Using lam_B_eff here made the starting
    # point scale-dependent, which the previous fixed-point Sigma step was too
    # forgiving to expose and the quasi-Newton one is not.
    B = []
    for j, X in enumerate(Xs):
        p = X.shape[1]
        XtX = X.T @ X + lam_B * np.eye(p)
        Xty = X.T @ Y[:, [j]]
        try:
            B.append(np.linalg.solve(XtX, Xty))
        except np.linalg.LinAlgError as exc:
            # lam_B used to be floored at 1e-3 by a falsy-zero bug, so a
            # rank-deficient design was quietly ridged into solvability. Now
            # that lam_B = 0 means zero, say what happened rather than letting
            # a bare "Singular matrix" out -- and do not silently substitute a
            # pseudo-inverse, which would be the same kind of quiet
            # substitution that hid this in the first place.
            msg = f"Equation {j} has a singular X'X" + (
                " and lam_B is 0, so there is nothing to regularize it. "
                "Drop the collinear columns or pass lam_B > 0."
                if lam_B == 0
                else f" even with lam_B={lam_B}. Drop the collinear columns."
            )
            raise np.linalg.LinAlgError(msg) from exc

    R = Y - XB_from_Blist(Xs, B)

    # ----------------------------
    # Traces & baseline
    # ----------------------------
    if init_D is None:
        D0 = np.maximum(np.var(R, axis=0), d_floor_eff)
    else:
        D0 = np.asarray(init_D, dtype=float)
        if D0.shape != (K,):
            raise ValueError(f"init_D must have shape ({K},), got {D0.shape}")
        if not np.isfinite(D0).all() or (D0 <= 0).any():
            raise ValueError("init_D must be finite and strictly positive")
        D0 = np.maximum(D0, d_floor_eff)
    F, D, loss, initial_step = _sigma_step(R, D0, k, d_floor_eff)
    initial_step["accepted"] = True
    sigma_steps = [initial_step]

    def objective(loss, coefficients):
        return loss + lam_B_eff * sum(float(np.sum(b**2)) for b in coefficients) / (
            2 * N
        )

    nll_trace = [loss]
    objective_trace = [objective(loss, B)]
    nll_beta_trace: list[float] = []
    reached_tolerance = False
    cg_info = None

    X_dot, X_Tdot = make_block_design_ops(Xs)
    # Only the covariance weights change across sweeps.
    norms = np.concatenate([np.sum(X * X, axis=0) for X in Xs])

    def solve_beta(F, D, initial):
        Dinv, C_chol = woodbury_chol(F, D)
        weights = np.repeat(siginv_diag(F, Dinv, C_chol), p_list)
        diagonal = np.maximum(weights * norms + lam_B_eff, np.finfo(float).tiny)

        def weighted_projection(M):
            S = apply_siginv_to_matrix(M, F, D, Dinv=Dinv, C_chol=C_chol)
            return X_Tdot(S)

        def A_mv(bvec):
            return weighted_projection(X_dot(bvec)) + lam_B_eff * bvec

        rhs = weighted_projection(Y)
        bvec, info = cg_solve(
            A_mv,
            rhs,
            x0=stack_B_list(initial),
            maxit=cg_maxit,
            tol=cg_tol,
            M_pre=lambda v: v / diagonal,
        )
        # Compare the same objective the normal equations minimize. Use the
        # quadratic difference to avoid subtracting two large log determinants.
        previous = stack_B_list(initial)
        delta = bvec - previous
        change = float(delta @ (A_mv(bvec + previous) - 2 * rhs))
        info["accepted"] = change <= 0
        if change > 0:
            bvec = previous
            info["residual"] = float(np.linalg.norm(rhs - A_mv(bvec)))
            info["converged"] = bool(info["residual"] <= cg_tol * np.linalg.norm(rhs))
        return unstack_B_vec(bvec, p_list), info

    for sweep in range(sweeps):
        B, beta_step = solve_beta(F, D, B)
        updated = Y - XB_from_Blist(Xs, B)
        unchanged = beta_step["iterations"] == 0 and np.array_equal(updated, R)
        R = updated
        loss = float(nll_per_row(R, F, D))
        nll_beta_trace.append(loss)
        last = sigma_steps[-1]
        if unchanged and last["success"] and last["accepted"]:
            # No coefficients moved, so this is the same optimization problem.
            step = {**last, "iterations": 0, "message": "Unchanged residuals"}
        else:
            F_try, D_try, candidate, step = _sigma_step(R, D, k, d_floor_eff)
            step["accepted"] = candidate <= loss
            if step["accepted"]:
                F, D, loss = F_try, D_try, candidate
        sigma_steps.append(step)
        nll_trace.append(loss)
        previous = objective_trace[-1]
        current = objective(loss, B)
        objective_trace.append(current)
        # A change of response units adds K log(scale) to the reported NLL.
        scale = max(1.0, abs(previous - 0.5 * K * np.log(var_ref)))
        small_step = (
            previous - current <= rel_tol * scale
            and beta_step["converged"]
            and step["success"]
        )
        if small_step or sweep + 1 == sweeps:
            # The covariance changed since the last coefficient update.
            # Keep iterating if solving at the new weights changes the
            # objective by more than the outer stopping tolerance.
            B, cg_info = solve_beta(F, D, B)
            nll_trace[-1] = float(nll_per_row(Y - XB_from_Blist(Xs, B), F, D))
            objective_trace[-1] = objective(nll_trace[-1], B)
            if (
                small_step
                and previous - objective_trace[-1] <= rel_tol * scale
                and cg_info["converged"]
            ):
                reached_tolerance = True
                break

    # Even total fitted noise (factor plus diagonal) must exceed this floor.
    # Comparing with the full OLS residual second moment avoids flagging an
    # ordinary small uniqueness in an otherwise well-explained factor model.
    # With no residual degrees of freedom OLS can interpolate by construction.
    floor_dominated = np.flatnonzero(
        (np.asarray(p_list) < N) & (np.mean(ols_R**2, axis=0) < d_floor_eff)
    )
    if floor_dominated.size:
        warnings.warn(
            f"The shared variance floor ({d_floor_eff:.6g}) exceeds the OLS "
            "residual mean square for outcome columns "
            f"{floor_dominated.tolist()} (zero-based). Standard errors may be "
            "inflated even after convergence. Check outcome units and refit "
            "on comparable scales.",
            RuntimeWarning,
            stacklevel=2,
        )

    info = {
        "p_list": p_list,
        "cg": cg_info,
        "converged": reached_tolerance,
        "objective_trace": objective_trace,
        "nll_trace": nll_trace,
        "nll_beta_trace": nll_beta_trace,
        "sigma_iters": [s["iterations"] for s in sigma_steps],
        "sigma_steps": sigma_steps,
        "var_ref": var_ref,
        "d_floor_eff": d_floor_eff,
        "floor_dominated": floor_dominated.tolist(),
        "lam_B_eff": lam_B_eff,
    }
    return B, F, D, (F.nbytes + D.nbytes) / 1e6, info
