"""First-order adjustment for estimating the equation covariance.

With weights and ridge held fixed, let A map the stacked responses to the
coefficients. The plug-in variance is A C A' for estimated noise C. The
Kackar-Harville term adds the variance from changing A on centered errors,
using the expected Gaussian information for the covariance parameters.

The correction is local. It omits shrinkage bias, rank selection, changes
in the effective penalty and higher-order effects. Small samples, near-zero
variances and redundant factors can make the approximation unreliable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .ops import GramBlocks, assemble_blocks, df_rescaled, gram_blocks

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "covariance_information",
    "kh_correction",
    "lambda_from_derivatives",
    "sigma_derivatives",
]


def sigma_derivatives(F: np.ndarray) -> np.ndarray:
    """``dSigma/dtheta`` for ``theta = (vec F, D)``, stacked as ``(r, K, K)``.

    ``dSigma/dF_ab = e_a f_b' + f_b e_a'`` and ``dSigma/dD_a = e_a e_a'``.
    ``vec F`` is column-major, so index ``b*K + a`` is ``F[a, b]`` and the
    last ``K`` entries are ``D``. Only ``F`` enters; ``D`` is not needed
    because its derivative does not depend on its value.

    Args:
        F: Factor loadings, ``(K, k)``.

    Returns:
        The stacked derivatives, ``(K*k + K, K, K)``.
    """
    K, k = F.shape
    out = np.zeros((K * k + K, K, K))
    for b in range(k):
        for a in range(K):
            i = b * K + a
            out[i, a, :] += F[:, b]
            out[i, :, a] += F[:, b]
    for a in range(K):
        out[K * k + a, a, a] = 1.0
    return out


def covariance_information(Sigma: np.ndarray, dS: np.ndarray, n: int) -> np.ndarray:
    """Expected Fisher information for ``theta`` under ``y ~ N(., Sigma (x) I_n)``.

    ``I_ij = (n / 2) tr(Sigma^-1 dSigma_i Sigma^-1 dSigma_j)``, the standard
    result for Gaussian covariance parameters, with the ``n`` because each of
    the ``n`` rows contributes independently. Takes ``Sigma`` and its
    derivatives rather than ``(F, D)`` so the same code serves any
    parameterization; the tests use it with an unstructured ``Sigma``.

    Args:
        Sigma: The ``K x K`` covariance.
        dS: Stacked derivatives ``(r, K, K)``.
        n: Number of rows.

    Returns:
        The ``(r, r)`` information matrix.
    """
    Sinv = np.linalg.inv(Sigma)
    r, K, _ = dS.shape
    # A_i = Sigma^-1 dSigma_i, batched. tr(A_i A_j) = <vec A_i, vec A_j'>, so the
    # whole r x r matrix is one (r, K^2) @ (K^2, r) product. Written as matmuls
    # rather than einsum: an unoptimised einsum here cost eleven seconds at K=60.
    A = Sinv @ dS
    A_flat = A.reshape(r, K * K)
    At_flat = A.transpose(0, 2, 1).reshape(r, K * K)
    return 0.5 * n * (A_flat @ At_flat.T)


def _pinv_rank(info: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Eigen-decompose a symmetric PSD matrix and invert its top ``rank`` eigenvalues.

    Returns the inverse eigenvalues and eigenvectors, so callers can use the
    factored form ``W = V diag(w) V'`` directly.

    Args:
        info: Symmetric positive semi-definite matrix.
        rank: Number of eigenvalues to keep.

    Returns:
        ``(w, V)`` with ``w`` of length ``rank`` and ``V`` of shape ``(r, rank)``.
    """
    vals, vecs = np.linalg.eigh(info)
    order = np.argsort(vals)[::-1][:rank]
    # At a boundary the fitted rank can be lower than the requested rank.
    keep = order[vals[order] > np.finfo(float).eps * info.shape[0] * vals[-1]]
    return 1.0 / vals[keep], vecs[:, keep]


def lambda_from_derivatives(
    Xs: Sequence[np.ndarray],
    Sigma: np.ndarray,
    dS: np.ndarray,
    *,
    rank: int | None = None,
    lam_B: float = 0.0,
    gram: GramBlocks | None = None,
    noise: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(Phi, Lambda)`` for any covariance parameterization given its derivatives.

    For unpenalized GLS with matching weights and noise, write
    ``W = sum_s w_s v_s v_s'`` and ``Delta_s = sum_i v_si dSigma_i``,

        sum_ij W_ij Q_ij        = X'(Sigma^-1 T Sigma^-1 (x) I) X,
                                  T = sum_s w_s Delta_s Sigma^-1 Delta_s
        sum_ij W_ij P_i Phi P_j = sum_s w_s Ptilde_s Phi Ptilde_s,
                                  Ptilde_s = -X'(Sigma^-1 Delta_s Sigma^-1 (x) I) X

    so the ``r^2`` double sum becomes ``r`` block assemblies. The brute-force
    double loop is kept in the tests as the reference.

    Args:
        Xs: One design matrix per equation.
        Sigma: The ``K x K`` covariance.
        dS: Stacked derivatives ``(r, K, K)``.
        rank: Rank of the information matrix, if it is singular by
            construction. Defaults to full rank.
        lam_B: Ridge added to the GLS normal matrix, as the fit used it.
        gram: Output of :func:`alsgls.ops.gram_blocks`, if already computed.
        noise: Equation noise covariance for sampling variation. Defaults to Sigma.

    Returns:
        ``Phi`` and ``Lambda``, both ``(p_total, p_total)``.
    """
    n = Xs[0].shape[0]
    if gram is None:
        gram = gram_blocks(Xs)

    Sinv = np.linalg.inv(Sigma)
    normal = assemble_blocks(Sinv, gram)
    H = np.linalg.inv(normal + lam_B * np.eye(normal.shape[0]))
    noise_weight = Sinv if noise is None else Sinv @ noise @ Sinv
    middle = normal if noise is None else assemble_blocks(noise_weight, gram)
    Phi = H if noise is None and lam_B == 0 else H @ middle @ H.T
    if not len(dS):
        return Phi, np.zeros_like(Phi)

    info = covariance_information(Sigma, dS, n)
    # Loadings have response units and diagonal variances have squared
    # units. Normalize before deciding which directions are numerically zero.
    scales = np.sqrt(np.maximum(np.diag(info), 0.0))
    scales[scales == 0] = 1.0
    w, V = _pinv_rank(
        info / np.outer(scales, scales), dS.shape[0] if rank is None else rank
    )
    V = V / scales[:, None]

    r, K, _ = dS.shape
    kept = w.size

    # Delta_s = sum_i V[i, s] dSigma_i, one K x K matrix per kept eigenvector.
    Delta = (V.T @ dS.reshape(r, K * K)).reshape(kept, K, K)

    # For A = H X' W, the sensitivity of the fitted linear map is
    # dA = -H X' W dSigma W (I - X A). Expand dA noise dA' in blocks
    # to avoid materializing the stacked design or the residual maker.
    B = (w[:, None, None] * Delta) @ noise_weight
    T = B.transpose(1, 0, 2).reshape(K, kept * K) @ Delta.reshape(kept * K, K)
    correction = assemble_blocks(Sinv @ T @ Sinv, gram)
    for weight, change in zip(w, Delta, strict=True):
        P = assemble_blocks(Sinv @ change @ Sinv, gram)
        cross = (
            P if noise is None else assemble_blocks(Sinv @ change @ noise_weight, gram)
        )
        projected = cross @ H.T @ P
        correction += weight * (P @ Phi @ P - projected - projected.T)

    extra = H @ correction @ H.T
    return Phi, (extra + extra.T) / 2


def coefficient_covariance(
    Xs: Sequence[np.ndarray],
    F: np.ndarray,
    D: np.ndarray,
    n: int,
    lam_B_eff: float,
    method: str,
) -> np.ndarray:
    """Evaluate sampling variance at the weights used to fit the coefficients.

    Args:
        Xs: Training designs.
        F: Loadings.
        D: Independent variances.
        n: Number of independent rows.
        lam_B_eff: Effective coefficient penalty held fixed for inference.
        method: Plug-in ("plugin") or first-order correction ("kh").

    Returns:
        Fixed-weight sampling covariance with the optional first-order term.

    Raises:
        ValueError: If the covariance method is unknown.
    """
    if method not in ("kh", "plugin"):
        raise ValueError(f"method must be one of ('kh', 'plugin'), got {method!r}")
    widths = [X.shape[1] for X in Xs]
    Fc, Dc = df_rescaled(F, D, n, widths)
    Sigma = F @ F.T + np.diag(D)
    # In balanced systems the rescale is scalar. Apply it after the solve.
    balanced = len(set(widths)) == 1
    noise = None if balanced else Fc @ Fc.T + np.diag(Dc)
    k = F.shape[1]
    derivatives = sigma_derivatives(F) if method == "kh" else np.empty((0, 0, 0))
    Phi, extra = lambda_from_derivatives(
        Xs,
        Sigma,
        derivatives,
        rank=len(derivatives) - k * (k - 1) // 2,
        lam_B=lam_B_eff,
        noise=noise,
    )
    result = Phi + extra
    if balanced:
        result *= n / (n - widths[0])
    return (result + result.T) / 2


def kh_correction(
    Xs: Sequence[np.ndarray],
    F: np.ndarray,
    D: np.ndarray,
    *,
    lam_B: float = 0.0,
    gram: GramBlocks | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(Phi, Lambda)`` for ``Sigma = F F' + diag(D)``.

    The information is singular in ``k(k-1)/2`` rotation directions, along
    which the derivatives vanish, so ``W`` is taken at that reduced rank.

    Args:
        Xs: One design matrix per equation.
        F: Factor loadings, ``(K, k)``.
        D: Diagonal variances, length ``K``.
        lam_B: Ridge added to the GLS normal matrix, as the fit used it.
        gram: Output of :func:`alsgls.ops.gram_blocks`, if already computed.

    Returns:
        ``Phi`` and ``Lambda``, both ``(p_total, p_total)``. The corrected
        covariance is their sum.
    """
    k = F.shape[1]
    dS = sigma_derivatives(F)
    return lambda_from_derivatives(
        Xs,
        F @ F.T + np.diag(D),
        dS,
        rank=dS.shape[0] - k * (k - 1) // 2,
        lam_B=lam_B,
        gram=gram,
    )
