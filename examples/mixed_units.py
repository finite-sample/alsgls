"""Fit on comparable scales and report coefficients in the original units."""

import numpy as np
from scipy.linalg import hadamard

from alsgls import ALSGLS


def fit_in_units(
    xs: list[np.ndarray],
    y: np.ndarray,
    units: np.ndarray,
    *,
    rank: int = 1,
    lam_B: float = 0.0,
    method: str = "kh",
) -> tuple[np.ndarray, np.ndarray]:
    """Convert outcomes using prespecified divisors, without centering them.

    Args:
        xs: Training designs in equation order.
        y: Training responses, one column per design.
        units: Positive reporting units per modeling unit, one per response.
        rank: Number of covariance factors.
        lam_B: Ridge strength on coefficients in the modeling units.
        method: Coefficient covariance method, "kh" or "plugin".

    Returns:
        Stacked coefficients and their covariance in reporting units.

    Raises:
        ValueError: If a divisor is missing, nonpositive or nonfinite.
        RuntimeError: If the model does not converge.
    """
    scale = np.asarray(units, dtype=float)
    if scale.shape != (len(xs),) or not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("Supply a positive finite divisor for each outcome")
    fit = ALSGLS(rank=rank, lam_B=lam_B).fit(xs, y / scale)
    if not fit.info_["converged"]:
        raise RuntimeError("The model did not converge")
    # Each coefficient has its equation's units. A covariance has both.
    q = np.repeat(scale, [b.size for b in fit.B_list_])
    beta = np.concatenate(fit.B_list_).ravel() * q
    return beta, q[:, None] * fit.covariance(method) * q[None, :]


def main() -> None:
    """Change only the reporting units of the fourth response."""
    h = hadamard(64, dtype=float)
    xs = [h[:, :2]] * 4
    y = 2 + 3 * h[:, 1, None] + h[:, 2:6] + 0.5 * h[:, 6, None]
    units = np.array([1.0, 1.0, 1.0, 100_000.0])
    for name, values in [("Original", y), ("Mixed units", y * units)]:
        fit = ALSGLS(rank=1, lam_B=0).fit(xs, values)
        print(name, "slope SEs:", np.sqrt(np.diag(fit.covariance()))[1::2])
    _, cov = fit_in_units(xs, y * units, units)
    print("Converted slope SEs:", np.sqrt(np.diag(cov))[1::2])


if __name__ == "__main__":
    main()
