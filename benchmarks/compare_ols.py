"""Paired known-truth experiment. One observation is an independent four-equation row.

Run from a writable directory. The first equation's first slope is the sole
coverage target. MSE averages the two slopes over all equations per trial.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag
from scipy.stats import t

from alsgls import ALSGLS

R = 400
K = 4
p = 3


def sample(n, common, rho, redraw):
    """Pair the methods on identical draws for each design and sample size."""
    rng = np.random.default_rng((22026 if redraw else 12026) + n)
    out = []
    for trial in range(R):
        if trial == 0 or redraw:
            x = [
                np.column_stack((np.ones(n), rng.normal(size=(n, 2)))) for _ in range(K)
            ]
            if common:
                x = [x[0]] * K
            truth = np.array([0.0, 1.0, 0.0])
            mean = np.column_stack([a @ truth for a in x])
            z = block_diag(*x)
            w = np.kron(
                np.linalg.inv(rho * np.ones((K, K)) + (1 - rho) * np.eye(K)),
                np.eye(n),
            )
            direct = np.linalg.solve(z.T @ w @ z, z.T @ w)
            pinv = [np.linalg.pinv(a) for a in x]
        y = (
            mean
            + np.sqrt(rho) * rng.standard_normal((n, 1))
            + np.sqrt(1 - rho) * rng.standard_normal((n, K))
        )
        ols = np.array([a @ y[:, j] for j, a in enumerate(pinv)])
        oracle = (direct @ y.T.ravel()).reshape(K, p)
        # One-step feasible GLS uses every pairwise residual covariance.
        resid = y - np.column_stack([a @ b for a, b in zip(x, ols, strict=True)])
        ztw = z.T @ np.kron(np.linalg.inv(resid.T @ resid / n), np.eye(n))
        sur = np.linalg.solve(ztw @ z, ztw @ y.T.ravel()).reshape(K, p)
        os = (
            np.linalg.norm(y[:, 0] - x[0] @ ols[0])
            / np.sqrt(n - p)
            * np.linalg.norm(pinv[0][1])
        )
        fit = ALSGLS(rank=1, lam_B=0).fit(x, y)
        est = np.hstack(fit.B_list_).T
        q = t.ppf(0.975, K * (n - p))
        se = [np.sqrt(fit.covariance(m)[1, 1]) for m in ("plugin", "kh")]
        out.append(
            [
                *(np.mean((b[:, 1:] - truth[1:]) ** 2) for b in (ols, oracle, est)),
                abs(ols[0, 1] - 1) <= t.ppf(0.975, n - p) * os,
                *(abs(est[0, 1] - 1) <= q * s for s in se),
                np.max(abs(est - ols)),
                len(fit.info_["nll_trace"]) - 1,
                fit.info_["converged"],
                np.mean((sur[:, 1:] - truth[1:]) ** 2),
            ]
        )
    return np.array(out)


def main():
    """Save one row per simulation and report paired comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redraw", action="store_true")
    redraw = parser.parse_args().redraw
    with Path("redraw.csv" if redraw else "study.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "n",
                "design",
                "rho",
                "draw",
                "ols",
                "known",
                "fit",
                "ols_cover",
                "plugin_cover",
                "kh_cover",
                "max_diff",
                "sweeps",
                "converged",
                "sur",
            ]
        )
        for n in (20, 100):
            for common, rho in [(True, 0.8), (False, 0.1), (False, 0.8)]:
                a = sample(n, common, rho, redraw)
                label = "same" if common else "different"
                for i, row in enumerate(a):
                    writer.writerow([n, label, rho, i, *row])
                stream.flush()
                delta = a[:, 2] - a[:, 0]
                print(
                    n,
                    label,
                    rho,
                    "MSE ratios known,fit,sur",
                    np.round(a[:, [1, 2, 9]].mean(0) / a[:, 0].mean(), 4),
                    "diff",
                    delta.mean(),
                    "MCSE",
                    delta.std(ddof=1) / np.sqrt(R),
                    "covered",
                    a[:, 3:6].sum(0),
                    "max diff",
                    a[:, 6].max(),
                    "did not converge",
                    int((a[:, 8] == 0).sum()),
                    flush=True,
                )


if __name__ == "__main__":
    main()
