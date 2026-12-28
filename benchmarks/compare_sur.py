"""Compare factor GLS, equation-by-equation OLS and unrestricted SUR."""

from __future__ import annotations

import argparse
import itertools
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import multivariate_normal

from alsgls import ALSGLS
from alsgls.ops import XB_from_Blist

if TYPE_CHECKING:
    from collections.abc import Iterable


def _simulate_sur(N_tr: int, N_te: int, K: int, p: int, k: int, seed: int):
    rng = np.random.default_rng(seed)
    N = N_tr + N_te
    Xs = [rng.standard_normal((N, p)) for _ in range(K)]
    B = [rng.standard_normal((p, 1)) for _ in range(K)]
    F = rng.standard_normal((K, k)) / np.sqrt(max(K, 1))
    D = 0.2 + 0.3 * rng.random(K)
    Z = rng.standard_normal((N, k))
    Y = (
        XB_from_Blist(Xs, B)
        + Z @ F.T
        + rng.standard_normal((N, K)) * np.sqrt(D)[None, :]
    )
    return (
        [X[:N_tr] for X in Xs],
        Y[:N_tr],
        [X[N_tr:] for X in Xs],
        Y[N_tr:],
        B,
        F,
        D,
    )


def _stack_beta(B_list: Iterable[np.ndarray]) -> np.ndarray:
    blocks = [np.asarray(b).ravel() for b in B_list]
    return np.concatenate(blocks) if blocks else np.empty(0)


def _fit_ols(ols, xs, y):
    fits = [ols(y[:, j], x).fit() for j, x in enumerate(xs)]
    sigma = np.diag([np.mean(fit.resid**2) for fit in fits])
    return [fit.params[:, None] for fit in fits], sigma, True


def _fit_sur(sur, xs, y):
    system = {f"eq{j}": (y[:, j], x) for j, x in enumerate(xs)}
    result = sur(system).fit(method="gls", iterate=False)
    names = list(system)
    beta = [result.equations[key].params.to_numpy()[:, None] for key in names]
    return beta, result.sigma.loc[names, names].to_numpy(), True


def _fit_factor(k, xs, y):
    fit = ALSGLS(rank=k, lam_B=0).fit(xs, y)
    return fit.B_list_, fit.F_ @ fit.F_.T + np.diag(fit.D_), fit.info_["converged"]


def _measure(fit, args, backend):
    start = time.perf_counter()
    result = fit(*args)
    elapsed = time.perf_counter() - start
    if backend == "none":
        return result, elapsed, None
    if backend != "memray":
        raise ValueError("Use 'none' or 'memray' for allocation tracking")
    import memray

    # A second run keeps tracing overhead out of the timing. Track the
    # same operation, including extraction of the dense covariance, for all.
    with tempfile.TemporaryDirectory() as directory:
        trace = Path(directory) / "allocations.bin"
        with memray.Tracker(str(trace)):
            tracked = fit(*args)
        peak = memray.FileReader(str(trace)).metadata.peak_memory
        del tracked
    return result, elapsed, peak


@dataclass
class BenchmarkResult:
    """One method's fit quality, memory, and timing on one grid point."""

    K: int
    N: int
    p: int
    k: int
    method: str
    beta_rmse: float | None
    test_nll: float | None
    peak_allocated_bytes: int | None
    wall_time: float | None
    status: str


def run_benchmark(
    grid: Iterable[tuple[int, int, int, int]],
    *,
    seed: int = 0,
    memory_backend: str = "none",
) -> list[BenchmarkResult]:
    """Run every solver over the (K, N, p, k) grid and collect results."""
    from linearmodels.system import SUR
    from statsmodels.regression.linear_model import OLS

    results = []
    for K, N, p, k in grid:
        x, y, test_x, test_y, truth, _, _ = _simulate_sur(N, N // 2, K, p, k, seed)
        for name, fit, arg in (
            ("alsgls", _fit_factor, k),
            ("statsmodels OLS", _fit_ols, OLS),
            ("linearmodels SUR", _fit_sur, SUR),
        ):
            # An unrestricted covariance from N residual rows has rank at most
            # N. A singular Gaussian has no comparable full-dimensional density.
            if fit is _fit_sur and K > N:
                results.append(
                    BenchmarkResult(
                        K,
                        N,
                        p,
                        k,
                        name,
                        None,
                        None,
                        None,
                        None,
                        "unavailable: unrestricted covariance is singular (K > N)",
                    )
                )
                continue
            try:
                (beta, sigma, converged), elapsed, peak = _measure(
                    fit, (arg, x, y), memory_backend
                )
            except np.linalg.LinAlgError as exc:
                results.append(
                    BenchmarkResult(
                        K, N, p, k, name, None, None, None, None, f"fit failed: {exc}"
                    )
                )
                continue
            diff = _stack_beta(beta) - _stack_beta(truth)
            residuals = test_y - XB_from_Blist(test_x, beta)
            status = "ok" if converged else "not converged"
            try:
                nll = -float(np.mean(multivariate_normal.logpdf(residuals, cov=sigma)))
            except np.linalg.LinAlgError:
                nll = None
                status += ", test likelihood unavailable: singular covariance"
            results.append(
                BenchmarkResult(
                    K,
                    N,
                    p,
                    k,
                    name,
                    float(np.sqrt(np.mean(diff**2))),
                    nll,
                    peak,
                    elapsed,
                    status,
                )
            )
    return results


def parse_grid(K_vals, N_vals, p_vals, k_vals):
    """Expand per-dimension value lists into a full benchmark grid."""
    return list(itertools.product(K_vals, N_vals, p_vals, k_vals))


def main(argv: Iterable[str] | None = None) -> None:
    """Parse CLI arguments, run the benchmark grid, and print a report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--K", nargs="*", type=int, default=[20, 40])
    parser.add_argument("--N", nargs="*", type=int, default=[200])
    parser.add_argument("--p", nargs="*", type=int, default=[3])
    parser.add_argument("--k", nargs="*", type=int, default=[2, 4])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--memory-backend",
        choices=["memray", "none"],
        default="none",
    )
    parser.add_argument("--json", type=Path, help="Optional path to dump JSON results")
    args = parser.parse_args(argv)

    grid = parse_grid(args.K, args.N, args.p, args.k)
    results = run_benchmark(grid, seed=args.seed, memory_backend=args.memory_backend)

    for row in results:
        elapsed = "---" if row.wall_time is None else f"{row.wall_time:.2f}s"
        print(
            f"K={row.K:3d} N={row.N:4d} p={row.p:2d} k={row.k:2d} | {row.method:12s} "
            f"beta_RMSE={row.beta_rmse!r} test_NLL={row.test_nll!r} "
            f"peak_allocated_bytes={row.peak_allocated_bytes!r} "
            f"time={elapsed} status={row.status}"
        )

    if args.json:
        args.json.write_text(json.dumps([row.__dict__ for row in results], indent=2))


if __name__ == "__main__":
    main()
