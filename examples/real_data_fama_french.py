"""Estimate residual correlations across 49 industries with common predictors."""

import hashlib
import io
import re
import zipfile
from urllib.request import urlopen

import numpy as np
import pandas as pd

from alsgls import ALSGLS

_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"


def _monthly_table(text: str) -> pd.DataFrame:
    lines = text.splitlines()
    first = next(
        (i for i, line in enumerate(lines) if re.match(r"^\s*\d{6},", line)), None
    )
    if not first or not lines[first - 1].lstrip().startswith(","):
        raise ValueError("Missing monthly table or header")
    names = [s.strip() for s in lines[first - 1].split(",")[1:]]
    if not all(names) or len(names) != len(set(names)):
        raise ValueError("Expected unique, nonempty column names")
    end = first
    while end < len(lines) and lines[end].strip():
        if lines[end].count(",") != len(names):
            raise ValueError(f"Wrong column count at line {end + 1}")
        end += 1
    table = pd.read_csv(
        io.StringIO("\n".join(lines[first:end])),
        names=["date", *names],
        index_col="date",
        skipinitialspace=True,
        na_values=[-99.99, -999],
    ).astype(float)
    table.index = pd.to_datetime(table.index.astype(str), format="%Y%m")
    if not table.index.is_unique:
        raise ValueError("Duplicate month in returns")
    return table.sort_index().loc["1990-01":].dropna()


def _download(filename: str) -> pd.DataFrame:
    with urlopen(_BASE + filename, timeout=45) as response:  # noqa: S310
        data = response.read()
    print(filename, "SHA-256", hashlib.sha256(data).hexdigest())
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        (csv,) = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        return _monthly_table(archive.read(csv).decode("utf-8"))


def load_ff_49_industries() -> pd.DataFrame:
    """Read the first monthly panel, which contains value-weighted returns."""
    ind = _download("49_Industry_Portfolios_CSV.zip")
    if len(ind.columns) != 49 or not {"Agric", "Food", "Other"} <= set(ind.columns):
        raise ValueError("Unexpected industry labels")
    return ind


def load_ff_factors() -> pd.DataFrame:
    """Load monthly factors and the risk-free rate in percent."""
    factors = _download("F-F_Research_Data_Factors_CSV.zip")
    return factors[["Mkt-RF", "SMB", "HML", "RF"]]


def main() -> None:
    """Compare unpenalized estimates and report fitted residual correlations."""
    ind = load_ff_49_industries()
    ff3 = load_ff_factors()
    common = ind.index.intersection(ff3.index)
    if common.empty:
        raise ValueError("No matching complete months")
    ind, ff3 = ind.loc[common], ff3.loc[common]
    print(f"{common[0]:%Y-%m} through {common[-1]:%Y-%m}, {len(common)} months")
    print(ind.iloc[:2, :5].to_string())
    Y = (ind.to_numpy() - ff3["RF"].to_numpy()[:, None]) / 100
    X = np.c_[np.ones(len(ind)), ff3[["Mkt-RF", "SMB", "HML"]].to_numpy() / 100]
    ols = np.linalg.lstsq(X, Y, rcond=None)[0]
    est = ALSGLS(
        rank="bic", rank_candidates=list(range(1, 10)), lam_B=0, max_sweeps=30
    ).fit([X] * Y.shape[1], Y)
    print("Rank    BIC         NLL per row   Converged")
    for row in est.rank_selection_results_:
        print(
            f"{row['k']:4}  {row['bic']:10.2f}  {row['nll']:11.5f}   {row['converged']}"
        )
    print(f"Selected rank {est.rank_}")
    diff = np.max(np.abs(np.hstack(est.B_list_) - ols))
    print(f"Largest absolute coefficient difference from OLS {diff:.3g}")
    sigma = est.F_ @ est.F_.T + np.diag(est.D_)
    sd = np.sqrt(np.diag(sigma))
    corr = sigma / np.outer(sd, sd)
    i, j = np.triu_indices_from(corr, k=1)
    print("Strongest fitted residual correlations by magnitude")
    for pair in np.argsort(-np.abs(corr[i, j]))[:5]:
        a, b = i[pair], j[pair]
        print(f"{ind.columns[a]:6} {ind.columns[b]:6} {corr[a, b]:.3f}")


if __name__ == "__main__":
    main()
