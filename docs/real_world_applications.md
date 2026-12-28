# Fama-French 49 industry portfolios

How much do industry returns move together after accounting for the market,
size and value factors? Each equation regresses one industry's monthly excess
return on a constant and the same three factors. The common predictors make
this a useful check. With no coefficient penalty, ordinary least squares
and joint GLS must agree up to rounding. The covariance describes what the
regressions leave unexplained.

From a source checkout, run

```bash
pip install -e '.[pandas]'
python examples/real_data_fama_french.py
```

The script downloads the [49 industry portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html)
and [three factors](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
from Kenneth French’s Data Library. It reads the first monthly table in each
archive, strips spaces from the source labels and treats −99.99 and −999 as
missing. It keeps common complete months starting in January 1990.
It subtracts the risk-free rate from each value-weighted industry return
and converts percentages to fractions before fitting.

## October 2026 data

The two archives contained 442 usable months through October 2026. Here
are the first five industries in the source order, in percent before
subtracting the risk-free rate.

| Month | Agric | Food | Soda | Beer | Smoke |
| --- | ---: | ---: | ---: | ---: | ---: |
| January 1990 | −11.46 | −10.23 | −10.62 | −9.02 | −8.65 |
| February 1990 | 9.14 | −0.93 | −0.92 | 0.48 | −2.56 |

All nine ranks converged. The largest absolute coefficient difference
from ordinary least squares was below $3\times 10^{-15}$. BIC favored
four factors, with five factors only about 2.2 points behind.

| Rank | BIC | Negative log likelihood per row |
| ---: | ---: | ---: |
| 1 | −75,837.99 | −87.81542 |
| 2 | −76,597.57 | −89.00543 |
| 3 | −77,038.31 | −89.82786 |
| 4 | −77,207.81 | −90.33657 |
| 5 | −77,205.63 | −90.64418 |
| 6 | −77,182.87 | −90.92163 |
| 7 | −77,093.09 | −91.11636 |
| 8 | −77,022.74 | −91.32618 |
| 9 | −76,925.06 | −91.49820 |

The strongest fitted residual correlations were Food and Beer (0.455),
Beer and Hshld (0.446), and Steel and Mach (0.445). These correlations
stay the same when the estimated factors rotate. Individual factor
loadings can change sign or order under an equivalent representation.
The example describes co-movement. It does not test forecasting performance
or account for serial dependence in monthly returns.

The data library updates the archives. The script prints SHA-256 digests
so a rerun can be matched to these inputs.

- Industry portfolios — `13935b0f6e099f8c37561e111a9c4c4e8658b9be53e52db540f96ff3c8c1522e`
- Factors — `f1a8f8fbe751f733e5d4382744cbf0732160a288f10af8aba400867d8fa029ba`
