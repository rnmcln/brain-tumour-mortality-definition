"""Direct age standardisation with Fay-Feuer gamma intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

AGE_GROUPS = ["< 1 year", "1-4 years", "5-14 years", "15-24 years", "25-34 years",
              "35-44 years", "45-54 years", "55-64 years", "65-74 years",
              "75-84 years", "85+ years"]

# 2000 United States standard population (per million), eleven age groups,
# as used by NCHS and CDC WONDER for age-adjusted rates.
STD_2000 = pd.Series([13818, 55317, 145565, 138646, 135573, 162613, 134834,
                      87247, 66037, 44842, 15508], index=AGE_GROUPS, dtype=float)
assert STD_2000.sum() == 1_000_000

SUPPRESSION_MAX = 9  # WONDER suppresses counts of 1 to 9


def aamr(deaths: pd.Series, pop: pd.Series, ages=None, per=1e5, alpha=0.05):
    """Directly standardised rate with Fay-Feuer (1997) gamma interval.

    deaths, pop: indexed by age group. Missing deaths (hidden cells) must be
    supplied explicitly by the caller (0 for the primary estimate, 9 for the
    upper bound); NaN deaths are not allowed.
    ages: restrict to these age groups and renormalise the standard weights
    (truncated standardisation).
    Returns dict(rate, lo, hi, var, deaths).
    """
    ages = list(ages) if ages is not None else AGE_GROUPS
    w = STD_2000.loc[ages] / STD_2000.loc[ages].sum()
    d = deaths.reindex(ages).astype(float)
    n = pop.reindex(ages).astype(float)
    if d.isna().any() or n.isna().any() or (n <= 0).any():
        raise ValueError("deaths and populations must be complete for standardisation")
    wi = w / n
    rate = float((wi * d).sum())
    var = float((wi ** 2 * d).sum())
    wm = float(wi.max())
    a = alpha / 2
    lo = stats.gamma.ppf(a, rate ** 2 / var, scale=var / rate) if var > 0 else 0.0
    hi = stats.gamma.ppf(1 - a, (rate + wm) ** 2 / (var + wm ** 2),
                         scale=(var + wm ** 2) / (rate + wm))
    return dict(rate=rate * per, lo=lo * per, hi=hi * per, var=var * per ** 2,
                deaths=float(d.sum()))
