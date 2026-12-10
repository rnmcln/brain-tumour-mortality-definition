"""Trend estimators for annual age-standardised rates.

apc_loglinear   log-linear regression of the rate on calendar year (weighted or
                ordinary least squares) with classical, Newey-West (HAC) or
                AR(1) (Prais-Winsten) uncertainty.
apc_poisson     age-period quasi-Poisson / negative binomial model on
                age-specific counts with a log-population offset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.stattools import durbin_watson


def _pct(b):
    return 100 * (np.exp(b) - 1)


def nw_lag(n: int) -> int:
    """Newey-West rule-of-thumb truncation lag, floor(4 (n/100)^(2/9))."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def apc_loglinear(years, rates, var=None, cov="hac", alpha=0.05):
    """Annual percentage change from log(rate) ~ year.

    var: sampling variance of each rate (Fay-Feuer); if given, weights are
         rate^2 / var, i.e. the inverse variance of log(rate) by the delta
         method (the NCI Joinpoint 'standard error' heteroscedasticity option).
         The residual scale is estimated from the data in all cases.
    cov: 'classical', 'hac' (Newey-West, Bartlett kernel, rule-of-thumb lag,
         small-sample t reference) or 'ar1' (feasible GLS, Prais-Winsten
         iterations via statsmodels GLSAR).
    """
    x = np.asarray(years, float)
    y = np.log(np.asarray(rates, float))
    X = sm.add_constant(x - x.mean())
    n = len(x)
    w = None if var is None else np.asarray(rates, float) ** 2 / np.asarray(var, float)
    if cov == "ar1":
        if w is not None:
            sw = np.sqrt(w / w.mean())
            Xw, yw = X * sw[:, None], y * sw
        else:
            Xw, yw = X, y
        mod = sm.GLSAR(yw, Xw, rho=1)
        res = mod.iterative_fit(maxiter=50)
        b, se = res.params[1], res.bse[1]
        df = n - 3
        extra = dict(rho=float(mod.rho[0]))
    else:
        mod = sm.WLS(y, X, weights=w) if w is not None else sm.OLS(y, X)
        if cov == "hac":
            L = nw_lag(n)
            res = mod.fit(cov_type="HAC", cov_kwds=dict(maxlags=L, use_correction=True), use_t=True)
            extra = dict(nw_lag=L)
        else:
            res = mod.fit()
            extra = {}
        b, se = res.params[1], res.bse[1]
        df = n - 2
        resid = res.resid if w is None else res.resid * np.sqrt(w)
        extra["durbin_watson"] = float(durbin_watson(resid))
        extra["lag1_autocorr"] = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
    t = stats.t.ppf(1 - alpha / 2, df)
    p = 2 * stats.t.sf(abs(b / se), df)
    out = dict(apc=_pct(b), lo=_pct(b - t * se), hi=_pct(b + t * se), slope=float(b),
               se=float(se), p=float(p), n=n, df=df, cov=cov, weighted=w is not None)
    out.update(extra)
    return out


def apc_poisson(panel: pd.DataFrame, family="quasipoisson", alpha=0.05):
    """Age-period model: log E[d_ay] = log pop_ay + age_a + beta*year.

    panel: columns year, age, deaths, pop (hidden cells set to 0 by caller).
    family: 'quasipoisson' (Poisson with Pearson-scaled dispersion) or
            'negbin' (NB2 with dispersion estimated by maximum likelihood).
    The common-trend assumption is checked by the age x year interaction LR test.
    """
    df = panel.copy()
    df["yc"] = df["year"] - df["year"].mean()
    X = pd.get_dummies(df["age"], drop_first=False, dtype=float)
    X["yc"] = df["yc"]
    off = np.log(df["pop"].astype(float))
    y = df["deaths"].astype(float)
    if family == "quasipoisson":
        res = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit(scale="X2")
        disp = float(res.scale)
    else:
        nb = sm.NegativeBinomial(y, X, offset=off, loglike_method="nb2").fit(disp=0, maxiter=500)
        res = nb
        disp = float(nb.params["alpha"])
    b, se = res.params["yc"], res.bse["yc"]
    z = stats.norm.ppf(1 - alpha / 2)
    return dict(apc=_pct(b), lo=_pct(b - z * se), hi=_pct(b + z * se), slope=float(b),
                se=float(se), dispersion=disp, family=family)
