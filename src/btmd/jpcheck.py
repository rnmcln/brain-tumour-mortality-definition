"""Checks of the joinpoint implementation against independent code.

The NCI Joinpoint program was not used. The implementation in joinpoint.py is
checked in four ways, each using code that shares nothing with joinpoint.py
except the input series:

1. Exhaustive grid fit. For every admissible set of k joinpoints (k = 0..kmax),
   the model is refitted with statsmodels WLS; the set with the smallest
   weighted SSE is compared with the set chosen by joinpoint.py, and the
   segment APCs, AAPC and their intervals are recomputed from the statsmodels
   fit (covariance with the joinpoint locations counted as parameters in the
   residual degrees of freedom, as in joinpoint.py and the NCI program).
2. Permutation test. The sequential test of Kim et al. (2000) is re-coded with
   plain loops, a different random-number stream and its own permutation
   count, and the selected number of joinpoints is compared.
3. AAPC identity. For a continuous piecewise log-linear model the
   length-weighted mean slope equals the difference of the fitted log rates at
   the ends of the period divided by its length; the AAPC is recomputed from
   the fitted end points.
4. Continuous joinpoints. With k fixed at the selected value, the unweighted
   model is refitted by the iterative method of Muggeo (2003) as implemented in
   the Python package piecewise-regression, in which joinpoints are not
   restricted to observed years. The estimated locations are compared with
   those of the unweighted grid fit.
"""
from __future__ import annotations

import itertools

import numpy as np
import statsmodels.api as sm
from scipy import stats

from .joinpoint import Joinpoint


def _admissible(n, k, end_min=2, between_min=2):
    out = []
    for combo in itertools.combinations(range(n), k):
        ok = all(c >= end_min and c <= n - 1 - end_min for c in combo)
        ok = ok and all(b - a - 1 >= between_min for a, b in zip(combo, combo[1:]))
        if ok:
            out.append(combo)
    return out


def _X(x, joins):
    cols = [np.ones(len(x)), x]
    cols += [np.clip(x - j, 0, None) for j in joins]
    return np.column_stack(cols)


def grid_fit(years, rates, var, k):
    x = np.asarray(years, float)
    y = np.log(np.asarray(rates, float))
    w = None if var is None else np.asarray(rates, float) ** 2 / np.asarray(var, float)
    best = None
    for combo in _admissible(len(x), k):
        joins = x[list(combo)]
        X = _X(x, joins)
        res = sm.WLS(y, X, weights=w).fit() if w is not None else sm.OLS(y, X).fit()
        # weighted SSE on the same scale as joinpoint.py (weights normalised to mean 1)
        sse = float(np.sum((w / w.mean() if w is not None else 1.0) * res.resid ** 2))
        if best is None or sse < best[0] - 1e-12:
            best = (sse, joins, res, X)
    sse, joins, res, X = best
    n, p = len(x), X.shape[1]
    df = n - p - k
    s2 = sse / df
    wn = np.ones(n) if w is None else w / w.mean()
    cov = s2 * np.linalg.inv((X * wn[:, None]).T @ X)
    return dict(sse=sse, joins=[int(j) for j in joins], beta=np.asarray(res.params), cov=cov, df=df,
                fitted=X @ np.asarray(res.params))


def summarise(fit, years, alpha=0.05):
    x = np.asarray(years, float)
    edges = [x[0]] + list(fit["joins"]) + [x[-1]]
    t = stats.t.ppf(1 - alpha / 2, fit["df"])
    segs, slopes, lens = [], [], []
    for i in range(len(edges) - 1):
        L = np.zeros(len(fit["beta"]))
        L[1] = 1
        L[2:2 + i] = 1
        b = float(L @ fit["beta"])
        se = float(np.sqrt(L @ fit["cov"] @ L))
        segs.append(dict(start=int(edges[i]), end=int(edges[i + 1]), apc=100 * np.expm1(b),
                         lo=100 * np.expm1(b - t * se), hi=100 * np.expm1(b + t * se)))
        slopes.append(L)
        lens.append(edges[i + 1] - edges[i])
    La = sum(l / sum(lens) * L for l, L in zip(lens, slopes))
    b = float(La @ fit["beta"])
    se = float(np.sqrt(La @ fit["cov"] @ La))
    aapc = dict(apc=100 * np.expm1(b), lo=100 * np.expm1(b - t * se), hi=100 * np.expm1(b + t * se))
    # identity check: mean slope from fitted end points
    aapc_ends = 100 * np.expm1((fit["fitted"][-1] - fit["fitted"][0]) / (x[-1] - x[0]))
    return segs, aapc, float(aapc_ends)


def perm_select(years, rates, var, kmax, nperm=999, alpha=0.05, seed=7):
    """Sequential permutation procedure re-coded with loops (independent RNG stream)."""
    x = np.asarray(years, float)
    y = np.log(np.asarray(rates, float))
    w = np.ones(len(x)) if var is None else np.asarray(rates, float) ** 2 / np.asarray(var, float)
    w = w / w.mean()
    sw = np.sqrt(w)
    rng = np.random.Generator(np.random.PCG64(seed))
    sets = {k: [_X(x, x[list(c)]) * sw[:, None] for c in _admissible(len(x), k)] for k in range(kmax + 1)}

    def min_sse(yw, k):
        best = np.inf
        for Xw in sets[k]:
            beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
            r = yw - Xw @ beta
            best = min(best, float(r @ r))
        return best

    yw = y * sw
    a, b = 0, kmax
    steps = []
    while a < b:
        s0, s1 = min_sse(yw, a), min_sse(yw, b)
        stat = (s0 - s1) / s1
        # null fit with a joinpoints
        best = None
        for Xw in sets[a]:
            beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
            r = yw - Xw @ beta
            if best is None or r @ r < best[0]:
                best = (float(r @ r), Xw @ beta, r)
        _, fit0, r0 = best
        exceed = 0
        for _ in range(nperm):
            yp = fit0 + rng.permutation(r0)
            p0, p1 = min_sse(yp, a), min_sse(yp, b)
            exceed += (p0 - p1) / p1 >= stat - 1e-12
        p = (exceed + 1) / (nperm + 1)
        rej = p < alpha / (b - a)
        steps.append(dict(k0=a, k1=b, p=float(p), reject=bool(rej)))
        if rej:
            a += 1
        else:
            b -= 1
    return a, steps


def muggeo(years, rates, k, start):
    import piecewise_regression as pw
    x = np.asarray(years, float)
    y = np.log(np.asarray(rates, float))
    fit = pw.Fit(x, y, start_values=list(map(float, start)), n_breakpoints=k, verbose=False)
    r = fit.get_results()
    if not r.get("converged"):
        return dict(converged=False)
    est = r["estimates"]
    # rounded: the iterative fit differs between runs in the last binary digit
    bps = [round(float(est[f"breakpoint{i + 1}"]["estimate"]), 10) for i in range(k)]
    return dict(converged=True, breakpoints=bps)


def check(series, main, nperm=999):
    """series: dict name -> DataFrame(rate, var) indexed by year; main: results of joinpoint_all."""
    out = {}
    for d, s in series.items():
        yrs, r, v = s.index.values, s.rate.values, s["var"].values
        m = main[d]
        jp = Joinpoint(yrs, r, v)
        # 1. grid fit for every k, compared with joinpoint.py
        per_k = []
        for k in range(jp.kmax + 1):
            g = grid_fit(yrs, r, v, k)
            f = jp.fit(k)
            per_k.append(dict(k=k, joins_indep=g["joins"], joins_main=[int(j) for j in f["joins"]],
                              sse_rel_diff=abs(g["sse"] - f["sse"]) / f["sse"]))
        g = grid_fit(yrs, r, v, m["k"])
        segs, aapc, aapc_ends = summarise(g, yrs)
        dev = [abs(a["apc"] - b["apc"]) for a, b in zip(segs, m["segments"])]
        dev += [abs(a[c] - b[c]) for a, b in zip(segs, m["segments"]) for c in ("lo", "hi")]
        dev += [abs(aapc[c] - m["aapc"][c]) for c in ("apc", "lo", "hi")]
        # 2. permutation selection, independent code
        k_ind, steps = perm_select(yrs, r, v, jp.kmax, nperm=nperm)
        # 4. continuous joinpoints, unweighted
        gu = grid_fit(yrs, r, None, m["k"])
        mg = muggeo(yrs, r, m["k"], gu["joins"]) if m["k"] > 0 else dict(converged=True, breakpoints=[])
        out[d] = dict(
            grid_all_k_same_joins=all(p["joins_indep"] == p["joins_main"] for p in per_k),
            grid_max_sse_rel_diff=max(p["sse_rel_diff"] for p in per_k),
            per_k=per_k,
            selected_joins_indep=g["joins"], selected_joins_main=m["joins"],
            max_abs_diff_apc_ci_aapc=float(max(dev)),
            aapc_from_endpoints=aapc_ends, aapc_main=m["aapc"]["apc"],
            perm_k_indep=k_ind, perm_k_main=m["k"], perm_steps_indep=steps, nperm_indep=nperm,
            unweighted_grid_joins=gu["joins"], muggeo=mg,
        )
    return out
