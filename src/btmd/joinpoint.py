"""Joinpoint regression following the NCI Joinpoint conventions.

Model: log(rate_t) = b0 + b1 t + sum_k d_k (t - tau_k)_+ , continuous at the
joinpoints, fitted by weighted least squares with weights equal to the inverse
delta-method variance of log(rate) (Joinpoint 'standard error' option).

Defaults follow the Joinpoint software (Kim et al. 2000; Kim et al. 2022):
* grid search with joinpoints restricted to observed years;
* at least 2 observations between a joinpoint and either end of the series
  and between adjacent joinpoints (joinpoints themselves excluded);
* maximum number of joinpoints from the number of observations
  (22 to 26 observations -> 4);
* number of joinpoints chosen by the sequential permutation procedure of
  Kim et al. (2000) with Bonferroni-adjusted levels (overall alpha 0.05,
  4499 permutations of the residuals of the null model);
* segment APCs and the AAPC (Clegg et al. 2009) with t-based intervals
  conditional on the estimated joinpoint locations.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy import stats


def default_kmax(n: int) -> int:
    for lo, k in [(27, 5), (22, 4), (17, 3), (12, 2), (7, 1)]:
        if n >= lo:
            return k
    return 0


def candidate_sets(n: int, k: int, end_min: int = 2, between_min: int = 2):
    """Index sets of k joinpoints satisfying the spacing rules."""
    cands = range(end_min, n - 1 - end_min + 1)
    for combo in itertools.combinations(cands, k):
        if all(combo[i + 1] - combo[i] - 1 >= between_min for i in range(k - 1)):
            yield combo


def design(x, joins):
    cols = [np.ones_like(x), x]
    for j in joins:
        cols.append(np.maximum(x - j, 0.0))
    return np.column_stack(cols)


class Joinpoint:
    def __init__(self, years, rates, var=None, kmax=None, end_min=2, between_min=2):
        self.x = np.asarray(years, float)
        self.y = np.log(np.asarray(rates, float))
        n = len(self.x)
        if var is None:
            self.w = np.ones(n)
        else:
            w = np.asarray(rates, float) ** 2 / np.asarray(var, float)
            self.w = w / w.mean()
        self.sw = np.sqrt(self.w)
        self.n = n
        self.kmax = default_kmax(n) if kmax is None else kmax
        self.end_min, self.between_min = end_min, between_min
        # residual-maker matrices in the weighted space for every candidate set
        self.sets = {}
        for k in range(self.kmax + 1):
            combos = list(candidate_sets(n, k, end_min, between_min))
            Ms = []
            for c in combos:
                X = design(self.x, self.x[list(c)]) * self.sw[:, None]
                H = X @ np.linalg.pinv(X)
                Ms.append(np.eye(n) - H)
            self.sets[k] = (combos, np.stack(Ms))

    def best(self, k, Yw):
        """Minimum SSE over candidate sets with k joins for each row of Yw (weighted)."""
        combos, Ms = self.sets[k]
        # SSE_c(y) = y' M_c y for each combo c and each row y (chunked over rows)
        out_s, out_i = [], []
        for s in range(0, len(Yw), 150):
            Y = Yw[s:s + 150]
            R = np.einsum("pi,cij->pcj", Y, Ms, optimize=True)
            sse = np.einsum("pcj,pj->pc", R, Y)
            idx = sse.argmin(axis=1)
            out_s.append(sse[np.arange(len(Y)), idx])
            out_i.append(idx)
        return np.concatenate(out_s), np.concatenate(out_i)

    def fit(self, k):
        yw = (self.y * self.sw)[None, :]
        sse, idx = self.best(k, yw)
        combo = self.sets[k][0][idx[0]]
        joins = self.x[list(combo)]
        X = design(self.x, joins)
        Xw = X * self.sw[:, None]
        beta, *_ = np.linalg.lstsq(Xw, self.y * self.sw, rcond=None)
        p = X.shape[1]
        s2 = float(sse[0]) / (self.n - p - k)  # joinpoint locations count as parameters
        cov = s2 * np.linalg.inv(Xw.T @ Xw)
        return dict(k=k, joins=joins, beta=beta, cov=cov, sse=float(sse[0]),
                    df=self.n - p - k, fitted=X @ beta)

    def perm_test(self, k0, k1, nperm=4499, seed=20260731):
        """Kim et al. (2000) permutation test of k0 against k1 joinpoints."""
        f0 = self.fit(k0)
        f1 = self.fit(k1)
        stat = (f0["sse"] - f1["sse"]) / f1["sse"]
        r0w = (self.y - f0["fitted"]) * self.sw
        fit0w = f0["fitted"] * self.sw
        rng = np.random.default_rng(seed + 100 * k0 + k1)
        perms = np.stack([rng.permutation(r0w) for _ in range(nperm)])
        Yw = fit0w[None, :] + perms
        s0, _ = self.best(k0, Yw)
        s1, _ = self.best(k1, Yw)
        null = (s0 - s1) / s1
        pval = (1 + np.sum(null >= stat - 1e-12)) / (nperm + 1)
        return dict(k0=k0, k1=k1, stat=float(stat), p=float(pval))

    def select(self, alpha=0.05, nperm=4499):
        """Sequential procedure: test a vs b, starting a=0, b=kmax; Bonferroni alpha/(b-a)."""
        a, b = 0, self.kmax
        tests = []
        while a < b:
            t = self.perm_test(a, b, nperm=nperm)
            t["alpha_adj"] = alpha / (b - a)
            t["reject"] = t["p"] < t["alpha_adj"]
            tests.append(t)
            if t["reject"]:
                a += 1
            else:
                b -= 1
        return a, tests

    def bic_select(self):
        out = []
        for k in range(self.kmax + 1):
            f = self.fit(k)
            p = 2 + 2 * k  # intercept, slope, k slope changes, k locations
            bic = np.log(f["sse"] / self.n) + p * np.log(self.n) / self.n
            out.append((k, float(bic)))
        return min(out, key=lambda t: t[1])[0], out

    @staticmethod
    def segments(fit, x, alpha=0.05):
        """Segment APCs and AAPC over the full range with t intervals."""
        joins = list(fit["joins"])
        edges = [x[0]] + joins + [x[-1]]
        beta, cov, df = fit["beta"], fit["cov"], fit["df"]
        t = stats.t.ppf(1 - alpha / 2, df)
        segs = []
        L_all = []
        for i in range(len(edges) - 1):
            L = np.zeros(len(beta))
            L[1] = 1
            for j in range(i):
                L[2 + j] = 1
            b = L @ beta
            se = float(np.sqrt(L @ cov @ L))
            segs.append(dict(start=int(edges[i]), end=int(edges[i + 1]),
                             apc=100 * (np.exp(b) - 1), lo=100 * (np.exp(b - t * se) - 1),
                             hi=100 * (np.exp(b + t * se) - 1),
                             p=float(2 * stats.t.sf(abs(b / se), df))))
            L_all.append((edges[i + 1] - edges[i], L))
        tot = sum(wi for wi, _ in L_all)
        La = sum((wi / tot) * L for wi, L in L_all)
        b = La @ beta
        se = float(np.sqrt(La @ cov @ La))
        aapc = dict(apc=100 * (np.exp(b) - 1), lo=100 * (np.exp(b - t * se) - 1),
                    hi=100 * (np.exp(b + t * se) - 1), p=float(2 * stats.t.sf(abs(b / se), df)))
        return segs, aapc
