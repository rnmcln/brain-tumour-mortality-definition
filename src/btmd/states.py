"""State-level analyses (pooled 1999-2020, state of residence)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import data as D
from .rates import AGE_GROUPS, SUPPRESSION_MAX, aamr

DEFS = {"narrow": "state_age_narrow_d77", "broad": "state_age_broad_d77", "d43": "state_age_d43_d77"}
OLD = ["65-74 years", "75-84 years", "85+ years"]


def panels():
    """State x age deaths for each definition, with a shared population panel.

    A population is missing only where the cell is hidden in all three tables;
    for those cells (all are '< 1 year' or '1-4 years') the population is
    approximated for the suppression bound only (see pop_for_bounds).
    """
    p = {}
    for d, q in DEFS.items():
        df = D.load_form(q)
        p[d] = df.set_index(["state", "age"])[["deaths", "pop"]]
    states = sorted(set(p["narrow"].index.get_level_values(0)))
    full = pd.MultiIndex.from_product([states, AGE_GROUPS], names=["state", "age"])
    pop = pd.concat([p[d]["pop"].reindex(full) for d in p], axis=1).bfill(axis=1).iloc[:, 0]
    deaths = {d: p[d]["deaths"].reindex(full) for d in p}
    return states, deaths, pop


def pop_for_bounds(pop: pd.Series) -> tuple[pd.Series, int]:
    """Fill populations of cells hidden in every table (young age groups in
    small states) from the state's 25-34 years population and the national
    age ratio, 1999-2020. These cells have no displayed deaths in any
    definition; the approximation affects only the Fay-Feuer upper limit and
    the suppression upper bound."""
    pop = pop.copy()
    n_missing = int(pop.isna().sum())
    natpop = D.population_panel()
    nat = natpop[natpop.index.get_level_values(0) <= 2020].groupby(level=1).sum()
    for (s, a) in pop.index[pop.isna()]:
        ref = "25-34 years"
        pop[(s, a)] = pop[(s, ref)] * nat[a] / nat[ref]
    return pop, n_missing


def state_rates(states, deaths, pop, ages=None):
    ages = ages or AGE_GROUPS
    popb, _ = pop_for_bounds(pop)
    rows = []
    for s in states:
        r = {"state": s}
        for d in DEFS:
            dd = deaths[d].loc[s].reindex(ages)
            hidden = dd.isna()
            pp = pop.loc[s].reindex(ages)
            # primary: hidden cells contribute 0 deaths (cells with no displayed
            # population have no displayed deaths in any table and drop out)
            pp0 = pp.where(pp.notna(), popb.loc[s].reindex(ages))
            lo = aamr(dd.fillna(0), pp0, ages)
            hi = aamr(dd.fillna(SUPPRESSION_MAX), popb.loc[s].reindex(ages), ages)
            r[d] = lo["rate"]
            r[d + "_lo"] = lo["lo"]
            r[d + "_hi"] = lo["hi"]
            r[d + "_var"] = lo["var"]
            r[d + "_ub"] = hi["rate"]
            r[d + "_n"] = lo["deaths"]
            r[d + "_hidden"] = int(hidden.sum())
        r["d43_share"] = 100 * r["d43_n"] / r["broad_n"]
        rows.append(r)
    return pd.DataFrame(rows).set_index("state")


def between_var(est, var):
    """Method-of-moments between-state variance (DerSimonian-Laird form)."""
    w = 1 / var
    mu = np.sum(w * est) / np.sum(w)
    q = np.sum(w * (est - mu) ** 2)
    k = len(est)
    tau2 = max(0.0, (q - (k - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w)))
    return tau2, mu, q


def eb_shrink(est, var):
    tau2, mu, _ = between_var(est, var)
    b = tau2 / (tau2 + var)
    return mu + b * (est - mu), b


def quartile(x):
    r = stats.rankdata(x, method="average")
    return np.minimum((4 * (r - 0.5) / len(x)).astype(int), 3)


def disattenuated_corr(x, vx, y, vy):
    """Pearson correlation corrected for independent sampling error in x and y."""
    cxy = np.cov(x, y, ddof=1)[0, 1]
    sx2 = np.var(x, ddof=1) - np.mean(vx)
    sy2 = np.var(y, ddof=1) - np.mean(vy)
    return cxy / np.sqrt(sx2 * sy2), np.mean(vx) / np.var(x, ddof=1), np.mean(vy) / np.var(y, ddof=1)


def analyse(df, deaths, pop, states, nboot=4999, nsim=2000, seed=20260731):
    rng = np.random.default_rng(seed)
    out = {}
    n = len(df)
    out["n_states"] = n
    # descriptive ranges
    for k in ["d43_share", "d43", "narrow", "broad"]:
        out[f"range_{k}"] = dict(min=float(df[k].min()), max=float(df[k].max()),
                                 argmin=df[k].idxmin(), argmax=df[k].idxmax(),
                                 ratio=float(df[k].max() / df[k].min()),
                                 median=float(df[k].median()))
    # heterogeneity of the uncertain-behaviour share across states
    k_ = df["d43_n"].values
    m_ = df["broad_n"].values
    p0 = k_.sum() / m_.sum()
    chi2 = np.sum((k_ - m_ * p0) ** 2 / (m_ * p0 * (1 - p0)))
    out["share_heterogeneity"] = dict(chi2=float(chi2), df=n - 1, p=float(stats.chi2.sf(chi2, n - 1)),
                                      pooled_share=100 * float(p0))
    lg = np.log(k_ / (m_ - k_))
    vlg = 1 / k_ + 1 / (m_ - k_)
    tau2, mu, q = between_var(lg, vlg)
    shr, _ = eb_shrink(lg, vlg)
    shr_p = 100 / (1 + np.exp(-shr))
    out["share_eb"] = dict(tau_logit=float(np.sqrt(tau2)), min=float(shr_p.min()), max=float(shr_p.max()),
                           argmin=df.index[shr_p.argmin()], argmax=df.index[shr_p.argmax()],
                           ratio=float(shr_p.max() / shr_p.min()))
    df["d43_share_eb"] = shr_p
    # correlations
    def spear(a, b):
        r, p = stats.spearmanr(a, b)
        bs = []
        for _ in range(nboot):
            i = rng.integers(0, n, n)
            bs.append(stats.spearmanr(a[i], b[i])[0])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return dict(rho=float(r), p=float(p), lo=float(lo), hi=float(hi))
    u, nr, br, sh = df["d43"].values, df["narrow"].values, df["broad"].values, df["d43_share"].values
    out["spearman_d43rate_narrow"] = spear(u, nr)
    out["spearman_share_narrow"] = spear(sh, nr)
    out["spearman_narrow_broad"] = spear(nr, br)
    r_lin = stats.linregress(u, nr)
    out["linreg_narrow_on_d43rate"] = dict(slope=float(r_lin.slope), r2=float(r_lin.rvalue ** 2),
                                           p=float(r_lin.pvalue))
    # correlation corrected for sampling error (log scale, delta-method variances)
    lu, ln_ = np.log(u), np.log(nr)
    vlu, vln = df["d43_var"].values / u ** 2, df["narrow_var"].values / nr ** 2
    rc, relu, reln = disattenuated_corr(lu, vlu, ln_, vln)
    out["pearson_log_d43_narrow"] = dict(observed=float(np.corrcoef(lu, ln_)[0, 1]), corrected=float(rc),
                                         noise_share_var_d43=float(relu), noise_share_var_narrow=float(reln))
    eu, _ = eb_shrink(lu, vlu)
    en, _ = eb_shrink(ln_, vln)
    out["spearman_eb_d43_narrow"] = dict(rho=float(stats.spearmanr(eu, en)[0]),
                                         p=float(stats.spearmanr(eu, en)[1]))
    # dispersion of state rates, observed and net of sampling variance
    disp = {}
    for d in ["narrow", "broad"]:
        x, v = df[d].values, df[d + "_var"].values
        tau2, mu, q = between_var(x, v)
        disp[d] = dict(sd=float(np.std(x, ddof=1)), iqr=float(np.subtract(*np.percentile(x, [75, 25]))),
                       cv=float(100 * np.std(x, ddof=1) / np.mean(x)), tau=float(np.sqrt(tau2)),
                       mean=float(np.mean(x)), tau_rel=float(100 * np.sqrt(tau2) / np.mean(x)))
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, n, n)
        tn = between_var(df["narrow"].values[i], df["narrow_var"].values[i])[0]
        tb = between_var(df["broad"].values[i], df["broad_var"].values[i])[0]
        bs.append(np.sqrt(tb / tn) if tn > 0 else np.nan)
    disp["tau_ratio_broad_narrow"] = dict(est=disp["broad"]["tau"] / disp["narrow"]["tau"],
                                          lo=float(np.nanpercentile(bs, 2.5)), hi=float(np.nanpercentile(bs, 97.5)))
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, n, n)
        bs.append((np.std(br[i], ddof=1) / np.mean(br[i])) / (np.std(nr[i], ddof=1) / np.mean(nr[i])))
    disp["cv_ratio_broad_narrow"] = dict(est=float(disp["broad"]["cv"] / disp["narrow"]["cv"]),
                                         lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    out["dispersion"] = disp
    # quartile reclassification and a sampling-noise benchmark
    qn, qb = quartile(nr), quartile(br)
    moved = qn != qb
    out["quartile"] = dict(moved=int(moved.sum()), moved_states=list(df.index[moved]),
                           moved_by_more_than_one=int((np.abs(qn - qb) > 1).sum()),
                           kappa_weighted=float(_weighted_kappa(qn, qb)))
    df["q_narrow"], df["q_broad"] = qn, qb
    # benchmark: two independent Poisson replicates of the narrow age-specific
    # counts (hidden cells at 0); count states whose quartile differs.
    popb, _ = pop_for_bounds(pop)
    from .rates import STD_2000
    w = (STD_2000 / STD_2000.sum()).values
    lam = np.stack([deaths["narrow"].loc[s].reindex(AGE_GROUPS).fillna(0).values for s in states])
    pp = np.stack([popb.loc[s].reindex(AGE_GROUPS).values for s in states])
    sims = []
    sims_obs = []
    for _ in range(nsim):
        r1 = (rng.poisson(lam) / pp * w).sum(1)
        r2 = (rng.poisson(lam) / pp * w).sum(1)
        sims.append(int((quartile(r1) != quartile(r2)).sum()))
        sims_obs.append(int((quartile(r1) != qn).sum()))
    out["quartile_noise"] = dict(replicate_vs_replicate_median=float(np.median(sims)),
                                 replicate_vs_replicate_p95=float(np.percentile(sims, 95)),
                                 replicate_vs_replicate_p5=float(np.percentile(sims, 5)),
                                 replicate_vs_observed_median=float(np.median(sims_obs)))
    # suppression bounds
    out["hidden_cells"] = {d: int(df[d + "_hidden"].sum()) for d in DEFS}
    out["states_with_hidden"] = {d: int((df[d + "_hidden"] > 0).sum()) for d in DEFS}
    out["max_rate_bound_gap"] = {d: float((df[d + "_ub"] - df[d]).max()) for d in DEFS}
    out["max_rate_bound_gap_state"] = {d: (df[d + "_ub"] - df[d]).idxmax() for d in DEFS}
    ub = df[["d43_ub", "narrow_ub", "broad_ub"]]
    out["spearman_upper_bound_d43_narrow"] = float(stats.spearmanr(ub["d43_ub"], ub["narrow_ub"])[0])
    out["quartile_moved_upper_bound"] = int((quartile(ub["narrow_ub"].values) != quartile(ub["broad_ub"].values)).sum())
    return out


def _weighted_kappa(a, b, k=4):
    O = np.zeros((k, k))
    for i, j in zip(a, b):
        O[i, j] += 1
    W = np.array([[abs(i - j) / (k - 1) for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()


def old_age_sensitivity(states, deaths, pop):
    """Truncated standardisation to ages 65+, where no state cell is hidden."""
    df = state_rates(states, deaths, pop, ages=OLD)
    hid = int(sum(df[d + "_hidden"].sum() for d in DEFS))
    nr, br, u = df["narrow"].values, df["broad"].values, df["d43"].values
    return dict(hidden_cells=hid,
                spearman_d43rate_narrow=dict(zip(["rho", "p"], map(float, stats.spearmanr(u, nr)))),
                spearman_narrow_broad=float(stats.spearmanr(nr, br)[0]),
                quartile_moved=int((quartile(nr) != quartile(br)).sum()),
                share_range=[float(df.d43_share.min()), float(df.d43_share.max())],
                cv_narrow=float(100 * np.std(nr, ddof=1) / np.mean(nr)),
                cv_broad=float(100 * np.std(br, ddof=1) / np.mean(br))), df
