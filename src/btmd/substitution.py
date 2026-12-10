"""Analyses of substitution between behaviour blocks and of deaths leaving them.

age_offset        change in C71, D43.0-D43.2 and D33.0-D33.2 rates between
                  1999-2003 and 2020-2024 within age bands, the share of the
                  D43 fall offset by a C71 rise, and expected versus observed
                  deaths at the earlier rates, with Poisson bootstrap intervals
old_age_detail    the same for five-year age groups from 75 years (C71 and D43)
any_mention       records with a brain code in any cause field (definition that
                  does not depend on underlying-cause selection)
d43_attribution   underlying cause of records that mention D43.0-D43.2
destinations      candidate destination codes as underlying cause by age
cns_wide          C70-C72 series
by_sex            uncertain-behaviour share by sex
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data as D
from .rates import AGE_GROUPS, STD_2000, aamr
from .trends import apc_loglinear

BANDS = {"0-14": AGE_GROUPS[:3], "15-44": AGE_GROUPS[3:6], "45-64": AGE_GROUPS[6:8],
         "65-74": AGE_GROUPS[8:9], "75-84": AGE_GROUPS[9:10], "85+": AGE_GROUPS[10:]}
P0, P1 = list(range(1999, 2004)), list(range(2020, 2025))
YEARS = list(range(1999, 2025))


def _panels():
    pop = D.population_panel()
    n = D.year_age_panel("narrow")["deaths"].fillna(0)
    u = D.year_age_panel("d43")["deaths"].fillna(0)
    b = D.year_age_panel("broad")["deaths"].fillna(0)
    o = (b - n - u).clip(lower=0)  # D33.0-D33.2
    return pop, n, u, o


def _arr(x, ages):
    """(year, age) Series -> array [len(YEARS), len(ages)]."""
    return np.array([[x.loc[(y, a)] for a in ages] for y in YEARS], float)


I0 = [YEARS.index(y) for y in P0]
I1 = [YEARS.index(y) for y in P1]


def _stats(N, U, O, P, w):
    """N, U, O: death arrays [..., years, ages]; P: population [years, ages];
    w: within-band standard weights. Rates per 100,000 pooled over each period,
    standardised within the band."""
    r = {}
    p0, p1 = P[I0].sum(0), P[I1].sum(0)
    for lab, X in [("c71", N), ("d43", U), ("d33", O)]:
        r[f"{lab}_0"] = (X[..., I0, :].sum(-2) / p0 * w).sum(-1) * 1e5
        r[f"{lab}_1"] = (X[..., I1, :].sum(-2) / p1 * w).sum(-1) * 1e5
        r[f"d_{lab}"] = r[f"{lab}_1"] - r[f"{lab}_0"]
    r["broad_0"] = r["c71_0"] + r["d43_0"] + r["d33_0"]
    r["broad_1"] = r["c71_1"] + r["d43_1"] + r["d33_1"]
    r["d_broad"] = r["broad_1"] - r["broad_0"]
    with np.errstate(divide="ignore", invalid="ignore"):
        r["offset"] = np.where(r["d_d43"] < 0, r["d_c71"] / -r["d_d43"], np.nan)
    for lab, X in [("c71", N), ("d43", U)]:
        exp = (X[..., I0, :].sum(-2) / p0 * p1).sum(-1)
        r[f"exp_{lab}"] = exp
        r[f"obs_{lab}"] = X[..., I1, :].sum((-2, -1))
    r["excess_c71"] = r["obs_c71"] - r["exp_c71"]
    r["deficit_d43"] = r["exp_d43"] - r["obs_d43"]
    return r


def age_offset(nboot=4999, seed=20261210):
    pop, n, u, o = _panels()
    rng = np.random.default_rng(seed)
    out = {}
    bands = dict(BANDS)
    bands["75+"] = AGE_GROUPS[9:]
    bands["all ages"] = AGE_GROUPS
    keys = ["d_c71", "d_d43", "d_d33", "d_broad", "offset", "excess_c71", "deficit_d43"]
    for name, ages in bands.items():
        w = (STD_2000.loc[ages] / STD_2000.loc[ages].sum()).values
        N, U, O, P = _arr(n, ages), _arr(u, ages), _arr(o, ages), _arr(pop, ages)
        est = _stats(N, U, O, P, w)
        bs = _stats(rng.poisson(N, (nboot,) + N.shape).astype(float),
                    rng.poisson(U, (nboot,) + U.shape).astype(float),
                    rng.poisson(O, (nboot,) + O.shape).astype(float), P, w)
        ci = {k: [float(np.nanpercentile(bs[k], 2.5)), float(np.nanpercentile(bs[k], 97.5))] for k in keys}
        idx = [(y, a) for y in YEARS for a in ages]
        hidden = int(sum(D.year_age_panel(d).loc[idx, "hidden"].sum() for d in ["narrow", "d43", "broad"]))
        out[name] = dict(est={k: float(v) for k, v in est.items()}, ci=ci, hidden_cells=hidden)
    return out


def _load_new(qid, n, vals=("deaths", "pop", "crude")):
    """Load a revision table for D77 (to 2020) and D157 (from 2021) and return the
    rows with integer year; hidden or suppressed cells have deaths = NaN."""
    frames = []
    for ds, lim in [("d77", lambda y: y <= 2020), ("d157", lambda y: y >= 2021)]:
        t = D.load_new(f"{qid}_{ds}", n, list(vals))
        t = t[~t.is_total].copy()
        t["year"] = t.label1.astype(int)
        frames.append(t[t.year.map(lim)])
    return pd.concat(frames)


def _std_series(df, age_col="label2"):
    """Age-standardised rate by year from a year x ten-year-age table; suppressed
    cells at 0 (rate) and at 9 (upper bound)."""
    recs = []
    pop_ref = D.population_panel()
    for y, g in df.groupby("year"):
        g = g[g[age_col].isin(AGE_GROUPS)].set_index(age_col)
        d = g["deaths"].reindex(AGE_GROUPS)
        p = g["pop"].reindex(AGE_GROUPS)
        p = p.fillna(pop_ref.loc[y])
        r = aamr(d.fillna(0), p)
        r9 = aamr(d.fillna(9), p)
        recs.append(dict(year=y, rate=r["rate"], lo=r["lo"], hi=r["hi"], var=r["var"],
                         rate_ub=r9["rate"], deaths=float(d.fillna(0).sum()),
                         hidden=int(d.isna().sum())))
    return pd.DataFrame(recs).set_index("year")


def _trend(s):
    return dict(wls_hac=apc_loglinear(s.index.values, s.rate.values, s["var"].values, cov="hac"),
                r1999=float(s.rate.iloc[0]), r2024=float(s.rate.iloc[-1]),
                pct=float(100 * (s.rate.iloc[-1] / s.rate.iloc[0] - 1)))


def any_mention():
    df = _load_new("mcd_brainany_year_age", 2)
    s = _std_series(df)
    return s, _trend(s)


def cns_wide():
    df = _load_new("nat_year_age_c70c72", 2)
    s = _std_series(df)
    return s, _trend(s)


def d43_attribution():
    """Records mentioning D43.0-D43.2 by year and underlying cause (113 list).

    The denominator is the sum of the mutually exclusive top-level categories
    (labels marked '#', excluding the two subcategories that are also contained
    in broader categories); suppressed categories count as zero, so the
    denominator is a lower bound (by at most 9 per suppressed category)."""
    from .descriptive import OVERLAP_113
    df = _load_new("mcd_d43_year_ucd113", 2)
    lab = df.label2.astype(str)
    rows = []
    for y, g in df.groupby("year"):
        gl = g.label2.astype(str)
        top = g[gl.str.startswith("#") & ~gl.isin(OVERLAP_113)]
        den = float(top.deaths.fillna(0).sum())
        nb = float(top[top.label2.str.startswith("#In situ neoplasms")].deaths.fillna(0).sum())
        mal = float(top[top.label2.str.startswith("#Malignant neoplasms")].deaths.fillna(0).sum())
        cns = g[gl.str.startswith("Malignant neoplasms of meninges, brain")].deaths
        cns_v = float(cns.iloc[0]) if len(cns) and cns.notna().iloc[0] else 0.0
        rows.append(dict(year=y, total=den, d00_d48=nb, c70_c72=cns_v, other_malignant=mal - cns_v,
                         other=den - nb - mal, suppressed_top=int(top.deaths.isna().sum()),
                         c70_c72_suppressed=bool(len(cns) and cns.isna().iloc[0])))
    piv = pd.DataFrame(rows).set_index("year")
    piv["pct_d00_d48"] = 100 * piv.d00_d48 / piv.total
    return piv, df


def c71_records_by_year():
    """Records mentioning C71 anywhere, annual totals."""
    frames = []
    for ds, lim in [("d77", lambda y: y <= 2020), ("d157", lambda y: y >= 2021)]:
        t = D.load_new(f"mcd_c71_records_by_year_{ds}", 1, ["deaths", "pop", "crude"])
        t = t[~t.is_total].copy()
        t["year"] = t.label1.astype(int)
        frames.append(t[t.year.map(lim)])
    return pd.concat(frames).set_index("year")["deaths"]


def destinations():
    """Candidate destination codes as underlying cause: rate per 100,000 by year,
    age band and code; suppressed cells at 0, with the count of such cells."""
    df = _load_new("ucd_dest_year_age_code", 3)
    df = df[df.label2.isin(AGE_GROUPS)]
    df["code"] = df.code3.astype(str)
    pop = D.population_panel()
    rows = []
    for (y, code), g in df.groupby(["year", "code"]):
        g = g.set_index("label2")
        for band, ages in {"<65": AGE_GROUPS[:8], "65-74": AGE_GROUPS[8:9], "75-84": AGE_GROUPS[9:10],
                           "85+": AGE_GROUPS[10:], "all ages": AGE_GROUPS}.items():
            d = g["deaths"].reindex(ages)
            p = pop.loc[y].reindex(ages)
            rows.append(dict(year=y, code=code, label=g.label3.iloc[0], band=band,
                             deaths=float(d.fillna(0).sum()), hidden=int(d.isna().sum()),
                             rate=float(d.fillna(0).sum() / p.sum() * 1e5)))
    return pd.DataFrame(rows)


def old_age_detail(nboot=4999, seed=11):
    """C71 and D43.0-D43.2 by five-year age group from 75 years (split by the
    113-cause list). WONDER gives no population for five-year groups above 84
    years, so the comparison uses the D43 share of C71 plus D43 deaths in each
    group and period (exact binomial interval); rates and the offset ratio are
    given for 75-79 and 80-84 years."""
    from scipy import stats as st
    df = _load_new("nat_year_age5_c71d43", 3)
    lab = df.label3.astype(str)
    df["blk"] = np.where(lab.str.contains("meninges, brain"), "c71",
                         np.where(lab.str.contains("In situ neoplasms"), "d43", "other"))
    df["age5"] = df.label2.astype(str)
    groups = {"75-79": ["75-79 years"], "80-84": ["80-84 years"], "85-89": ["85-89 years"],
              "90-94": ["90-94 years"], "95+": ["95-99 years", "100+ years"]}
    rng = np.random.default_rng(seed)
    out = {}
    for g, labs in groups.items():
        sub = df[df.age5.isin(labs)]
        res = {}
        cnt = {}
        for per, yrs in [("0", P0), ("1", P1)]:
            x = sub[sub.year.isin(yrs)]
            c = float(x[x.blk == "c71"].deaths.fillna(0).sum())
            u = float(x[x.blk == "d43"].deaths.fillna(0).sum())
            res[f"c71_n_{per}"], res[f"d43_n_{per}"] = c, u
            res[f"hidden_{per}"] = int(x[x.blk.isin(["c71", "d43"])].deaths.isna().sum())
            m = c + u
            res[f"share_{per}"] = 100 * u / m
            res[f"share_{per}_ci"] = [100 * float(st.beta.ppf(0.025, u, m - u + 1)),
                                     100 * float(st.beta.ppf(0.975, u + 1, m - u))]
            p = x[x.blk == "c71"].drop_duplicates(["year", "age5"])["pop"]
            if p.notna().all() and len(p):
                cnt[per] = (c, u, float(p.sum()))
        if len(cnt) == 2:
            for per in ["0", "1"]:
                c, u, p = cnt[per]
                res[f"c71_rate_{per}"], res[f"d43_rate_{per}"] = c / p * 1e5, u / p * 1e5
            res["d_c71"] = res["c71_rate_1"] - res["c71_rate_0"]
            res["d_d43"] = res["d43_rate_1"] - res["d43_rate_0"]
            res["offset"] = res["d_c71"] / -res["d_d43"] if res["d_d43"] < 0 else np.nan
            c0, u0, p0 = cnt["0"]
            c1, u1, p1 = cnt["1"]
            bc0, bu0 = rng.poisson(c0, nboot) / p0, rng.poisson(u0, nboot) / p0
            bc1, bu1 = rng.poisson(c1, nboot) / p1, rng.poisson(u1, nboot) / p1
            dd = bu1 - bu0
            off = np.where(dd < 0, (bc1 - bc0) / -dd, np.nan)
            res["offset_ci"] = [float(np.nanpercentile(off, 2.5)), float(np.nanpercentile(off, 97.5))]
        out[g] = res
    return out


def by_sex():
    df = _load_new("nat_year_sex_c71d43", 3)
    lab = df.label3.astype(str)
    df["blk"] = np.where(lab.str.contains("meninges, brain"), "c71",
                         np.where(lab.str.contains("In situ neoplasms"), "d43", "other"))
    out = {}
    for sex, g in df.groupby("label2"):
        r = {}
        for per, yrs in [("1999-2003", P0), ("2020-2024", P1)]:
            x = g[g.year.isin(yrs)]
            c = float(x[x.blk == "c71"].deaths.fillna(0).sum())
            u = float(x[x.blk == "d43"].deaths.fillna(0).sum())
            r[per] = dict(c71=c, d43=u, share=100 * u / (c + u))
        out[str(sex)] = r
    return out


DEST_GROUPS = {"G93.5-G93.6": ["G93.5", "G93.6"], "G93.8-G93.9": ["G93.8", "G93.9"],
               "R90.0": ["R90.0"], "C79.3": ["C79.3"], "C80": ["C80.0", "C80.9", "C80"],
               "D48.9": ["D48.9"]}


def destination_summary(dest):
    """Period rates (1999-2003, 2020-2024, crude within band, per 100,000 per year),
    change and log-linear APC (HAC) for each destination group and band."""
    out = {}
    pop = D.population_panel()
    band_ages = {"<65": AGE_GROUPS[:8], "65-74": AGE_GROUPS[8:9], "75-84": AGE_GROUPS[9:10],
                 "85+": AGE_GROUPS[10:], "all ages": AGE_GROUPS}
    for g, codes in DEST_GROUPS.items():
        sub = dest[dest.code.isin(codes)]
        if sub.empty:
            out[g] = None
            continue
        out[g] = {"label": "; ".join(sorted(sub.label.unique()))}
        for band, ages in band_ages.items():
            x = sub[sub.band == band].groupby("year").agg(deaths=("deaths", "sum"), hidden=("hidden", "sum"))
            x = x.reindex(YEARS).fillna(0)
            p = pd.Series({y: float(pop.loc[y].reindex(ages).sum()) for y in YEARS})
            rate = x.deaths / p * 1e5
            r0 = float(x.deaths.loc[P0].sum() / p.loc[P0].sum() * 1e5)
            r1 = float(x.deaths.loc[P1].sum() / p.loc[P1].sum() * 1e5)
            tr = apc_loglinear(np.array(YEARS), rate.values, None, cov="hac") if (rate > 0).all() else None
            out[g][band] = dict(rate_0=r0, rate_1=r1, change=r1 - r0, deaths_0=float(x.deaths.loc[P0].sum()),
                                deaths_1=float(x.deaths.loc[P1].sum()), hidden=int(x.hidden.sum()), apc=tr,
                                series=[float(v) for v in rate.values])
    return out


PM = list(range(2010, 2015))
LEAK_GROUPS = ["G93.5-G93.6", "G93.8-G93.9", "D48.9"]


def destination_timing(dest):
    """Combined rate of the candidate destination codes G93.5-G93.6, G93.8-G93.9
    and D48.9 as underlying cause, pooled over 1999-2003, 2010-2014 and 2020-2024,
    at 75-84, 85+ and 75+ years (75+ standardised within the band to the 2000
    standard), and the year of the lowest annual G93.8-G93.9 rate at 85+."""
    pop = D.population_panel()
    codes = [c for g in LEAK_GROUPS for c in DEST_GROUPS[g]]
    sub = dest[dest.code.isin(codes)]
    out = {}
    per = {"0": P0, "m": PM, "1": P1}
    band_rate = {}
    for band, ages in {"75-84": AGE_GROUPS[9:10], "85+": AGE_GROUPS[10:]}.items():
        x = sub[sub.band == band].groupby("year").deaths.sum().reindex(YEARS).fillna(0)
        p = pd.Series({y: float(pop.loc[y].reindex(ages).sum()) for y in YEARS})
        band_rate[band] = {k: float(x.loc[v].sum() / p.loc[v].sum() * 1e5) for k, v in per.items()}
    w = STD_2000.loc[AGE_GROUPS[9:]] / STD_2000.loc[AGE_GROUPS[9:]].sum()
    band_rate["75+"] = {k: float(w.iloc[0] * band_rate["75-84"][k] + w.iloc[1] * band_rate["85+"][k]) for k in per}
    for band, r in band_rate.items():
        out[band] = dict(rate_0=r["0"], rate_m=r["m"], rate_1=r["1"], change=r["1"] - r["0"],
                         change_after_2010_2014=r["1"] - r["m"])
    g = sub[(sub.band == "85+") & sub.code.isin(DEST_GROUPS["G93.8-G93.9"])]
    s = g.groupby("year").deaths.sum().reindex(YEARS).fillna(0)
    p = pd.Series({y: float(pop.loc[y].reindex(AGE_GROUPS[10:]).sum()) for y in YEARS})
    r = s / p * 1e5
    out["g938_85p_min_year"] = int(r.idxmin())
    out["g938_85p_min_rate"] = float(r.min())
    out["g938_85p_rate_1999"] = float(r.loc[1999])
    out["g938_85p_rate_2024"] = float(r.loc[2024])
    return out
