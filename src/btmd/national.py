"""National analyses: counts, standardised series, trends, decomposition."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2

from . import data as D
from .rates import AGE_GROUPS, STD_2000, SUPPRESSION_MAX, aamr
from .trends import apc_loglinear, apc_poisson
from .joinpoint import Joinpoint

YEARS = list(range(1999, 2025))
DEFS = ["narrow", "broad", "d43"]


def splice_checks():
    """Compare D77 and D157 in the overlap years 2018-2020, cell by cell."""
    out = {}
    for d in DEFS:
        a = D.load_api(f"nat_year_age_{d}_d77")
        b = D.load_api(f"nat_year_age_{d}_d157")
        a = a[~a.is_total & a.label1.isin(["2018", "2019", "2020"])].set_index(["label1", "label2"])
        b = b[~b.is_total & b.label1.isin(["2018", "2019", "2020"])].set_index(["label1", "label2"])
        j = a[["deaths", "pop"]].join(b[["deaths", "pop"]], lsuffix="_a", rsuffix="_b", how="outer")
        out[f"age_{d}"] = dict(cells=int(len(j)),
                               death_mismatch=int((j.deaths_a.fillna(-1) != j.deaths_b.fillna(-1)).sum()),
                               pop_mismatch=int((j.pop_a.fillna(-1) != j.pop_b.fillna(-1)).sum()))
    for d in ["narrow", "broad"]:
        a = D.load_api(f"nat_year_{d}_d77")
        b = D.load_api(f"nat_year_{d}_d157")
        a = a[~a.is_total].set_index("label1")
        b = b[~b.is_total].set_index("label1")
        yrs = ["2018", "2019", "2020"]
        out[f"year_{d}"] = dict(identical=bool((a.loc[yrs, "deaths"] == b.loc[yrs, "deaths"]).all()
                                               and (a.loc[yrs, "pop"] == b.loc[yrs, "pop"]).all()))
    for q in ["c71code", "dcode"]:
        a = D.load_api(f"nat_year_{q}_d77")
        b = D.load_api(f"nat_year_{q}_d157")
        a = a[~a.is_total & a.label1.isin(["2018", "2019", "2020"])].set_index(["label1", "code2"])
        b = b[~b.is_total & b.label1.isin(["2018", "2019", "2020"])].set_index(["label1", "code2"])
        j = a[["deaths"]].join(b[["deaths"]], lsuffix="_a", rsuffix="_b", how="outer")
        out[f"code_{q}"] = dict(cells=int(len(j)),
                                mismatch=int((j.deaths_a.fillna(-1) != j.deaths_b.fillna(-1)).sum()))
    return out


def annual_counts():
    """Year-level counts from WONDER totals (never from sums of displayed cells)."""
    rows = []
    tot = {}
    for d in ["narrow", "broad"]:
        a = D.load_api(f"nat_year_{d}_d77")
        b = D.load_api(f"nat_year_{d}_d157")
        a = a[~a.is_total]
        b = b[~b.is_total]
        a = a[a.label1.astype(int) <= 2020]
        b = b[b.label1.astype(int) >= 2021]
        x = pd.concat([a, b]).assign(year=lambda z: z.label1.astype(int)).set_index("year")
        tot[d] = x
    codes = []
    for q, lim in [("nat_year_c71code_d77", lambda y: y <= 2020), ("nat_year_c71code_d157", lambda y: y >= 2021)]:
        t = D.load_api(q)
        t = t[~t.is_total]
        t["year"] = t.label1.astype(int)
        codes.append(t[t.year.map(lim)])
    c71 = pd.concat(codes)
    dcs = []
    for q, lim in [("nat_year_dcode_d77", lambda y: y <= 2020), ("nat_year_dcode_d157", lambda y: y >= 2021)]:
        t = D.load_api(q)
        t = t[~t.is_total]
        t["year"] = t.label1.astype(int)
        dcs.append(t[t.year.map(lim)])
    dc = pd.concat(dcs)
    hidden_d43 = []
    for y in YEARS:
        cc = c71[c71.year == y].set_index("code2")["deaths"]
        dd = dc[dc.year == y].set_index("code2")["deaths"]
        d43_shown = [c for c in D.D43_BRAIN if c in dd.index]
        if len(d43_shown) < 3:
            hidden_d43.append(y)
        d43 = float(dd.reindex(D.D43_BRAIN).sum()) if len(d43_shown) == 3 else np.nan
        # cerebral and unspecified meninges (the spinal codes D32.1/D42.1 are
        # frequently suppressed and are left out of the annual series)
        men_unc = dd.reindex(["D42.0", "D42.9"])
        men_ben = dd.reindex(["D32.0", "D32.9"])
        rows.append(dict(
            year=y, dataset=tot["narrow"].loc[y, "dataset"],
            narrow=int(tot["narrow"].loc[y, "deaths"]), broad=int(tot["broad"].loc[y, "deaths"]),
            pop=int(tot["narrow"].loc[y, "pop"]),
            c71_9=int(cc.get("C71.9")), c71_subsites_hidden=int(10 - len(cc)),
            d43=d43,
            d42_cer_unsp=float(men_unc.sum()) if men_unc.notna().all() else np.nan,
            d32_cer_unsp=float(men_ben.sum()) if men_ben.notna().all() else np.nan,
            wonder_aadj_narrow=float(tot["narrow"].loc[y, "aadj"]),
            wonder_aadj_broad=float(tot["broad"].loc[y, "aadj"]),
        ))
    df = pd.DataFrame(rows).set_index("year")
    df["pct_c71_9"] = 100 * df.c71_9 / df.narrow
    df["pct_d43_of_broad"] = 100 * df.d43 / df.broad
    return df, hidden_d43


def standardised_series(fill: float = 0.0):
    """AAMR per year and definition; hidden cells set to `fill` deaths."""
    pop = D.population_panel()
    out = {}
    hidden = {}
    for d in DEFS:
        p = D.year_age_panel(d)
        hidden[d] = [(int(y), a) for (y, a) in p.index[p.hidden]]
        recs = []
        for y in YEARS:
            sub = p.loc[y]
            deaths = sub["deaths"].fillna(fill)
            r = aamr(deaths, pop.loc[y])
            r["year"] = y
            recs.append(r)
        out[d] = pd.DataFrame(recs).set_index("year")
    return out, hidden, pop


def trend_table(series):
    """Whole-period APC under several estimators for each definition."""
    res = {}
    for d, s in series.items():
        yrs, r, v = s.index.values, s.rate.values, s["var"].values
        res[d] = dict(
            wls_hac=apc_loglinear(yrs, r, v, cov="hac"),
            wls_classical=apc_loglinear(yrs, r, v, cov="classical"),
            ols_classical=apc_loglinear(yrs, r, None, cov="classical"),
            ols_hac=apc_loglinear(yrs, r, None, cov="hac"),
            wls_ar1=apc_loglinear(yrs, r, v, cov="ar1"),
        )
    return res


def poisson_trends(fill=0.0):
    pop = D.population_panel()
    res = {}
    for d in DEFS:
        p = D.year_age_panel(d).copy()
        p["deaths"] = p["deaths"].fillna(fill)
        p["pop"] = pop
        p = p.reset_index()
        res[d] = dict(quasipoisson=apc_poisson(p, "quasipoisson"), negbin=apc_poisson(p, "negbin"))
    return res


def ratio_series(series):
    """Annual ratio of the broad to the C71 rate with the delta-method variance of
    its logarithm. C71 deaths are nested in broad deaths, so with Poisson counts
    in each age group Cov(broad, C71) = Var(C71) for the standardised rates and
    Var(log B - log N) = Var(B)/B^2 + Var(N)/N^2 - 2 Var(N)/(B N)."""
    b, n = series["broad"], series["narrow"]
    ratio = b.rate / n.rate
    vlog = b["var"] / b.rate ** 2 + n["var"] / n.rate ** 2 - 2 * n["var"] / (b.rate * n.rate)
    return pd.DataFrame({"rate": ratio, "var": vlog * ratio ** 2})


def ratio_trend(series):
    """Difference in log-linear slopes, broad minus narrow, via the log rate ratio.

    Narrow deaths are a subset of broad deaths, so the two APCs are not
    independent; regressing log(broad/narrow) on year gives the difference in
    slopes with an interval that accounts for the dependence.
    """
    rs = ratio_series(series)
    return dict(weighted=apc_loglinear(rs.index.values, rs.rate.values, rs["var"].values, cov="hac"),
                unweighted=apc_loglinear(rs.index.values, rs.rate.values, None, cov="hac"))


def joinpoint_all(series, nperm=4499):
    out = {}
    for d, s in series.items():
        jp = Joinpoint(s.index.values, s.rate.values, s["var"].values)
        k, tests = jp.select(nperm=nperm)
        fit = jp.fit(k)
        segs, aapc = Joinpoint.segments(fit, jp.x)
        kb, bics = jp.bic_select()
        fitb = jp.fit(kb)
        segb, aapcb = Joinpoint.segments(fitb, jp.x)
        # unweighted, minimum segment 4 years (the specification used in the draft)
        jp4 = Joinpoint(s.index.values, s.rate.values, None, kmax=2, end_min=3, between_min=2)
        k4, tests4 = jp4.select(nperm=999)
        fit4 = jp4.fit(k4)
        seg4, aapc4 = Joinpoint.segments(fit4, jp4.x)
        aapc_by_k = []
        for kk in range(jp.kmax + 1):
            fk = jp.fit(kk)
            aapc_by_k.append(dict(k=kk, joins=[int(j) for j in fk["joins"]], aapc=Joinpoint.segments(fk, jp.x)[1]))
        _, aapc4 = Joinpoint.segments(fit4, jp4.x)
        out[d] = dict(kmax=jp.kmax, k=k, aapc_by_k=aapc_by_k, joins=[int(j) for j in fit["joins"]], tests=tests,
                      segments=segs, aapc=aapc, fitted=list(np.exp(fit["fitted"])),
                      bic=dict(k=kb, table=bics, joins=[int(j) for j in fitb["joins"]],
                               segments=segb, aapc=aapcb),
                      draft_spec=dict(k=k4, joins=[int(j) for j in fit4["joins"]], tests=tests4,
                                      segments=seg4, aapc=aapc4))
    return out


def decomposition(series, pop):
    """Contributions of each code block to the change in the broad rate, and a
    counterfactual for the number of uncertain-behaviour deaths."""
    n, b, u = series["narrow"], series["broad"], series["d43"]
    y0, y1 = 1999, 2024
    d_b = b.rate[y1] - b.rate[y0]
    d_n = n.rate[y1] - n.rate[y0]
    d_u = u.rate[y1] - u.rate[y0]
    d_33 = d_b - d_n - d_u
    # expected D43 and C71 deaths in 2024 at 1999 age-specific rates
    exp = {}
    for d in ["narrow", "d43"]:
        p = D.year_age_panel(d)
        r0 = p.loc[y0, "deaths"].fillna(0) / pop.loc[y0]
        exp[d] = dict(expected=float((r0 * pop.loc[y1]).sum()),
                      observed=float(p.loc[y1, "deaths"].fillna(0).sum()))
    return dict(change_broad=d_b, change_narrow=d_n, change_d43=d_u, change_d33=d_33,
                share_of_broad_change_d43=d_u / d_b, share_of_broad_change_narrow=d_n / d_b,
                expected_2024_at_1999_rates=exp,
                narrow_if_all_d43_moved=n.rate[y1] - d_u)


def suppression_bounds(series_lo, series_hi, trends_lo, trends_hi):
    out = {}
    for d in DEFS:
        diff = (series_hi[d].rate - series_lo[d].rate)
        out[d] = dict(max_rate_diff=float(diff.max()),
                      apc_lo=trends_lo[d]["wls_hac"]["apc"], apc_hi=trends_hi[d]["wls_hac"]["apc"])
    return out


def age_band_d43():
    """Uncertain-behaviour share of broad deaths and D43 rate trend by broad age band."""
    bands = {"0-14": AGE_GROUPS[:3], "15-44": AGE_GROUPS[3:6], "45-64": AGE_GROUPS[6:8],
             "65-74": AGE_GROUPS[8:9], "75-84": AGE_GROUPS[9:10], "85+": AGE_GROUPS[10:]}
    pop = D.population_panel()
    pb = D.year_age_panel("broad")
    pu = D.year_age_panel("d43")
    pn = D.year_age_panel("narrow")
    rows = []
    for name, ages in bands.items():
        for period, yrs in [("1999-2003", range(1999, 2004)), ("2020-2024", range(2020, 2025))]:
            idx = [(y, a) for y in yrs for a in ages]
            bu, bb, bn = pu.loc[idx, "deaths"], pb.loc[idx, "deaths"], pn.loc[idx, "deaths"]
            pp = pop.loc[idx].sum()
            rows.append(dict(band=name, period=period,
                             d43=float(bu.fillna(0).sum()), broad=float(bb.fillna(0).sum()),
                             narrow=float(bn.fillna(0).sum()),
                             hidden_cells=int(bu.isna().sum() + bb.isna().sum() + bn.isna().sum()),
                             pop=float(pp)))
        # D43 crude rate trend within band (log-linear, HAC)
        yrs = np.array(YEARS)
        rate_u = np.array([pu.loc[[(y, a) for a in ages], "deaths"].fillna(0).sum() /
                           pop.loc[[(y, a) for a in ages]].sum() for y in YEARS])
        rate_n = np.array([pn.loc[[(y, a) for a in ages], "deaths"].fillna(0).sum() /
                           pop.loc[[(y, a) for a in ages]].sum() for y in YEARS])
        rate_b = np.array([pb.loc[[(y, a) for a in ages], "deaths"].fillna(0).sum() /
                           pop.loc[[(y, a) for a in ages]].sum() for y in YEARS])
        # exact Poisson 95% limits of the annual rates (counts with hidden cells at zero)
        ci = {}
        for lab, pnl in [("d43", pu), ("narrow", pn), ("broad", pb)]:
            dd = np.array([pnl.loc[[(y, a) for a in ages], "deaths"].fillna(0).sum() for y in YEARS])
            pp = np.array([pop.loc[[(y, a) for a in ages]].sum() for y in YEARS])
            lo = np.where(dd > 0, chi2.ppf(0.025, 2 * dd) / 2, 0.0) / pp * 1e5
            hi = chi2.ppf(0.975, 2 * dd + 2) / 2 / pp * 1e5
            ci[lab] = [[float(a), float(b)] for a, b in zip(lo, hi)]
        rows.append(dict(band=name, period="trend",
                         ci_d43=ci["d43"], ci_narrow=ci["narrow"], ci_broad=ci["broad"],
                         apc_d43=apc_loglinear(yrs, rate_u, None, cov="hac"),
                         apc_narrow=apc_loglinear(yrs, rate_n, None, cov="hac"),
                         apc_broad=apc_loglinear(yrs, rate_b, None, cov="hac"),
                         rate_d43=list(rate_u * 1e5), rate_narrow=list(rate_n * 1e5),
                         rate_broad=list(rate_b * 1e5)))
    return rows
