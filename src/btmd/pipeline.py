"""Run every analysis from the cached WONDER responses and write results/.

Outputs
  results/results.json            every quantity quoted in the paper
  results/tables/*.csv            analysis tables (derived; not version-controlled)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D
from . import descriptive as Desc
from . import national as N
from . import states as S

OUT = D.ROOT / "results"


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def run(nperm=4499, nboot=4999, nsim=2000):
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    R = {}
    R["splice"] = N.splice_checks()

    ac, hidden_d43_years = N.annual_counts()
    R["annual_hidden_d43_years"] = hidden_d43_years
    series, hidden, pop = N.standardised_series(0.0)
    series9, _, _ = N.standardised_series(9.0)
    R["national_hidden_cells"] = {d: [f"{y} {a}" for y, a in v] for d, v in hidden.items()}

    # year-level table
    yr = ac.copy()
    for d in N.DEFS:
        yr[f"aamr_{d}"] = series[d].rate
        yr[f"aamr_{d}_lo"] = series[d].lo
        yr[f"aamr_{d}_hi"] = series[d].hi
    yr["ratio_broad_narrow"] = yr.aamr_broad / yr.aamr_narrow
    yr.to_csv(OUT / "tables" / "national_year.csv")
    diffs = []
    for d in ["narrow", "broad"]:
        diffs.extend(list((yr[f"aamr_{d}"] - yr[f"wonder_aadj_{d}"]).abs()))
    R["wonder_aadj_check"] = dict(
        max_abs_diff=float(max(diffs)),
        n_agree_1dp=int(sum((yr[f"aamr_{d}"].round(1) == yr[f"wonder_aadj_{d}"]).sum() for d in ["narrow", "broad"])),
        n=2 * len(yr))

    R["years"] = {str(y): dict(
        narrow=int(yr.loc[y, "narrow"]), broad=int(yr.loc[y, "broad"]), d43=float(yr.loc[y, "d43"]),
        pct_c71_9=float(yr.loc[y, "pct_c71_9"]), pct_d43=float(yr.loc[y, "pct_d43_of_broad"]),
        aamr_narrow=[float(yr.loc[y, c]) for c in ["aamr_narrow", "aamr_narrow_lo", "aamr_narrow_hi"]],
        aamr_broad=[float(yr.loc[y, c]) for c in ["aamr_broad", "aamr_broad_lo", "aamr_broad_hi"]],
        aamr_d43=[float(yr.loc[y, c]) for c in ["aamr_d43", "aamr_d43_lo", "aamr_d43_hi"]],
        ratio=float(yr.loc[y, "ratio_broad_narrow"])) for y in yr.index}
    R["pct_c71_9_extremes"] = dict(max=float(yr.pct_c71_9.max()), argmax=[int(y) for y in yr.index[yr.pct_c71_9.round(1) == yr.pct_c71_9.round(1).max()]],
                                   min=float(yr.pct_c71_9.min()), argmin=int(yr.pct_c71_9.idxmin()))
    R["pooled_1999_2020"] = dict(
        narrow=int(D.load_api("nat_year_narrow_d77").query("is_total").deaths.iloc[0]),
        broad=int(D.load_api("nat_year_broad_d77").query("is_total").deaths.iloc[0]))
    R["pooled_2021_2024"] = dict(narrow=int(yr.loc[2021:2024, "narrow"].sum()), broad=int(yr.loc[2021:2024, "broad"].sum()))
    R["pooled_1999_2024"] = dict(narrow=R["pooled_1999_2020"]["narrow"] + R["pooled_2021_2024"]["narrow"],
                                 broad=R["pooled_1999_2020"]["broad"] + R["pooled_2021_2024"]["broad"],
                                 d43=float(yr.d43.sum()))
    R["change_counts"] = dict(narrow_1999=int(yr.loc[1999, "narrow"]), narrow_2024=int(yr.loc[2024, "narrow"]),
                              d43_1999=float(yr.loc[1999, "d43"]), d43_2024=float(yr.loc[2024, "d43"]))

    # trends
    T = N.trend_table(series)
    T9 = N.trend_table(series9)
    R["trend_loglinear"] = T
    R["trend_poisson"] = N.poisson_trends(0.0)
    R["trend_ratio"] = N.ratio_trend(series)
    R["suppression_national"] = N.suppression_bounds(series, series9, T, T9)
    J = N.joinpoint_all(series, nperm=nperm)
    R["joinpoint"] = J
    # joinpoint on the broad/narrow ratio (unweighted)
    from .joinpoint import Joinpoint
    ratio = series["broad"].rate / series["narrow"].rate
    jr = Joinpoint(ratio.index.values, ratio.values, None)
    kr, tests_r = jr.select(nperm=nperm)
    fr = jr.fit(kr)
    sr, ar = Joinpoint.segments(fr, jr.x)
    R["joinpoint_ratio"] = dict(k=kr, joins=[int(j) for j in fr["joins"]], tests=tests_r, segments=sr, aapc=ar)
    R["end_to_end"] = {d: dict(r1999=float(series[d].rate[1999]), r2024=float(series[d].rate[2024]),
                               pct=float(100 * (series[d].rate[2024] / series[d].rate[1999] - 1)))
                       for d in N.DEFS}
    R["decomposition"] = N.decomposition(series, pop)
    # observed 2024 counts from WONDER totals (the age-specific D43 table hides one infant cell)
    R["decomposition"]["expected_2024_at_1999_rates"]["d43"]["observed"] = float(yr.loc[2024, "d43"])
    R["decomposition"]["expected_2024_at_1999_rates"]["narrow"]["observed"] = float(yr.loc[2024, "narrow"])
    R["age_bands"] = N.age_band_d43()

    # descriptive
    codes = Desc.cns_codes()
    codes.to_csv(OUT / "tables" / "cns_codes_pooled_1999_2020.csv")
    R["codes_pooled"] = {c: float(v) for c, v in codes.deaths.items()}
    R["family_specificity"] = Desc.family_specificity(codes)
    R["comparators"] = Desc.comparator_specificity()
    R["age_specificity"] = Desc.age_specificity()
    R["attribution"] = Desc.attribution()

    # states
    st, de, sp = S.panels()
    sdf = S.state_rates(st, de, sp)
    R["states"] = S.analyse(sdf, de, sp, st, nboot=nboot, nsim=nsim)  # adds EB share and quartiles to sdf
    sens, sdf65 = S.old_age_sensitivity(st, de, sp)
    R["states_65plus"] = sens
    sdf.to_csv(OUT / "tables" / "state_1999_2020.csv")
    sdf65.to_csv(OUT / "tables" / "state_65plus_1999_2020.csv")
    R["states_table"] = {s: dict(share=float(r.d43_share), share_eb=float(r.d43_share_eb), d43=float(r.d43),
                                 narrow=float(r.narrow), broad=float(r.broad), q_narrow=int(r.q_narrow),
                                 q_broad=int(r.q_broad), d43_n=float(r.d43_n), broad_n=float(r.broad_n),
                                 hidden_d43=int(r.d43_hidden), d43_ub=float(r.d43_ub))
                         for s, r in sdf.iterrows()}

    R = _clean(R)
    (OUT / "results.json").write_text(json.dumps(R, indent=1))
    return R


if __name__ == "__main__":
    run()
