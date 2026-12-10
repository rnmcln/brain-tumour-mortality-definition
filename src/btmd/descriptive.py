"""Site specificity, cause attribution and code-block descriptives."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data as D
from .rates import AGE_GROUPS

COMPARATORS = {"Larynx": "C32", "Stomach": "C16", "Colon": "C18", "Pancreas": "C25",
               "Oesophagus": "C15", "Lung and bronchus": "C34", "Bladder": "C67", "Breast": "C50"}

# rows of the 113-cause list that are subsets of another top-level row
OVERLAP_113 = ("#COVID-19 (U07.1)", "#Enterocolitis due to Clostridium difficile (A04.7)")


def cns_codes():
    """Pooled 1999-2020 underlying-cause counts by four-character code, C69-C72 and D32-D43."""
    a = D.load_api("nat_code_c69c72_d77")
    b = D.load_api("nat_code_dblock_d77")
    a = a[~a.is_total]
    b = b[~b.is_total]
    df = pd.concat([a, b])[["code1", "label1", "deaths"]].rename(columns={"code1": "code", "label1": "label"})
    return df.set_index("code")


def family_specificity(codes: pd.DataFrame):
    """Unspecified-site share within code families (displayed cells; denominators
    are lower bounds where a subcode is suppressed)."""
    fam = {
        "C71": (D.C71, "C71.9"), "C70": (["C70.0", "C70.1", "C70.9"], "C70.9"),
        "C72": ([c for c in codes.index if c.startswith("C72")], "C72.9"),
        "D33 brain": (D.D33_BRAIN, "D33.2"), "D43 brain": (D.D43_BRAIN, "D43.2"),
        "D32": (["D32.0", "D32.1", "D32.9"], "D32.9"), "D42": (["D42.0", "D42.1", "D42.9"], "D42.9"),
    }
    out = {}
    for k, (cs, un) in fam.items():
        tot = float(codes.deaths.reindex(cs).fillna(0).sum())
        u = float(codes.deaths.get(un, np.nan))
        out[k] = dict(total=tot, unspecified=u, pct=100 * u / tot,
                      displayed=int(codes.deaths.reindex(cs).notna().sum()), n_codes=len(cs))
    return out


def comparator_specificity():
    t = D.load_api("nat_code_comparators_d77")
    t = t[~t.is_total]
    out = {}
    for name, fam in COMPARATORS.items():
        sub = t[t.code1.str.startswith(fam + ".")]
        tot = float(sub.deaths.sum())
        u = float(sub.set_index("code1").deaths.get(fam + ".9"))
        out[name] = dict(code=fam, total=tot, unspecified=u, pct=100 * u / tot)
    return out


def age_specificity():
    t = D.load_api("nat_age_c71code_d77")
    t = t[~t.is_total]
    out = []
    for a in AGE_GROUPS:
        sub = t[t.label1 == a]
        tot = float(sub.deaths.sum())
        u = float(sub.set_index("code2").deaths.get("C71.9"))
        out.append(dict(age=a, total_displayed=tot, c71_9=u, pct=100 * u / tot,
                        subsites_displayed=int(len(sub) - 1)))
    return out


def attribution():
    out = {}
    for q, per in [("mcd_c71_by_ucd113_d77", "1999-2020"), ("mcd_c71_by_ucd113_d157", "2018-2024")]:
        t = D.load_api(q)
        t = t[~t.is_total]
        top = t[(t.hier == 1) & (~t.label1.isin(OVERLAP_113))]
        denom = float(top.deaths.sum())
        cns = float(t[t.label1.str.startswith("Malignant neoplasms of meninges, brain")].deaths.iloc[0])
        other = t[(t.hier == 1) & (~t.label1.isin(OVERLAP_113)) & (~t.label1.str.startswith("#Malignant neoplasms"))]
        other = other.sort_values("deaths", ascending=False).head(6)
        malig_other = float(t[t.label1.str.startswith("#Malignant neoplasms")].deaths.iloc[0]) - cns
        out[per] = dict(denominator=denom, ucd_c70_c72=cns, pct=100 * cns / denom,
                        other_malignant=malig_other, pct_other_malignant=100 * malig_other / denom,
                        top_other=[(r.label1, float(r.deaths), 100 * r.deaths / denom) for r in other.itertuples()])
    return out
