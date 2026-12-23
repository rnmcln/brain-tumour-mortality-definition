"""Query registry and loaders that turn cached WONDER responses into tidy tables."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .parse import api_table, form_table
from .rates import AGE_GROUPS

ROOT = Path(__file__).resolve().parents[2]
RAW_API = ROOT / "data" / "raw" / "api"
RAW_FORM = ROOT / "data" / "raw" / "form"

C71 = [f"C71.{i}" for i in range(10)]
D33_BRAIN = ["D33.0", "D33.1", "D33.2"]
D43_BRAIN = ["D43.0", "D43.1", "D43.2"]

# query id -> (response file, dataset, number of grouping columns, value columns, description)
API_QUERIES = {
    "nat_year_narrow_d77": ("resp_a1.xml", "D77", 1, ["deaths", "pop", "crude", "aadj", "pct"],
                            "C71 underlying cause by year, 1999-2020, with WONDER age-adjusted rate"),
    "nat_year_broad_d77": ("resp_a2.xml", "D77", 1, ["deaths", "pop", "crude", "aadj", "pct"],
                           "C71 + D33.0-D33.2 + D43.0-D43.2 by year, 1999-2020"),
    "nat_year_narrow_d157": ("resp_a3.xml", "D157", 1, ["deaths", "pop", "crude", "aadj", "pct"],
                             "C71 by year, 2018-2024"),
    "nat_year_broad_d157": ("resp_a4.xml", "D157", 1, ["deaths", "pop", "crude", "aadj", "pct"],
                            "Broad definition by year, 2018-2024"),
    "nat_year_age_narrow_d77": ("resp_s1.xml", "D77", 2, ["deaths", "pop", "crude"],
                                "C71 by year and ten-year age group, 1999-2020"),
    "nat_year_age_broad_d77": ("resp_s2.xml", "D77", 2, ["deaths", "pop", "crude"],
                               "Broad definition by year and age, 1999-2020"),
    "nat_year_age_d43_d77": ("resp_s3.xml", "D77", 2, ["deaths", "pop", "crude"],
                             "D43.0-D43.2 by year and age, 1999-2020"),
    "nat_year_age_narrow_d157": ("resp_s4.xml", "D157", 2, ["deaths", "pop", "crude"],
                                 "C71 by year and age, 2018-2024"),
    "nat_year_age_broad_d157": ("resp_s5.xml", "D157", 2, ["deaths", "pop", "crude"],
                                "Broad definition by year and age, 2018-2024"),
    "nat_year_age_d43_d157": ("resp_s6.xml", "D157", 2, ["deaths", "pop", "crude"],
                              "D43.0-D43.2 by year and age, 2018-2024"),
    "nat_year_c71code_d77": ("resp_t4.xml", "D77", 2, ["deaths", "pop", "crude"],
                             "C71 by year and four-character code, 1999-2020"),
    "nat_year_c71code_d157": ("resp_q9.xml", "D157", 2, ["deaths", "pop", "crude"],
                              "C71 by year and four-character code, 2018-2024"),
    "nat_year_dcode_d77": ("resp_q12.xml", "D77", 2, ["deaths", "pop", "crude"],
                           "D32, D33, D42, D43 by year and code, 1999-2020"),
    "nat_year_dcode_d157": ("resp_q13.xml", "D157", 2, ["deaths", "pop", "crude"],
                            "D32, D33, D42, D43 by year and code, 2018-2024"),
    "nat_code_c69c72_d77": ("resp_t2.xml", "D77", 1, ["deaths", "pop", "crude"],
                            "C69-C72 by four-character code, pooled 1999-2020"),
    "nat_code_dblock_d77": ("resp_q3.xml", "D77", 1, ["deaths", "pop", "crude"],
                            "D32, D33, D42, D43 by code, pooled 1999-2020"),
    "nat_age_c71code_d77": ("resp_q6.xml", "D77", 2, ["deaths", "pop", "crude"],
                            "C71 by age and code, pooled 1999-2020"),
    "nat_code_comparators_d77": ("resp_q7.xml", "D77", 1, ["deaths", "pop", "crude"],
                                 "C15-C26, C30-C39, C50, C64-C68, C76-C80 by code, pooled 1999-2020"),
    "mcd_c71_by_ucd113_d77": ("resp_q4.xml", "D77", 1, ["deaths", "pop", "crude"],
                              "Records mentioning C71 anywhere, by underlying cause (113 list), 1999-2020"),
    "mcd_c71_by_ucd113_d157": ("resp_q10.xml", "D157", 1, ["deaths", "pop", "crude"],
                               "Records mentioning C71 anywhere, by underlying cause (113 list), 2018-2024"),
}

FORM_QUERIES = {
    "state_age_narrow_d77": ("w_sA.out", "D77", "C71 by state of residence and age, pooled 1999-2020"),
    "state_age_broad_d77": ("w_sB.out", "D77", "Broad definition by state and age, pooled 1999-2020"),
    "state_age_d43_d77": ("w_sC.out", "D77", "D43.0-D43.2 by state and age, pooled 1999-2020"),
}


def _resolve(folder: Path, qid: str, legacy: str, ext: str) -> Path:
    """Responses re-run with scripts/rerun_queries.py are named <query id>.<ext>;
    the archived responses keep their original file names."""
    p = folder / f"{qid}.{ext}"
    return p if p.exists() else folder / legacy


def load_api(qid: str) -> pd.DataFrame:
    fn, ds, n, vals, _ = API_QUERIES[qid]
    df = api_table(_resolve(RAW_API, qid, fn, "xml"), n, vals)
    for c in [c for c in df.columns if c.startswith("label")]:
        df[c] = df[c].astype("object").where(df[c].isna(), df[c].astype(str).str.strip())
    df["dataset"] = ds
    return df


def load_form(qid: str) -> pd.DataFrame:
    fn, ds, _ = FORM_QUERIES[qid]
    df = form_table(_resolve(RAW_FORM, qid, fn, "html"), 2, ["deaths", "pop", "crude"])
    df["state"] = df["label1"].str.replace(r"\s*\(\d+\)$", "", regex=True)
    df["age"] = df["label2"]
    df["dataset"] = ds
    return df[df["age"].isin(AGE_GROUPS)]


def year_age_panel(defn: str) -> pd.DataFrame:
    """Year x age deaths and population, 1999-2024, D77 to 2020 and D157 from 2021.

    Hidden cells (suppressed 1-9 or zero) are returned with deaths=NaN and
    flagged hidden=True; their population is taken from another definition's
    table for the same year and age (populations are identical across
    definitions within a dataset).
    """
    a = load_api(f"nat_year_age_{defn}_d77")
    b = load_api(f"nat_year_age_{defn}_d157")
    a = a[~a.is_total]
    b = b[~b.is_total]
    a = a[a.label1.astype(int) <= 2020]
    b = b[b.label1.astype(int) >= 2021]
    df = pd.concat([a, b])
    df = df.rename(columns={"label1": "year", "label2": "age"})
    df["year"] = df["year"].astype(int)
    df = df[df.age.isin(AGE_GROUPS)][["year", "age", "deaths", "pop", "dataset"]]
    full = pd.MultiIndex.from_product([range(1999, 2025), AGE_GROUPS], names=["year", "age"])
    df = df.set_index(["year", "age"]).reindex(full)
    df["hidden"] = df["deaths"].isna()
    return df


def population_panel() -> pd.DataFrame:
    """Year x age population assembled from all age-specific national tables."""
    pops = []
    for d in ["narrow", "broad", "d43"]:
        p = year_age_panel(d)["pop"]
        pops.append(p)
    pop = pd.concat(pops, axis=1).bfill(axis=1).iloc[:, 0]
    return pop


# Tables added in the revision (December 2026). Responses are stored as
# data/raw/api/<query id>.xml; zero and suppressed rows are requested explicitly
# for all but the four tables first specified as proposed queries.
NEW_QUERIES = {
    "mcd_c71_records_by_year_d77": "Records mentioning C71 anywhere, by year, 1999-2020",
    "mcd_c71_records_by_year_d157": "Records mentioning C71 anywhere, by year, 2018-2024",
    "nat_year_age_cnswide_d77": "C70-C72, D32, D33, D42, D43 (all subsites) by year and age, 1999-2020",
    "nat_year_age_cnswide_d157": "C70-C72, D32, D33, D42, D43 (all subsites) by year and age, 2018-2024",
    "nat_year_age_meninges_d77": "C70, D32, D42 by year and age, 1999-2020",
    "nat_year_age_meninges_d157": "C70, D32, D42 by year and age, 2018-2024",
    "nat_year_age_othercns_d77": "C72, D33.3-D33.9, D43.3-D43.9 by year and age, 1999-2020",
    "nat_year_age_othercns_d157": "C72, D33.3-D33.9, D43.3-D43.9 by year and age, 2018-2024",
    "mcd_brainany_year_age_d77": "Records with C71, D33.0-D33.2 or D43.0-D43.2 in any cause field, by year and age, 1999-2020",
    "mcd_brainany_year_age_d157": "Same, 2018-2024",
    "mcd_d43_year_ucd113_d77": "Records mentioning D43.0-D43.2, by year and underlying cause (113 list), 1999-2020",
    "mcd_d43_year_ucd113_d157": "Same, 2018-2024",
    "ucd_dest_year_age_code_d77": "G93.5, G93.6, G93.8, G93.9, R90.0, C79.3, C80, D48.9 as underlying cause by year, age and code, 1999-2020",
    "ucd_dest_year_age_code_d157": "Same, 2018-2024",
    "nat_year_age_c70c72_d77": "C70-C72 by year and age, 1999-2020",
    "nat_year_age_c70c72_d157": "C70-C72 by year and age, 2018-2024",
    "nat_year_age5_c71d43_d77": "C71 and D43.0-D43.2 (split by 113 list) by year and five-year age group, 1999-2020",
    "nat_year_age5_c71d43_d157": "Same, 2018-2024",
    "nat_year_sex_c71d43_d77": "C71 and D43.0-D43.2 (split by 113 list) by year and sex, 1999-2020",
    "nat_year_sex_c71d43_d157": "Same, 2018-2024",
}


# number of grouping variables in each added table
NEW_QUERY_GROUPS = {q: (1 if q.startswith("mcd_c71_records") else
                        3 if q.startswith(("ucd_dest", "nat_year_age5", "nat_year_sex")) else 2)
                    for q in NEW_QUERIES}


def load_new(qid: str, n: int, vals: list[str]) -> pd.DataFrame:
    if qid not in NEW_QUERIES:
        raise KeyError(qid)
    df = api_table(RAW_API / f"{qid}.xml", n, vals)
    for c in [c for c in df.columns if c.startswith("label")]:
        df[c] = df[c].astype("object").where(df[c].isna(), df[c].astype(str).str.strip())
    df["dataset"] = "D157" if qid.endswith("d157") else "D77"
    return df
