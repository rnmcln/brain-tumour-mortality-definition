"""Write the request documents for the national tables added in the revision.

Each specification lists only the parameters that differ from the request-form
defaults of the dataset; queries/wonder_request.py completes them into a
sendable document. Zero and suppressed rows are requested explicitly so that
true zeros can be told apart from suppressed cells (suppressed counts are
never displayed or derived).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "queries"))
import wonder_request as W  # noqa: E402

C71 = [f"C71.{i}" for i in range(10)]
C70 = ["C70.0", "C70.1", "C70.9"]
C72 = ["C72.0", "C72.1", "C72.2", "C72.3", "C72.4", "C72.5", "C72.8", "C72.9"]
D33 = ["D33.0", "D33.1", "D33.2"]
D43 = ["D43.0", "D43.1", "D43.2"]
# possible destinations of a death certified as a brain tumour without a codable
# neoplasm term (non-neoplastic brain codes, ill-defined findings, unspecified-site neoplasms)
DEST = ["G93.5", "G93.6", "G93.8", "G93.9", "R90.0", "C79.3", "C80", "D48.9"]

SHOW = {"O_show_zeros": "true", "O_show_suppressed": "true"}


def specs(ds):
    y, age10, age5, sex, ucd113, ucd = (f"{ds}.V1-level1", f"{ds}.V5", f"{ds}.V51", f"{ds}.V7",
                                        f"{ds}.V4", f"{ds}.V2-level3")
    s = ds.lower()
    return {
        # records with a brain code in any cause field (underlying or contributing), by year and age
        f"mcd_brainany_year_age_{s}": {"B_1": y, "B_2": age10, f"V_{ds}.V13": C71 + D33 + D43, **SHOW},
        # records mentioning D43.0-D43.2, by year and underlying cause (113-cause list)
        f"mcd_d43_year_ucd113_{s}": {"B_1": y, "B_2": ucd113, f"V_{ds}.V13": D43, **SHOW},
        # records mentioning C71 and records mentioning D43.0-D43.2: totals by year come from the
        # grand-total rows of the tables above and of mcd_c71_records_by_year
        # candidate destination codes as underlying cause, by year, age and code
        f"ucd_dest_year_age_code_{s}": {"B_1": y, "B_2": age10, "B_3": ucd, f"V_{ds}.V2": DEST, **SHOW},
        # C70-C72 (the CBTRUS / ACS malignant brain and other CNS definition), by year and age
        f"nat_year_age_c70c72_{s}": {"B_1": y, "B_2": age10, f"V_{ds}.V2": C70 + C71 + C72, **SHOW},
        # C71 and D43.0-D43.2 separated by the 113-cause list, by year and five-year age group
        f"nat_year_age5_c71d43_{s}": {"B_1": y, "B_2": age5, "B_3": ucd113, f"V_{ds}.V2": C71 + D43, **SHOW},
        # C71 and D43.0-D43.2 by year and sex
        f"nat_year_sex_c71d43_{s}": {"B_1": y, "B_2": sex, "B_3": ucd113, f"V_{ds}.V2": C71 + D43, **SHOW},
    }


if __name__ == "__main__":
    out = ROOT / "queries" / "api"
    for ds in ["D77", "D157"]:
        for qid, p in specs(ds).items():
            (out / f"{qid}.{ds}.xml").write_text(W.to_xml(W.complete(p, ds)), encoding="utf-8")
            print("wrote", f"{qid}.{ds}.xml")
