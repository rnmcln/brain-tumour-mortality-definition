"""Compare parsed WONDER responses in data/raw/ with the totals and cell
fingerprints recorded in
checks/expected_totals.json (values from the responses retrieved on
31 July 2026, and 10 December 2026 for the tables added in revision). Differences after a live re-run indicate data revisions or a
changed request; they are reported, not corrected.

  python scripts/check_totals.py            # check
  python scripts/check_totals.py --write    # record current totals
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from btmd import data as D  # noqa: E402

CHECKS = D.ROOT / "checks" / "expected_totals.json"


def fingerprint(df):
    """SHA-256 of the displayed cells. A fingerprint is stored instead of the sum
    of displayed deaths so that the checks file cannot be combined with
    published totals to recover counts that WONDER suppresses."""
    cols = [c for c in df.columns if c not in ("hier",)]
    txt = df[cols].astype(str).sort_values(cols).to_csv(index=False)
    return hashlib.sha256(txt.encode()).hexdigest()[:16]


def current():
    out = {}
    for qid in D.API_QUERIES:
        try:
            t = D.load_api(qid)
        except (FileNotFoundError, ValueError) as e:
            out[qid] = dict(error=str(e))
            continue
        rows = t[~t.is_total]
        out[qid] = dict(displayed_rows=int(len(rows)), fingerprint=fingerprint(rows),
                        grand_total=(int(t[t.is_total].deaths.max()) if t.is_total.any() else None))
    for qid in D.NEW_QUERIES:
        path = D.RAW_API / f"{qid}.xml"
        try:
            t = D.api_table(path, D.NEW_QUERY_GROUPS[qid], ["deaths"])
        except (FileNotFoundError, ValueError) as e:
            out[qid] = dict(error=str(e))
            continue
        rows = t[~t.is_total]
        out[qid] = dict(displayed_rows=int(len(rows)), fingerprint=fingerprint(rows),
                        grand_total=(int(t[t.is_total].deaths.max()) if t.is_total.any() else None))
    for qid in D.FORM_QUERIES:
        try:
            t = D.load_form(qid)
        except (FileNotFoundError, ValueError) as e:
            out[qid] = dict(error=str(e))
            continue
        out[qid] = dict(displayed_rows=int(len(t)), fingerprint=fingerprint(t),
                        jurisdictions=int(t.state.nunique()))
    return out


def main():
    cur = current()
    if "--write" in sys.argv:
        CHECKS.parent.mkdir(exist_ok=True)
        CHECKS.write_text(json.dumps(cur, indent=1))
        print("recorded", len(cur), "queries")
        return 0
    exp = json.loads(CHECKS.read_text())
    bad = 0
    for qid, e in exp.items():
        c = cur.get(qid, {})
        status = "ok" if c == e else "DIFF"
        bad += status != "ok"
        print(f"{status:4s} {qid}" + ("" if status == "ok" else f"  expected {e}  found {c}"))
    print(f"{len(exp) - bad}/{len(exp)} queries match")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
