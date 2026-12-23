"""Compare parsed WONDER responses in data/raw/ with the row counts, totals and
fingerprints recorded in
checks/expected_totals.json (values from the responses retrieved on
31 July 2026, and 10 December 2026 for the tables added in revision). Differences after a live re-run indicate data revisions or a
changed request; they are reported, not corrected.

  python scripts/check_totals.py            # check
  python scripts/check_totals.py --write    # record current totals
"""
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from btmd import data as D  # noqa: E402

CHECKS = D.ROOT / "checks" / "expected_totals.json"


def hides_counts(rows, path):
    """True if a cell is shown as Suppressed or the response says that rows are hidden."""
    txt = Path(path).read_text(encoding="utf-8", errors="replace")
    return bool(rows.deaths.isna().any()
                or re.search(r"[Ss]uppressed[^<]{0,80}hidden|hidden[^<]{0,80}[Ss]uppressed", txt))


def fingerprint(df, labels_only):
    """SHA-256 of the displayed cells, or of their row labels only. Neither counts
    nor totals are recorded for tables with suppressed cells."""
    cols = [c for c in df.columns if c not in ("hier",)
            and (not labels_only or c.startswith("label") or c == "dataset")]
    txt = df[cols].astype(str).sort_values(cols).to_csv(index=False)
    return hashlib.sha256(txt.encode()).hexdigest()[:16]


def summary(t, rows, path):
    hidden = hides_counts(rows, path)
    total = None if hidden or not t.is_total.any() else int(t[t.is_total].deaths.max())
    return dict(displayed_rows=int(len(rows)), hides_counts=hidden,
                fingerprint=fingerprint(rows, hidden), grand_total=total)


def current():
    out = {}
    for qid in D.API_QUERIES:
        try:
            t = D.load_api(qid)
        except (FileNotFoundError, ValueError) as e:
            out[qid] = dict(error=str(e))
            continue
        rows = t[~t.is_total]
        out[qid] = summary(t, rows, D._resolve(D.RAW_API, qid, D.API_QUERIES[qid][0], "xml"))
    for qid in D.NEW_QUERIES:
        path = D.RAW_API / f"{qid}.xml"
        try:
            t = D.api_table(path, D.NEW_QUERY_GROUPS[qid], ["deaths"])
        except (FileNotFoundError, ValueError) as e:
            out[qid] = dict(error=str(e))
            continue
        rows = t[~t.is_total]
        out[qid] = summary(t, rows, path)
    for qid in D.FORM_QUERIES:
        try:
            t = D.load_form(qid)
        except (FileNotFoundError, ValueError) as e:
            out[qid] = dict(error=str(e))
            continue
        hidden = hides_counts(t, D._resolve(D.RAW_FORM, qid, D.FORM_QUERIES[qid][0], "html"))
        out[qid] = dict(displayed_rows=int(len(t)), hides_counts=hidden,
                        fingerprint=fingerprint(t, hidden), jurisdictions=int(t.state.nunique()))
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
