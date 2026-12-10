"""Re-submit the archived WONDER queries to the live service.

API queries: every queries/api/<id>.<dataset>.xml (or queries/proposed/*.xml)
is a complete request document and is posted unchanged to
https://wonder.cdc.gov/controller/datarequest/<dataset>, one request at a
time. Requests are spaced 60 s apart by default (--interval, at least 30 s);
CDC asks automated users to leave about two minutes between queries for bulk
work.

State-level queries (queries/form/*.json) cannot be sent through the API,
which rejects location grouping for the mortality datasets; they are posted to
the interactive request form after accepting the data-use agreement.

Responses are written to data/raw/api/ and data/raw/form/ (git-ignored). By
using this script you accept the CDC WONDER data-use restrictions
(https://wonder.cdc.gov/datause.html).

Usage:
  python scripts/rerun_queries.py                 # all archived API queries
  python scripts/rerun_queries.py --form          # state-level form queries
  python scripts/rerun_queries.py --proposed      # queries not yet run
  python scripts/rerun_queries.py --only nat_year_age_d43_d77
  python scripts/rerun_queries.py --interval 120
"""
import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "queries"))
import wonder_request as W  # noqa: E402

BASE_URL = "https://wonder.cdc.gov/controller/datarequest/"


def run_api(paths, sender):
    out = ROOT / "data" / "raw" / "api"
    out.mkdir(parents=True, exist_ok=True)
    for p in paths:
        qid, dataset = p.stem.rsplit(".", 1)
        try:
            txt = sender.post(dataset, p.read_text(encoding="utf-8"))
        except Exception as e:  # network or server error: report and continue
            print("FAIL", qid, e)
            continue
        (out / f"{qid}.xml").write_text(txt, encoding="utf-8")
        ok = "<data-table" in txt
        print(("ok  " if ok else "FAIL"), qid, "" if ok else W.messages(txt)[:2])


def run_form(paths, sender):
    out = ROOT / "data" / "raw" / "form"
    out.mkdir(parents=True, exist_ok=True)
    for p in paths:
        spec = json.loads(p.read_text())
        ds = spec["dataset"]
        sender.wait()
        agree = urllib.parse.urlencode([("stage", "about"), ("saved_id", ""), ("dataset_code", ds),
                                        ("dataset_label", spec["dataset_label"]),
                                        ("dataset_vintage", spec["dataset_vintage"]),
                                        ("action-I Agree", "I Agree")]).encode()
        page = urllib.request.urlopen(urllib.request.Request(BASE_URL + ds, data=agree), timeout=300).read().decode("utf-8", "replace")
        m = re.search(r'action="(/controller/datarequest/%s;jsessionid=[^"]+)"' % ds, page)
        if not m:
            print("FAIL", p.stem, "(form page not returned)")
            continue
        opts = json.loads((ROOT / "queries" / "api" / f"_form_options_{ds}.json").read_text())
        pairs = [(k, v) for k, v in opts.items() if v != ""]
        pairs = [(k, v) for k, v in pairs if k not in spec["parameters"]]
        for k, v in spec["parameters"].items():
            pairs.append((k, v))
        pairs += [("stage", "request"), ("action-Send", "Send"), ("dataset_code", ds),
                  ("dataset_label", spec["dataset_label"]), ("dataset_vintage", spec["dataset_vintage"])]
        sender.wait()
        txt = urllib.request.urlopen(urllib.request.Request("https://wonder.cdc.gov" + m.group(1),
                                     data=urllib.parse.urlencode(pairs).encode()), timeout=900).read().decode("utf-8", "replace")
        (out / f"{p.stem}.html").write_text(txt, encoding="utf-8")
        print("ok  " if "<tbody>" in txt else "FAIL", p.stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--form", action="store_true")
    ap.add_argument("--proposed", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--interval", type=float, default=60.0,
                    help="seconds between requests (default 60, minimum 30)")
    a = ap.parse_args()
    sender = W.Sender(a.interval)
    if a.form:
        folder = ROOT / "queries" / ("proposed" if a.proposed else "form")
        paths = sorted(folder.glob("*.json"))
        if a.only:
            paths = [p for p in paths if p.stem in a.only]
        run_form(paths, sender)
        return
    folder = ROOT / "queries" / ("proposed" if a.proposed else "api")
    paths = sorted(p for p in folder.glob("*.xml"))
    if a.only:
        paths = [p for p in paths if p.stem.rsplit(".", 1)[0] in a.only]
    run_api(paths, sender)


if __name__ == "__main__":
    sys.exit(main())
