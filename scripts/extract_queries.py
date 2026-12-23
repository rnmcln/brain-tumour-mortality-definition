"""Write a complete, sendable request document for each cached API response to queries/api/.

Run once after placing the cached responses in data/raw/api/. The parameters
echoed in each response are merged over the request-form defaults of the
dataset and the Finder modes are set so that the echoed selections are read
(queries/wonder_request.py explains why). The documents can be re-submitted
unchanged with scripts/rerun_queries.py.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "queries"))
from btmd import data as D  # noqa: E402
from btmd.parse import request_parameters  # noqa: E402
import wonder_request as W  # noqa: E402

out = ROOT / "queries" / "api"
out.mkdir(parents=True, exist_ok=True)
for qid, (fn, ds, *_rest) in D.API_QUERIES.items():
    echo = request_parameters(D.RAW_API / fn)
    if echo is None:
        raise SystemExit(f"{fn}: no request parameters found")
    doc = W.to_xml(W.complete(W.read_params(echo), ds))
    (out / f"{qid}.{ds}.xml").write_text(doc, encoding="utf-8")
    print("wrote", f"{qid}.{ds}.xml")
