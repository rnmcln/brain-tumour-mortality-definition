"""Parsers for cached CDC WONDER responses.

Two response types are handled:

* API responses (XML) returned by POST /controller/datarequest/{D77|D157}.
  Each echoes its <request-parameters> block, which is extracted verbatim
  into queries/api/ by scripts/extract_queries.py.
* Interactive-form responses (HTML), used for state-level tables because the
  API refuses location grouping for the mortality datasets.

Both parsers return only the cells that WONDER displays. Rows with suppressed
counts (1 to 9 deaths) and rows with zero deaths are hidden by WONDER under
the default options used here; they are never reconstructed.
"""
from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd


def _num(x):
    """Convert a WONDER value string to a number; non-numeric flags -> None."""
    if x is None:
        return None
    x = x.replace(",", "").strip()
    if re.fullmatch(r"-?\d+", x):
        return int(x)
    if re.fullmatch(r"-?\d+\.\d+", x):
        return float(x)
    return None  # 'Suppressed', 'Unreliable', 'Not Applicable', percentages


def request_parameters(path: Path) -> str | None:
    """Return the <request-parameters> block echoed in an API response."""
    t = Path(path).read_text(encoding="utf-8", errors="replace")
    m = re.search(r"<request-parameters>.*?</request-parameters>", t, re.S)
    return m.group(0) if m else None


def dataset_code(path: Path) -> str | None:
    t = Path(path).read_text(encoding="utf-8", errors="replace")
    m = re.search(r'<dataset code="(\w+)"', t)
    return m.group(1) if m else None


def api_table(path: Path, n_labels: int, value_names: list[str]) -> pd.DataFrame:
    """Parse the data-table of an API response.

    n_labels: number of grouping columns (B_1..B_n).
    value_names: names for the value cells in order (e.g. deaths, population, crude).

    Label cells carry an optional row span (attribute r) and an optional code
    (attribute cd). When show-all-labels is false, repeated leading labels are
    omitted and must be carried down. Total rows (cells with attribute c or dt)
    are returned separately with is_total=True.
    """
    t = Path(path).read_text(encoding="utf-8", errors="replace")
    root = ET.fromstring(t)
    dt = root.find(".//data-table")
    if dt is None:
        raise ValueError(f"{path}: no data-table (error response?)")
    carry = [None] * n_labels  # [label, code, remaining_span]
    out = []
    for r in dt.findall("r"):
        cells = list(r)
        labs, vals, total_level, hier = [], [], None, None
        for c in cells:
            if c.get("c") is not None:
                total_level = int(c.get("c"))
            elif c.get("l") is not None:
                labs.append((c.get("l"), c.get("cd"), int(c.get("r") or 1)))
                if c.get("h") is not None:
                    hier = int(c.get("h"))
            elif c.get("dt") is not None:
                vals.append(c.get("dt"))
            elif c.get("v") is not None:
                vals.append(c.get("v"))
        if total_level is not None:
            # total row: labels present are the outer levels still in scope
            # c = number of innermost grouping levels collapsed by this total;
            # the remaining outer levels come from explicit labels or the carry.
            row = {f"label{i+1}": None for i in range(n_labels)}
            row.update({f"code{i+1}": None for i in range(n_labels)})
            n_outer = n_labels - total_level
            if labs:
                for i, (l, cd, _) in enumerate(labs[:n_outer]):
                    row[f"label{i+1}"] = l
                    row[f"code{i+1}"] = cd
            else:
                for i in range(n_outer):
                    if carry[i] is not None:
                        row[f"label{i+1}"] = carry[i][0]
                        row[f"code{i+1}"] = carry[i][1]
            row["is_total"] = True
            row["total_level"] = total_level
        else:
            row = {"is_total": False, "total_level": None}
            n_new = len(labs)
            n_carry = n_labels - n_new
            li = 0
            for col in range(n_labels):
                if col < n_carry and carry[col] is not None and carry[col][2] > 0:
                    l, cd = carry[col][0], carry[col][1]
                    carry[col][2] -= 1
                else:
                    l, cd, span = labs[li]
                    li += 1
                    carry[col] = [l, cd, span - 1]
                row[f"label{col+1}"] = l
                row[f"code{col+1}"] = cd
        row["hier"] = hier
        for name, v in zip(value_names, vals):
            row[name] = _num(v)
            row[name + "_raw"] = v
        out.append(row)
    return pd.DataFrame(out)


def form_table(path: Path, n_labels: int, value_names: list[str]) -> pd.DataFrame:
    """Parse the results table of an interactive-form HTML response."""
    o = Path(path).read_text(encoding="utf-8", errors="replace")
    start = o.find("Deaths")
    m = re.search(r"<tbody>(.*?)</tbody>", o[start:], re.S)
    if not m:
        raise ValueError(f"{path}: no results table")
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", m.group(1), re.S)
    carry = [None] * n_labels
    out = []
    for r in rows:
        ths = re.findall(r"<th([^>]*)>(.*?)</th>", r, re.S)
        tds = re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)
        labs = []
        for attr, txt in ths:
            s = html.unescape(re.sub("<[^>]+>", "", txt).replace("&nbsp;", " ")).strip()
            span = int((re.search(r'rowspan="(\d+)"', attr) or [None, "1"])[1])
            labs.append((s, span))
        vals = [html.unescape(re.sub("<[^>]+>", "", x)).strip() for x in tds]
        if not labs and not vals:
            continue
        row = {}
        li = 0
        n_carry = n_labels - len(labs)
        for col in range(n_labels):
            if col < n_carry and carry[col] is not None and carry[col][1] > 0:
                row[f"label{col+1}"] = carry[col][0]
                carry[col][1] -= 1
            else:
                s, span = labs[li]
                li += 1
                row[f"label{col+1}"] = s
                carry[col] = [s, span - 1]
        for name, v in zip(value_names, vals):
            row[name] = _num(v)
            row[name + "_raw"] = v
        out.append(row)
    df = pd.DataFrame(out)
    return df


def form_query_criteria(path: Path) -> str:
    """Return the 'Query Criteria' footnote text of a form response."""
    o = Path(path).read_text(encoding="utf-8", errors="replace")
    i = o.find("UCD - ICD-10 Codes")
    j = o.find("Rate Options", i)
    s = re.sub("<[^>]+>", " ", o[i:j + 120])
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def form_access_note(path: Path) -> str:
    o = Path(path).read_text(encoding="utf-8", errors="replace")
    m = re.search(r"Accessed at (.*?) on ([A-Z][a-z]{2} \d+, \d{4} [\d:]+ [AP]M)", re.sub("<[^>]+>", " ", o))
    return m.group(2) if m else ""
