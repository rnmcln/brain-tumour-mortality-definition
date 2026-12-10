"""Build complete CDC WONDER API request documents and send them.

A cached WONDER response repeats the parameters of its request
(<request-parameters>), but that echo is not itself a sendable request: it
omits the request-form options (O_ parameters, F_ and I_ Finder fields) and
reports every Finder selection in its V_ parameter, whichever field it was
submitted in. Sent back on its own it fails; merged over the form defaults it
returns a table in which the Finder selections (cause of death codes, years)
are silently ignored, because the defaults put each Finder in regular mode
(O_<n>_fmode=freg), where the service reads F_ and not V_.

complete() therefore takes the form defaults of the dataset, overlays the
given parameters and, for every Finder variable whose V_ selection is
restricted, switches the Finder to advanced mode (fadv) with the codes as one
newline-delimited value and F_ left at *All*. It also selects the matching
radio-button options when a request restricts the 113-cause lists or groups by
five-year or single-year age groups. Rebuilt in this way, cached
requests were sent again and returned the cached tables cell for cell.

Requests are sent one at a time as an application/x-www-form-urlencoded POST
(the same body as `curl --data-urlencode request_xml@file.xml
--data accept_datause_restrictions=true`), with a pause between requests.
"""
import html
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

URL = "https://wonder.cdc.gov/controller/datarequest/%s"
DEFAULTS_DIR = Path(__file__).resolve().parent
MIN_INTERVAL = 30.0


def form_defaults(dataset):
    """Request-form defaults of a dataset (form_defaults_<dataset>.json next to this file)."""
    return json.loads((DEFAULTS_DIR / ("form_defaults_%s.json" % dataset)).read_text(encoding="utf-8"))


def _items(value):
    vals = value if isinstance(value, list) else [value]
    out = []
    for v in vals:
        out += [x.strip() for x in str(v).splitlines() if x.strip()]
    return out


def restricted(value):
    items = _items(value)
    return bool(items) and not all(i.startswith("*All*") for i in items)


def read_params(text):
    """Parameters of a <request-parameters> block, as {name: str or [str, ...]}."""
    block = re.search(r"<request-parameters>.*?</request-parameters>", text, re.S).group(0)
    out = {}
    for p in re.findall(r"<parameter>.*?</parameter>", block, re.S):
        name = html.unescape(re.search(r"<name>(.*?)</name>", p, re.S).group(1).strip())
        vals = [html.unescape(v) for v in re.findall(r"<value>(.*?)</value>", p, re.S)]
        out[name] = vals[0] if len(vals) == 1 else vals
    return out


def dataset_of(params):
    for k, v in params.items():
        m = re.match(r"[VFIB]_?(D\d+)\.", k) or re.match(r"(D\d+)\.", str(v))
        if m:
            return m.group(1)
    raise ValueError("dataset not identifiable from parameters")


def complete(params, dataset=None, keep_value_lists=False):
    """Complete, sendable request parameters (see module docstring).

    params: parameters to set (for example the echo of a cached response, or
    a request specification); a value is a string or a list of strings.
    keep_value_lists: keep a list given for an advanced-mode V_ parameter as
    several <value> elements instead of one newline-delimited value (only
    to reproduce a request that was sent that way).
    """
    ds = dataset or dataset_of(params)
    d = form_defaults(ds)
    d.update(params)
    finders = [k[2:-6] for k in d if re.fullmatch(r"O_V\d+_fmode", k)]
    for num in finders:
        v = d.get("V_%s.%s" % (ds, num))
        if v is not None and restricted(v):
            d["O_%s_fmode" % num] = "fadv"
            d["F_%s.%s" % (ds, num)] = "*All*"
            if not (keep_value_lists and isinstance(v, list)):
                d["V_%s.%s" % (ds, num)] = "\n".join(_items(v))
    groups = [d.get("B_%d" % i, "") for i in range(1, 6)]
    if restricted(d.get("V_%s.V4" % ds, "*All*")):
        d["O_ucd"] = "%s.V4" % ds
    if restricted(d.get("V_%s.V15" % ds, "*All*")):
        d["O_mcd"] = "%s.V15" % ds
    for age in ("V51", "V52"):
        if "%s.%s" % (ds, age) in groups:
            d["O_age"] = "%s.%s" % (ds, age)
    d["O_javascript"] = "off"
    d["accept_datause_restrictions"] = "true"
    return {k: v for k, v in d.items() if v not in ("", [], None)}


def to_xml(params):
    """Serialise parameters, one <parameter> per line; a list gives several <value> elements."""
    lines = ["<request-parameters>"]
    for k, v in params.items():
        vals = v if isinstance(v, list) else [v]
        lines.append("<parameter><name>%s</name>%s</parameter>" % (
            html.escape(k, quote=False),
            "".join("<value>%s</value>" % html.escape(str(x), quote=False) for x in vals)))
    lines.append("</request-parameters>")
    return "\n".join(lines) + "\n"


class Sender:
    """Post request documents one at a time, at least `interval` seconds apart."""

    def __init__(self, interval=60.0):
        if interval < MIN_INTERVAL:
            raise ValueError("interval below %d s; CDC asks automated users to space requests" % MIN_INTERVAL)
        self.interval = float(interval)
        self._last = 0.0

    def wait(self):
        """Sleep until `interval` seconds have passed since the previous request."""
        wait = self.interval - (time.time() - self._last)
        if self._last and wait > 0:
            time.sleep(wait)
        self._last = time.time()

    def post(self, dataset, request_xml, timeout=900):
        """POST one request document to the API and return the response text."""
        self.wait()
        body = urllib.parse.urlencode({"request_xml": request_xml,
                                       "accept_datause_restrictions": "true"}).encode("ascii")
        req = urllib.request.Request(URL % dataset, data=body,
                                     headers={"Content-Type": "application/x-www-form-urlencoded"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        finally:
            self._last = time.time()


def messages(response_text):
    return [re.sub(r"<!\[CDATA\[|\]\]>|<[^>]+>", "", m).strip()
            for m in re.findall(r"<message>(.*?)</message>", response_text, re.S)]
