"""The report's HTML (spec 008 FR-003, FR-006; research R5; contracts/report.md "Format").

One HTML5 file written with stdlib `string.Template` and `html.escape`: inline CSS for the screen and for print, PNG
figures as base64 `data:` URIs, no script, no web font and nothing fetched. Every number is
`<span class="n" data-k="KEY">TEXT</span>`, its KEY an entry of the numbers file. Sections come in the content's order
(contracts/report.md), each marker a visible box.

`scan(html)` is verify's reader: the (key, text) of every number span, and every digit of the visible text outside a
span except in the contract's fixed strings ("95 %", "spec 006", "spec 007", "1.0.1+", a section number 1 to 8 at the
start of a section heading, "Figure 1", "Figure 2"). A digit is an ASCII 0-9; superscript powers in units are not.
"""
from __future__ import annotations

import base64
import html as _html
import re
from html.parser import HTMLParser
from string import Template

CSS = """
:root { --fg: #1b1b1b; --muted: #555; --rule: #d4d4d4; --head: #f3f3f3; --marker: #9a4a00; --marker-bg: #fff4e6;
        --exp: #5a3d99; --exp-bg: #f3effb; --bg: #ffffff; }
html { background: var(--bg); }
body { margin: 0 auto; max-width: 1000px; padding: 24px 16px 56px; background: var(--bg); color: var(--fg);
       font: 16px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }
header.top h1 { font-size: 1.7rem; margin: 0 0 4px; }
header.top p { margin: 0; color: var(--muted); }
h2 { font-size: 1.3rem; margin: 36px 0 10px; padding-bottom: 4px; border-bottom: 2px solid var(--rule); }
p { margin: 8px 0; }
.n { font-variant-numeric: tabular-nums; white-space: nowrap; }
td .n { white-space: normal; }
.table-wrap { overflow-x: auto; margin: 10px 0 16px; }
table { border-collapse: collapse; width: 100%; font-size: 0.93rem; }
th, td { text-align: left; vertical-align: top; padding: 6px 8px; border-bottom: 1px solid var(--rule); }
th { background: var(--head); font-weight: 600; }
table.claims td:nth-child(7) { font-size: 0.82rem; color: var(--muted); min-width: 16em; }
.marker { border: 2px solid var(--marker); background: var(--marker-bg); color: var(--fg); padding: 10px 14px;
          margin: 12px 0; border-radius: 4px; font-weight: 600; }
.experimental { border-left: 6px solid var(--exp); background: var(--exp-bg); padding: 8px 12px; font-weight: 600; }
figure { margin: 14px 0 22px; }
figure img { display: block; max-width: 100%; height: auto; border: 1px solid var(--rule); }
figcaption { margin-top: 6px; font-size: 0.93rem; color: var(--muted); }
ul { margin: 6px 0 12px; padding-left: 22px; }
@media print {
  body { max-width: none; padding: 0; font-size: 10.5pt; }
  h2 { break-after: avoid; margin-top: 18pt; }
  figure, .marker, tr { break-inside: avoid; }
  figure img { max-width: 16cm; border: none; }
  .marker, .experimental, th { background: none; }
  .table-wrap { overflow: visible; }
}
"""

PAGE = Template("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$title</title>
<style>$css</style>
</head>
<body>
<header class="top">
<h1>$h1</h1>
<p>$sub</p>
</header>
<main>
$sections
</main>
</body>
</html>
""")

TITLES = {"fit": ("sraging report", "sraging report: one cohort"),
          "comparison": ("sraging comparison report", "sraging report: an arm against its control")}
SUB = ("Made from a stored result and its data; nothing was refitted. Every number below is listed, with its source, "
       "in the numbers file beside this file.")


def _e(s) -> str:
    return _html.escape(str(s), quote=True)


def _parts(parts, numbers) -> str:
    out = []
    for p in parts:
        if isinstance(p, str):
            out.append(_e(p))
        else:
            k = p["k"]
            out.append(f'<span class="n" data-k="{_e(k)}">{_e(numbers[k]["text"])}</span>')
    return "".join(out)


def _block(b, numbers, pngs) -> str:
    kind = b["kind"]
    if kind == "p":
        cls = f' class="{_e(b["cls"])}"' if b.get("cls") else ""
        return f"<p{cls}>{_parts(b['parts'], numbers)}</p>"
    if kind == "marker":
        return f'<div class="marker" role="note">{_parts(b["parts"], numbers)}</div>'
    if kind == "list":
        return "<ul>" + "".join(f"<li>{_parts(i, numbers)}</li>" for i in b["items"]) + "</ul>"
    if kind == "figure":
        png = pngs.get(b["name"])
        if png is None:
            raise ValueError(f"report: no PNG for {b['name']}")
        src = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        return (f'<figure><img src="{src}" alt="{_e(b["alt"])}">'
                f"<figcaption>{_parts(b['caption'], numbers)}</figcaption></figure>")
    if kind == "table":
        head = "".join(f"<th>{_e(h)}</th>" for h in b["head"])
        rows = "\n".join("<tr>" + "".join(f"<td>{_parts(c, numbers)}</td>" for c in r) + "</tr>" for r in b["rows"])
        return (f'<div class="table-wrap"><table class="{_e(b["name"])}"><thead><tr>{head}</tr></thead>'
                f"<tbody>\n{rows}\n</tbody></table></div>")
    raise ValueError(f"report: unknown block kind {kind!r}")


def render(content: dict, pngs: dict) -> str:
    """The HTML of `content` (report.content.build) with its figures' PNG bytes."""
    numbers = content["numbers"]
    secs = []
    for i, s in enumerate(content["sections"], 1):
        body = "\n".join(_block(b, numbers, pngs) for b in s["blocks"])
        secs.append(f'<section id="{_e(s["id"])}">\n<h2>{i}. {_e(s["title"])}</h2>\n{body}\n</section>')
    title, h1 = TITLES[content["kind"]]
    return PAGE.substitute(title=_e(title), css=CSS, h1=_e(h1), sub=_e(SUB), sections="\n".join(secs))


# ============================================================================================ verify's reader
ALLOWED = re.compile(r"95 %|spec 00[67](?![0-9])|1\.0\.1\+|Figure [12](?![0-9])")
HEADING_NUMBER = re.compile(r"^\s*[1-8]\.\s")
DIGIT = re.compile(r"[0-9]")
VOID = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track",
                  "wbr"})
HIDDEN = frozenset({"style", "script", "template"})


class _Scan(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack: list = []
        self.span = None
        self.spans: list = []
        self.unmarked: list = []
        self.section = None
        self.hidden = 0
        self.fresh_h2 = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "section":
            self.section = a.get("id")
        if tag in HIDDEN:
            self.hidden += 1
        if tag == "span" and "n" in (a.get("class") or "").split():
            if self.span is not None:
                self.unmarked.append(f"a number span inside the number span {self.span[0]!r}")
            self.span = [a.get("data-k"), ""]
            self.stack.append("span.n")
            return
        if tag == "h2":
            self.fresh_h2 = True
        if tag not in VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in HIDDEN:
            self.hidden = max(0, self.hidden - 1)
        if tag in VOID:
            return
        if tag == "span" and self.stack and self.stack[-1] == "span.n":
            self.stack.pop()
            self.spans.append((self.span[0], self.span[1]))
            self.span = None
            return
        if tag in self.stack:
            while self.stack and self.stack.pop() != tag:
                pass

    def handle_data(self, data):
        if self.hidden:
            return
        if self.span is not None:
            self.span[1] += data
            return
        tag = self.stack[-1] if self.stack else "document"
        text = data
        if tag == "h2" and self.fresh_h2:
            text = HEADING_NUMBER.sub("", text, count=1)
        if tag == "h2" and data.strip():
            self.fresh_h2 = False
        if DIGIT.search(ALLOWED.sub("", text)):
            self.unmarked.append(f"a digit outside a number span in <{tag}> of section {self.section or '(none)'}: "
                                 f"{data.strip()!r}")


def scan(html_text: str):
    """([(key, text) of each number span, in order], [each digit found outside a span, with its location])."""
    p = _Scan()
    p.feed(html_text)
    p.close()
    return p.spans, p.unmarked
