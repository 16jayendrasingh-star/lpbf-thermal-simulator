"""Run using uv run scripts/report.py from the repository root."""

# /// script
# requires-python = ">=3.12"
# dependencies = ["markdown==3.11.5", "weasyprint==70.0"]
# ///
import re
from pathlib import Path

from markdown import markdown
from weasyprint import HTML

docs = Path("docs")
css = """
@page {size:A4;margin:19mm 17mm 20mm;
@bottom-left {content:"IN625    /    Single-track thermal simulation";font:9pt sans-serif;color:#436176}
@bottom-right {content:counter(page);font:9pt sans-serif;color:#436176}}
body{font:10.5pt/1.45 'DejaVu Sans';color:#182e3a}
h1,h2,h3{break-after:avoid;color:#0a5361;line-height:1.2}
h1{font-size:20pt;break-before:page}h2{font-size:14pt}h3{font-size:12pt}
a{color:#09636b}table{border-collapse:collapse;font-size:8.6pt;width:100%;break-inside:avoid}
th,td{padding:4pt;text-align:left;border-bottom:1px solid #aec4cb}
th{color:white;background:#174761} img{width:100%}p{orphans:3;widows:3}
blockquote{border-left:3pt solid #08978b;padding-left:10pt;margin:12pt 0}
"""
intro = """# Heat transfer in a single laser track

**IN625 · Computational study and experimental comparison**

How well can a conduction model predict melt geometry and cooling on a bare plate? The study follows a numerical reference solution through calibration, out-of-sample evaluation and a simulated camera comparison.

![Experimental comparison](replication.png)

Across the 31 supplemental settings, adding surface energy losses reduced peak temperatures but worsened depth errors on both machines. At the finest resolution, the simulated camera still gave cooling rates 2.7–4.7 times the reported AMMT means.

**Scope**  Research simulation with no qualification of machine settings. Supporting numerical records and code are included in the project archive.
"""
parts = [intro] + [
    (docs / f"{name}.md").read_text()
    for name in ("baseline", "report", "transfer", "replication", "camera")
]
html = markdown("\n\n".join(parts), extensions=["tables"])
html = re.sub(r'<a href="(?!https?://)[^"]*">(.*?)</a>', r"\1", html)
HTML(
    string="<title>IN625 thermal study</title><style>" + css + "</style>" + html,
    base_url=str(docs.resolve()) + "/",
).write_pdf(docs / "study.pdf")
