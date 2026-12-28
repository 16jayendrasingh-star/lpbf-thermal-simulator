"""Run using uv run scripts/v3_report.py from the repository root."""

# /// script
# requires-python = ">=3.12"
# dependencies = ["markdown==3.11.5", "weasyprint==70.0"]
# ///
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
intro = (docs / "v3.md").read_text()
css = css.replace(
    "IN625    /    Single-track thermal simulation",
    "LPBF    /    Version 3 research brief",
)
css += "img {max-height: 99mm; object-fit: contain} body {font-size: 10pt} h1 {font-size: 18pt}"
html = markdown(intro, extensions=["tables"])
HTML(
    string="<title>LPBF thermal simulator · Version 3</title><style>"
    + css
    + "</style>"
    + html,
    base_url=str(docs.resolve()) + "/",
).write_pdf(docs / "v3-study.pdf")
