"""Render the two-page release brief from the versioned Markdown notes."""

# /// script
# requires-python = ">=3.12"
# dependencies = ["markdown==3.11.5", "weasyprint==70.0"]
# ///
from pathlib import Path

from markdown import markdown
from weasyprint import HTML

docs = Path("docs")
body = markdown(
    (docs / "v4-release.md").read_text(), extensions=["tables", "fenced_code"]
)
css = """
@page {size:A4; margin:19mm 17mm 20mm;
@bottom-left {content:"LPBF    /    Research software    /    4.0.0";font:9pt sans-serif;color:#436176}
@bottom-right {content:counter(page);font:9pt sans-serif;color:#436176}}
body{font:10pt/1.45 'DejaVu Sans';color:#182e3a}
h1,h2{color:#0a5361;line-height:1.2}
h1{font-size:21pt} h2{font-size:14pt}
h2:nth-of-type(3){break-before:page}
a{color:#09636b}table{border-collapse:collapse;font-size:9pt;width:100%}
th,td{padding:4pt;text-align:left;border-bottom:1px solid #aec4cb}
th{color:white;background:#174761} pre{background:#ebf3f5;padding:12pt}
code{font:9pt 'DejaVu Sans Mono'}
"""
report = HTML(
    string="<title>LPBF thermal simulator 4.0.0</title><style>"
    + css
    + "</style>"
    + body,
    base_url="https://github.com/16jayendrasingh-star/lpbf-thermal-simulator/blob/v4.0.0/docs/",
).render()
if len(report.pages) != 2:
    raise ValueError("Unexpected release brief length")
report.write_pdf(docs / "v4.pdf")
