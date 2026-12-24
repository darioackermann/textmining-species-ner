"""Markdown -> HTML -> PDF (headless Chromium). Usage: uv run --with markdown python scripts/md_to_pdf.py report/handover/HANDOVER.md"""
import subprocess, sys
from pathlib import Path
import markdown

src = Path(sys.argv[1]).resolve(); html_path = src.with_suffix(".html"); pdf_path = src.with_suffix(".pdf")
body = markdown.markdown(src.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "sane_lists"])
css = """
@page { size: A4; margin: 16mm 15mm; }
body { font: 10pt/1.45 'DejaVu Sans', 'Segoe UI', Arial, sans-serif; color: #191919; max-width: 100%; }
h1 { font-size: 19pt; margin: 0 0 4pt; } h2 { font-size: 14pt; margin: 18pt 0 6pt; border-bottom: 1px solid #c2c2c2; padding-bottom: 2pt; page-break-after: avoid; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; page-break-after: avoid; } p, li { orphans: 3; widows: 3; } em { color: #444; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 8.8pt; page-break-inside: auto; } tr { page-break-inside: avoid; }
th, td { border: 1px solid #c2c2c2; padding: 3pt 5pt; text-align: left; vertical-align: top; } th { background: #f2f2f2; }
code { font: 8.6pt 'DejaVu Sans Mono', monospace; background: #f4f4f4; padding: 0 2pt; border-radius: 2pt; }
pre { background: #f6f6f6; border: 1px solid #e0e0e0; border-radius: 4pt; padding: 6pt 8pt; white-space: pre-wrap; font-size: 8.4pt; page-break-inside: avoid; } pre code { background: none; padding: 0; }
img { max-width: 100%; height: auto; display: block; margin: 8pt auto; page-break-inside: avoid; } blockquote { margin-left: 0; padding-left: 8pt; border-left: 3px solid #c2c2c2; color: #444; }
"""
html_path.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>Hand-over: species NER</title><style>{css}</style></head><body>{body}</body></html>", encoding="utf-8")
subprocess.run(["chromium", "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", f"file://{html_path}"], check=True, capture_output=True, timeout=180)
print("wrote", pdf_path)
