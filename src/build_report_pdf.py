"""Build report-new.pdf from report-new.md (Markdown -> HTML -> PDF via PyMuPDF Story).

Run from the repo root:  .venv/bin/python src/build_report_pdf.py
Uses only `markdown` + `pymupdf` (already available): WeasyPrint needs system pango
libs that are not installed here, so the HTML is rendered with PyMuPDF's Story engine
instead. The cover page is drawn separately and prepended; page footers are stamped
afterwards. Figure paths in the markdown resolve relative to the repo root.
"""

import re
import sys
from pathlib import Path

import fitz
import markdown

BASE = sys.argv[1] if len(sys.argv) > 1 else "report-new"  # e.g. "report-simple"

ROOT = Path(__file__).resolve().parents[1]
A4 = fitz.paper_rect("a4")
MARGIN = 46  # pt

USER_CSS = """
body { font-family: Helvetica, Arial, sans-serif; font-size: 9.8pt; color: #2D3748; line-height: 1.4; }
h1 { font-size: 16pt; color: #2B6CB0; border-bottom: 2pt solid #2B6CB0; padding-bottom: 3pt;
     margin: 0 0 8pt 0; }
h2 { font-size: 12pt; color: #2D3748; margin: 11pt 0 5pt 0; }
h3 { font-size: 10.5pt; color: #2D3748; margin: 8pt 0 4pt 0; }
p { margin: 4pt 0; text-align: justify; }
ul, ol { margin: 4pt 0 4pt 14pt; }
li { margin: 2pt 0; }
table { border-collapse: collapse; width: 100%; margin: 7pt 0; font-size: 8.2pt; }
th { background-color: #2B6CB0; color: #ffffff; padding: 3pt 4pt; text-align: left;
     border: 0.6pt solid #2B6CB0; }
td { padding: 2.5pt 4pt; border: 0.6pt solid #CBD5E0; vertical-align: top; }
tr:nth-child(even) td { background-color: #F7FAFC; }
img { max-width: 100%; margin: 5pt 0 2pt 0; }
code { font-family: Courier, monospace; font-size: 8.2pt; background-color: #EDF2F7; }
pre { background-color: #2D3748; color: #E2E8F0; padding: 7pt 9pt; font-size: 7.8pt; }
pre code { background-color: transparent; color: #E2E8F0; }
hr { border: none; border-top: 0.8pt solid #CBD5E0; margin: 10pt 0; }
em { color: #4A5568; }
strong { color: #1A202C; }
"""


def render_body(html: str) -> fitz.Document:
    """Render the body HTML to a paginated A4 PDF with PyMuPDF's Story engine.

    The archive points at a tiny webroot holding only a symlink to figures/ —
    pointing it at the repo root makes fitz walk .venv/ and data/raw (GBs).
    Each top-level <h1> section starts on a fresh page (Story's user_css cannot
    express page-break-before — that property hangs the engine — so we split the
    HTML at <h1> boundaries and render one Story per section).
    """
    webroot = Path("/tmp/rwebroot")
    webroot.mkdir(exist_ok=True)
    link = webroot / "figures"
    if not link.exists():
        link.symlink_to(ROOT / "figures")
    parts = html.split("<h1>")
    segments = [parts[0]] + ["<h1>" + p for p in parts[1:]]
    writer = fitz.DocumentWriter(str(ROOT / "_body_tmp.pdf"))
    for seg in segments:
        if not re.sub(r"<[^>]+>", "", seg).strip():
            continue  # skip the empty chunk before the first <h1>
        story = fitz.Story(html=f"<html><body>{seg}</body></html>",
                           archive=fitz.Archive(str(webroot)), user_css=USER_CSS)
        where = A4 + (MARGIN, MARGIN, -MARGIN, -MARGIN)
        more = True
        while more:
            dev = writer.begin_page(A4)   # every section starts on a new page
            more, _ = story.place(where)
            story.draw(dev)
            writer.end_page()
        # avoid a trailing blank page if a section ends exactly at the bottom
    writer.close()
    return fitz.open(str(ROOT / "_body_tmp.pdf"))


def make_cover() -> fitz.Document:
    doc = fitz.open()
    page = doc.new_page(width=A4.width, height=A4.height)
    page.draw_rect(A4, color=None, fill=(0.176, 0.216, 0.282))  # #2D3748
    page.draw_rect(fitz.Rect(0, A4.height - 14, A4.width, A4.height),
                   color=None, fill=(0.925, 0.8, 0.294))  # #ECC94B accent bar
    page.insert_textbox(fitz.Rect(60, 110, A4.width - 60, 200),
                        "Can Nothing Fold?", fontsize=34, fontname="hebo",
                        color=(1, 1, 1))
    page.insert_textbox(fitz.Rect(60, 205, A4.width - 60, 300),
                        "An end-to-end AI study of whether Nothing should launch a "
                        "foldable smartphone in 2027",
                        fontsize=14.5, fontname="helv", color=(0.93, 0.95, 0.97))
    page.insert_textbox(fitz.Rect(60, 330, A4.width - 60, 420),
                        "Detailed analysis report - merged final draft (report-new)\n"
                        "Fundamentals of Artificial Intelligence and Machine Learning - "
                        "Group Project 2026-27\n"
                        "MSc Managing with Data & Artificial Intelligence (M2) - 2026-2027",
                        fontsize=11, fontname="helv", color=(0.8, 0.84, 0.88))
    page.insert_textbox(fitz.Rect(60, A4.height - 220, A4.width - 60, A4.height - 70),
                        "Merges report.md and report1.pdf, with a scenario-analysis section "
                        "(assumption ledger) added. All numbers canonical from results/*.csv.\n"
                        "October–November 2026",
                        fontsize=9.5, fontname="helv", color=(0.66, 0.71, 0.76))
    return doc


def stamp_footers(doc: fitz.Document, skip_first: int = 1):
    total = doc.page_count
    for i in range(skip_first, total):
        page = doc[i]
        page.insert_textbox(fitz.Rect(46, 30, A4.width - 46, 42),
                            "Can Nothing Fold? — Detailed analysis report",
                            fontsize=7.5, fontname="helv", color=(0.44, 0.5, 0.59))
        page.insert_textbox(fitz.Rect(46, A4.height - 34, A4.width - 46, A4.height - 22),
                            f"{i + 1} / {total}", fontsize=7.5, fontname="helv",
                            color=(0.44, 0.5, 0.59), align=fitz.TEXT_ALIGN_RIGHT)


def main():
    md_text = (ROOT / f"{BASE}.md").read_text()
    # split off the cover div if present (rendered separately); YAML-only files pass through
    if '<div class="cover">' in md_text:
        start = md_text.index('<div class="cover">')
        cover_end = md_text.index("</div>", start) + len("</div>")
        body_md = md_text[cover_end:]
    else:
        body_md = md_text
    # strip a leading YAML front-matter block (pandoc-style) for the PDF body
    if body_md.lstrip().startswith("---"):
        end_yaml = body_md.index("\n---", 3)
        body_md = body_md[end_yaml + 4:]
    body_html = markdown.markdown(body_md, extensions=["extra", "fenced_code", "sane_lists"])
    body_html = f"<html><head><meta charset='utf-8'></head><body>{body_html}</body></html>"

    body = render_body(body_html)
    cover = make_cover()
    out = fitz.open()
    out.insert_pdf(cover)
    out.insert_pdf(body)
    stamp_footers(out)
    dest = ROOT / f"{BASE}.pdf"
    out.save(str(dest), deflate=True, garbage=3)
    print(f"wrote {dest} ({dest.stat().st_size / 1e6:.2f} MB, {out.page_count} pages)")
    (ROOT / "_body_tmp.pdf").unlink()


if __name__ == "__main__":
    main()
