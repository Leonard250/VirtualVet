"""Save a web page (text + images) as a PDF in Data/ so process_pdfs.py can read it.

Run:  python fetch_web_page.py URL [--name FILE_NAME] [--title "Document title"]
          [--sections "Fever|Abscess"] [--keep-figures 23,25]

--sections keeps only the parts of the page under headings containing one of those
words (with their sub-headings); --keep-figures drops every numbered figure ("Fig. N")
except those listed. Use them to take just the pig-relevant parts of a multi-species page.

The page and its images are kept in web_sources/<name>/ (so you can check what was
downloaded), then printed to Data/<name>.pdf with headless Google Chrome. The PDF
starts with the page title, the source URL and the download date, so answers that
cite it can point back to the original page.
"""

import argparse
import datetime as dt
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "Data"
SOURCES_DIR = HERE / "web_sources"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
USER_AGENT = "Mozilla/5.0 (Macintosh) document-archiver"
try:                                   # python.org builds of Python on macOS ship without root certificates
    import certifi
    SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CONTEXT = ssl.create_default_context()
NAV_IMAGES = {"back.gif", "next.gif", "toc.gif", "top.gif"}   # FAO page arrows, not content

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: Georgia, serif; font-size: 11pt; line-height: 1.4; color: #111; }
.source { border: 1px solid #999; padding: 8px 10px; margin-bottom: 16px; font-size: 9.5pt; }
.source p { margin: 2px 0; }
h1 { font-size: 18pt; } h2 { font-size: 15pt; margin-top: 22px; }
h3 { font-size: 13pt; margin-top: 18px; } h4 { font-size: 11.5pt; }
h1, h2, h3, h4 { break-after: avoid; }
.figure { break-inside: avoid; text-align: center; margin: 12px 0; }
.figure img { max-width: 100%; max-height: 95mm; }
.figure p { font-size: 9.5pt; margin: 4px 0 0; }
img { max-width: 100%; }
"""


def fetch(url: str) -> tuple[bytes, str]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60, context=SSL_CONTEXT) as resp:
        return resp.read(), resp.headers.get_content_charset() or ""


def decode(raw: bytes, charset: str) -> str:
    meta = re.search(rb'charset=["\']?([\w-]+)', raw[:4000], re.I)
    for enc in (charset, meta.group(1).decode() if meta else "", "utf-8", "cp1252"):
        if enc:
            try:
                return raw.decode(enc)
            except (LookupError, UnicodeDecodeError):
                continue
    return raw.decode("utf-8", errors="replace")


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-")[:120] or "web-page"


FIG_RE = re.compile(r"\s*Fig(?:ure)?\.?\s*(\d+)", re.I)


def fig_number(text: str | None) -> int | None:
    m = FIG_RE.match(text or "")
    return int(m.group(1)) if m else None


def is_caption(el) -> bool:
    return el is not None and el.name == "p" and el.find("img") is None and fig_number(el.get_text()) is not None


def pair_figures(body) -> list[tuple]:
    """Match each image to its "Fig. N" caption: (image block, caption or None, figure number or None).

    Uses the number in the image's alt text when it has one ("fig 140"), because some pages put
    the caption above the image and others below. Otherwise takes the caption just below the
    image, or failing that the one just above it.
    """
    captions = {}
    for cap in body.find_all("p"):
        if is_caption(cap):
            captions.setdefault(fig_number(cap.get_text()), cap)
    pairs, claimed = [], set()
    for img in body.find_all("img"):
        parent = img.parent
        block = parent if parent is not None and parent.name in ("center", "p", "div") else img
        number = fig_number(img.get("alt"))
        caption = captions.get(number) if number is not None else None
        if caption is None:
            for near in (block.find_next_sibling(), block.find_previous_sibling()):
                if is_caption(near) and id(near) not in claimed:
                    caption = near
                    break
        if caption is not None and id(caption) in claimed:
            caption = None
        if caption is not None:
            claimed.add(id(caption))
            number = fig_number(caption.get_text())
        pairs.append((block, caption, number))
    return pairs


def select_content(body, sections: list[str], keep_figures: set[int] | None) -> None:
    """Keep only the wanted sections and figures of a page whose headings sit in one flat list."""
    if sections:
        wanted = [w.lower() for w in sections]
        keep, keep_level = True, 0
        for el in list(body.children):
            name = getattr(el, "name", None)
            if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                level, text = int(name[1]), " ".join(el.get_text(" ").split()).lower()
                if level == 1 or any(w in text for w in wanted):
                    keep, keep_level = True, level
                elif not (keep and keep_level > 1 and level > keep_level):
                    keep = False
            if not keep:
                el.extract()
    if keep_figures is not None:
        for block, caption, number in pair_figures(body):
            if number is not None and number not in keep_figures:
                block.decompose()
                if caption is not None:
                    caption.decompose()
        for cap in body.find_all("p"):           # captions whose image was not found
            n = fig_number(cap.get_text())
            if n is not None and n not in keep_figures:
                cap.decompose()


def clean_and_localise(soup: BeautifulSoup, base_url: str, img_dir: Path) -> None:
    for tag in soup(["script", "style", "noscript", "iframe", "form"]):
        tag.decompose()

    img_dir.mkdir(parents=True, exist_ok=True)
    for img in soup.find_all("img"):
        src = img.get("src") or ""
        if Path(urlparse(src).path).name.lower() in NAV_IMAGES:
            (img.find_parent("a") or img).decompose()
            continue
        file_name = Path(urlparse(src).path).name
        try:
            data, _ = fetch(urljoin(base_url, src))
            (img_dir / file_name).write_bytes(data)
            img["src"] = f"{img_dir.name}/{file_name}"
            for attr in ("width", "height", "border"):
                img.attrs.pop(attr, None)
        except Exception as exc:
            print(f"  ! could not download image {src}: {exc}")
            img.decompose()

    # Keep every figure on the same PDF page as its own "Fig. N:" caption, placed below it.
    for block, caption, _ in pair_figures(soup):
        figure = soup.new_tag("div", attrs={"class": "figure"})
        block.wrap(figure)
        if caption is not None:
            figure.append(caption.extract())

    for a in soup.find_all("a"):          # links are dead in a PDF; keep their text
        a.unwrap()


def render_pdf(html_path: Path, pdf_path: Path) -> None:
    if not Path(CHROME).exists():
        sys.exit("Google Chrome was not found; open web_sources/.../index.html and use Print > Save as PDF.")
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", f"--user-data-dir={profile}",
                        "--no-pdf-header-footer", "--print-to-pdf-no-header",
                        f"--print-to-pdf={pdf_path}", html_path.as_uri()],
                       check=True, capture_output=True, timeout=180)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("--name", help="file name for the PDF, without .pdf")
    ap.add_argument("--title", help="title printed at the top of the PDF")
    ap.add_argument("--note", default="", help="extra line for the source box (e.g. the publication it belongs to)")
    ap.add_argument("--sections", default="", help="keep only these headings, separated by |")
    ap.add_argument("--keep-figures", default=None, help="figure numbers to keep, e.g. 23,25 (others dropped)")
    args = ap.parse_args()

    url = args.url.split("#")[0]
    raw, charset = fetch(url)
    soup = BeautifulSoup(decode(raw, charset), "html.parser")
    title = args.title or (soup.title.get_text(" ", strip=True) if soup.title else url)
    name = args.name or safe_name(title)

    work = SOURCES_DIR / name
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    (work / "original.html").write_bytes(raw)

    body = soup.body or soup
    sections = [w.strip() for w in args.sections.split("|") if w.strip()]
    keep_figs = ({int(n) for n in re.findall(r"\d+", args.keep_figures)}
                 if args.keep_figures is not None else None)
    select_content(body, sections, keep_figs)
    clean_and_localise(body, url, work / "images")

    today = dt.date.today().isoformat()
    note = f"<p>{args.note}</p>" if args.note else ""
    page = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title>"
            f"<style>{CSS}</style></head><body>"
            f"<div class='source'><p><b>{title}</b></p>{note}"
            f"<p>Source: {url}</p><p>Retrieved: {today}</p></div>"
            f"{body.decode_contents()}</body></html>")
    html_path = work / "index.html"
    html_path.write_text(page, encoding="utf-8")

    DATA_DIR.mkdir(exist_ok=True)
    pdf_path = DATA_DIR / f"{name}.pdf"
    render_pdf(html_path, pdf_path)
    n_img = len(list((work / "images").glob("*")))
    print(f"Saved {pdf_path.relative_to(HERE)}  ({n_img} images, {pdf_path.stat().st_size // 1024} KB)")
    print(f"Downloaded page kept in {work.relative_to(HERE)}/")


if __name__ == "__main__":
    main()
