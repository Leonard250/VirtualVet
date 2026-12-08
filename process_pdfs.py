#!/usr/bin/env python3

import argparse
import base64
import io
import json
import logging
import os
import sys
import time
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    EasyOcrOptions,
    OcrAutoOptions,
    PdfPipelineOptions,
    TableFormerMode,
    TesseractCliOcrOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import ImageRefMode, PictureItem, TableItem, TextItem

log = logging.getLogger("pdf_pipeline")


def build_converter(force_ocr: bool, ocr_engine: str, ocr_langs: list[str], describe: str) -> DocumentConverter:
    opts = PdfPipelineOptions()


    opts.do_ocr = True
    if ocr_engine == "easyocr":
        opts.ocr_options = EasyOcrOptions(lang=ocr_langs, force_full_page_ocr=force_ocr)
    elif ocr_engine == "tesseract":
        opts.ocr_options = TesseractCliOcrOptions(lang=ocr_langs, force_full_page_ocr=force_ocr)
    else:
        opts.ocr_options = OcrAutoOptions(force_full_page_ocr=force_ocr)


    opts.do_table_structure = True
    opts.table_structure_options.mode = TableFormerMode.ACCURATE
    opts.table_structure_options.do_cell_matching = True


    opts.images_scale = 2.0
    opts.generate_picture_images = True
    opts.generate_table_images = True


    if describe == "local":
        from docling.datamodel.pipeline_options import smolvlm_picture_description

        opts.do_picture_description = True
        opts.picture_description_options = smolvlm_picture_description
        opts.picture_description_options.prompt = (
            "Describe this figure in detail. If it is a chart, state the axes, "
            "units, trends and key values. If it is a diagram, explain its parts."
        )

    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def figure_prompt(caption: str, context: str) -> str:
    return (
        "This figure comes from a PDF document.\n"
        f"Caption: {caption or '(none)'}\n"
        f"Surrounding text: {context[:1500] or '(none)'}\n\n"
        "Describe what the figure shows so that someone who cannot see it "
        "could answer questions about it. For charts give the chart type, axes, "
        "units, trends and the important values; for tables in image form, "
        "transcribe them as Markdown; for diagrams or photos explain the "
        "parts and how they relate. Be factual; do not guess values you cannot read."
    )


def to_png_b64(image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


class OllamaDescriber:

    def __init__(self, model: str, host: str):
        import urllib.request

        self.model, self.url = model, host.rstrip("/") + "/api/chat"
        self._req = urllib.request
        try:
            self._req.urlopen(host.rstrip("/") + "/api/tags", timeout=5).read()
        except Exception:
            sys.exit(f"Can't reach Ollama at {host}. Install it from ollama.com, then run: "
                     f"ollama pull {model}")

    def describe(self, image, caption: str, context: str) -> str:
        import re

        body = json.dumps({
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0.1, "num_ctx": 8192},
            "messages": [{
                "role": "user",
                "content": figure_prompt(caption, context),
                "images": [to_png_b64(image)],
            }],
        }).encode()
        for attempt in range(2):
            try:
                req = self._req.Request(self.url, data=body, headers={"Content-Type": "application/json"})
                with self._req.urlopen(req, timeout=600) as r:
                    text = json.loads(r.read())["message"]["content"]

                return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            except Exception as e:
                log.warning("Ollama call failed (%s), retry %d", e, attempt + 1)
                time.sleep(3)
        return ""


class ClaudeDescriber:
    def __init__(self, model: str):
        import anthropic

        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("Set ANTHROPIC_API_KEY to use --describe claude")
        self.client = anthropic.Anthropic()
        self.model = model

    def describe(self, image, caption: str, context: str) -> str:
        b64 = to_png_b64(image)
        prompt = figure_prompt(caption, context)
        for attempt in range(3):
            try:
                msg = self.client.messages.create(
                    model=self.model,
                    max_tokens=800,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "image",
                             "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                            {"type": "text", "text": prompt},
                        ],
                    }],
                )
                return "".join(b.text for b in msg.content if b.type == "text").strip()
            except Exception as e:
                log.warning("Claude call failed (%s), retry %d", e, attempt + 1)
                time.sleep(2 ** attempt * 5)
        return ""


def page_of(item) -> int | None:
    prov = getattr(item, "prov", None)
    return prov[0].page_no if prov else None


def docling_description(pic) -> str:
    meta = getattr(pic, "meta", None)
    if meta is not None and getattr(meta, "description", None) is not None:
        return getattr(meta.description, "text", "") or ""
    for ann in getattr(pic, "annotations", []) or []:
        if getattr(ann, "kind", "") == "description":
            return getattr(ann, "text", "") or ""
    return ""


def nearby_text(doc, target, window: int = 3) -> str:
    items = [it for it, _ in doc.iterate_items()]
    try:
        i = items.index(target)
    except ValueError:
        return ""
    around = items[max(0, i - window): i] + items[i + 1: i + 1 + window]
    return " ".join(it.text for it in around if isinstance(it, TextItem))


def process_pdf(pdf: Path, out_root: Path, converter, describer) -> list[dict]:
    name = pdf.stem
    out = out_root / name
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    result = converter.convert(pdf)
    doc = result.document
    log.info("%s: converted %d pages in %.1fs", pdf.name, len(doc.pages), time.time() - t0)

    chunks: list[dict] = []


    for i, table in enumerate(doc.tables, 1):
        try:
            df = table.export_to_dataframe(doc=doc)
        except TypeError:
            df = table.export_to_dataframe()
        df.to_csv(out / "tables" / f"table_{i:02d}.csv", index=False)
        (out / "tables" / f"table_{i:02d}.html").write_text(
            table.export_to_html(doc=doc), encoding="utf-8"
        )
        chunks.append({
            "source": pdf.name, "type": "table", "id": f"table_{i:02d}",
            "page": page_of(table),
            "caption": table.caption_text(doc),
            "text": df.to_markdown(index=False),
        })


    figures = []
    for i, pic in enumerate(doc.pictures, 1):
        img = pic.get_image(doc)
        caption = pic.caption_text(doc)
        fig_path = out / "figures" / f"figure_{i:02d}.png"
        if img is not None:
            img.save(fig_path)

        desc = docling_description(pic)
        if describer is not None and img is not None:
            desc = describer.describe(img, caption, nearby_text(doc, pic))

        rec = {
            "id": f"figure_{i:02d}", "page": page_of(pic),
            "file": str(fig_path.relative_to(out)) if img is not None else None,
            "caption": caption, "description": desc,
        }
        figures.append(rec)
        chunks.append({
            "source": pdf.name, "type": "figure", "id": rec["id"], "page": rec["page"],
            "caption": caption,
            "text": f"{caption}\n{desc}".strip(),
        })
    (out / "figures.json").write_text(json.dumps(figures, indent=2, ensure_ascii=False), encoding="utf-8")


    section, buf, start_page = "", [], None
    def flush():
        if buf:
            chunks.append({
                "source": pdf.name, "type": "text", "section": section,
                "page": start_page, "text": "\n".join(buf),
            })
    for item, _level in doc.iterate_items():
        if isinstance(item, (TableItem, PictureItem)) or not isinstance(item, TextItem):
            continue
        label = str(getattr(item, "label", ""))
        if "section_header" in label or label.endswith("title"):
            flush()
            section, buf, start_page = item.text, [], page_of(item)
            continue
        if "page_header" in label or "page_footer" in label or label.endswith("caption"):
            continue
        if not buf:
            start_page = page_of(item)
        buf.append(item.text)
    flush()


    md = doc.export_to_markdown(image_mode=ImageRefMode.PLACEHOLDER)
    if figures:
        md += "\n\n## Figure descriptions\n"
        for f in figures:
            md += f"\n**{f['id']}** (page {f['page']}): {f['caption']}\n\n{f['description']}\n"
    (out / f"{name}.md").write_text(md, encoding="utf-8")
    doc.save_as_json(out / f"{name}.json", image_mode=ImageRefMode.PLACEHOLDER)

    log.info("%s: %d tables, %d figures, %d chunks",
             pdf.name, len(doc.tables), len(doc.pictures), len(chunks))
    return chunks


def main():
    ap = argparse.ArgumentParser(description="Extract text, OCR, tables and figure descriptions from PDFs.")
    ap.add_argument("--input", default="Data", help="folder with PDFs (searched recursively)")
    ap.add_argument("--output", default="output")
    ap.add_argument("--force-ocr", action="store_true", help="OCR every page, ignoring the text layer")
    ap.add_argument("--ocr-engine", choices=["auto", "easyocr", "tesseract"], default="auto")
    ap.add_argument("--ocr-langs", default="en",
                    help="comma-separated language codes for easyocr (en,fr) or tesseract (eng,fra)")
    ap.add_argument("--describe", choices=["none", "ollama", "local", "claude"], default="none",
                    help="how to describe figures: ollama = open-weight VLM via Ollama (recommended), "
                         "local = Docling's small built-in SmolVLM, claude = Claude API")
    ap.add_argument("--vlm", default="qwen3-vl:8b",
                    help="Ollama model for --describe ollama, e.g. qwen3-vl:8b, qwen3-vl:4b, qwen3-vl:30b, gemma3:12b")
    ap.add_argument("--ollama-host", default="http://localhost:11434")
    ap.add_argument("--claude-model", default="claude-sonnet-5-5")
    ap.add_argument("--skip-done", action="store_true", help="skip PDFs that already have output")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    in_dir, out_dir = Path(args.input), Path(args.output)
    pdfs = sorted(p for p in in_dir.rglob("*") if p.suffix.lower() == ".pdf")
    if not pdfs:
        sys.exit(f"No PDFs found in {in_dir.resolve()}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("Found %d PDFs in %s", len(pdfs), in_dir)

    converter = build_converter(args.force_ocr, args.ocr_engine, args.ocr_langs.split(","), args.describe)
    describer = None
    if args.describe == "ollama":
        describer = OllamaDescriber(args.vlm, args.ollama_host)
    elif args.describe == "claude":
        describer = ClaudeDescriber(args.claude_model)

    all_chunks, failed = [], []
    for pdf in pdfs:
        if args.skip_done and (out_dir / pdf.stem / f"{pdf.stem}.md").exists():
            log.info("Skipping %s (already done)", pdf.name)
            continue
        try:
            all_chunks.extend(process_pdf(pdf, out_dir, converter, describer))
        except Exception as e:
            log.exception("Failed on %s", pdf.name)
            failed.append({"file": pdf.name, "error": str(e)})

    with open(out_dir / "chunks.jsonl", "a" if args.skip_done else "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    if failed:
        (out_dir / "failed.json").write_text(json.dumps(failed, indent=2), encoding="utf-8")

    log.info("Done: %d PDFs ok, %d failed. Output in %s",
             len(pdfs) - len(failed), len(failed), out_dir.resolve())


if __name__ == "__main__":
    main()