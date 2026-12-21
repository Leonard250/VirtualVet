#!/usr/bin/env python3

import base64
import io
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    EasyOcrOptions,
    OcrAutoOptions,
    PdfPipelineOptions,
    TableFormerMode,
    TesseractCliOcrOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DoclingDocument, ImageRefMode, PictureItem, TableItem, TextItem

log = logging.getLogger("pdf_pipeline")

# =============================================================================
# SETTINGS: edit these, then run:  python process_pdfs.py
# =============================================================================
INPUT_DIR = "Data"                    # folder with your PDFs (subfolders included)
OUTPUT_DIR = "output"                 # where results are written

VISION_PROVIDER = "cmu"               # "cmu" (CMU AI Gateway), "claude", "openai", "ollama" or "none"
VISION_MODEL = "gemini/gemini-2.5-flash"     # model that describes the figures
FALLBACK_MODEL = "gpt-5.4-mini"       # tried when VISION_MODEL fails on a figure ("" = no fallback)
REVIEW_DESCRIPTIONS = True            # agent checks each description against image + document and revises it
PARALLEL_FIGURES = 4                  # figures described at the same time (use 1 for "ollama")
REDO_ALL_FIGURES = False              # True = describe every figure again, even if already done by this agent

CMU_GATEWAY_URL = "https://ai-gateway.andrew.cmu.edu"
CMU_KEY_ENV = "LLM_API_KEY"           # read from .env next to this script
ANTHROPIC_KEY_ENV = "ANTHROPIC_API_KEY"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_KEY_ENV = "OPENAI_API_KEY"
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_NUM_CTX = 12288

FORCE_OCR = False                     # True = OCR every page (for fully scanned PDFs)
OCR_ENGINE = "auto"                   # "auto", "easyocr" or "tesseract"
OCR_LANGS = ["en"]
# =============================================================================


def build_converter(force_ocr: bool, ocr_engine: str, ocr_langs: list[str]) -> DocumentConverter:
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
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


FIGURE_TYPES = [
    "chart", "table", "diagram", "anatomy", "disease_sign", "procedure",
    "equipment_or_housing", "photo", "map", "logo_or_decorative", "other",
]

TYPE_GUIDANCE = {
    "chart": "State the chart type, title, axes and units, each series and what it represents, the overall trend, "
             "and the key values (highest, lowest, thresholds, crossover points). Put readable values in `data` as a Markdown table.",
    "table": "Transcribe the whole table into `data` as Markdown, keeping headers, units and footnotes. "
             "In the summary, say what the table is used for.",
    "diagram": "Name every labelled part and explain how the parts connect or flow, following any arrows.",
    "anatomy": "Name every labelled organ or body part, where it is, and what the figure teaches about it.",
    "disease_sign": "Describe the visible signs precisely: body location, colour, size, texture, spread, how many animals "
                    "and their age group if visible. Name a disease only if the caption or document names it.",
    "procedure": "List the steps shown in order, with tools, animal handling positions, injection sites, angles or measurements.",
    "equipment_or_housing": "Describe the equipment or housing layout, visible or labelled dimensions and features, and its purpose.",
    "photo": "Describe what is shown with a pig farmer's eye: the animals, their condition and behaviour, the setting and equipment.",
    "map": "Describe the area covered, the legend, the categories and the main pattern.",
    "other": "Describe everything in the image that helps a pig farmer understand this part of the document.",
    "logo_or_decorative": "Name the organisation, programme or brand shown and transcribe any visible text. "
                          "One or two sentences are enough.",
}

INTENT_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": FIGURE_TYPES},
        "purpose": {"type": "string"},
        "document_says": {"type": "string"},
        "look_for": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["category", "purpose", "document_says", "look_for"],
}

DESCRIBE_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "purpose": {"type": "string"},
        "what_document_says": {"type": "string"},
        "summary": {"type": "string"},
        "details": {"type": "array", "items": {"type": "string"}},
        "data": {"type": "string"},
        "relevance": {"type": "string"},
        "keywords": {"type": "array", "items": {"type": "string"}},
        "matches_document": {"type": "boolean"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["title", "purpose", "what_document_says", "summary", "details", "data",
                 "relevance", "keywords", "matches_document", "confidence"],
}

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "complete": {"type": "boolean"},
        "consistent_with_document": {"type": "boolean"},
        "problems": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["complete", "consistent_with_document", "problems"],
}

STOPWORDS = set("""about above after again against also among another because been before being below between
both cannot could does doing down during each either every from further have having here into itself just
more most much must only other otherwise over same shall should some such than that their them then there
these they this those through under until upon very were what when where which while whom will with within
without would your figure figures shown shows show table page picture image diagram chart also used using
""".split())

FIG_WORDS = r"(?:fig(?:ure)?|plate|diagram|chart|graph|photo(?:graph)?|illustration|image|picture)s?"
FIG_LABEL = re.compile(rf"\b{FIG_WORDS}\.?\s*(\d+(?:[.\-]\d+)*[a-z]?)", re.I)


def page_of(item) -> int | None:
    prov = getattr(item, "prov", None)
    return prov[0].page_no if prov else None


def label_of(item) -> str:
    return str(getattr(item, "label", ""))


def is_body_text(item) -> bool:
    if not isinstance(item, TextItem) or not item.text.strip():
        return False
    label = label_of(item)
    return not (label.endswith("caption") or "page_header" in label or "page_footer" in label)


def doc_title(doc: DoclingDocument, fallback: str) -> str:
    for item, _ in doc.iterate_items():
        if isinstance(item, TextItem) and label_of(item).endswith("title") and item.text.strip():
            return item.text.strip()
    return fallback


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+", text) if s.strip()]


def keywords_of(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in STOPWORDS}


CAPTION_START = re.compile(rf"^\s*{FIG_WORDS}\.?\s*\d", re.I)


def _caption_lines(lines: list[str]) -> str:
    """First line that starts like "Fig. 12", plus the lines that continue its sentence."""
    lines = [" ".join(l.split()) for l in lines if l.strip()]
    for i, line in enumerate(lines):
        if CAPTION_START.match(line):
            out = [line]
            for nxt in lines[i + 1:i + 6]:
                if out[-1].endswith((".", ")", ":")) and nxt[:1].isupper():
                    break
                out.append(nxt)
            return " ".join(out)
    return ""


def caption_from_pdf_text(pdf_path: Path | None, doc: DoclingDocument, pic: PictureItem) -> str:
    """Read a caption straight from the PDF just below a figure.

    Docling sometimes takes a caption into the picture's area and drops its text; the words are
    still in the PDF, so look in a band around the figure's lower edge.
    """
    if pdf_path is None or not pdf_path.exists() or not pic.prov:
        return ""
    try:
        import pypdfium2 as pdfium

        prov = pic.prov[0]
        size = doc.pages[prov.page_no].size
        box = prov.bbox.to_bottom_left_origin(page_height=size.height)
        if box.r - box.l < 72 and box.t - box.b < 72:        # icons and logos (under 1 inch): no caption
            return ""
        text_page = pdfium.PdfDocument(str(pdf_path))[prov.page_no - 1].get_textpage()
        bottom, top = max(0.0, box.b - 50), min(size.height, box.b + 45)
        # Directly under the figure first (figures side by side each have their own caption),
        # then across the whole page (a centred caption can be wider than its figure).
        for left, right in ((max(0.0, box.l - 6), min(size.width, box.r + 6)), (0.0, size.width)):
            text = text_page.get_text_bounded(left=left, right=right, bottom=bottom, top=top)
            found = _caption_lines(re.split(r"[\r\n]+", text))
            if found:
                return found
        return ""
    except Exception as e:
        log.debug("Caption lookup in %s failed: %s", pdf_path.name, e)
        return ""


def find_caption(doc: DoclingDocument, pic: PictureItem, items: list, idx: int, pdf_path: Path | None,
                 taken: set) -> str:
    """Caption of a figure: Docling's link first, else the "Fig. N ..." text right after the figure,
    else the caption text in the PDF below it, else the "Fig. N ..." text right before it."""
    caption = (pic.caption_text(doc) or "").strip()
    if caption or idx < 0:
        return caption
    page = page_of(pic)

    def neighbour(j):
        if 0 <= j < len(items):
            it = items[j]
            if (isinstance(it, TextItem) and it.self_ref not in taken and page_of(it) == page
                    and CAPTION_START.match(it.text) and len(it.text.split()) <= 90):
                return it.text.strip()
        return ""

    for found in (neighbour(idx + 1), caption_from_pdf_text(pdf_path, doc, pic), neighbour(idx - 1)):
        if found and _fig_key(found, page) not in taken:      # another figure's or table's caption: not ours
            return found
    return ""


def _fig_key(text: str, page) -> str:
    m = FIG_LABEL.search(text or "")
    return f"label:{m.group(1).lower()}@{page}" if m else ""


def linked_captions(doc: DoclingDocument) -> set:
    """Captions Docling already linked to a figure or table: their refs, plus their numbers and pages
    as "label:3.2@14" (manuals often restart numbering per section, so a number alone is not unique)."""
    taken = set()
    for obj in list(doc.pictures) + list(doc.tables):
        for ref in getattr(obj, "captions", None) or []:
            taken.add(ref.cref)
            try:
                taken.add(_fig_key(ref.resolve(doc).text, page_of(obj)))
            except Exception:
                pass
    taken.discard("")
    return taken


def figure_context(doc: DoclingDocument, pic: PictureItem, items: list, title: str, window: int = 4,
                   pdf_path: Path | None = None, taken: set | None = None) -> dict:
    page = page_of(pic)
    refs = [it.self_ref for it in items]
    idx = refs.index(pic.self_ref) if pic.self_ref in refs else -1
    caption = find_caption(doc, pic, items, idx, pdf_path, taken if taken is not None else linked_captions(doc))

    section = ""
    for it in reversed(items[:idx] if idx >= 0 else []):
        if isinstance(it, TextItem) and "section_header" in label_of(it):
            section = it.text.strip()
            break

    def near(seq):
        return [it.text.strip() for it in seq
                if is_body_text(it) and (page is None or page_of(it) is None or abs(page_of(it) - page) <= 1)]

    before = near(items[max(0, idx - 3 * window):idx])[-window:] if idx >= 0 else []
    after = near(items[idx + 1:idx + 1 + 3 * window])[:window] if idx >= 0 else []

    inside = []
    for child in getattr(pic, "children", []) or []:
        try:
            node = child.resolve(doc)
        except Exception:
            continue
        if isinstance(node, TextItem) and not label_of(node).endswith("caption") and node.text.strip():
            inside.append(node.text.strip())

    label, mentions = "", []
    m = FIG_LABEL.search(caption)
    if m:
        label = m.group(0)
        pattern = re.compile(rf"\b{FIG_WORDS}\.?\s*{re.escape(m.group(1))}(?![\d.\-]*\d)", re.I)
        for it in items:
            if is_body_text(it):
                for s in sentences(it.text):
                    if pattern.search(s) and s not in mentions:
                        mentions.append(s)

    terms = keywords_of(" ".join([caption, " ".join(inside), section]))
    if len(terms) < 3:
        terms |= keywords_of(" ".join(before + after))
    already = set(mentions) | set(before) | set(after)
    scored = []
    if terms:
        for it in items:
            if is_body_text(it):
                for s in sentences(it.text):
                    if s in already or len(s.split()) < 6:
                        continue
                    overlap = len(terms & keywords_of(s))
                    if overlap >= 2:
                        scored.append((overlap, -abs((page_of(it) or 0) - (page or 0)), s))
    related = []
    for _o, _d, s in sorted(scored, reverse=True):
        if s not in related:
            related.append(s)
        if len(related) == 5:
            break

    return {
        "title": title,
        "section": section,
        "page": page,
        "caption": caption,
        "label": label,
        "mentions": mentions[:6],
        "related": related,
        "page_mode": False,
        "before": " ".join(before)[-1800:],
        "after": " ".join(after)[:1800],
        "inside": " | ".join(inside)[:800],
    }


def context_block(ctx: dict) -> str:
    lines = [f"Document: {ctx['title']}"]
    if ctx["section"]:
        lines.append(f"Section: {ctx['section']}")
    if ctx["page"]:
        lines.append(f"Page: {ctx['page']}")
    lines.append(f"Caption: {ctx['caption'] or '(no caption)'}")
    if ctx["mentions"]:
        lines.append(f"Places where the document refers to {ctx['label'] or 'this figure'}:")
        lines += [f"- {s}" for s in ctx["mentions"]]
    if ctx["before"]:
        lines.append(f"Text just before the figure: {ctx['before']}")
    if ctx["after"]:
        lines.append(f"Text just after the figure: {ctx['after']}")
    if ctx.get("related"):
        lines.append("Other passages in the document on the same subject:")
        lines += [f"- {s}" for s in ctx["related"]]
    if ctx["inside"]:
        lines.append(f"Text found inside the figure (OCR, may be imperfect): {ctx['inside']}")
    if ctx.get("page_mode"):
        lines.append("NOTE: the image is the WHOLE PAGE, because the figure could not be cut out. Find the "
                     "figure on the page (use the caption and position) and describe only that figure.")
    return "\n".join(lines)


ROLE = ("You are documenting figures from a pig farming / swine health manual so that a virtual vet "
        "assistant can find each figure and explain it to farmers.\n\n")


def intent_prompt(ctx: dict) -> str:
    return (
        ROLE +
        "STEP 1 of 3: understand why this figure is in the document.\n"
        "Read the document context carefully FIRST, then look at the image.\n\n"
        f"DOCUMENT CONTEXT\n{context_block(ctx)}\n\n"
        "Return JSON with:\n"
        f"- category: one of {', '.join(FIGURE_TYPES)}\n"
        "- purpose: 1-2 sentences on why the authors included this figure: what point of the text it supports "
        "or what it teaches the reader\n"
        "- document_says: what the document says about this figure or its subject (empty string if nothing)\n"
        "- look_for: 3-8 specific things to check in the image to describe it properly "
        "(labels, values, signs, steps, parts)"
    )


def describe_prompt(ctx: dict, category: str, intent: dict | None = None,
                    problems: list[str] | None = None, as_json: bool = True) -> str:
    intent = intent or {}
    plan = []
    if intent.get("purpose"):
        plan.append(f"Purpose of the figure in the document: {intent['purpose']}")
    if intent.get("document_says"):
        plan.append(f"What the document says about it: {intent['document_says']}")
    if intent.get("look_for"):
        plan.append("Check these in the image: " + "; ".join(str(x) for x in intent["look_for"]))
    fix = ""
    if problems:
        fix = ("A reviewer found these problems in the previous description. Fix all of them:\n- "
               + "\n- ".join(problems) + "\n\n")
    output = (
        "Return JSON with these fields:\n"
        "- title: short descriptive title\n"
        "- purpose: why the figure is in the document (1-2 sentences)\n"
        "- what_document_says: 1-2 sentences on what the document says about the figure (empty string if nothing)\n"
        "- summary: 2-4 sentences on what the figure shows and the point it makes, in the document's terms\n"
        "- details: list of specific observations (labels, parts, steps, signs, values)\n"
        "- data: Markdown table of the values for charts and tables, otherwise empty string\n"
        "- relevance: one sentence on why this matters to a pig farmer\n"
        "- keywords: 5-12 search terms, including everyday farmer wording and synonyms (e.g. scours/diarrhoea, sow/female pig)\n"
        "- matches_document: false if the image seems unrelated to the surrounding text\n"
        "- confidence: high, medium or low"
        if as_json else
        "Write a plain-text description: a title line, the purpose of the figure in the document, what the document "
        "says about it, a detailed description, the key details or values, why it matters to a pig farmer, "
        "and a line of search keywords."
    )
    return (
        ROLE +
        "STEP 2 of 3: describe the figure so it serves its purpose in the document.\n"
        "Describe it consistently with the document: use the document's terminology, connect what you see to the "
        "document's point, and add visible details the text does not mention.\n\n"
        "Rules: report only labels, values and names you can read in the image or that the document states. "
        "If something is unreadable, say so. Do not diagnose: name a disease only if the caption or document "
        "names it. Write in English.\n\n"
        f"Figure type: {category.replace('_', ' ')}. {TYPE_GUIDANCE.get(category, TYPE_GUIDANCE['other'])}\n\n"
        + ("\n".join(plan) + "\n\n" if plan else "") + fix +
        f"DOCUMENT CONTEXT\n{context_block(ctx)}\n\n{output}"
    )


def review_prompt(ctx: dict, description: str) -> str:
    return (
        ROLE +
        "STEP 3 of 3: review a description of this figure. Compare it with the image and the document context.\n"
        "Mark complete=false if important visible content is missing (labels, values, steps, signs) or the "
        "figure's purpose in the document is not explained. Mark consistent_with_document=false if it contradicts "
        "the document, invents values, or names a disease the document does not name. List each problem "
        "concretely in problems (empty list if none).\n\n"
        f"DOCUMENT CONTEXT\n{context_block(ctx)}\n\nDESCRIPTION TO REVIEW\n{description}"
    )


def text_only_prompt(ctx: dict) -> str:
    return (
        ROLE +
        "The image of this figure could not be analysed. Using ONLY the document context below, write the best "
        "possible description of what this figure shows and why it is in the document. Say plainly that the "
        "description is based on the document text. Do not invent visual details. End with a line of search keywords.\n\n"
        f"DOCUMENT CONTEXT\n{context_block(ctx)}"
    )


def compose_description(f: dict, category: str) -> str:
    parts = [f"{str(f.get('title', '')).strip()} ({category.replace('_', ' ')})."]
    if str(f.get("purpose", "")).strip():
        parts.append(f"Purpose in the document: {str(f['purpose']).strip()}")
    if str(f.get("what_document_says", "")).strip():
        parts.append(f"The document says: {str(f['what_document_says']).strip()}")
    parts.append(str(f.get("summary", "")).strip())
    details = [d.strip() for d in f.get("details", []) if isinstance(d, str) and d.strip()]
    if details:
        parts.append("Details: " + "; ".join(details) + ".")
    if str(f.get("data", "")).strip():
        parts.append("Data:\n" + str(f["data"]).strip())
    if str(f.get("relevance", "")).strip():
        parts.append(f"Why it matters: {str(f['relevance']).strip()}")
    keywords = [k.strip() for k in f.get("keywords", []) if isinstance(k, str) and k.strip()]
    if keywords:
        parts.append("Keywords: " + ", ".join(keywords))
    return "\n".join(p for p in parts if p)


def fallback_description(ctx: dict) -> str:
    parts = ["Figure (description pending: the models could not be reached; it will be retried on the next run)."]
    if ctx["caption"]:
        parts.append(f"Caption: {ctx['caption']}")
    if ctx["mentions"]:
        parts.append("The document says: " + " ".join(ctx["mentions"][:3]))
    elif ctx["before"] or ctx["after"]:
        parts.append("Surrounding text: " + (ctx["before"][-500:] + " " + ctx["after"][:500]).strip())
    return "\n".join(parts)


def parse_json(text: str) -> dict | None:
    if not text:
        return None
    for candidate in (text, (re.search(r"\{.*\}", text, re.S) or [None])[0]):
        if candidate:
            try:
                value = json.loads(candidate)
                if isinstance(value, dict):
                    return value
            except (json.JSONDecodeError, TypeError):
                pass
    return None


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def prepare_image(image: Image.Image, max_side: int = 1600, min_side: int = 448) -> Image.Image:
    img = image.convert("RGB")
    longest = max(img.size)
    if longest > max_side:
        scale = max_side / longest
    elif longest < min_side:
        scale = min(4.0, min_side / longest)
    else:
        return img
    return img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS)


def to_png_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


class OllamaVLM:
    def __init__(self, model: str, host: str, num_ctx: int):
        self.model, self.num_ctx = model, num_ctx
        self.url = host.rstrip("/") + "/api/chat"
        self.send_think, self.use_schema, self.warned_thinking = True, True, False
        try:
            tags = json.loads(urllib.request.urlopen(host.rstrip("/") + "/api/tags", timeout=5).read())
        except Exception:
            sys.exit(f"Can't reach Ollama at {host}. Open the Ollama app (or run `ollama serve`), then try again.")
        names = {m.get(k) for m in tags.get("models", []) for k in ("name", "model")}
        if (model if ":" in model else model + ":latest") not in names:
            have = ", ".join(sorted(n for n in names if n)) or "none"
            sys.exit(f"Ollama model '{model}' is not downloaded. Installed: {have}.\n"
                     f"Run `ollama pull {model}` or pass an installed name with --vlm.")
        log.info("Describing figures with Ollama model %s", model)

    def generate(self, prompt: str, image_b64: str, schema: dict | None, max_tokens: int, temperature: float) -> str:
        budget = max_tokens
        use_format = schema is not None and self.use_schema
        for attempt in range(4):
            payload = {
                "model": self.model,
                "stream": False,
                "messages": [{"role": "user", "content": prompt, **({"images": [image_b64]} if image_b64 else {})}],
                "options": {"temperature": temperature, "num_ctx": self.num_ctx, "num_predict": budget},
            }
            if use_format:
                payload["format"] = schema
            if self.send_think:
                payload["think"] = False
            try:
                req = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=900) as r:
                    response = json.loads(r.read())
                message = response.get("message", {})
                text = strip_thinking(message.get("content", ""))
                if text:
                    if schema is not None and self.use_schema and not use_format:
                        self.use_schema = False
                        log.warning("%s answers only without the JSON format constraint; "
                                    "turning it off for the rest of the run", self.model)
                    return text
                thinking = message.get("thinking") or ""
                log.warning("Empty answer from %s (attempt %d: stop=%s, tokens=%s, thinking=%d chars, json_format=%s)",
                            self.model, attempt + 1, response.get("done_reason"), response.get("eval_count"),
                            len(thinking), use_format)
                if thinking and not self.warned_thinking:
                    self.warned_thinking = True
                    log.warning("%s is spending its output on hidden reasoning; giving it a larger budget. "
                                "An instruct (non-thinking) variant of the model would be faster.", self.model)
                budget = min(budget * 3, 8192)
                if attempt >= 1 and use_format:
                    use_format = False
                    log.warning("Retrying without the JSON format constraint")
                continue
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="ignore")[:300]
                if e.code == 400 and "think" in detail.lower() and self.send_think:
                    self.send_think = False
                    continue
                if e.code == 400 and "format" in detail.lower() and self.use_schema:
                    self.use_schema = False
                    continue
                if e.code == 404:
                    sys.exit(f"Ollama says the model was not found: {detail}")
                log.warning("Ollama error %s: %s (attempt %d)", e.code, detail, attempt + 1)
            except Exception as e:
                log.warning("Ollama call failed: %s (attempt %d)", e, attempt + 1)
            time.sleep(3 * (attempt + 1))
        return ""


class ClaudeVLM:
    def __init__(self, model: str, base_url: str = "", key_env: str = "ANTHROPIC_API_KEY"):
        try:
            import anthropic
        except ImportError:
            sys.exit("Install the Anthropic SDK first: pip install anthropic")
        key = os.environ.get(key_env)
        if not key:
            sys.exit(f"Set your key first: put {key_env}=... in .env, or run: export {key_env}=...")
        self._anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=key, base_url=base_url or None, max_retries=4, timeout=300)
        self.model, self.send_temperature = model, True
        log.info("Describing figures with %s%s", model, f" via {base_url}" if base_url else " (Anthropic API)")

    def generate(self, prompt: str, image_b64: str, schema: dict | None, max_tokens: int, temperature: float) -> str:
        if schema is not None:
            prompt += "\n\nRespond with only the JSON object, no other text."
        for attempt in range(4):
            kwargs = {
                "model": self.model, "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": (
                    [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_b64}}]
                    if image_b64 else []) + [{"type": "text", "text": prompt}]}],
            }
            if self.send_temperature:
                kwargs["extra_body"] = {"temperature": temperature}
            try:
                msg = self.client.messages.create(**kwargs)
                text = strip_thinking("".join(getattr(b, "text", "") or "" for b in msg.content))
                if text:
                    return text
                log.warning("Empty answer from %s (attempt %d)", self.model, attempt + 1)
                continue
            except (self._anthropic.AuthenticationError, self._anthropic.PermissionDeniedError) as e:
                sys.exit(f"API key rejected: {e}")
            except self._anthropic.NotFoundError as e:
                sys.exit(f"Model '{self.model}' not found: {e}")
            except self._anthropic.BadRequestError as e:
                if "temperature" in str(e).lower() and self.send_temperature:
                    self.send_temperature = False
                    log.warning("%s does not accept a temperature setting; continuing without it", self.model)
                    continue
                log.warning("Request rejected by %s: %s (attempt %d)", self.model, e, attempt + 1)
            except TypeError as e:
                if self.send_temperature:
                    self.send_temperature = False
                    continue
                sys.exit(f"Incompatible Anthropic SDK: {e}. Run: pip install -U anthropic")
            except Exception as e:
                log.warning("Call to %s failed: %s (attempt %d)", self.model, e, attempt + 1)
            time.sleep(5 * 2 ** attempt)
        return ""


class OpenAICompatVLM:
    def __init__(self, base_url: str, model: str, key_env: str):
        key = os.environ.get(key_env)
        if not key:
            sys.exit(f"Set your key first: export {key_env}=...")
        if not model:
            sys.exit("Pass the vision model name with --api-model")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.key = model, key
        self.json_mode, self.tokens_field = True, "max_tokens"
        log.info("Describing figures with %s via %s", model, base_url)

    def generate(self, prompt: str, image_b64: str, schema: dict | None, max_tokens: int, temperature: float) -> str:
        for attempt in range(6):
            payload = {
                "model": self.model,
                "temperature": temperature,
                self.tokens_field: max_tokens,
                "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}] + (
                    [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}}]
                    if image_b64 else [])}],
            }
            if schema is not None and self.json_mode:
                payload["response_format"] = {"type": "json_object"}
            req = urllib.request.Request(self.url, data=json.dumps(payload).encode(), headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    message = json.loads(r.read())["choices"][0]["message"]
                content = message.get("content") or ""
                if isinstance(content, list):
                    content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
                text = strip_thinking(content)
                if text:
                    return text
                log.warning("Empty answer from %s (attempt %d)", self.model, attempt + 1)
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="ignore")[:400]
                low = detail.lower()
                if e.code == 400 and self.json_mode and ("response_format" in low or "json" in low):
                    self.json_mode = False
                    continue
                if e.code == 400 and self.tokens_field == "max_tokens" and "max_completion_tokens" in low:
                    self.tokens_field = "max_completion_tokens"
                    continue
                if e.code == 400 and "temperature" in low and "temperature" in payload:
                    temperature = 1.0
                    continue
                if e.code in (401, 403):
                    sys.exit(f"API key rejected ({e.code}): {detail}")
                if e.code == 404:
                    sys.exit(f"Endpoint or model not found ({self.url}, {self.model}): {detail}")
                if e.code == 429 or e.code >= 500:
                    wait = float(e.headers.get("Retry-After") or 5 * 2 ** attempt)
                    log.warning("API busy (%s), waiting %.0fs", e.code, wait)
                    time.sleep(min(wait, 120))
                    continue
                log.warning("API error %s: %s (attempt %d)", e.code, detail, attempt + 1)
            except Exception as e:
                log.warning("API call failed: %s (attempt %d)", e, attempt + 1)
            time.sleep(3 * (attempt + 1))
        return ""


class FigureAgent:
    """Describes every figure: understand its purpose from the document, describe it,
    review the description and revise it, escalating to a fallback model, a full-page
    image or the document text instead of ever skipping a figure."""

    def __init__(self, models: list, workers: int = 1, name: str = "", review: bool = True):
        self.models, self.workers, self.name, self.review = models, max(1, workers), name, review

    @staticmethod
    def _complete(f: dict | None, category: str) -> bool:
        if not f:
            return False
        summary = str(f.get("summary", "")).strip()
        if category == "logo_or_decorative":
            return len(summary) >= 15
        has_substance = bool(f.get("details")) or bool(str(f.get("data", "")).strip())
        return len(summary) >= 40 and has_substance

    def _with_image(self, vlm, b64: str, ctx: dict) -> dict | None:
        raw_intent = vlm.generate(intent_prompt(ctx), b64, INTENT_SCHEMA, 1000, 0.0)
        if not raw_intent:
            return None
        intent = parse_json(raw_intent) or {}
        category = intent.get("category") if intent.get("category") in FIGURE_TYPES else "other"
        if category == "logo_or_decorative" and not ctx["caption"] and not ctx["mentions"] and not ctx.get("page_mode"):
            return {"status": "dropped_logo", "category": category, "description": "",
                    "fields": {"intent": intent}, "reviewed": False, "revised": False}
        fields, problems, reviewed = None, None, False
        for attempt in range(3):
            f = parse_json(vlm.generate(describe_prompt(ctx, category, intent, problems), b64,
                                        DESCRIBE_SCHEMA, 3000, 0.1 if attempt == 0 else 0.3))
            if self._complete(f, category):
                fields = f
                if not self.review or problems is not None:
                    break
                verdict = parse_json(vlm.generate(review_prompt(ctx, compose_description(f, category)), b64,
                                                  REVIEW_SCHEMA, 800, 0.0))
                reviewed = True
                if not verdict or (verdict.get("complete", True) and verdict.get("consistent_with_document", True)):
                    break
                problems = [str(p) for p in verdict.get("problems") or []] or \
                    ["Make the description more complete and consistent with the document."]
            elif fields is not None:
                break
        if fields:
            if intent.get("purpose") and not str(fields.get("purpose", "")).strip():
                fields["purpose"] = intent["purpose"]
            return {"status": "described", "category": category, "description": compose_description(fields, category),
                    "fields": {**fields, "intent": intent}, "reviewed": reviewed, "revised": problems is not None}
        text = vlm.generate(describe_prompt(ctx, category, intent, as_json=False), b64, None, 2500, 0.2)
        if len(text) >= 60:
            return {"status": "described", "category": category, "description": text,
                    "fields": {"intent": intent}, "reviewed": False, "revised": False}
        return None

    def describe(self, image: Image.Image | None, ctx: dict, page_image: Image.Image | None = None) -> dict:
        source_image = image if image is not None else page_image
        if source_image is not None:
            ctx = {**ctx, "page_mode": image is None}
            b64 = to_png_b64(prepare_image(source_image, max_side=2000 if image is None else 1600))
            for model_name, vlm in self.models:
                try:
                    result = self._with_image(vlm, b64, ctx)
                except SystemExit:
                    raise
                except Exception as e:
                    log.warning("%s crashed on a figure: %s", model_name, e)
                    result = None
                if result:
                    result["model"] = model_name
                    result["image_used"] = "full page" if image is None else "figure"
                    return result
                log.warning("%s could not describe a figure; trying the next option", model_name)
        for model_name, vlm in self.models:
            text = vlm.generate(text_only_prompt(ctx), None, None, 1500, 0.2)
            if len(text) >= 40:
                return {"status": "described_from_text", "category": "other", "description": text,
                        "fields": {}, "model": model_name, "image_used": "none"}
        return {"status": "needs_retry", "category": "", "description": fallback_description(ctx), "fields": {}}


def crop_from_pdf(pdf_path: Path | None, doc: DoclingDocument, pic: PictureItem, scale: float = 2.0) -> Image.Image | None:
    if pdf_path is None or not pdf_path.exists() or not pic.prov:
        return None
    try:
        import pypdfium2 as pdfium

        prov = pic.prov[0]
        page_height = doc.pages[prov.page_no].size.height
        box = prov.bbox.to_top_left_origin(page_height=page_height)
        pdf = pdfium.PdfDocument(str(pdf_path))
        rendered = pdf[prov.page_no - 1].render(scale=scale).to_pil()
        left, top = max(0, box.l * scale), max(0, box.t * scale)
        right, bottom = min(rendered.width, box.r * scale), min(rendered.height, box.b * scale)
        if right - left < 5 or bottom - top < 5:
            return None
        return rendered.crop((left, top, right, bottom))
    except Exception as e:
        log.warning("Could not crop figure from %s: %s", pdf_path.name, e)
        return None


def render_page(pdf_path: Path | None, page_no: int | None, scale: float = 2.0) -> Image.Image | None:
    if pdf_path is None or not pdf_path.exists() or not page_no:
        return None
    try:
        import pypdfium2 as pdfium

        return pdfium.PdfDocument(str(pdf_path))[page_no - 1].render(scale=scale).to_pil()
    except Exception as e:
        log.warning("Could not render page %s of %s: %s", page_no, pdf_path.name, e)
        return None


def figure_image(doc, pic, pdf_path, saved_png: Path | None) -> Image.Image | None:
    if saved_png is not None and saved_png.exists():
        return Image.open(saved_png).convert("RGB")
    img = pic.get_image(doc)
    if img is None:
        img = crop_from_pdf(pdf_path, doc, pic)
    return img


GOOD_STATUSES = ("described", "described_from_text", "dropped_logo")


def reusable(old: dict | None, describer) -> bool:
    if not old or old.get("status") not in GOOD_STATUSES:
        return False
    if not old.get("description") and old.get("status") != "dropped_logo":
        return False
    if describer is None:
        return True
    return not REDO_ALL_FIGURES and old.get("described_by") == describer.name


def build_outputs(doc: DoclingDocument, name: str, source_name: str, pdf_path: Path | None, out: Path,
                  describer: FigureAgent | None, reuse_pngs: bool = False,
                  previous: dict | None = None, stats: Counter | None = None) -> list[dict]:
    stats = stats if stats is not None else Counter()
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    chunks: list[dict] = []

    for i, table in enumerate(doc.tables, 1):
        try:
            df = table.export_to_dataframe(doc=doc)
        except TypeError:
            df = table.export_to_dataframe()
        df.to_csv(out / "tables" / f"table_{i:02d}.csv", index=False)
        (out / "tables" / f"table_{i:02d}.html").write_text(table.export_to_html(doc=doc), encoding="utf-8")
        chunks.append({
            "source": source_name, "type": "table", "id": f"table_{i:02d}", "page": page_of(table),
            "caption": table.caption_text(doc), "text": df.to_markdown(index=False),
        })

    items = [it for it, _ in doc.iterate_items()]
    title = doc_title(doc, name)
    taken = linked_captions(doc)
    jobs = []
    for i, pic in enumerate(doc.pictures, 1):
        fig_id = f"figure_{i:02d}"
        png = out / "figures" / f"{fig_id}.png"
        ctx = figure_context(doc, pic, items, title, pdf_path=pdf_path, taken=taken)
        img = figure_image(doc, pic, pdf_path, png if reuse_pngs else None)
        if img is not None and not (reuse_pngs and png.exists()):
            img.save(png)
        old = (previous or {}).get(fig_id)
        reused = None
        if reusable(old, describer) and (old.get("caption") or "") == ctx["caption"]:
            reused = {k: old.get(k, "") for k in ("status", "category", "description", "described_by")}
            reused["fields"] = old.get("fields", {})
        page_img = None
        if img is None and reused is None and describer is not None:
            page_img = render_page(pdf_path, ctx["page"])
            if page_img is not None:
                page_img.save(png)
        jobs.append((fig_id, png, ctx, img, reused, page_img))

    def run(job):
        fig_id, _png, ctx, img, reused, page_img = job
        if reused is not None:
            result = reused
        elif describer is not None:
            try:
                result = describer.describe(img, ctx, page_img)
                result["described_by"] = describer.name
            except Exception as e:
                log.exception("Describing %s %s crashed", source_name, fig_id)
                result = {"status": "needs_retry", "category": "", "description": fallback_description(ctx),
                          "fields": {}, "error": str(e)}
        else:
            result = {"status": "not_described", "category": "", "description": "", "fields": {}}
        log.info("%s %s (page %s): %s %s", source_name, fig_id, ctx["page"], result["status"], result["category"])
        return result

    def make_rec(job, result):
        fig_id, png, ctx = job[0], job[1], job[2]
        return {
            "id": fig_id, "page": ctx["page"], "file": f"figures/{fig_id}.png" if png.exists() else None,
            "caption": ctx["caption"], "label": ctx["label"], "section": ctx["section"],
            "document_mentions": ctx["mentions"], **result,
        }

    done: dict[int, dict] = {}
    lock = threading.Lock()
    to_describe = sum(1 for j in jobs if j[4] is None)
    if jobs:
        log.info("%s: %d figures, %d to describe, %d already done", source_name, len(jobs), to_describe,
                 len(jobs) - to_describe)

    def save_progress():
        recs = []
        for k, job in enumerate(jobs):
            if k in done:
                recs.append(make_rec(job, done[k]))
            else:
                old = (previous or {}).get(job[0])
                recs.append(old or {"id": job[0], "page": job[2]["page"], "caption": job[2]["caption"],
                                    "status": "pending", "description": ""})
        tmp = out / "figures.json.tmp"
        tmp.write_text(json.dumps(recs, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(out / "figures.json")

    def run_indexed(k):
        result = run(jobs[k])
        with lock:
            done[k] = result
            if jobs[k][4] is None and describer is not None:
                fresh = sum(1 for i in done if jobs[i][4] is None)
                if fresh % 5 == 0 or fresh == to_describe:
                    log.info("%s: %d/%d figures described, progress saved", source_name, fresh, to_describe)
                    save_progress()
        return result

    workers = describer.workers if describer is not None else 1
    if workers > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_indexed, range(len(jobs))))
    else:
        results = [run_indexed(k) for k in range(len(jobs))]

    figures = []
    for job, result in zip(jobs, results):
        fig_id, png, ctx, reused = job[0], job[1], job[2], job[4]
        stats[result["status"]] += 1
        stats["kept from earlier run" if reused is not None else "newly described"] += 1
        rec = make_rec(job, result)
        figures.append(rec)
        if result["status"] not in ("decorative", "dropped_logo"):
            chunks.append({
                "source": source_name, "type": "figure", "id": fig_id, "page": ctx["page"],
                "section": ctx["section"], "caption": ctx["caption"], "category": result["category"],
                "status": result["status"],
                "image": f"{name}/figures/{fig_id}.png" if png.exists() else None,
                "text": "\n".join(p for p in (ctx["caption"], result["description"]) if p).strip(),
            })
    (out / "figures.json").write_text(json.dumps(figures, indent=2, ensure_ascii=False), encoding="utf-8")

    section, buf, start_page = "", [], None

    def flush():
        if buf:
            chunks.append({"source": source_name, "type": "text", "section": section,
                           "page": start_page, "text": "\n".join(buf)})

    for item in items:
        if not isinstance(item, TextItem):
            continue
        label = label_of(item)
        if "section_header" in label or label.endswith("title"):
            flush()
            section, buf, start_page = item.text, [], page_of(item)
            continue
        if not is_body_text(item):
            continue
        if not buf:
            start_page = page_of(item)
        buf.append(item.text)
    flush()

    md = doc.export_to_markdown(image_mode=ImageRefMode.PLACEHOLDER)
    shown = [f for f in figures if f["status"] not in ("decorative", "dropped_logo")]
    if shown:
        md += "\n\n## Figure descriptions\n"
        for f in shown:
            md += f"\n### {f['id']} (page {f['page']})\n\n![{f['id']}]({f['file']})\n\n{f['description']}\n"
    (out / f"{name}.md").write_text(md, encoding="utf-8")
    return chunks


def make_describer() -> FigureAgent | None:
    provider = VISION_PROVIDER.lower()
    if provider == "none":
        return None

    def backend(model: str):
        if provider == "cmu":
            return ClaudeVLM(model, CMU_GATEWAY_URL, CMU_KEY_ENV)
        if provider == "claude":
            return ClaudeVLM(model, "", ANTHROPIC_KEY_ENV)
        if provider == "openai":
            return OpenAICompatVLM(OPENAI_BASE_URL, model, OPENAI_KEY_ENV)
        if provider == "ollama":
            return OllamaVLM(model, OLLAMA_HOST, OLLAMA_NUM_CTX)
        sys.exit(f'Unknown VISION_PROVIDER "{VISION_PROVIDER}". Use "cmu", "claude", "openai", "ollama" or "none".')

    models = [(VISION_MODEL, backend(VISION_MODEL))]
    if FALLBACK_MODEL and FALLBACK_MODEL != VISION_MODEL:
        models.append((FALLBACK_MODEL, backend(FALLBACK_MODEL)))
    workers = 1 if provider == "ollama" else PARALLEL_FIGURES
    log.info("Figure agent: %s, up to %d figures at a time%s", " then ".join(m for m, _ in models), workers,
             ", with self-review" if REVIEW_DESCRIPTIONS else "")
    return FigureAgent(models, workers, f"{provider}:{VISION_MODEL}:agent-v2", REVIEW_DESCRIPTIONS)


def load_previous_figures(out: Path) -> dict:
    path = out / "figures.json"
    if not path.exists():
        return {}
    try:
        return {f["id"]: f for f in json.loads(path.read_text(encoding="utf-8"))}
    except Exception:
        return {}


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    here = Path(__file__).resolve().parent
    try:
        from dotenv import load_dotenv
        load_dotenv(Path.cwd() / ".env")
        load_dotenv(here / ".env")
    except ImportError:
        pass

    base = Path.cwd() if (Path.cwd() / INPUT_DIR).exists() else here
    in_dir, out_dir = base / INPUT_DIR, base / OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(p for p in in_dir.rglob("*") if p.suffix.lower() == ".pdf") if in_dir.exists() else []
    converted = {d.name: d for d in out_dir.iterdir() if d.is_dir() and (d / f"{d.name}.json").exists()}
    pdf_by_stem = {p.stem: p for p in pdfs}
    names = sorted(set(pdf_by_stem) | set(converted))
    if not names:
        sys.exit(f"No PDFs found in {in_dir.resolve()}")

    new = [n for n in names if n not in converted]
    log.info("%d documents: %d already converted, %d new to convert (input: %s)",
             len(names), len(names) - len(new), len(new), in_dir)
    describer = make_describer()

    converter = None
    stats: Counter = Counter()
    all_chunks, failed = [], []
    for n, name in enumerate(names, 1):
        pdf = pdf_by_stem.get(name)
        out = out_dir / name
        source_name = pdf.name if pdf else f"{name}.pdf"
        log.info("[%d/%d] %s", n, len(names), source_name)
        try:
            if name in converted:
                doc = DoclingDocument.load_from_json(out / f"{name}.json")
                chunks = build_outputs(doc, name, source_name, pdf, out, describer, reuse_pngs=True,
                                       previous=load_previous_figures(out), stats=stats)
            else:
                if converter is None:
                    converter = build_converter(FORCE_OCR, OCR_ENGINE, OCR_LANGS)
                out.mkdir(parents=True, exist_ok=True)
                t0 = time.time()
                doc = converter.convert(pdf).document
                log.info("%s: converted %d pages in %.1fs", pdf.name, len(doc.pages), time.time() - t0)
                doc.save_as_json(out / f"{name}.json", image_mode=ImageRefMode.PLACEHOLDER)
                chunks = build_outputs(doc, name, source_name, pdf, out, describer, stats=stats)
            all_chunks.extend(chunks)
        except Exception as e:
            log.exception("Failed on %s", source_name)
            failed.append({"file": source_name, "error": str(e)})

    with open(out_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    failed_path = out_dir / "failed.json"
    if failed:
        failed_path.write_text(json.dumps(failed, indent=2), encoding="utf-8")
    elif failed_path.exists():
        failed_path.unlink()

    log.info("Figures: %s", ", ".join(f"{k}={v}" for k, v in sorted(stats.items())) or "none")
    if stats.get("needs_retry"):
        log.warning("%d figures could not reach any model (network or gateway problem); "
                    "run the script again to retry just those.", stats["needs_retry"])
    log.info("Done: %d documents ok, %d failed, %d chunks. Output in %s",
             len(names) - len(failed), len(failed), len(all_chunks), out_dir.resolve())


if __name__ == "__main__":
    main()