"""Load the processed manuals into Weaviate.

Run after process_pdfs.py:   python build_index.py

Reads output/chunks.jsonl, cleans and splits the content, removes duplicates,
embeds every chunk with the model in kb.py and uploads it to Weaviate.
Settings are in kb.py. Safe to run again: unchanged chunks are not re-embedded.
"""

import base64
import hashlib
import io
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import kb

RECREATE_COLLECTION = True      # True = rebuild the collection from scratch on every run

TOPIC_KEYWORDS = {
    "disease": ["disease", "infection", "virus", "viral", "bacteria", "bacterial", "parasite", "worm", "fever",
                "diarrh", "scour", "cough", "lesion", "symptom", "sign", "mortality", "outbreak", "pathogen",
                "swine fever", "erysipelas", "pneumonia", "mange", "lameness", "abortion"],
    "treatment": ["treat", "antibiotic", "drug", "dose", "dosage", "inject", "medicine", "medication",
                  "anthelmintic", "dewormer", "withdrawal period", "therapy", "mg/kg"],
    "vaccination": ["vaccin", "immunis", "immuniz", "booster"],
    "biosecurity": ["biosecurity", "quarantine", "disinfect", "isolat", "footbath", "visitor", "hygiene",
                    "notifiable", "report to"],
    "nutrition": ["feed", "nutrition", "ration", "protein", "energy", "mineral", "vitamin", "water intake",
                  "creep", "diet"],
    "reproduction": ["sow", "boar", "gilt", "farrow", "oestrus", "estrus", "heat detection", "mating",
                     "insemination", "pregnan", "gestation", "litter", "wean"],
    "piglet_care": ["piglet", "newborn", "colostrum", "iron injection", "teeth clipping", "castrat", "tail docking"],
    "housing": ["housing", "pen", "floor", "ventilation", "temperature", "bedding", "shelter", "space allowance"],
    "procedure": ["step 1", "steps", "procedure", "how to", "first,", "then ", "technique", "restrain"],
}


def normalise(text: str) -> str:
    text = text.replace("­", "").replace("​", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def title_from_source(source: str) -> str:
    stem = re.sub(r"\.pdf$", "", source, flags=re.I)
    stem = re.sub(r"[-_]+", " ", stem)
    stem = re.sub(r"\s+\d{3,}$", "", stem)
    stem = stem.strip()
    return stem[:1].upper() + stem[1:]


def topics_for(text: str) -> list[str]:
    low = text.lower()
    return [topic for topic, words in TOPIC_KEYWORDS.items() if any(w in low for w in words)]


def split_words(text: str, size: int, overlap: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    pieces, current, count = [], [], 0
    for para in paragraphs:
        words = para.split()
        if len(words) > size:
            for start in range(0, len(words), size - overlap):
                if current:
                    pieces.append(" ".join(current))
                    current, count = [], 0
                pieces.append(" ".join(words[start:start + size]))
            continue
        if count + len(words) > size and current:
            pieces.append(" ".join(current))
            tail = " ".join(current).split()[-overlap:] if overlap else []
            current, count = ([" ".join(tail)] if tail else []), len(tail)
        current.append(para)
        count += len(words)
    if current:
        pieces.append(" ".join(current))
    return pieces


def split_table(markdown: str, max_words: int) -> list[str]:
    lines = [l for l in markdown.splitlines() if l.strip()]
    if len(markdown.split()) <= max_words or len(lines) <= 3:
        return [markdown]
    header, rows = lines[:2], lines[2:]
    parts, current = [], []
    for row in rows:
        if current and len(" ".join(header + current + [row]).split()) > max_words:
            parts.append("\n".join(header + current))
            current = []
        current.append(row)
    if current:
        parts.append("\n".join(header + current))
    return parts


class DocExtras:
    """Full figure records (figures.json) and original table HTML for each processed manual."""

    def __init__(self, out: Path):
        self.out, self._figures, self.missing = out, {}, Counter()

    def figure(self, source: str, fig_id: str) -> dict:
        stem = Path(source).stem
        if stem not in self._figures:
            path = self.out / stem / "figures.json"
            try:
                self._figures[stem] = {f["id"]: f for f in json.loads(path.read_text(encoding="utf-8"))}
            except Exception:
                self._figures[stem] = {}
                self.missing["figures.json not found"] += 1
        return self._figures[stem].get(fig_id, {})

    def table_html(self, source: str, table_id: str) -> str:
        path = self.out / Path(source).stem / "tables" / f"{table_id}.html"
        return path.read_text(encoding="utf-8") if path.exists() else ""


def figure_properties(record: dict) -> dict:
    fields = record.get("fields") or {}
    intent = fields.get("intent") or {}
    details = fields.get("details") or []
    return {
        "figure_id": record.get("id", ""),
        "purpose": str(fields.get("purpose") or intent.get("purpose") or ""),
        "what_document_says": str(fields.get("what_document_says") or intent.get("document_says") or ""),
        "details": "; ".join(str(d) for d in details) if isinstance(details, list) else str(details),
        "figure_data": str(fields.get("data") or ""),
        "keywords": [str(k) for k in fields.get("keywords") or []],
        "document_mentions": [str(m) for m in record.get("document_mentions") or []],
        "described_by": str(record.get("model") or record.get("described_by") or ""),
        "image_used": str(record.get("image_used") or ""),
    }


def encode_image(path: Path) -> str | None:
    if not path.exists():
        return None
    from PIL import Image

    img = Image.open(path).convert("RGB")
    img.thumbnail((kb.IMAGE_MAX_SIDE, kb.IMAGE_MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def prepare(raw_chunks: list[dict], extras: DocExtras | None = None) -> list[dict]:
    prepared, seen = [], set()
    counters: Counter = Counter()
    for chunk in raw_chunks:
        kind = chunk.get("type", "text")
        if kind == "figure" and chunk.get("status") in ("decorative", "dropped_logo"):
            counters["logos skipped"] += 1
            continue
        text = normalise(chunk.get("text", ""))
        if not text:
            continue
        source = chunk.get("source", "")
        section = normalise(chunk.get("section") or "")
        caption = normalise(chunk.get("caption") or "")
        if kind == "text":
            pieces = split_words(text, kb.CHUNK_WORDS, kb.OVERLAP_WORDS)
            pieces = [p for p in pieces if len(p.split()) >= kb.MIN_WORDS]
        elif kind == "table":
            pieces = split_table(text, kb.TABLE_MAX_WORDS)
        else:
            pieces = [text]
        for n, piece in enumerate(pieces):
            fingerprint = hashlib.sha1(re.sub(r"\W+", " ", piece.lower()).strip().encode()).hexdigest()
            if fingerprint in seen:
                counters["duplicates removed"] += 1
                continue
            seen.add(fingerprint)
            base = chunk.get("id") or f"p{chunk.get('page')}"
            chunk_id = f"{source}|{kind}|{base}|{section[:40]}|{n}|{fingerprint[:10]}"
            title = title_from_source(source)
            context = f"{title}. {section}".strip(". ") if section else title
            if kind == "table" and caption:
                context += f". {caption}"
            record = {
                "chunk_id": chunk_id,
                "chunk_type": kind,
                "text": piece,
                "embed_text": f"{context}\n{piece}",
                "source": source,
                "title": title,
                "page": chunk.get("page") or 0,
                "section": section,
                "caption": caption,
                "category": chunk.get("category") or "",
                "image_path": chunk.get("image") or "",
                "topics": topics_for(f"{section} {caption} {piece}"),
            }
            if extras is not None and kind == "figure":
                record.update(figure_properties(extras.figure(source, chunk.get("id", ""))))
            if extras is not None and kind == "table":
                record["table_html"] = extras.table_html(source, chunk.get("id", ""))
            prepared.append(record)
            counters[kind] += 1
    print("Prepared chunks: " + ", ".join(f"{k}={v}" for k, v in sorted(counters.items())))
    return prepared


def alignment_check(chunks: list[dict], image_vectors: dict, image_embedder, sample: int = 40) -> None:
    """Sanity check: does each figure's caption find its own image among the sampled figures?"""
    captioned = [i for i in image_vectors if len(chunks[i].get("caption", "").split()) >= 3][:sample]
    if len(captioned) < 5:
        return
    import numpy as np

    images = np.array([image_vectors[i] for i in captioned])
    hits = 0
    for row, i in enumerate(captioned):
        q = np.array(image_embedder.embed_query(chunks[i]["caption"]))
        ranking = np.argsort(-(images @ q))
        hits += int(row in ranking[:5])
    print(f"Image search check: {hits}/{len(captioned)} captions found their own figure in the top 5 "
          f"(random guessing would give about {min(5, len(captioned)) * 100 // len(captioned)}%)")


def document_records(out: Path, chunks: list[dict]) -> list[dict]:
    per_doc: dict[str, Counter] = {}
    pages: dict[str, int] = {}
    for c in chunks:
        stem = Path(c["source"]).stem
        per_doc.setdefault(stem, Counter())[c["chunk_type"]] += 1
        pages[stem] = max(pages.get(stem, 0), int(c.get("page") or 0))
    records = []
    for folder in sorted(p for p in out.iterdir() if p.is_dir() and (p / f"{p.name}.md").exists()):
        stem = folder.name
        logos = 0
        try:
            logos = sum(1 for f in json.loads((folder / "figures.json").read_text(encoding="utf-8"))
                        if f.get("status") in ("dropped_logo", "decorative"))
        except Exception:
            pass
        counts = per_doc.get(stem, Counter())
        records.append({
            "source": f"{stem}.pdf", "title": title_from_source(stem),
            "markdown": (folder / f"{stem}.md").read_text(encoding="utf-8"),
            "pages": pages.get(stem, 0), "n_text_chunks": counts["text"], "n_tables": counts["table"],
            "n_figures": counts["figure"], "n_logos_dropped": logos,
        })
    return records


def main():
    kb.load_env()
    out = kb.output_dir()
    chunks_file = out / "chunks.jsonl"
    if not chunks_file.exists():
        sys.exit(f"{chunks_file} not found. Run python process_pdfs.py first.")
    raw = [json.loads(line) for line in chunks_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Read {len(raw)} chunks from {chunks_file}")

    extras = DocExtras(out)
    chunks = prepare(raw, extras)
    for problem, n in extras.missing.items():
        print(f"  warning: {problem} for {n} manual(s)")
    (out / "index_chunks.jsonl").write_text(
        "\n".join(json.dumps({k: v for k, v in c.items() if k != "embed_text"}, ensure_ascii=False) for c in chunks),
        encoding="utf-8")

    print(f"Embedding with {kb.EMBED_MODEL} (cached chunks are skipped)...")
    t0 = time.time()
    vectors = kb.Embedder().embed([c["embed_text"] for c in chunks], kb.DOC_PREFIX, progress=True)
    print(f"Embeddings ready in {time.time() - t0:.0f}s ({len(vectors[0])} dimensions)")

    image_vectors: dict[int, list[float]] = {}
    image_embedder = None
    if kb.IMAGE_VECTORS:
        figure_idx = [i for i, c in enumerate(chunks)
                      if c["chunk_type"] == "figure" and c.get("image_path") and (out / c["image_path"]).exists()]
        if figure_idx:
            print(f"Embedding {len(figure_idx)} figure images with {kb.IMAGE_EMBED_MODEL}...")
            t0 = time.time()
            image_embedder = kb.ImageEmbedder()
            found = image_embedder.embed_images([out / chunks[i]["image_path"] for i in figure_idx], progress=True)
            image_vectors = {i: v for i, v in zip(figure_idx, found) if v}
            print(f"Image vectors ready in {time.time() - t0:.0f}s ({len(image_vectors)} figures)")
            alignment_check(chunks, image_vectors, image_embedder)

    from weaviate.util import generate_uuid5

    client = kb.connect()
    try:
        has_docs = kb.create_collection(client, recreate=RECREATE_COLLECTION)
        collection = client.collections.get(kb.COLLECTION)
        print(f"Uploading {len(chunks)} chunks to {kb.COLLECTION}"
              f"{' with figure images' if kb.STORE_IMAGES else ''}...")
        images = 0
        with collection.batch.fixed_size(batch_size=50) as batch:
            for n, (c, v) in enumerate(zip(chunks, vectors), 1):
                props = {k: val for k, val in c.items() if k != "embed_text"}
                if kb.STORE_IMAGES and c["chunk_type"] == "figure" and c.get("image_path"):
                    encoded = encode_image(out / c["image_path"])
                    if encoded:
                        props["image"] = encoded
                        images += 1
                named = {"text": v}
                if n - 1 in image_vectors:
                    named["image"] = image_vectors[n - 1]
                batch.add_object(properties=props, vector=named, uuid=generate_uuid5(c["chunk_id"]))
                if n % 1000 == 0:
                    print(f"  uploaded {n}/{len(chunks)}", flush=True)
        failed = collection.batch.failed_objects
        if failed:
            print(f"{len(failed)} chunks failed to upload. First error: {failed[0].message}")

        docs_note = ""
        if has_docs:
            docs = client.collections.get(kb.DOCS_COLLECTION)
            records = document_records(out, chunks)
            with docs.batch.fixed_size(batch_size=5) as batch:
                for r in records:
                    batch.add_object(properties=r, uuid=generate_uuid5(r["source"]))
            if docs.batch.failed_objects:
                print(f"{len(docs.batch.failed_objects)} manuals failed to upload: "
                      f"{docs.batch.failed_objects[0].message}")
            total_docs = docs.aggregate.over_all(total_count=True).total_count
            docs_note = f", {total_docs} manuals in {kb.DOCS_COLLECTION}"

        total = collection.aggregate.over_all(total_count=True).total_count
        print(f"Done: {total} chunks ({images} with stored images, {len(image_vectors)} with image vectors) "
              f"in {kb.COLLECTION}{docs_note}.")
        print("Try it with: python search_test.py")
    finally:
        client.close()


if __name__ == "__main__":
    main()
