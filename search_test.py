"""Ask VirtualVet's knowledge base a question and see what it finds.

Run:  python search_test.py      then type questions; press Enter on an empty line to quit.
Prefix a question with  fig:  to search only figures, or  table:  for tables only.
Prefix with  img:  to match the question against the figure IMAGES themselves,
or type  photo: /path/to/picture.jpg  to find figures that look like a photo.
"""

import textwrap

import kb


def show(results: list[dict]) -> None:
    if not results:
        print("  No results.\n")
        return
    for n, r in enumerate(results, 1):
        where = f"{r.get('title') or r.get('source')}, p. {r.get('page')}"
        section = f" | {r['section']}" if r.get("section") else ""
        print(f"\n{n}. [{r.get('chunk_type')}] score {r['score']:.3f}  {where}{section}")
        if r.get("topics"):
            print(f"   topics: {', '.join(r['topics'])}")
        if r.get("image_path"):
            print(f"   image: {kb.OUTPUT_DIR}/{r['image_path']}")
        body = " ".join((r.get("text") or "").split())
        print(textwrap.indent(textwrap.fill(body[:420] + ("..." if len(body) > 420 else ""), 100), "   "))
    print()


def main():
    kb.load_env()
    embedder = kb.Embedder()
    image_embedder = None
    client = kb.connect()
    try:
        if not client.collections.exists(kb.COLLECTION):
            print(f"Collection {kb.COLLECTION} not found. Run python build_index.py first.")
            return
        print(f"Searching {kb.COLLECTION}. Type a question (empty line to quit).")
        while True:
            try:
                question = input("\nQuestion: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question:
                break
            low = question.lower()
            if low.startswith(("img:", "photo:")):
                if image_embedder is None:
                    image_embedder = kb.ImageEmbedder()
                if low.startswith("img:"):
                    show(kb.search_images(client, image_embedder, question[4:].strip()))
                else:
                    path = question[6:].strip().strip("'\"")
                    show(kb.search_by_photo(client, image_embedder, path) if path and __import__("os").path.exists(path)
                         else [])
                continue
            types = None
            for prefix, kind in (("fig:", "figure"), ("table:", "table")):
                if question.lower().startswith(prefix):
                    types, question = [kind], question[len(prefix):].strip()
            show(kb.search(client, embedder, question, chunk_types=types))
    finally:
        client.close()


if __name__ == "__main__":
    main()
