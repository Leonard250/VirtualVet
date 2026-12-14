"""VirtualVet knowledge base: shared settings, embeddings, Weaviate access and search.

Used by build_index.py (loading the manuals) and search_test.py (checking retrieval),
and later by the chatbot backend.
"""

import hashlib
import json
import os
import sqlite3
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

# =============================================================================
# SETTINGS
# =============================================================================
OUTPUT_DIR = "output"                       # folder written by process_pdfs.py
COLLECTION = "VirtualVetKnowledge"          # Weaviate collection: one object per text/table/figure chunk
DOCS_COLLECTION = "VirtualVetDocuments"     # Weaviate collection: one object per manual (full text + counts)
STORE_IMAGES = True                         # store each figure image (JPEG) inside Weaviate
IMAGE_MAX_SIDE = 1024                       # stored images are resized to fit this many pixels

EMBED_MODEL = "nomic-embed-text"            # Ollama embedding model (ollama pull nomic-embed-text)
DOC_PREFIX = "search_document: "            # nomic needs these prefixes; set both to "" for other models
QUERY_PREFIX = "search_query: "
OLLAMA_HOST = "http://localhost:11434"
EMBED_BATCH = 32

WEAVIATE_URL_ENV = "WEAVIATE_URL"           # names of the entries in .env
WEAVIATE_KEY_ENV = "WEAVIATE_API_KEY"

CHUNK_WORDS = 350                           # target size of a text chunk
OVERLAP_WORDS = 50                          # words repeated between neighbouring chunks
MIN_WORDS = 12                              # shorter text chunks are dropped (stray headings, page junk)
TABLE_MAX_WORDS = 450                       # larger tables are split by rows, header repeated

TOP_K = 8                                   # results returned by search()
HYBRID_ALPHA = 0.6                          # 1.0 = meaning only, 0.0 = keywords only
# =============================================================================

HERE = Path(__file__).resolve().parent


def load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(Path.cwd() / ".env")
    load_dotenv(HERE / ".env")


def output_dir() -> Path:
    return Path.cwd() / OUTPUT_DIR if (Path.cwd() / OUTPUT_DIR).exists() else HERE / OUTPUT_DIR


class Embedder:
    def __init__(self, model: str = EMBED_MODEL, host: str = OLLAMA_HOST, cache_path: Path | None = None):
        self.model, self.host = model, host.rstrip("/")
        try:
            tags = json.loads(urllib.request.urlopen(self.host + "/api/tags", timeout=5).read())
        except Exception:
            sys.exit(f"Can't reach Ollama at {host}. Open the Ollama app, then try again.")
        names = {m.get(k) for m in tags.get("models", []) for k in ("name", "model")}
        if (model if ":" in model else model + ":latest") not in names:
            sys.exit(f"The embedding model is not downloaded. Run: ollama pull {model}")
        cache_path = cache_path or output_dir() / ".embedding_cache.sqlite"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(cache_path))
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec TEXT)")

    def _key(self, text: str) -> str:
        return hashlib.sha1(f"{self.model}\n{text}".encode()).hexdigest()

    def _call(self, texts: list[str]) -> list[list[float]]:
        body = json.dumps({"model": self.model, "input": texts, "truncate": True,
                           "options": {"num_ctx": 8192}}).encode()
        req = urllib.request.Request(self.host + "/api/embed", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            vectors = json.loads(r.read())["embeddings"]
        if len(vectors) != len(texts):
            raise RuntimeError(f"Ollama returned {len(vectors)} vectors for {len(texts)} texts")
        return vectors

    def embed(self, texts: list[str], prefix: str, progress: bool = False) -> list[list[float]]:
        full = [prefix + t for t in texts]
        keys = [self._key(t) for t in full]
        found = {}
        for i in range(0, len(keys), 500):
            part = keys[i:i + 500]
            rows = self.db.execute(f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(part))})", part)
            found.update({k: json.loads(v) for k, v in rows})
        missing = [i for i, k in enumerate(keys) if k not in found]
        for n, start in enumerate(range(0, len(missing), EMBED_BATCH)):
            idx = missing[start:start + EMBED_BATCH]
            vectors = self._call([full[i] for i in idx])
            self.db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)",
                                [(keys[i], json.dumps(v)) for i, v in zip(idx, vectors)])
            self.db.commit()
            found.update({keys[i]: v for i, v in zip(idx, vectors)})
            if progress and (n % 10 == 0 or start + EMBED_BATCH >= len(missing)):
                print(f"  embedded {min(start + EMBED_BATCH, len(missing))}/{len(missing)} new chunks", flush=True)
        return [found[k] for k in keys]


def connect():
    import weaviate
    from weaviate.classes.init import Auth

    load_env()
    url, key = os.environ.get(WEAVIATE_URL_ENV, "").strip(), os.environ.get(WEAVIATE_KEY_ENV, "").strip()
    if not url:
        sys.exit(f"Add your Weaviate address to .env, e.g.\n  {WEAVIATE_URL_ENV}=https://xxxx.weaviate.cloud\n"
                 f"  {WEAVIATE_KEY_ENV}=your-key")
    parsed = urlparse(url if "://" in url else "https://" + url)
    if parsed.hostname in ("localhost", "127.0.0.1"):
        return weaviate.connect_to_local(host=parsed.hostname, port=parsed.port or 8080,
                                         grpc_port=int(os.environ.get("WEAVIATE_GRPC_PORT", "50051")))
    if not key:
        sys.exit(f"Add {WEAVIATE_KEY_ENV}=... to .env")
    return weaviate.connect_to_weaviate_cloud(cluster_url=url, auth_credentials=Auth.api_key(key))


def create_collection(client, recreate: bool) -> None:
    from weaviate.classes.config import Configure, DataType, Property

    def text(name, searchable=True):
        return Property(name=name, data_type=DataType.TEXT, index_searchable=searchable)

    def texts(name, searchable=True):
        return Property(name=name, data_type=DataType.TEXT_ARRAY, index_searchable=searchable)

    def make(name, properties):
        if client.collections.exists(name):
            if not recreate:
                return
            client.collections.delete(name)
        try:
            client.collections.create(name, properties=properties, vector_config=Configure.Vectors.self_provided())
        except (AttributeError, TypeError):
            client.collections.create(name, properties=properties, vectorizer_config=Configure.Vectorizer.none())

    make(COLLECTION, [
        text("text"), text("section"), text("caption"), text("source"), text("title", False),
        text("chunk_type", False), text("chunk_id", False), text("figure_id", False),
        Property(name="page", data_type=DataType.INT),
        texts("topics"),
        # figures
        text("category", False), text("purpose"), text("what_document_says"), text("details"),
        text("figure_data"), texts("keywords"), texts("document_mentions"),
        text("image_path", False), text("described_by", False), text("image_used", False),
        Property(name="image", data_type=DataType.BLOB),
        # tables
        text("table_html", False),
    ])
    make(DOCS_COLLECTION, [
        text("source"), text("title"), text("markdown"),
        Property(name="pages", data_type=DataType.INT),
        Property(name="n_text_chunks", data_type=DataType.INT),
        Property(name="n_tables", data_type=DataType.INT),
        Property(name="n_figures", data_type=DataType.INT),
        Property(name="n_logos_dropped", data_type=DataType.INT),
    ])


def get_image(client, chunk_id: str) -> bytes | None:
    """Return the stored JPEG bytes of a figure chunk (None if it has no image)."""
    import base64

    from weaviate.classes.query import Filter

    collection = client.collections.get(COLLECTION)
    found = collection.query.fetch_objects(filters=Filter.by_property("chunk_id").equal(chunk_id), limit=1,
                                           return_properties=["image"])
    if not found.objects or not found.objects[0].properties.get("image"):
        return None
    return base64.b64decode(found.objects[0].properties["image"])


SEARCH_PROPERTIES = ["text", "section", "caption", "source", "title", "chunk_type", "chunk_id", "figure_id", "page",
                     "topics", "category", "purpose", "what_document_says", "details", "figure_data", "keywords",
                     "image_path", "table_html"]


def search(client, embedder: Embedder, question: str, k: int = TOP_K, alpha: float = HYBRID_ALPHA,
           chunk_types: list[str] | None = None) -> list[dict]:
    from weaviate.classes.query import Filter, MetadataQuery

    collection = client.collections.get(COLLECTION)
    vector = embedder.embed([question], QUERY_PREFIX)[0]
    filters = Filter.by_property("chunk_type").contains_any(chunk_types) if chunk_types else None
    response = collection.query.hybrid(
        query=question, vector=vector, alpha=alpha, limit=k, filters=filters,
        query_properties=["text", "caption^2", "keywords^2", "purpose", "section"],
        return_properties=SEARCH_PROPERTIES,
        return_metadata=MetadataQuery(score=True),
    )
    return [{**obj.properties, "score": round(obj.metadata.score or 0.0, 4)} for obj in response.objects]
