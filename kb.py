"""VirtualVet knowledge base: shared settings, embeddings, Weaviate access and search.

Used by build_index.py (loading the manuals) and search_test.py (checking retrieval),
and later by the chatbot backend.
"""

import hashlib
import json
import os
import sqlite3
import sys
import threading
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

IMAGE_VECTORS = True                        # also give every figure an image vector (search by picture)
IMAGE_EMBED_MODEL = "google/siglip2-base-patch16-224"   # runs locally, downloaded once (~1.5 GB)
IMAGE_QUERY_TEMPLATE = "a photo of {}"      # how a text question is phrased when matched against images

EMBED_MODEL = "nomic-embed-text"            # Ollama embedding model (ollama pull nomic-embed-text)
DOC_PREFIX = "search_document: "            # nomic needs these prefixes; set both to "" for other models
QUERY_PREFIX = "search_query: "
OLLAMA_HOST = "http://localhost:11434"
EMBED_BATCH = 32

WEAVIATE_URL_ENV = "WEAVIATE_URL"           # names of the entries in .env
WEAVIATE_KEY_ENV = "WEAVIATE_API_KEY"
CONNECT_TIMEOUT = 45                        # seconds allowed for the first connection to Weaviate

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
        self.db = sqlite3.connect(str(cache_path), check_same_thread=False)  # web app: used from several threads
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec TEXT)")
        self._lock = threading.Lock()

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
        with self._lock:
            return self._embed(texts, prefix, progress)

    def _embed(self, texts: list[str], prefix: str, progress: bool) -> list[list[float]]:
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


class ImageEmbedder:
    """SigLIP 2: puts figure images and short text descriptions into one shared vector space."""

    def __init__(self, model_name: str = IMAGE_EMBED_MODEL, cache_path: Path | None = None):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch, self.model_name = torch, model_name
        self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading image model {model_name} on {self.device} (first time downloads it)...", flush=True)
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        cache_path = cache_path or output_dir() / ".embedding_cache.sqlite"
        self.db = sqlite3.connect(str(cache_path), check_same_thread=False)  # web app: used from several threads
        self.db.execute("CREATE TABLE IF NOT EXISTS img (key TEXT PRIMARY KEY, vec TEXT)")

    def _features(self, out):
        t = out if self.torch.is_tensor(out) else getattr(out, "pooler_output", None)
        if t is None:
            t = out[0]
        return self.torch.nn.functional.normalize(t.float(), dim=-1).cpu().tolist()

    def embed_images(self, paths: list[Path], batch_size: int = 16, progress: bool = False) -> list[list[float] | None]:
        from PIL import Image

        keys = []
        for p in paths:
            try:
                keys.append(hashlib.sha1(self.model_name.encode() + Path(p).read_bytes()).hexdigest())
            except OSError:
                keys.append(None)
        found = {}
        wanted = [k for k in keys if k]
        for i in range(0, len(wanted), 500):
            part = wanted[i:i + 500]
            rows = self.db.execute(f"SELECT key, vec FROM img WHERE key IN ({','.join('?' * len(part))})", part)
            found.update({k: json.loads(v) for k, v in rows})
        todo = [i for i, k in enumerate(keys) if k and k not in found]
        for n, start in enumerate(range(0, len(todo), batch_size)):
            idx = todo[start:start + batch_size]
            images = [Image.open(paths[i]).convert("RGB") for i in idx]
            with self.torch.no_grad():
                inputs = self.processor(images=images, return_tensors="pt").to(self.device)
                vectors = self._features(self.model.get_image_features(**inputs))
            self.db.executemany("INSERT OR REPLACE INTO img VALUES (?, ?)",
                                [(keys[i], json.dumps(v)) for i, v in zip(idx, vectors)])
            self.db.commit()
            found.update({keys[i]: v for i, v in zip(idx, vectors)})
            if progress and (n % 10 == 0 or start + batch_size >= len(todo)):
                print(f"  embedded {min(start + batch_size, len(todo))}/{len(todo)} new images", flush=True)
        return [found.get(k) if k else None for k in keys]

    def embed_query(self, text: str) -> list[float]:
        with self.torch.no_grad():
            inputs = self.processor(text=[IMAGE_QUERY_TEMPLATE.format(text)], padding="max_length", max_length=64,
                                    truncation=True, return_tensors="pt").to(self.device)
            return self._features(self.model.get_text_features(**inputs))[0]

    def embed_photo(self, path: Path) -> list[float]:
        return self.embed_images([Path(path)])[0]


def connect():
    import weaviate
    from weaviate.classes.init import AdditionalConfig, Auth, Timeout

    load_env()
    # The first gRPC handshake to Weaviate Cloud can take 10+ s on slow links; the client's 2 s default fails.
    config = AdditionalConfig(timeout=Timeout(init=CONNECT_TIMEOUT, query=60, insert=180))
    url, key = os.environ.get(WEAVIATE_URL_ENV, "").strip(), os.environ.get(WEAVIATE_KEY_ENV, "").strip()
    if not url:
        sys.exit(f"Add your Weaviate address to .env, e.g.\n  {WEAVIATE_URL_ENV}=https://xxxx.weaviate.cloud\n"
                 f"  {WEAVIATE_KEY_ENV}=your-key")
    parsed = urlparse(url if "://" in url else "https://" + url)
    if parsed.hostname in ("localhost", "127.0.0.1"):
        return weaviate.connect_to_local(host=parsed.hostname, port=parsed.port or 8080,
                                         grpc_port=int(os.environ.get("WEAVIATE_GRPC_PORT", "50051")),
                                         additional_config=config)
    if not key:
        sys.exit(f"Add {WEAVIATE_KEY_ENV}=... to .env")
    return weaviate.connect_to_weaviate_cloud(cluster_url=url, auth_credentials=Auth.api_key(key),
                                             additional_config=config)


def create_collection(client, recreate: bool) -> bool:
    """Create the chunk collection and, if the Weaviate plan allows a second one, the per-manual
    collection. Returns True when the per-manual collection is available."""
    from weaviate.classes.config import Configure, DataType, Property

    def text(name, searchable=True):
        return Property(name=name, data_type=DataType.TEXT, index_searchable=searchable)

    def texts(name, searchable=True):
        return Property(name=name, data_type=DataType.TEXT_ARRAY, index_searchable=searchable)

    def make(name, properties, vector_names):
        if client.collections.exists(name):
            if not recreate:
                return
            client.collections.delete(name)
        try:
            config = [Configure.Vectors.self_provided(name=v) for v in vector_names]
            client.collections.create(name, properties=properties, vector_config=config)
        except (AttributeError, TypeError):
            config = [Configure.NamedVectors.none(name=v) for v in vector_names]
            client.collections.create(name, properties=properties, vectorizer_config=config)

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
    ], ["text", "image"])
    try:
        make_docs(make, text)
        return True
    except Exception as e:                  # e.g. free sandboxes allow only one collection
        if "limit" not in str(e).lower():
            raise
        print(f"Note: {DOCS_COLLECTION} was not created ({e.__class__.__name__}: this Weaviate plan limits "
              f"the number of collections). Search does not need it; continuing without it.")
        return False


def make_docs(make, text) -> None:
    from weaviate.classes.config import DataType, Property

    make(DOCS_COLLECTION, [
        text("source"), text("title"), text("markdown"),
        Property(name="pages", data_type=DataType.INT),
        Property(name="n_text_chunks", data_type=DataType.INT),
        Property(name="n_tables", data_type=DataType.INT),
        Property(name="n_figures", data_type=DataType.INT),
        Property(name="n_logos_dropped", data_type=DataType.INT),
    ], ["text"])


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
        query=question, vector=vector, alpha=alpha, limit=k, filters=filters, target_vector="text",
        query_properties=["text", "caption^2", "keywords^2", "purpose", "section"],
        return_properties=SEARCH_PROPERTIES,
        return_metadata=MetadataQuery(score=True),
    )
    return [{**obj.properties, "score": round(obj.metadata.score or 0.0, 4)} for obj in response.objects]


def search_images(client, image_embedder: ImageEmbedder, question: str, k: int = TOP_K) -> list[dict]:
    """Find figures whose IMAGE matches a text question (not just their description)."""
    return _near_image(client, image_embedder.embed_query(question), k)


def search_by_photo(client, image_embedder: ImageEmbedder, photo_path, k: int = TOP_K) -> list[dict]:
    """Find figures in the manuals that look like a photo (e.g. a farmer's picture of a sick pig)."""
    return _near_image(client, image_embedder.embed_photo(Path(photo_path)), k)


def _near_image(client, vector: list[float], k: int) -> list[dict]:
    from weaviate.classes.query import MetadataQuery

    collection = client.collections.get(COLLECTION)
    response = collection.query.near_vector(near_vector=vector, target_vector="image", limit=k,
                                            return_properties=SEARCH_PROPERTIES,
                                            return_metadata=MetadataQuery(distance=True))
    return [{**o.properties, "score": round(1 - (o.metadata.distance or 0.0), 4)} for o in response.objects]
