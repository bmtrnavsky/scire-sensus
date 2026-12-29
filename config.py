# config.py -- pgvector RAG configuration v3.0 (ported to Windows bare metal)
# Upgraded: nomic-embed-text (768d local) -> qwen3-embedding-8b (4096d OpenRouter)
import os
from pathlib import Path


def _load_dotenv(path=Path(__file__).with_name(".env")):
    """Minimal .env loader (no dependency). Real env vars take precedence."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _require(name):
    val = os.environ.get(name)
    if not val:
        raise RuntimeError(f"Missing required env var {name} (set it or add it to .env; see .env.example)")
    return val


_load_dotenv()

DB_DSN = _require("DB_DSN")

def _env_path(name, default):
    return Path(os.environ.get(name, default)).expanduser()


SOURCE_ROOTS = {
    # Point these at your own folders via VAULT_ROOT / PDF_ROOT_DIR,
    # or edit the defaults below.
    "vault": _env_path("VAULT_ROOT", "~/documents/notes-vault"),
    "pdfs":  _env_path("PDF_ROOT_DIR", "~/documents/rag-sources"),
}

SUPPORTED_EXTS = {".md", ".pdf"}

EXCLUDE_MARKERS = [
    # NOTE: "/70 Archives/" and "/10 Daily Notes/" removed 2026-09-05 --
    # both now get ingested and tagged domain='timebound_context' instead
    # of being excluded (see TIMEBOUND_MARKERS check in
    # ingest_rag_pgvector_v3.py). Don't re-add them here.
    "/00 Meta/Templates/",
    "/99 System/",
    "/Council of Rivals Backup/",
    ".obsidian",
    "(conflict ",
]

# Paths that get ingested normally but tagged domain='timebound_context'
# instead of appearing in default rag_search/rag_semantic results.
# Queried separately via rag_search_time_bound. See ingest_rag_pgvector_v3.py.
TIMEBOUND_MARKERS = [
    "/70 Archives/",
    "/10 Daily Notes/",
]

EXCLUDE_PDF_MARKERS = []

# --- Models and providers ---------------------------------------------------
# Every model call goes through providers.py. Each step has its own endpoint,
# model and key, so you can mix providers (e.g. local embeddings + cloud
# rerank). Embeddings and chat use the OpenAI request format; any compatible
# endpoint works. Defaults reproduce the original OpenRouter setup, and
# OPENROUTER_API_KEY is used as the fallback key for every step.
# See README "Choosing your models".

def _env(name, default=""):
    v = os.environ.get(name)
    return default if v is None else v.strip()


def _env_bool(name, default):
    v = os.environ.get(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name, default):
    v = os.environ.get(name)
    return default if v in (None, "") else int(v)


OPENROUTER_API_KEY = _env("OPENROUTER_API_KEY")   # optional fallback key
_OPENROUTER = "https://openrouter.ai/api/v1"

# Embeddings (OpenAI /embeddings format)
EMBED_BASE_URL = _env("EMBED_BASE_URL", _OPENROUTER)
EMBED_API_KEY  = _env("EMBED_API_KEY", OPENROUTER_API_KEY)
EMBED_MODEL    = _env("EMBED_MODEL", "qwen/qwen3-embedding-8b")
# Must match the halfvec(N) columns in schema.sql / research_schema.sql.
# Longer vectors are truncated to this size; shorter ones are an error.
EMBED_DIM      = _env_int("EMBED_DIM", 4000)
# Send the "dimensions" field (OpenAI text-embedding-3, Qwen3 via OpenRouter).
# Turn off for models/servers that reject it.
EMBED_SEND_DIMENSIONS = _env_bool("EMBED_SEND_DIMENSIONS", True)
EMBED_BATCH_SIZE = _env_int("EMBED_BATCH_SIZE", 5)
# OpenRouter-only provider pins; ignored for any other endpoint. Empty = no pin.
EMBED_PROVIDER_PIN_INGEST = _env("EMBED_PROVIDER_PIN_INGEST", "DeepInfra")
EMBED_PROVIDER_PIN_QUERY  = _env("EMBED_PROVIDER_PIN_QUERY", "DeepInfra")

# Query instruction and document prefix are model-specific. Qwen3-Embedding
# wants an instruction on queries only (format per the model card:
# "Instruct: {task}\nQuery: {q}"). Other models differ: nomic-embed-text uses
# "search_query: " / "search_document: ", most OpenAI-style models use none.
# Changing EMBED_DOC_PREFIX changes every stored vector: re-embed everything.
# Read raw (not stripped): trailing spaces in a prefix matter, so quote the
# value in .env (EMBED_DOC_PREFIX="search_document: "). Write a line break as \n.
QUERY_INSTRUCT = os.environ.get("EMBED_QUERY_INSTRUCT",
                      "Instruct: Given a question, retrieve relevant passages from a "
                      "personal knowledge vault that answer it\nQuery: ").replace("\\n", "\n")
EMBED_DOC_PREFIX = os.environ.get("EMBED_DOC_PREFIX", "").replace("\\n", "\n")

# Chat (OpenAI /chat/completions format): PDF summaries and query expansion
CHAT_BASE_URL = _env("CHAT_BASE_URL", _OPENROUTER)
CHAT_API_KEY  = _env("CHAT_API_KEY", OPENROUTER_API_KEY)
# Query expansion: 2 rephrasings per search. "none" turns it off.
EXPAND_MODEL  = _env("EXPAND_MODEL", "deepseek/deepseek-v4-flash")

OLLAMA_URL  = "http://localhost:11434"  # kept for legacy reference
FLASK_PORT  = 5556

DEFAULT_TOP_K = 8
MAX_TOP_K     = 12

# --- Chunking ---
MD_CHUNK_MAX     = 400    # word cap per heading section
MD_CHUNK_OVERLAP = 50

PDF_CHUNK_MAX     = 500   # word cap per section (was 2000; ~500 dilutes embeddings less)
PDF_CHUNK_OVERLAP = 75

# --- PDF doc summaries (contextual retrieval, PDF-only) ---
# One short summary per PDF via the chat endpoint (CHAT_BASE_URL), prepended to each chunk of
# that doc before embedding. MD notes are self-titled and need no prefix.
SUMMARY_MODEL      = _env("SUMMARY_MODEL", "mistralai/mistral-small-3.2-24b-instruct")  # "none" turns PDF summaries off
SUMMARY_MAX_CHARS  = 6000   # head characters sent to the summarizer
SUMMARY_MAX_TOKENS = 100

# --- Reranker ---
# RERANK_PROVIDER picks the request shape and a default URL:
#   openrouter (default) | cohere | jina | voyage  -> Cohere-style
#     {model, query, documents, top_n} -> results[{index, relevance_score}]
#   custom -> same Cohere-style shape at RERANK_URL (any compatible server)
#   tei    -> Hugging Face text-embeddings-inference /rerank at RERANK_URL
#   none   -> no rerank; results keep fused (RRF) order
# Rerank 4 Pro scores are uncalibrated, so RERANK_MIN_SCORE is a garbage-trim
# (0.05), not a calibrated relevance threshold.
RERANK_PROVIDER = _env("RERANK_PROVIDER", "openrouter").lower()
_RERANK_DEFAULT_URLS = {
    "openrouter": _OPENROUTER + "/rerank",
    "cohere":     "https://api.cohere.com/v2/rerank",
    "jina":       "https://api.jina.ai/v1/rerank",
    "voyage":     "https://api.voyageai.com/v1/rerank",
}
if RERANK_PROVIDER not in set(_RERANK_DEFAULT_URLS) | {"custom", "tei", "none"}:
    raise RuntimeError(f"RERANK_PROVIDER={RERANK_PROVIDER!r}: use openrouter, cohere, "
                       "jina, voyage, custom, tei or none")
RERANK_URL     = _env("RERANK_URL", _RERANK_DEFAULT_URLS.get(RERANK_PROVIDER, ""))
if RERANK_PROVIDER in ("custom", "tei") and not RERANK_URL:
    raise RuntimeError(f"RERANK_PROVIDER={RERANK_PROVIDER} needs RERANK_URL")
RERANK_API_KEY = _env("RERANK_API_KEY", OPENROUTER_API_KEY)
RERANK_MODEL   = _env("RERANK_MODEL", "cohere/rerank-4-pro")
RERANK_POOL       = _env_int("RERANK_POOL", 45)  # RRF candidates fed to the reranker (was 20)
# Tuned for Cohere Rerank 4 Pro. Other rerankers score on other scales:
# re-check on your eval set, or set 0 to keep everything the reranker returns.
RERANK_MIN_SCORE  = float(_env("RERANK_MIN_SCORE", "0.05"))  # drop reranked docs below this ...
RERANK_MIN_KEEP   = 3     # ... but always keep at least this many
RERANK_FALLBACK_LOG = str(Path(__file__).with_name("rerank_fallback.log"))
