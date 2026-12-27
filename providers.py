"""Model provider calls for Scire Sensus: embeddings, chat, and rerank.

Every model call goes through this module, and every endpoint, model and key
comes from config.py (env vars or .env). Nothing here names a provider.

- Embeddings and chat use the OpenAI request format, so any compatible
  endpoint works: OpenAI, OpenRouter, DeepSeek, Together, Groq, a local
  Ollama / LM Studio / vLLM / llama.cpp server, and so on.
- Rerank has no OpenAI standard. The Cohere-style shape (query, documents,
  top_n -> results[index, relevance_score]) is used by Cohere, Jina,
  OpenRouter, Voyage and others; a bare list of {index, score} (Hugging Face
  TEI) is also accepted.

Transport rules: https only, except plain http to a loopback host
(localhost / 127.x / ::1) for local servers. A key is only sent when one is
set, so keyless local servers work.
"""
from __future__ import annotations

import ipaddress
import time
from urllib.parse import urlparse

import requests

import config as cfg


class ProviderError(RuntimeError):
    """A provider call failed or returned something unusable."""


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------

def _is_loopback(host: str) -> bool:
    if host in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_url(url: str, what: str) -> str:
    """Return url if it is https, or http to a loopback host. Raise otherwise."""
    parts = urlparse(url or "")
    if parts.scheme not in ("https", "http") or not parts.hostname:
        raise ProviderError(f"{what}: {url!r} is not an http(s) URL")
    if parts.username or parts.password:
        raise ProviderError(f"{what}: credentials in the URL are not allowed; use the API key setting")
    if parts.scheme == "http" and not _is_loopback(parts.hostname):
        raise ProviderError(
            f"{what}: plain http is only allowed for local servers "
            f"(localhost / 127.0.0.1 / ::1); use https for {parts.hostname}")
    return url.rstrip("/")


def _is_openrouter(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def _headers(key: str) -> dict:
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


# Seconds to wait before each new try of a search's embedding call.
QUERY_RETRY_WAITS = (2, 4, 8)
MAX_RETRY_WAIT = 15  # cap on a wait the provider asks for (Retry-After)


def _send(url: str, key: str, payload: dict, timeout: float, waits: tuple) -> requests.Response:
    """POST, trying again after each wait when the provider is busy (429),
    broken (5xx) or unreachable. Other errors, such as a bad key, and slow
    calls that time out are not retried."""
    for wait in (*waits, None):
        try:
            resp = requests.post(url, headers=_headers(key), json=payload,
                                 timeout=timeout, allow_redirects=False)
        except requests.ConnectionError as exc:
            if wait is None or isinstance(exc, requests.Timeout):
                raise
            why = "no connection"
        else:
            if wait is None or not (resp.status_code == 429 or resp.status_code >= 500):
                return resp
            why = f"HTTP {resp.status_code}"
            asked = str(resp.headers.get("Retry-After", ""))
            if asked.isdigit():
                wait = min(max(wait, int(asked)), MAX_RETRY_WAIT)
        print(f"[provider] {why} from {url}, trying again in {wait}s", flush=True)
        time.sleep(wait)


def _post(url: str, key: str, payload: dict, timeout: float, key_name: str = "",
          waits: tuple = ()) -> object:
    if not key and not _is_loopback(urlparse(url).hostname or ""):
        raise ProviderError(f"No API key for {url}. Set {key_name or 'the key for this step'} "
                            "(or OPENROUTER_API_KEY as the shared fallback).")
    resp = _send(url, key, payload, timeout, waits)
    if resp.is_redirect:
        raise ProviderError(f"{url} redirected to {resp.headers.get('location')!r}; "
                            "refusing to follow with your key. Point the setting at the final URL.")
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

def _fit_dim(vec: list) -> list:
    """Truncate to EMBED_DIM (Matryoshka style; cosine search is scale-free).

    A vector shorter than EMBED_DIM cannot fit the halfvec(EMBED_DIM) column,
    so it is an error with a pointer to the fix, never a silent pad.
    """
    if len(vec) > cfg.EMBED_DIM:
        return vec[:cfg.EMBED_DIM]
    if len(vec) < cfg.EMBED_DIM:
        raise ProviderError(
            f"{cfg.EMBED_MODEL} returned {len(vec)} dimensions but EMBED_DIM is "
            f"{cfg.EMBED_DIM}. Set EMBED_DIM={len(vec)} and create the schema with "
            f"halfvec({len(vec)}) (see README, 'Choosing your models').")
    return vec


def embed(texts: list, purpose: str = "document", timeout: float = 120,
          waits: tuple = ()) -> list:
    """Embed a list of strings. purpose is 'document' (ingest) or 'query' (search).

    Prefixes are applied by the caller (QUERY_INSTRUCT / embed_input), so this
    function sends exactly what it is given. waits turns on retries: one new
    try after each wait, in seconds.
    """
    if not texts:
        return []
    url = check_url(cfg.EMBED_BASE_URL, "EMBED_BASE_URL") + "/embeddings"
    payload = {"model": cfg.EMBED_MODEL, "input": list(texts)}
    if cfg.EMBED_SEND_DIMENSIONS:
        payload["dimensions"] = cfg.EMBED_DIM
    pin = cfg.EMBED_PROVIDER_PIN_QUERY if purpose == "query" else cfg.EMBED_PROVIDER_PIN_INGEST
    if pin and _is_openrouter(url):
        # OpenRouter-only routing field; other endpoints would reject it.
        payload["provider"] = {"only": [pin]}
    data = _post(url, cfg.EMBED_API_KEY, payload, timeout, "EMBED_API_KEY", waits)
    try:
        rows = sorted(data["data"], key=lambda x: x.get("index", 0))
        vecs = [r["embedding"] for r in rows]
    except (KeyError, TypeError) as exc:
        raise ProviderError(f"embedding response from {url} is not OpenAI-shaped: {exc}") from None
    if len(vecs) != len(texts):
        raise ProviderError(f"got {len(vecs)} embeddings for {len(texts)} inputs from {url}")
    return [_fit_dim(v) for v in vecs]


# ---------------------------------------------------------------------------
# Chat (PDF summaries, query expansion)
# ---------------------------------------------------------------------------

def chat(prompt: str, model: str, max_tokens: int, temperature: float,
         timeout: float = 60) -> str:
    """One user message in, the reply text out (OpenAI chat format)."""
    url = check_url(cfg.CHAT_BASE_URL, "CHAT_BASE_URL") + "/chat/completions"
    data = _post(url, cfg.CHAT_API_KEY, {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }, timeout, "CHAT_API_KEY")
    try:
        return (data["choices"][0]["message"]["content"] or "").strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError(f"chat response from {url} is not OpenAI-shaped: {exc}") from None


# ---------------------------------------------------------------------------
# Rerank
# ---------------------------------------------------------------------------

def rerank_enabled() -> bool:
    return cfg.RERANK_PROVIDER != "none"


def rerank(query: str, docs: list, top_n: int, timeout: float = 15) -> list:
    """Return [(index, score), ...] best first. Raises on any failure so the
    caller can fall back to fused order loudly."""
    if not rerank_enabled():
        raise ProviderError("rerank is disabled (RERANK_PROVIDER=none)")
    url = check_url(cfg.RERANK_URL, "RERANK_URL")
    payload = {"model": cfg.RERANK_MODEL, "query": query,
               "documents": docs, "top_n": top_n}
    if cfg.RERANK_PROVIDER == "tei":
        # Hugging Face text-embeddings-inference: {query, texts} -> [{index, score}]
        payload = {"query": query, "texts": docs}
    data = _post(url, cfg.RERANK_API_KEY, payload, timeout, "RERANK_API_KEY")
    hits = data.get("results") if isinstance(data, dict) else data
    if not isinstance(hits, list):
        raise ProviderError(f"rerank response from {url} has no results list")
    out = []
    for h in hits:
        score = h.get("relevance_score", h.get("score"))
        if score is None or "index" not in h:
            raise ProviderError(f"rerank hit from {url} lacks index/score: {h!r}")
        out.append((int(h["index"]), float(score)))
    out.sort(key=lambda t: t[1], reverse=True)
    return out[:top_n]
