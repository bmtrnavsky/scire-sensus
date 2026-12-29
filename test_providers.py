"""Tests for providers.py: any-endpoint model calls (2026-12-15).

Run:  python -m unittest test_providers -v   (from the repo root)
No database or network access: requests.post is mocked.
"""
import importlib
import os
import unittest
from unittest import mock

import requests

PROVIDER_VARS = [
    "OPENROUTER_API_KEY", "EMBED_BASE_URL", "EMBED_API_KEY", "EMBED_MODEL", "EMBED_DIM",
    "EMBED_SEND_DIMENSIONS", "EMBED_PROVIDER_PIN_INGEST", "EMBED_PROVIDER_PIN_QUERY",
    "EMBED_QUERY_INSTRUCT", "EMBED_DOC_PREFIX", "CHAT_BASE_URL", "CHAT_API_KEY",
    "SUMMARY_MODEL", "EXPAND_MODEL", "RERANK_PROVIDER", "RERANK_URL", "RERANK_API_KEY",
    "RERANK_MODEL", "RERANK_MIN_SCORE",
]


def load(**env):
    """Reload config + providers under a clean, explicit environment."""
    clean = {k: v for k, v in os.environ.items() if k not in PROVIDER_VARS}
    clean.setdefault("DB_DSN", "postgresql://test")
    clean.update(env)
    with mock.patch.dict(os.environ, clean, clear=True):
        import config
        importlib.reload(config)
        import providers
        importlib.reload(providers)
    return config, providers


def fake_response(json_body, status=200):
    r = mock.Mock()
    r.json.return_value = json_body
    r.is_redirect = False
    r.status_code = status
    r.raise_for_status = mock.Mock()
    return r


def embed_body(n, dim):
    return {"data": [{"index": i, "embedding": [0.1] * dim} for i in reversed(range(n))]}


class DefaultsMatchOriginal(unittest.TestCase):
    """With only OPENROUTER_API_KEY set, requests match the pre-change code."""

    def setUp(self):
        self.cfg, self.p = load(OPENROUTER_API_KEY="or-key")

    def test_ingest_embed_payload(self):
        with mock.patch("providers.requests.post", return_value=fake_response(embed_body(2, 4000))) as post:
            vecs = self.p.embed(["a", "b"], purpose="document")
        url = post.call_args.args[0]
        kw = post.call_args.kwargs
        self.assertEqual(url, "https://openrouter.ai/api/v1/embeddings")
        self.assertEqual(kw["json"], {"model": "qwen/qwen3-embedding-8b", "input": ["a", "b"],
                                      "dimensions": 4000, "provider": {"only": ["DeepInfra"]}})
        self.assertEqual(kw["headers"]["Authorization"], "Bearer or-key")
        self.assertEqual(len(vecs), 2)

    def test_query_embed_pins_deepinfra(self):
        with mock.patch("providers.requests.post", return_value=fake_response(embed_body(1, 4000))) as post:
            self.p.embed(["q"], purpose="query")
        self.assertEqual(post.call_args.kwargs["json"]["provider"], {"only": ["DeepInfra"]})

    def test_query_instruct_unchanged(self):
        self.assertEqual(self.cfg.QUERY_INSTRUCT,
                         "Instruct: Given a question, retrieve relevant passages from a "
                         "personal knowledge vault that answer it\nQuery: ")
        self.assertEqual(self.cfg.EMBED_DOC_PREFIX, "")

    def test_chat_and_rerank_urls(self):
        with mock.patch("providers.requests.post",
                        return_value=fake_response({"choices": [{"message": {"content": " hi "}}]})) as post:
            self.assertEqual(self.p.chat("x", model="m", max_tokens=5, temperature=0), "hi")
        self.assertEqual(post.call_args.args[0], "https://openrouter.ai/api/v1/chat/completions")
        body = {"results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}]}
        with mock.patch("providers.requests.post", return_value=fake_response(body)) as post:
            self.assertEqual(self.p.rerank("q", ["d0", "d1"], 2), [(1, 0.9), (0, 0.2)])
        self.assertEqual(post.call_args.args[0], "https://openrouter.ai/api/v1/rerank")
        self.assertEqual(post.call_args.kwargs["json"]["model"], "cohere/rerank-4-pro")


class OtherProviders(unittest.TestCase):

    def test_openai_embeddings_no_openrouter_fields(self):
        cfg, p = load(EMBED_BASE_URL="https://api.openai.com/v1/", EMBED_API_KEY="sk-1",
                      EMBED_MODEL="text-embedding-3-large", EMBED_DIM="3072")
        with mock.patch("providers.requests.post", return_value=fake_response(embed_body(1, 3072))) as post:
            p.embed(["a"])
        self.assertEqual(post.call_args.args[0], "https://api.openai.com/v1/embeddings")
        self.assertNotIn("provider", post.call_args.kwargs["json"])
        self.assertEqual(post.call_args.kwargs["json"]["dimensions"], 3072)
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer sk-1")

    def test_local_http_no_key(self):
        cfg, p = load(EMBED_BASE_URL="http://localhost:11434/v1", EMBED_SEND_DIMENSIONS="false")
        with mock.patch("providers.requests.post", return_value=fake_response(embed_body(1, 4096))) as post:
            vec = p.embed(["a"])[0]
        self.assertNotIn("Authorization", post.call_args.kwargs["headers"])
        self.assertNotIn("dimensions", post.call_args.kwargs["json"])
        self.assertEqual(len(vec), 4000)  # truncated to EMBED_DIM

    def test_remote_http_refused(self):
        cfg, p = load(EMBED_BASE_URL="http://embeddings.example.com/v1", EMBED_API_KEY="k")
        with mock.patch("providers.requests.post") as post:
            with self.assertRaises(p.ProviderError):
                p.embed(["a"])
        post.assert_not_called()

    def test_missing_key_for_remote_refused(self):
        cfg, p = load(EMBED_BASE_URL="https://api.openai.com/v1")
        with mock.patch("providers.requests.post") as post:
            with self.assertRaisesRegex(p.ProviderError, "EMBED_API_KEY"):
                p.embed(["a"])
        post.assert_not_called()

    def test_short_vector_is_an_error(self):
        cfg, p = load(OPENROUTER_API_KEY="k")
        with mock.patch("providers.requests.post", return_value=fake_response(embed_body(1, 768))):
            with self.assertRaisesRegex(p.ProviderError, "EMBED_DIM=768"):
                p.embed(["a"])

    def test_per_step_keys_and_fallback(self):
        cfg, p = load(OPENROUTER_API_KEY="shared", CHAT_BASE_URL="https://api.deepseek.com/v1",
                      CHAT_API_KEY="ds-key")
        self.assertEqual(cfg.CHAT_API_KEY, "ds-key")
        self.assertEqual(cfg.EMBED_API_KEY, "shared")
        self.assertEqual(cfg.RERANK_API_KEY, "shared")

    def test_cohere_direct(self):
        cfg, p = load(RERANK_PROVIDER="cohere", RERANK_API_KEY="co", RERANK_MODEL="rerank-v3.5")
        body = {"results": [{"index": 0, "relevance_score": 0.5}]}
        with mock.patch("providers.requests.post", return_value=fake_response(body)) as post:
            p.rerank("q", ["d"], 1)
        self.assertEqual(post.call_args.args[0], "https://api.cohere.com/v2/rerank")

    def test_tei_shape(self):
        cfg, p = load(RERANK_PROVIDER="tei", RERANK_URL="http://127.0.0.1:8080/rerank")
        body = [{"index": 0, "score": 0.1}, {"index": 1, "score": 0.8}]
        with mock.patch("providers.requests.post", return_value=fake_response(body)) as post:
            self.assertEqual(p.rerank("q", ["a", "b"], 2), [(1, 0.8), (0, 0.1)])
        self.assertEqual(post.call_args.kwargs["json"], {"query": "q", "texts": ["a", "b"]})

    def test_rerank_none(self):
        cfg, p = load(RERANK_PROVIDER="none")
        self.assertFalse(p.rerank_enabled())

    def test_custom_needs_url(self):
        with self.assertRaises(RuntimeError):
            load(RERANK_PROVIDER="custom")

    def test_unknown_provider_rejected(self):
        with self.assertRaises(RuntimeError):
            load(RERANK_PROVIDER="mystery")

    def test_redirect_refused(self):
        cfg, p = load(OPENROUTER_API_KEY="k")
        r = fake_response({})
        r.is_redirect = True
        r.headers = {"location": "https://elsewhere.example/"}
        with mock.patch("providers.requests.post", return_value=r):
            with self.assertRaisesRegex(p.ProviderError, "redirect"):
                p.embed(["a"])


class CallersUseProviders(unittest.TestCase):
    """Server and ingest go through providers, honoring the off switches."""

    def test_expand_off(self):
        load(OPENROUTER_API_KEY="k", EXPAND_MODEL="none")
        import rag_flask_mcp
        importlib.reload(rag_flask_mcp)
        with mock.patch("providers.requests.post") as post:
            self.assertEqual(rag_flask_mcp.expand_query("hello"), ["hello"])
        post.assert_not_called()

    def test_rerank_off_keeps_order(self):
        load(OPENROUTER_API_KEY="k", RERANK_PROVIDER="none")
        import rag_flask_mcp
        importlib.reload(rag_flask_mcp)
        rows = [{"chunk_text": str(i)} for i in range(5)]
        with mock.patch("providers.requests.post") as post:
            self.assertEqual(rag_flask_mcp.rerank_results("q", rows, top_n=3), rows[:3])
        post.assert_not_called()

    def test_summary_off(self):
        load(OPENROUTER_API_KEY="k", SUMMARY_MODEL="none")
        import ingest_rag_pgvector_v3 as ing
        importlib.reload(ing)
        with mock.patch("ingest_rag_pgvector_v3.psycopg2.connect") as conn:
            self.assertEqual(ing.get_pdf_summary(mock.Mock(), [], "h"), "")
        conn.assert_not_called()

    def test_ingest_doc_prefix(self):
        load(OPENROUTER_API_KEY="k", EMBED_DOC_PREFIX="search_document: ")
        import ingest_rag_pgvector_v3 as ing
        importlib.reload(ing)
        with mock.patch("providers.requests.post", return_value=fake_response(embed_body(1, 4000))) as post:
            ing.get_embeddings_batch(["text"])
        self.assertEqual(post.call_args.kwargs["json"]["input"], ["search_document: text"])


class SearchRetries(unittest.TestCase):
    """A search retries a struggling provider, then says search is down."""

    def setUp(self):
        self.cfg, self.p = load(OPENROUTER_API_KEY="k")
        import rag_flask_mcp
        self.server = importlib.reload(rag_flask_mcp)
        self.ok = fake_response(embed_body(1, 4000))
        patcher = mock.patch("providers.time.sleep")
        self.sleep = patcher.start()
        self.addCleanup(patcher.stop)

    def bad(self, status, **headers):
        r = fake_response({}, status)
        r.headers = headers
        r.raise_for_status.side_effect = requests.HTTPError(f"{status} error")
        return r

    def waits(self):
        return [c.args[0] for c in self.sleep.call_args_list]

    def test_busy_broken_and_unreachable_then_ok(self):
        replies = [self.bad(429), self.bad(503), requests.ConnectionError("down"), self.ok]
        with mock.patch("providers.requests.post", side_effect=replies):
            self.assertEqual(len(self.server.get_query_embedding("q")), 4000)
        self.assertEqual(self.waits(), [2, 4, 8])

    def test_provider_wait_is_honored_up_to_the_cap(self):
        replies = [self.bad(429, **{"Retry-After": "6"}), self.bad(429, **{"Retry-After": "60"}), self.ok]
        with mock.patch("providers.requests.post", side_effect=replies):
            self.server.get_query_embedding("q")
        self.assertEqual(self.waits(), [6, 15])

    def test_bad_key_and_timeouts_are_not_retried(self):
        for reply in (self.bad(401), requests.ReadTimeout("slow"), requests.ConnectTimeout("slow")):
            with mock.patch("providers.requests.post", side_effect=[reply]) as post:
                with self.assertRaises(requests.RequestException):
                    self.server.get_query_embedding("q")
            post.assert_called_once()
        self.sleep.assert_not_called()

    def test_ingest_calls_are_not_retried(self):
        with mock.patch("providers.requests.post", side_effect=[self.bad(429)]) as post:
            with self.assertRaises(requests.HTTPError):
                self.p.embed(["a"])
        post.assert_called_once()

    def test_outage_says_search_is_down(self):
        with mock.patch("providers.requests.post", side_effect=[self.bad(429)] * 4) as post:
            text = self.server.handle_tool_call("rag_search", {"query": "q"})["text"]
        self.assertEqual(post.call_count, 4)
        self.assertTrue(text.startswith("SEARCH IS DOWN. This is not an empty result"))


if __name__ == "__main__":
    unittest.main()
