# Scire Sensus

![Scire Sensus](docs/social-preview.png)

Personal knowledge RAG: ingest a Markdown vault + PDF library into Postgres/pgvector, then serve hybrid (vector + full-text, RRF fusion) search over HTTP for agent tools.

*Scire sensus* (SKEE-reh SEN-soos): Latin for "to know through the senses / perception". A retrieval layer that lets an agent query what you have read and written.

**In one line: point it at your notes and PDFs, and an agent gets passages back with a file path and a page number attached, so it can cite instead of guess.**

## What it does

- **Ingests** a Markdown vault and a PDF library into Postgres with pgvector: heading-aware chunking, per-file transactions, content-hash skip, purge guards.
- **Serves** five tools over HTTP on `127.0.0.1:5556`: hybrid search with reranking, pure vector search, a time-bound daily-notes slice, and two isolated research-corpus tools.
- **Runs on your models**: embeddings, summaries, query expansion and rerank each take their own provider. Any OpenAI-compatible endpoint works (OpenAI, DeepSeek, Groq, OpenRouter, or a local Ollama / LM Studio server with no key), and rerank works with Cohere, Jina, Voyage, OpenRouter, a local reranker, or none. See [Choosing your models](#choosing-your-models).
- **Measures** itself: a 30-query golden set with answer-phrase judgments scores hit@k and MRR for every candidate change before it ships.

## Install

Requirements:

- Python 3.10 or newer
- Postgres 15+ with the [pgvector](https://github.com/pgvector/pgvector) extension available
- `pdftotext` (poppler) for PDF ingest; `tesseract` only if you have scanned PDFs
- An embedding model, a chat model, and (optionally) a reranker from any provider. The defaults use one OpenRouter key for all three; any OpenAI-compatible endpoint works for embeddings and chat, including a local Ollama or LM Studio server. See [Choosing your models](#choosing-your-models).

Two things are easy to get wrong: schema order matters (`schema.sql`, then `research_schema.sql` if you want the isolated corpus, then `migrations/002_native_fts.sql`), and `VAULT_ROOT` / `PDF_ROOT_DIR` must point at real folders before the first ingest, or the purge guards will refuse the run rather than delete anything.

```bash
# 1. Postgres with pgvector, e.g.
createdb ragdb
psql -d ragdb -c "CREATE EXTENSION vector;"

# 2. Schema (order matters)
psql -d ragdb -f schema.sql
psql -d ragdb -f research_schema.sql             # optional: isolated research corpus
psql -d ragdb -f migrations/002_native_fts.sql   # 001 was squashed into schema.sql

# 3. Configure
cp .env.example .env        # fill in DB_DSN + one API key (or per-step providers)
# Point at your sources: VAULT_ROOT=~/my-notes PDF_ROOT_DIR=~/my-pdfs

# 4. Install + ingest + serve (a venv is recommended)
python -m venv .venv && .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python ingest_rag_pgvector_v3.py
python rag_flask_mcp.py     # listens on 127.0.0.1:5556
```

## What makes it different

Most personal RAG setups are tuned by feel. This one is tuned by measurement:

1. **Eval-measured, not vibe-tuned.** A 30-query golden set with answer-phrase judgments scores every change on hit@k and MRR before it ships. Fixes that help (query instruction format, document prefix removal) shipped; fixes that looked plausible but measured flat or negative (OR full-text queries alone, title prepending, larger PDF chunks, layout-preserving extraction) did not. The full audit trail is in `eval/AUDIT.md`.
2. **Hybrid retrieval with a rerank stage.** Dense vectors (by default Qwen3-Embedding-8B via OpenRouter, Matryoshka-truncated to 4000 dims for pgvector HNSW) plus native Postgres full-text search, fused with Reciprocal Rank Fusion (k=60), then reranked (by default with Cohere Rerank 4 Pro) over a 45-candidate pool with a garbage-trim cutoff. Either leg can be queried alone (`rag_semantic`) or fused (`rag_search`).
3. **Provenance on every hit.** Each result returns the source file path, heading path (Markdown) or page number (PDF), document type, and both the fusion and component scores, so the calling agent can cite where an answer came from and judge how much to trust it.
4. **Ingest is careful with your data.** Per-file transactions, content-hash skip (unchanged files are not re-embedded), purge-safety guards (a missing mount or a subset run can never trigger mass deletion), and PDF handling that degrades gracefully: pdftotext first, PyMuPDF second, Tesseract OCR last, with loud failures instead of silent gaps.
5. **Contextual retrieval for PDFs.** One short LLM summary per PDF (by default Mistral Small via OpenRouter, cached in `pdf_doc_summaries`) is prepended to every chunk of that document before embedding, so short chunks still carry document-level context. Markdown notes are self-titled and skip this step.

## How it works

```
Markdown vault --\
                +--> ingest_rag_pgvector_v3.py --> Postgres + pgvector --> rag_flask_mcp.py (HTTP :5556) --> agent tools
PDF library ----/                                                              ^
                                       your embedding model | your reranker (providers.py; defaults via OpenRouter)
```

1. **Ingest** (`ingest_rag_pgvector_v3.py`) - heading-based Markdown chunking (400 words, 50 overlap), PDF chunking (500 words, 75 overlap) with per-document summaries, PDF extraction (pdftotext, PyMuPDF, Tesseract OCR fallback), chunk embeddings via the configured model (default `qwen/qwen3-embedding-8b` on OpenRouter). Per-file transactions, content-hash skip, purge-safety guards.
2. **Serve** (`rag_flask_mcp.py`) - Flask API on `127.0.0.1:5556` with five tools: `rag_search` (hybrid RRF + rerank), `rag_semantic` (pure vector), `rag_search_time_bound` (daily-notes/archives slice, semantic or chronological), `research_rag_search` / `research_rag_semantic` (isolated per-project research corpus).
3. **Evaluate** (`eval/`) - golden-query harness (`run_eval.py`, hit@k / MRR), ablation variant builder (`build_variant.py`), rerank eval, and the audit report (`AUDIT.md`) documenting measured retrieval fixes.

## Methodology

The eval harness (`eval/run_eval.py`) scores retrieval against a golden set of 30 queries (22 vault notes, 8 PDFs; 9 keyword, 21 paraphrase). Each query names its gold files plus answer phrases. A hit means a returned chunk comes from a gold file AND contains an answer phrase (case and whitespace normalised), so judgments hold across re-chunking.

Metrics: hit@1, hit@8, hit@20, and MRR@8, reported for the hybrid path, the pure-vector path, and the keyword slice separately, plus a count of queries with zero full-text matches (a diagnostic for FTS health).

Ablations run in shadow indexes (`rag_eval.chunks_<tag>`) rebuilt from current ingest code by `eval/build_variant.py`, with candidate fixes prototyped as `--patch` flags. Embeddings are cached (`rag_eval.embed_cache`) so variants are cheap. The live `public.chunks` table is never written by eval code. Exact vector search is used as a control wherever HNSW recall itself is under suspicion.

Decision rule: a change ships only if it moves a metric clearly above noise on the 30-query set (one query is worth 0.033, so only deltas of several points count). Everything else is recorded in `eval/AUDIT.md` with its measured effect and left out.

## Results

Live index, 30-query golden set, hybrid path unless noted. Full per-variant numbers in `eval/AUDIT.md`.

| Stage | hit@8 | MRR@8 | hit@1 | Notes |
|---|---|---|---|---|
| Baseline (deployed settings at audit start) | 0.900 | 0.643 | 0.467 | 14/30 queries match zero FTS rows |
| + Fix 1: correct Qwen query instruction | 0.900 | 0.753 | 0.633 | Query-side only, safe on existing index |
| + Fix 2: drop stale `search_document:` chunk prefix (full re-embed) | 0.967 | 0.718 | 0.567 | Vector hit@8 0.867 to 0.967 |
| + PDF 500-word rechunk + per-doc summaries | 0.967 | 0.769 | 0.667 | Keyword hit@8 1.000, k20 hit@20 1.000 |
| + Native FTS (stored tsvector, OR query, length-norm rank) | 0.967 | 0.779 | 0.667 | Zero-FTS queries 18 to 0 |

Not shipped (measured, rejected): OR-only FTS without re-embed (no net gain once Fix 2 landed, and slower on expression index), title prepending (MRR up but recall@8 down), 2000-word PDF chunks (mixed), `-layout` extraction (no recall gain), code-fence heading fix (no change on this set).

Caveat: n=30, so treat small deltas as noise. Only the Fix 1, Fix 2, and rechunk/summary deltas are clearly above it. (Zero-FTS counts differ across rows because the corpus grew between measurements: 14/30 at baseline, 18 after the Fix 2 re-embed.)

## Provenance

Every search hit returns:

- `file_path`: full source path of the document
- `heading_path`: Markdown section trail (e.g. `Methods > Sampling`), or
- `page_number`: PDF page the chunk came from
- `doc_type`: markdown or pdf (plus domain tags; daily-notes/archives carry `timebound_context` and are excluded from default search)
- `rrf_score`: fused rank score, plus the underlying vector and FTS component scores

The Flask formatter renders these as a header line per hit (`[i] filename | doc_type | section or page | score=...`) followed by the full path and chunk text, so agents get citable context in plain text with no extra lookup.

## Configuration

All tuning lives in `config.py`, read from env vars or `.env`: model providers (see [Choosing your models](#choosing-your-models)), embedding model/dims, chunk sizes, rerank model + pool + cutoff, exclude markers, and the `timebound_context` markers that route daily-notes/archives into `rag_search_time_bound` instead of default search. Source folders come from `VAULT_ROOT` / `PDF_ROOT_DIR` env vars (see `.env.example`).

## Choosing your models

Every model call goes through `providers.py`, and each step has its own endpoint, model and key, all set in `.env`:

| Step | Request format | Settings | Default |
|---|---|---|---|
| Embeddings | OpenAI `/embeddings` | `EMBED_BASE_URL`, `EMBED_API_KEY`, `EMBED_MODEL`, `EMBED_DIM` | Qwen3-Embedding-8B via OpenRouter, 4000 dims |
| PDF summaries | OpenAI `/chat/completions` | `CHAT_BASE_URL`, `CHAT_API_KEY`, `SUMMARY_MODEL` | Mistral Small via OpenRouter |
| Query expansion | OpenAI `/chat/completions` | `CHAT_BASE_URL`, `CHAT_API_KEY`, `EXPAND_MODEL` | DeepSeek V4 Flash via OpenRouter |
| Rerank | Cohere-style `/rerank` | `RERANK_PROVIDER`, `RERANK_URL`, `RERANK_API_KEY`, `RERANK_MODEL` | Cohere Rerank 4 Pro via OpenRouter |

Each key falls back to `OPENROUTER_API_KEY`, so one key still covers the default setup. `SUMMARY_MODEL=none`, `EXPAND_MODEL=none` and `RERANK_PROVIDER=none` turn those steps off. `RERANK_PROVIDER` also accepts `cohere`, `jina`, `voyage`, `custom` (any Cohere-style endpoint at `RERANK_URL`) and `tei` (Hugging Face text-embeddings-inference).

Endpoints must be `https://`, except `http://` to `localhost` / `127.0.0.1` / `::1` for local servers, which also need no key. A fully local setup, for example:

```bash
EMBED_BASE_URL=http://localhost:11434/v1     # Ollama
EMBED_MODEL=qwen3-embedding:8b                 # any embedding model your server hosts
EMBED_DIM=4000                                 # vectors are truncated to this
EMBED_SEND_DIMENSIONS=false
CHAT_BASE_URL=http://localhost:11434/v1
SUMMARY_MODEL=qwen3:8b
EXPAND_MODEL=qwen3:8b
RERANK_PROVIDER=tei
RERANK_URL=http://localhost:8080/rerank
```

Three things to know when you change the embedding model:

1. **Dimensions.** `EMBED_DIM` must match the `halfvec(N)` columns in `schema.sql` and `research_schema.sql` (pgvector HNSW indexes halfvec up to 4000). Edit `4000` in both files before creating the schema. Longer vectors are truncated to `EMBED_DIM`; shorter ones stop the run with a message. Set `EMBED_SEND_DIMENSIONS=false` for servers that reject the `dimensions` field.
2. **Prefixes.** Many embedding models expect a query instruction or document prefix. Set `EMBED_QUERY_INSTRUCT` and `EMBED_DOC_PREFIX` to what your model card says (quote values with trailing spaces). The default instruction is Qwen3's. A stale prefix from an old model cost this project 0.11 MRR before it was caught.
3. **Re-embed.** Vectors from different models are not comparable. After any change to the model, dimensions or document prefix, clear and re-ingest everything, then rerun the eval.

`RERANK_MIN_SCORE` (default 0.05) is tuned for Cohere Rerank 4 Pro. Other rerankers score on other scales: recheck it on your eval set, or set it to 0.

## When a provider is down

Every search has to embed your query first, so a busy embedding provider would normally fail the whole search. Here is what happens instead:

- **The search tries again.** On a 429, a 5xx error or no connection, it waits 2, 4, then 8 seconds, with a new try after each. If the provider asks for a longer wait (`Retry-After`), that is honored up to 15 seconds. A bad key or a call that times out is not retried.
- **It says so if it still fails.** The tool returns `SEARCH IS DOWN. This is not an empty result`, so an agent does not mistake an outage for missing notes.
- **The other steps already fall back.** If query expansion fails, search uses your original query. If rerank fails, results keep their fused order and the failure is logged.

Retries cover search only. Ingest does not use them.

## Tests

```bash
python -m unittest test_ingest_purge_guard -v   # no DB or network needed (13 tests: purge guards + end-to-end ingest with mocked DB)
python -m unittest test_ocr_and_format -v       # needs Tesseract + poppler (10 tests: OCR fallback, result formatting, tesseract resolution)
python -m unittest test_providers -v            # no DB or network needed: endpoints, keys, request shapes, rerank formats, search retries
```

Unit suite status (2026-10-30, Windows bare metal): `test_ingest_purge_guard` 13/13 pass, `test_ocr_and_format` 10/10 pass with dependencies installed.

## Eval

`eval/sample_queries.jsonl` is a 5-query sample in the golden-set format (`id, type, query, gold_files, answer`). Build your own full set from your corpus, then:

```bash
cd eval && python run_eval.py --help
```

See `eval/AUDIT.md` for the method and an example findings report.

## Docs

`docs/README.md` indexes the written material (eval audit, schemas, config, test
suites) and holds the repo's social preview image.

## More in this suite

Five public MIT projects, each usable on its own:

| Project | What it gives you |
|---|---|
| [storm-fusion-research-pipeline](https://github.com/bmtrnavsky/storm-fusion-research-pipeline) | Multi-model research panel: seats retrieve and cite, a verifier checks every quote, a human holds the gates. |
| [disciplined-vibe-coding](https://github.com/bmtrnavsky/disciplined-vibe-coding) | A coding agent for non-engineers: define done, test first, and a blind reviewer checks the build before anything is called finished. |
| [spec-driven-data-analysis](https://github.com/bmtrnavsky/spec-driven-data-analysis) | Data analysis that shows its work: the question is locked before the data opens, evidence is append-only, a fresh reviewer checks it. |
| [scire-sensus](https://github.com/bmtrnavsky/scire-sensus) | This repo: personal knowledge RAG on Postgres/pgvector, every hit carrying its file path and page. |
| [deepseek-whale](https://github.com/bmtrnavsky/deepseek-whale) | DeepSeek peak/off-peak pricing in the Hermes desktop titlebar, so you never pay full price by accident. |

## Built by

Scire Sensus was built by [Brad Trnavsky](https://bradtrnavsky.com), an operations leader and solutions architect who designs AI systems that hold up in real operations. The [project page on bradtrnavsky.com](https://bradtrnavsky.com/projects/scire-sensus/) tells the story behind it, including how it evolved and why each design choice was made, and the rest of my open-source work is on the [Projects page](https://bradtrnavsky.com/projects/).

## License

MIT - see [LICENSE](LICENSE).
