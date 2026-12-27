# Scire Sensus: Ask Your Own Documents

![Scire Sensus](docs/social-preview.png)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](requirements.txt)
[![MCP server](https://img.shields.io/badge/MCP-server-teal.svg)](#connect-your-agent)

**Your AI agent has read half the internet and none of your documents. Scire Sensus fixes that.**

Ask what it costs to break your lease, and your agent reads the lease. It finds the clause, answers from what
the clause says, and tells you which file it came from so you can open it and check. The same goes for the
contract you signed two years ago, the manual in a drawer somewhere, the research papers you saved, and every
note you have ever taken.

This is called RAG, short for retrieval-augmented generation. Your documents go into a database on your own
computer. When you ask a question, Scire Sensus finds the passages that answer it and hands the actual text to
your agent, so it can answer from your paperwork instead of from memory.

It started as my own tool. I had more than a thousand notes and research PDFs, and I wanted my agents to know
what I had actually read and written. My own agents still use it.

The name is Latin for "to know through the senses." Say it SKEE-reh SEN-soos.

## See it read a lease

I made a sample lease, loaded the PDF and asked *what does it cost me to break my lease early?* This is the
top result:

```
[1] apartment-lease.pdf | pdf | § ENDING THE LEASE EARLY | score=0.0164
Path: /tmp/pdfs/apartment-lease.pdf

ENDING THE LEASE EARLY

The Tenant may end this lease before the twelve months are over by giving the Landlord 60
days written notice and paying a fee equal to one month of rent. The fee does not apply if
the Tenant is called to active military duty.
```

The question says "break my lease" and the lease says "end this lease before the twelve months are over." It
found the right clause anyway. Now your agent can tell you it takes 60 days written notice and one month of
rent, and that there is no fee if you are called to active duty. You would want to know about that last part,
and you never asked.

## Why install it

- **You can check the answer.** Every passage comes with its file and the section heading. If a PDF has no
  headings, you get the page where that passage's section starts.
- **It finds the exact word and the right idea.** Search by meaning alone will miss an account number or an
  error code, and keyword search misses a clause that used different words. This runs both and combines them,
  and then a reranker picks the best of what is left.
- **It was tested, and the results are in the repo.** On a 30-question test set, the right passage came up
  first 47% of the time when I started and 67% after the fixes. It is in the top eight 97% of the time. The
  [audit](eval/AUDIT.md) shows what I tried, including the ideas that did not work.
- **You pick the models.** Use OpenAI, OpenRouter, DeepSeek, Cohere or most other providers. You can also run
  every model on your own computer with no API key at all.
- **It is careful with your files.** It only reads them and never changes them. It skips anything that has not
  changed, and if a folder goes missing it will not wipe that folder out of your index.
- **It tells you when something is wrong.** If your model provider is down, search tries again, and then it
  says search is down so your agent does not decide the document was never there.

## Install

You need:

- Python 3.10 or newer
- Postgres 15 or newer with [pgvector](https://github.com/pgvector/pgvector) **0.7 or newer**. Ubuntu 24.04
  still ships 0.6, which will not work, so check yours before you start.
- Your documents as PDF or Markdown files. Save anything in Word as a PDF first.
- `pdftotext` (part of poppler) for PDFs, plus `tesseract` if any of them are scans
- One [OpenRouter](https://openrouter.ai/) key, or [your own choice of models](#choosing-your-models)

**1. Get the code**

```bash
git clone https://github.com/bmtrnavsky/scire-sensus
cd scire-sensus
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**2. Set up the database.** Run these in order.

```bash
createdb ragdb
psql -d ragdb -f schema.sql
psql -d ragdb -f research_schema.sql             # optional: empty tables for a separate research library
psql -d ragdb -f migrations/002_native_fts.sql
```

**3. Tell it where your files are**

```bash
cp .env.example .env
```

Open `.env` and fill in `DB_DSN` and `OPENROUTER_API_KEY`. Then uncomment your two folders, `PDF_ROOT_DIR` for
PDFs and `VAULT_ROOT` for Markdown notes, and point them at the real thing.

**4. Load your documents and start it up**

```bash
python ingest_rag_pgvector_v3.py
python rag_flask_mcp.py
```

Open http://localhost:5556/health and you should see how many files it loaded. Run the loader
(`ingest_rag_pgvector_v3.py`) again whenever you add something. It only processes what is new or changed.

## Connect your agent

Any agent that can use an MCP server over HTTP can use this one. The address is `http://127.0.0.1:5556/mcp`.

**Claude Code**

```bash
claude mcp add --transport http scire-sensus http://127.0.0.1:5556/mcp
```

**Hermes**, in `config.yaml`:

```yaml
mcp_servers:
  scire-sensus:
    url: http://127.0.0.1:5556/mcp
```

Then ask it something only your documents would know:

> Read my lease and tell me when I get my deposit back. Show me the clause.

Your agent gets five tools:

| Tool | Use it for |
|---|---|
| `rag_search` | Most questions. Searches by meaning and exact words, then reranks. |
| `rag_semantic` | Loose, exploratory questions where the wording does not matter. |
| `rag_search_time_bound` | Daily notes and archives, newest first. These stay out of normal search so an old journal entry does not crowd out a current answer. |
| `research_rag_search` | A separate library for research papers. The tables are here, but you load the papers yourself. |
| `research_rag_semantic` | The same research library, by meaning only. |

## Is it right for you?

It is a good fit if you have a pile of PDFs or a folder of Markdown notes (Obsidian works well) and you
already use an AI agent that should know what is in them.

It is built for one person and one library. It has no logins, so it only listens on your own computer, and it
should stay that way. You will need to be comfortable running Postgres. With cloud models, the text of your
documents goes to the provider you choose and you pay for what you use, so go with [local
models](#choosing-your-models) if your documents need to stay home.

## How it works

```
Markdown notes --\
                  +--> ingest_rag_pgvector_v3.py --> Postgres + pgvector --> rag_flask_mcp.py --> your agent
PDF library -----/
```

1. **Load.** Notes are split at their headings, and PDFs are split into passages of about 500 words. Scanned
   PDFs go through OCR. Each PDF also gets a one or two sentence summary attached to its passages, so a short
   passage still carries the context of the whole document.
2. **Search.** Vector search and Postgres full-text search run together and are combined with Reciprocal Rank
   Fusion. A reranker then reads up to 45 candidates and puts the best ones first.
3. **Test.** The `eval/` folder scores every change against a set of questions with known answers.

Each file loads in its own transaction, so one bad PDF cannot spoil the run. The loader also refuses to remove
more than about 5% of your files at once unless you force it.

## How I know it works

Most of the improvement came from finding small mistakes. The biggest one was a leftover instruction from an
older embedding model that was still being added to every search. Taking it out moved the right answer into
first place on five more questions out of 30. The test set is how I found it.

I also threw out ideas that sounded good. Adding titles to every passage and using bigger PDF passages both
looked like easy wins. Each one raised one score and lowered another, so I left them out.

### How the testing works

The eval script (`eval/run_eval.py`) scores retrieval against a golden set of 30 queries (22 vault notes, 8
PDFs; 9 keyword, 21 paraphrase). Each query names its gold files plus answer phrases. A hit means a returned
chunk comes from a gold file AND contains an answer phrase (case and whitespace normalised), so judgments hold
across re-chunking.

Metrics: hit@1, hit@8, hit@20, and MRR@8, reported for the hybrid path, the pure-vector path, and the keyword
slice separately, plus a count of queries with zero full-text matches (a diagnostic for FTS health).

Ablations run in shadow indexes (`rag_eval.chunks_<tag>`) rebuilt from current ingest code by
`eval/build_variant.py`, with candidate fixes prototyped as `--patch` flags. Embeddings are cached
(`rag_eval.embed_cache`) so variants are cheap. The live `public.chunks` table is never written by eval code.
Exact vector search is used as a control wherever HNSW recall itself is under suspicion.

Decision rule: a change ships only if it moves a metric clearly above noise on the 30-query set (one query is
worth 0.033, so only deltas of several points count). Everything else is recorded in `eval/AUDIT.md` with its
measured effect and left out.

### Every stage, measured

These scores are for the search itself, before the reranker.

Live index, 30-query golden set, hybrid path unless noted. Full per-variant numbers in `eval/AUDIT.md`.

| Stage | hit@8 | MRR@8 | hit@1 | Notes |
|---|---|---|---|---|
| Baseline (deployed settings at audit start) | 0.900 | 0.643 | 0.467 | 14/30 queries match zero FTS rows |
| + Fix 1: correct Qwen query instruction | 0.900 | 0.753 | 0.633 | Query-side only, safe on existing index |
| + Fix 2: drop stale `search_document:` chunk prefix (full re-embed) | 0.967 | 0.718 | 0.567 | Vector hit@8 0.867 to 0.967 |
| + PDF 500-word rechunk + per-doc summaries | 0.967 | 0.769 | 0.667 | Keyword hit@8 1.000, k20 hit@20 1.000 |
| + Native FTS (stored tsvector, OR query, length-norm rank) | 0.967 | 0.779 | 0.667 | Zero-FTS queries 18 to 0 |

Not shipped (measured, rejected): OR-only FTS without re-embed (no net gain once Fix 2 landed, and slower on
expression index), title prepending (MRR up but recall@8 down), 2000-word PDF chunks (mixed), `-layout`
extraction (no recall gain), code-fence heading fix (no change on this set).

Caveat: n=30, so treat small deltas as noise. Only the Fix 1, Fix 2, and rechunk/summary deltas are clearly
above it. (Zero-FTS counts differ across rows because the corpus grew between measurements: 14/30 at baseline,
18 after the Fix 2 re-embed.)

## Choosing your models

Every model call goes through `providers.py`, and each step has its own endpoint, model and key, all set in
`.env`:

| Step | Request format | Settings | Default |
|---|---|---|---|
| Embeddings | OpenAI `/embeddings` | `EMBED_BASE_URL`, `EMBED_API_KEY`, `EMBED_MODEL`, `EMBED_DIM` | Qwen3-Embedding-8B via OpenRouter, 4000 dims |
| PDF summaries | OpenAI `/chat/completions` | `CHAT_BASE_URL`, `CHAT_API_KEY`, `SUMMARY_MODEL` | Mistral Small via OpenRouter |
| Query expansion | OpenAI `/chat/completions` | `CHAT_BASE_URL`, `CHAT_API_KEY`, `EXPAND_MODEL` | DeepSeek V4 Flash via OpenRouter |
| Rerank | Cohere-style `/rerank` | `RERANK_PROVIDER`, `RERANK_URL`, `RERANK_API_KEY`, `RERANK_MODEL` | Cohere Rerank 4 Pro via OpenRouter |

Each key falls back to `OPENROUTER_API_KEY`, so one key still covers the default setup. `SUMMARY_MODEL=none`,
`EXPAND_MODEL=none` and `RERANK_PROVIDER=none` turn those steps off. `RERANK_PROVIDER` also accepts `cohere`,
`jina`, `voyage`, `custom` (any Cohere-style endpoint at `RERANK_URL`) and `tei` (Hugging Face
text-embeddings-inference).

Endpoints must be `https://`, except `http://` to `localhost` / `127.0.0.1` / `::1` for local servers, which
also need no key. A fully local setup, for example:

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

1. **Dimensions.** `EMBED_DIM` must match the `halfvec(N)` columns in `schema.sql` and `research_schema.sql`
   (pgvector HNSW indexes halfvec up to 4000). Edit `4000` in both files before creating the schema. Longer
   vectors are truncated to `EMBED_DIM`; shorter ones stop the run with a message. Set
   `EMBED_SEND_DIMENSIONS=false` for servers that reject the `dimensions` field.
2. **Prefixes.** Many embedding models expect a query instruction or document prefix. Set
   `EMBED_QUERY_INSTRUCT` and `EMBED_DOC_PREFIX` to what your model card says (quote values with trailing
   spaces). The default instruction is Qwen3's. A stale prefix from an old model cost this project 0.11 MRR
   before it was caught.
3. **Re-embed.** Vectors from different models are not comparable. After any change to the model, dimensions
   or document prefix, clear and re-ingest everything, then rerun the eval.

`RERANK_MIN_SCORE` (default 0.05) is tuned for Cohere Rerank 4 Pro. Other rerankers score on other scales:
recheck it on your eval set, or set it to 0.

## When a provider is down

Every search has to go to your embedding provider first, so a busy provider would normally fail the whole
search. This is what happens instead:

- **It tries again.** If the provider is busy, broken or unreachable (a 429, a 5xx error or no connection), it
  waits 2, 4, then 8 seconds, with a new try after each. If the provider asks for a longer wait, it goes up to
  15 seconds. A bad key or a call that times out is not retried.
- **It says so.** If it still fails, the tool returns `SEARCH IS DOWN. This is not an empty result`, so your
  agent does not mistake an outage for a missing document.
- **The other steps have a backup.** If query expansion fails, it searches with your original question. If the
  reranker fails, you still get results in their combined order and the failure is logged.

Retries cover searching only. Loading files does not use them.

## Settings

Everything you can tune is in `config.py`, and it reads from `.env`. That covers models, passage sizes, the
reranker cutoff, folders to skip, and which folders count as daily notes or archives. The daily notes and skip
folders match my own vault, so change `TIMEBOUND_MARKERS` and `EXCLUDE_MARKERS` to match yours.

## Tests

```bash
python -m unittest test_schema -v               # 3 tests: the database has every column the loader needs
python -m unittest test_ingest_purge_guard -v   # 13 tests: it never wipes your index by accident
python -m unittest test_providers -v            # 25 tests: providers, keys, request formats, retries
python -m unittest test_ocr_and_format -v       # 10 tests: scanned PDFs and result formatting (needs Tesseract and poppler)
```

Set `DB_DSN` to anything first. No test needs a running database or a network connection. All 51 passed on
Windows on 2026-12-26.

To score search on your own library, write questions in the format of `eval/sample_queries.jsonl` and run:

```bash
cd eval && python run_eval.py --help
```

More documentation is indexed in [`docs/README.md`](docs/README.md).

## Try it

Clone it, load one contract, and ask it about the part you never read. If you get stuck or find a bug, [open
an issue](https://github.com/bmtrnavsky/scire-sensus/issues). If it earns a spot in your setup, a star helps
other people find it.

## More in this suite

These are five public MIT projects, and each one works on its own:

| Project | What it gives you |
|---|---|
| [storm-fusion-research-pipeline](https://github.com/bmtrnavsky/storm-fusion-research-pipeline) | Multi-model research panel: seats retrieve and cite, a verifier checks every quote, a human holds the gates. |
| [disciplined-vibe-coding](https://github.com/bmtrnavsky/disciplined-vibe-coding) | A coding agent for non-engineers: define done, test first, and a blind reviewer checks the build before anything is called finished. |
| [spec-driven-data-analysis](https://github.com/bmtrnavsky/spec-driven-data-analysis) | Data analysis that shows its work: the question is locked before the data opens, evidence is append-only, a fresh reviewer checks it. |
| [scire-sensus](https://github.com/bmtrnavsky/scire-sensus) | This repo: personal knowledge RAG on Postgres/pgvector, every result carries its file and section or page. |
| [deepseek-whale](https://github.com/bmtrnavsky/deepseek-whale) | DeepSeek peak/off-peak pricing in the Hermes desktop titlebar, so you never pay full price by accident. |

## Built by

Scire Sensus was built by [Brad Trnavsky](https://bradtrnavsky.com), an operations leader and solutions
architect who designs AI systems that hold up in real operations. The [project page on
bradtrnavsky.com](https://bradtrnavsky.com/projects/scire-sensus/) has the full story, including what I tried
first and why I changed it. The rest of my open-source work is on the [Projects
page](https://bradtrnavsky.com/projects/).

## License

MIT - see [LICENSE](LICENSE).
