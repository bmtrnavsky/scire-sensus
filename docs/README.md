# docs

Index of the written material in this repo, plus the repository's social preview
image.

## Where the real documents live

| Document | What it covers |
|---|---|
| [`../README.md`](../README.md) | What the project is, install, configuration, what happens when a provider is down, results table |
| [`../eval/AUDIT.md`](../eval/AUDIT.md) | Measured retrieval-fix log: what shipped, what was rejected, and the numbers behind each call |
| [`../schema.sql`](../schema.sql) | Live index schema, including the stored `tsvector` used by native full-text search |
| [`../research_schema.sql`](../research_schema.sql) | Isolated research-corpus tables (separate from default search) |
| [`../config.py`](../config.py) | Every tunable: embedding model and dims, chunk sizes, rerank pool and cutoff, `timebound_context` markers |
| [`../test_ingest_purge_guard.py`](../test_ingest_purge_guard.py), [`../test_ocr_and_format.py`](../test_ocr_and_format.py), [`../test_providers.py`](../test_providers.py) | The three unit suites. The first and last need no database or network; the middle one needs Tesseract + poppler |

## Social preview

`docs/social-preview.png` is the social preview image, and it is shown at the top of
the main README. GitHub does not read it from the repo: to change the card people
see when they share a link, upload the file under **Settings → Social preview**.

## Adding a document

Put narrative write-ups here (`docs/<topic>.md`), keep machine-run things under
`eval/`, and add a row to the table above. Numbers in any write-up should name
the harness that produced them, so a reader can re-run it.
