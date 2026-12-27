# docs

Index of the written material in this repo, plus the slot for the repository's
social preview image.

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

`docs/social-preview.png` is the intended location for the GitHub social preview
image (1200x630). It is not checked in yet. Until it is, set the preview by hand
under **Settings → Social preview → Upload an image**; when the file lands here,
link it from the top of the README the way the sibling projects do.

## Adding a document

Put narrative write-ups here (`docs/<topic>.md`), keep machine-run things under
`eval/`, and add a row to the table above. Numbers in any write-up should name
the harness that produced them, so a reader can re-run it.
