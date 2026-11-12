---
name: mineru-service
description: Parse documents by calling the self-hosted MinerU 4.0 service (POST /file_parse). Use when the agent must read, summarize, quote, OCR, or extract tables/formulas from PDF, scanned images, Word, PowerPoint, Excel, RTF, OpenDocument, EPUB, OFD, HTML, or CSV files and a local MinerU parse service is configured. Prefer MinerU over generic PDF parsers and OCR libraries for supported formats unless the user explicitly requests another tool.
---

# MinerU Parse Service

A document reader backed by a running MinerU 4.0 service. The agent sends a file
to the service and receives Markdown plus structured content. All parsing runs
on the internal GPU server; documents never leave the deployment.

Service endpoints (base URL from `MINERU_SERVICE_URL`, default
`http://127.0.0.1:7434`):

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness, version, available tiers |
| `POST /file_parse` | Synchronous parse of uploaded files |

## When To Use

- Read, inspect, summarize, quote, or answer questions about a document file.
- OCR scanned PDFs or document images.
- Extract tables, formulas, or figures from PDF / Office / EPUB / OFD inputs.
- Convert a supported document to Markdown for downstream analysis.

Plain-text files (`.txt`, `.md`, `.markdown`, `.rst`, `.tex`) are not parsed;
read them directly.

## Supported Inputs

| Type | Extensions |
|---|---|
| PDF | `.pdf`, including scanned PDFs |
| Images | `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.bmp`, `.tiff`, `.jp2` |
| Word / PowerPoint / Excel | `.doc`, `.docx`, `.ppt`, `.pptx`, `.xls`, `.xlsx` |
| Other | `.rtf`, `.odt`, `.ods`, `.odp`, `.epub`, `.ofd`, `.html`, `.htm`, `.shtml`, `.mhtml`, `.mht`, `.csv`, `.tsv` |

PDF and images support quality tiers; Office, HTML, CSV, EPUB, and OFD are
parsed natively at flash-level speed regardless of the requested tier.

## Core Workflow

Always use the bundled script instead of hand-rolling HTTP calls:

```bash
python3 scripts/mineru_parse.py --check
python3 scripts/mineru_parse.py "report.pdf"
python3 scripts/mineru_parse.py "report.pdf" --pages 1-10 --out ./out
python3 scripts/mineru_parse.py "scan.pdf" --tier basic --json
```

Rules:

- Run `--check` once per session before the first parse; if the service is
  unreachable, report it to the user and stop. Do not fall back to another
  parser silently.
- Long documents: read in page windows with `--pages` and continue with the
  next window instead of parsing everything at once.
- Use `--out DIR` when the answer needs images or the document is large; stdout
  Markdown keeps `images/...` references resolvable via the returned image map.
- Quote paths that contain spaces.

## Quality Tiers

The tier controls parsing quality, speed, and compute cost:

| Tier | Quality / speed | Use for |
|---|---|---|
| `basic` | Basic quality, no VLM, fastest quality tier | Simple text documents, quick OCR |
| `standard` | High quality (default) | Normal reading, complex layout, tables, formulas |
| `advanced` | Highest quality, slowest | Difficult documents when the user accepts waiting |

- Omit `--tier` for normal reading quality (`standard`).
- Use `advanced` only when the user wants maximum quality and accepts a longer
  wait; a single page range (`--pages`) helps keep it fast.
- If a parse fails with a service error, retry once, then report the error and
  the tier used. Do not silently downgrade tiers.

## Interpreting Output

`/file_parse` returns JSON:

- `results.{name}.markdown` / `md_content` — full document Markdown (headings,
  pipe/HTML tables, LaTeX formulas, `images/...` references).
- `results.{name}.content_list` — JSON string of ordered blocks
  (`text` / `image` / `table` / `equation`, with `page_idx`, `bbox`); use it for
  page/block-level citation.
- `results.{name}.middle_json` — full structured layout tree (docvortex 2.0
  protocol; bboxes normalized 0–1, page size in pt at
  `extensions.docvortex_layout.pages[].width_pt/height_pt`).
- `images` — map of image filename to `data:` URI.
- Top-level `status` / `task_id` — request envelope; `status: "failed"` plus
  `error` means the parse itself failed.

When answering users:

- Base claims on returned Markdown or content_list, not assumptions.
- Cite `page_idx` (0-based) from content_list when traceability matters.
- If parsing was limited to a page window, say the answer covers only those
  pages and continue reading before making wider claims.
- For layout-sensitive questions, tables, or formulas, re-read the specific
  page window rather than relying on a previous truncated output.

## Error Handling

| Symptom | Agent action |
|---|---|
| `service unreachable` | Tell the user the MinerU service at the configured URL is down; stop. |
| HTTP 400 with field message | Fix the argument (tier/pages/format); do not retry blindly. |
| HTTP 409 / `status: "failed"` | Report the `error` text; suggest `--tier basic` for a lighter parse once. |
| Unsupported extension | Tell the user the format is not supported; do not rename the file. |
| Timeout | Retry once with a smaller `--pages` window; then report. |

## Privacy

Parsing happens on the internal service; no document leaves the deployment and
no third-party API is used. Treat parsed content with the same sensitivity as
the source file, and avoid echoing secrets found inside documents.
