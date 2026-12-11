# Benchmark User Guide: ParseBench & ExtractBench

This guide documents how to evaluate, benchmark, and compare PDF parsing and schema-guided extraction pipelines using **ParseBench** and **ExtractBench** against the RAG App backend.

---

## 1. Overview & Architecture

The benchmark harness tests document intelligence engines across two distinct evaluation paradigms:

1. **ParseBench**: Evaluates structural parsing accuracy, visual layout fidelity, table reconstruction, and inline text formatting directly against rule-based ground truths.
2. **ExtractBench**: Evaluates schema-guided information extraction, verifying structured JSON outputs, value accuracy, and spatial grounding evidence (`FieldCitation` bounding boxes).

```
┌────────────────────────────────────────────────────────┐
│                   Benchmark Runner                     │
│              (rag_app/benchmark_runner.py)             │
└───────────────┬────────────────────────┬───────────────┘
                │                        │
       POST /api/parse          POST /api/extract
                ▼                        ▼
┌────────────────────────────────────────────────────────┐
│                   RAG App Backend                      │
│                  (localhost:8000)                      │
│                                                        │
│  Parsers:                                              │
│  • IBM Docling (Local PyTorch / OCRMac / RapidOCR)     │
│  • Cohere Parse API                                    │
│  • LlamaParse API (LlamaCloud v2)                      │
│                                                        │
│  Observability:                                        │
│  • Langfuse (Traces, spans, generation metrics)        │
│  • Logfire (FastAPI & pipeline telemetry)              │
└────────────────────────────────────────────────────────┘
```

---

## 2. Prerequisites & Setup

### 2.0 Reproducible ExtractBench revision

Use ExtractBench revision `c972087fe7a5132132f7230d1bdb841d3fbf07ed` for all reported comparisons. Do not compare runs produced from an unpinned moving branch.

```bash
git -C ExtractBench checkout c972087fe7a5132132f7230d1bdb841d3fbf07ed
git -C ExtractBench rev-parse HEAD
```

The second command must print the same full revision before a benchmark run starts.

### 2.1 Backend Services
Ensure Docker is running and the backend container is healthy:

```bash
# Start backend and database services
cd rag_app
docker compose up -d

# Verify backend health probe
curl -s http://localhost:8000/health
# Response: {"status":"ok"}
```

### 2.2 Virtual Environments
The benchmark suites run with isolated virtual environments located at the workspace root:

- **ParseBench**: `ParseBench/.venv`
- **ExtractBench**: `ExtractBench/.venv`

If recreating environments:
```bash
# ParseBench environment
cd ParseBench
uv venv && uv sync

# ExtractBench environment
cd ExtractBench
uv venv && uv sync
```

### 2.3 Required Environment Variables
Configure API keys in `rag_app/.env` (or pass via environment):
```bash
# LLM & Parser APIs
COHERE_API_KEY="your-cohere-key"
LLAMA_CLOUD_API_KEY="your-llamacloud-key"

# Observability
LANGFUSE_PUBLIC_KEY="pk-lf-..."
LANGFUSE_SECRET_KEY="sk-lf-..."
LANGFUSE_HOST="https://cloud.langfuse.com"
LOGFIRE_TOKEN="your-logfire-token"
```

---

## 3. ParseBench Execution

ParseBench tests document conversion fidelity across 5 specialized rule categories:

| Category | Description | Key Metrics Evaluated |
|---|---|---|
| `layout` | Bounding box spatial accuracy & reading order | LAP (Layout Aware Precision), AF1 (Average F1), Reading Order Pass Rate, Canonical Label F1 (`Title`, `Section-header`, `Text`, `Picture`, `Table`, `Page-header`, `Page-footer`) |
| `chart` | Data series and coordinate value extraction | Rule pass rate for candidate data points, legend/series binding, and category alignments |
| `table` | Tabular row/column structure preservation | GriTS (Grid Table Similarity), TEDS (HTML table structure), record match rate |
| `text_content` | Verbatim text capture & page furniture rules | Header/footer detection, OCR accuracy on degraded/scanned documents |
| `text_formatting` | Inline semantic markup & styling | Bold (`**`), Italic (`*`), Underline (`<u>`), Strikethrough (`~~`), Superscript (`<sup>`), Subscript (`<sub>`), Highlight (`<mark>`) |

### 3.1 Running ParseBench via CLI

Use the ParseBench virtual environment to run `rag_app/benchmark_runner.py`:

```bash
# Run layout benchmark with Docling
../ParseBench/.venv/bin/python benchmark_runner.py parse \
  --pipeline poc_docling_parse \
  --group layout \
  --force

# Run chart benchmark with Docling
../ParseBench/.venv/bin/python benchmark_runner.py parse \
  --pipeline poc_docling_parse \
  --group chart \
  --force

# Run text formatting benchmark
../ParseBench/.venv/bin/python benchmark_runner.py parse \
  --pipeline poc_docling_parse \
  --group text_formatting \
  --force

# Run table benchmark
../ParseBench/.venv/bin/python benchmark_runner.py parse \
  --pipeline poc_docling_parse \
  --group table \
  --force

# Run text content benchmark
../ParseBench/.venv/bin/python benchmark_runner.py parse \
  --pipeline poc_docling_parse \
  --group text_content \
  --force
```

### 3.2 CLI Options
- `--pipeline`: Name of the registered pipeline (`poc_docling_parse`, `poc_cohere_parse`, `poc_llamaparse_parse`).
- `--group`: Target category group (`layout`, `chart`, `table`, `text_content`, `text_formatting`). If omitted, all groups run sequentially.
- `--input-dir`: Path to test dataset (default: `data/parse_test`).
- `--output-dir`: Destination for verdicts and HTML reports (default: `benchmarks_output/parse`).
- `--force`: Ignore cached inference results and re-run live predictions.
- `--max-concurrent`: Number of worker threads (default: `1`).

---

## 4. ExtractBench Execution

ExtractBench evaluates schema-constrained extraction over complex documents of varying length (`short`, `medium`, `long`).

### 4.1 Grounding Evidence (`FieldCitation`)
Each extracted field must trace back to bounding box coordinates on the source PDF:
- **`field_path`**: Dotted JSON property path (e.g. `vendor_name`, `line_items.0.unit_price`).
- **`page`**: 1-indexed page number.
- **`bbox`**: Normalized COCO coordinates `[x, y, width, height]` scaled to `[0.0, 1.0]`.

### 4.2 Running ExtractBench via CLI

Use the ExtractBench virtual environment:

```bash
# Run ExtractBench on Docling pipeline with JSON context
../ExtractBench/.venv/bin/python benchmark_runner.py extract \
  --pipeline poc_docling_extract_json \
  --force

# Run ExtractBench on Cohere pipeline
../ExtractBench/.venv/bin/python benchmark_runner.py extract \
  --pipeline poc_cohere_extract_json \
  --force

# Run the same Docling extraction with TOON context
../ExtractBench/.venv/bin/python benchmark_runner.py extract \
  --pipeline poc_docling_extract_toon \
  --force
```

The runner registers six comparable extraction pipelines: JSON and TOON for
Cohere Parse, LlamaParse, and Docling. `--force` reruns ExtractBench even when a
saved result exists. Add `--force-reparse` only when the backend parser cache
must also be bypassed.

### 4.3 Long Document Timeouts & Headroom
For multi-page financial filings or dense tabular reports (e.g., `real_sm0801_eco_full.pdf`), extraction runs in batch windows. The per-file timeout is configured to `1800.0s` in `benchmark_runner.py` to prevent premature HTTP client cancellation while the parser processes all pages.

---

## 5. Context Format Comparison (JSON vs. TOON)

The platform supports token-optimized serialization via **TOON** (Token-Oriented Object Notation).

To benchmark token savings and field-matching fidelity between standard JSON and TOON:
1. Navigate to the Streamlit UI at `http://localhost:8501`.
2. Select **Extraction Evaluation**.
3. Upload a PDF and schema to inspect:
   - Token reduction percentage (typically 20%–45% fewer tokens).
   - Execution latency comparison.
   - Field-by-field diff matrix.

Alternatively, call the API directly:
```bash
curl -X POST "http://localhost:8000/api/extract/compare-formats" \
  -F "file=@sample.pdf" \
  -F "schema={\"type\":\"object\",\"properties\":{\"invoice_number\":{\"type\":\"string\"}}}" \
  -F "parser=docling"
```

---

## 6. Inspecting Results & Dashboards

Benchmark runs generate comprehensive dashboards and raw metric logs in `rag_app/benchmarks_output/`:

- **HTML Dashboards**:
  - `benchmarks_output/parse/poc_docling_parse/_evaluation_report_dashboard.html`
  - `benchmarks_output/extract/poc_docling_extract_json/_evaluation_report_dashboard.html`
  - `benchmarks_output/parse/_leaderboard.html`
- **Structured CSV Reports**:
  - `_evaluation_results.csv`: Document-level pass rates and latency.
  - `_evaluation_rule_results.csv`: Granular rule-by-rule assertions (Pass/Fail, error details).
- **Langfuse Cloud**:
  - Open `https://cloud.langfuse.com` to trace generation steps, prompt token counts, and reranking latencies.

---

## 7. Troubleshooting & Best Practices

1. **Port 8000 Conflicts**:
   If `rag_backend` fails to bind port 8000, inspect running processes:
   ```bash
   lsof -i :8000
   ```
   Terminate any stale background server processes before starting Docker.

2. **Rate Limits (HTTP 429)**:
   Trial tier LLM APIs (e.g., Cohere) may return rate-limit errors on batch jobs. The extraction engine includes exponential backoff with jitter (`EXTRACTION_BATCH_ATTEMPTS=2`). For large runs, keep `--max-concurrent 1`.

3. **Cache Invalidation**:
   Parsed document blocks are cached under `rag_app/backend/processed_data/<hash>_<parser>_blocks_v<CACHE_VERSION>.json`.
   To force re-parsing, pass `--force` to the CLI or set `force_reparse=true` in API requests.
