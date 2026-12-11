# The AI Templates: RAG Parser Evaluation

This repository is an experimental, full-stack Retrieval-Augmented Generation (RAG) project for comparing how different PDF parsers affect retrieval and answer quality.

The main application lives in [`rag_app/`](rag_app/). It lets a user upload the same PDF through **Cohere Parse**, **LlamaParse**, or **IBM Docling**, stores the resulting chunks and embeddings in PostgreSQL with pgvector, and answers questions through a guarded LangGraph workflow. The repository also contains notebooks and scripts for parser experiments and evaluation.

> **Project status:** this is a strong learning/reference implementation, but it still has several correctness and deployment gaps listed in [Current limitations](#current-limitations-and-known-issues). Review those before treating parser comparisons as valid or deploying the app.

## What the application does

- Uploads and indexes PDF documents with one of three parsing strategies.
- Preserves parser-specific versions of the same document for comparison.
- Cleans and chunks parsed content, including special handling for tables.
- Creates Cohere embeddings and stores them in PostgreSQL/pgvector.
- Retrieves context with hybrid vector and full-text search using Reciprocal Rank Fusion (RRF).
- Reranks candidates with Cohere Rerank before answer generation.
- Routes questions through NeMo Guardrails and a LangGraph planner/retriever/responder graph.
- Keeps optional per-session conversation state in an in-process LangGraph `MemorySaver`.
- Records thumbs-up/down feedback in PostgreSQL.
- Reports retrieval, reranking, generation, and total latency.
- Includes benchmark questions and standalone evaluation scripts/notebooks.

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI :8501]
    UI --> API[FastAPI API :8000]

    subgraph Ingestion
        API --> P{PDF parser}
        P --> CP[Cohere Parse]
        P --> LP[LlamaParse]
        P --> DP[IBM Docling / local CPU]
        CP --> CL[Clean and chunk]
        LP --> CL
        DP --> CL
        CL --> E[Cohere embed-v4.0]
    end

    subgraph Query
        API --> G[NeMo Guardrails]
        G --> PL[LangGraph planner]
        PL -->|technical| R[Hybrid retrieval]
        PL -->|conversational| A[Cohere Chat]
        R --> RR[Cohere Rerank]
        RR --> A
    end

    E --> DB[(PostgreSQL + pgvector)]
    DB --> R
    API --> DB
    A --> UI
```

The three Docker Compose services are:

| Service | Technology | Host port | Purpose |
| --- | --- | ---: | --- |
| `frontend` | Streamlit | `8501` | Upload, document metrics, chat, feedback, and comparison UI |
| `backend` | FastAPI/Uvicorn | `8000` | Ingestion, retrieval, agent orchestration, guardrails, and REST API |
| `postgres` | PostgreSQL 16 + pgvector | `5433` | Document metadata, chunks, vectors, full-text index, and feedback |

## End-to-end flows

### Ingestion

1. The UI sends a PDF, parser name, and optional force flag to `POST /api/ingest`.
2. The backend saves the upload under `rag_app/backend/uploads/`.
3. The file's SHA-256 hash and parser name produce a deterministic document UUID.
4. Previously parsed blocks are reused from `processed_data/` unless force mode is enabled.
5. The selected parser produces normalized text/table blocks:
   - **Cohere Parse:** renders PDF pages to WebP and sends pages to Cohere Parse concurrently.
   - **LlamaParse:** uploads the PDF to LlamaCloud and uses the `agentic_plus` tier.
   - **Docling:** parses locally on CPU with OCR and layout-aware extraction.
6. The cleaner removes repeated headers/footers and normalizes the extracted blocks.
7. The chunker uses an 800-character target and 200-character overlap. Tables remain intact and may absorb short surrounding text for context.
8. Cohere `embed-v4.0` creates document embeddings.
9. The document and chunks are written to PostgreSQL in a transaction-like workflow.
10. The in-memory semantic retrieval cache is cleared so later queries see the new content.

The backend ingestion module also contains loaders for `.txt`, `.html`, `.docx`, and `.pptx`, plus a directory-ingestion CLI. The current HTTP endpoint and Streamlit uploader are PDF-oriented, and the Office loader has an undeclared dependency; see the limitations below.

### Query

1. `POST /api/query` passes the user message through NeMo Guardrails.
2. A LangGraph planner labels it conversational or rewrites it as a search query.
3. Technical questions use hybrid retrieval:
   - pgvector cosine similarity;
   - PostgreSQL English full-text search;
   - RRF to combine both rankings.
4. Cohere Rerank reduces up to 15 candidates to the top 5.
5. Cohere Chat generates the answer and can return citations to retrieved chunks.
6. The API returns the answer, sources, planner status, optional model thinking, and per-stage metrics.

Unfiltered retrieval results are cached in memory. A new query is treated as a hit when its embedding reaches at least `0.85` cosine similarity with a cached query. The cache holds up to 256 entries and is local to one backend process.

### Parser comparison

The backend's `POST /api/compare` runs the same questions against `cohere`, `llamaparse`, and `docling` indexes using the same retrieve/rerank/generate pipeline, then returns per-parser results and average latency.

The current Streamlit comparison tab does not call this endpoint; it makes repeated `/api/query` requests. Because of a filter propagation bug, those UI results are not currently isolated by parser. Use `/api/compare` directly until that issue is fixed.

## Repository layout

```text
.
|-- README.md                          # This project guide
|-- LICENSE                            # MIT license
|-- cohere_parser_rag_exercise_1.ipynb # Root parser-concepts exercise
`-- rag_app/
    |-- docker-compose.yml             # Frontend, backend, and pgvector stack
    |-- README.md                      # Short app-specific quick start
    |-- rag_architecture.png/.drawio   # Architecture diagram sources
    |-- RAG Parser Evaluation.pdf      # Project/report artifact
    |-- backend/
    |   |-- main.py                    # FastAPI app and API routes
    |   |-- Dockerfile
    |   |-- requirements.txt
    |   |-- test_llamaparse.py         # Manual LlamaParse smoke script
    |   `-- app/
    |       |-- config.py              # Models, database, tracing settings
    |       |-- db.py                  # Schema creation and DB connection
    |       |-- models.py              # Pydantic request/response models
    |       |-- agents/                # LangGraph state, graph, and nodes
    |       |-- guardrails/             # NeMo rules and initialization
    |       |-- ingestion/              # Parsers, cleaning, chunking, persistence
    |       `-- services/               # Cohere client, retrieval, reranking, cache
    |-- frontend/
    |   |-- app.py                     # Streamlit UI
    |   |-- Dockerfile
    |   `-- requirements.txt
    |-- notebooks/
    |   |-- cohere_parse_rag.ipynb     # Cohere parser experiment
    |   |-- llamaparse_rag.ipynb       # LlamaParse experiment
    |   |-- pipeline.py                # Standalone in-memory parser/RAG pipeline
    |   |-- numpy_rag.py               # Minimal NumPy similarity-search RAG
    |   |-- eval.py                    # API evaluation with LLM judging
    |   |-- eval_ragas.py              # RAGAS-based comparison experiment
    |   |-- Questions.csv/.md          # Benchmark question set
    |   `-- *_parsed_* / eval_results.json
    |                                      # Checked-in experiment outputs
    `-- docs/                            # Deeper overview, setup, architecture, and runbook
```

## Quick start with Docker

### Prerequisites

- Docker Desktop or Docker Engine with Compose
- A Cohere API key (required for guardrails, embeddings, reranking, generation, and Cohere Parse)
- A LlamaCloud API key only when using LlamaParse
- At least 4-6 GB of memory available to Docker if using Docling

### 1. Configure environment variables

There is currently no checked-in `.env.example`. Create `rag_app/.env` yourself:

```dotenv
COHERE_API_KEY=your-cohere-key
LLAMA_CLOUD_API_KEY=your-llamacloud-key

# Optional observability
LOGFIRE_TOKEN=
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=rag_scale_test

# Optional browser-origin restriction; defaults to * when omitted
ALLOWED_ORIGINS=http://localhost:8501
```

`GROQ_API_KEY` is passed by Docker Compose but is not used by the current Python code.

### 2. Start the stack

```bash
cd rag_app
docker compose up --build
```

The first backend build can take a while because Docling installs large ML dependencies. Docling may also download model assets the first time it is used.

### 3. Open and verify

- Streamlit: <http://localhost:8501>
- FastAPI interactive docs: <http://localhost:8000/docs>
- Liveness: <http://localhost:8000/health>
- Dependency readiness: <http://localhost:8000/ready>

Expected liveness response:

```json
{"status":"ok"}
```

Readiness returns HTTP 200 only when PostgreSQL, Cohere, and the guardrail singleton are all available; otherwise it returns HTTP 503 with individual check results.

### Useful Docker commands

```bash
# Run in the background
docker compose up --build -d

# Follow backend logs
docker compose logs -f backend

# Stop the stack
docker compose down

# Rebuild only the backend after dependency changes
docker compose build backend
docker compose up -d backend
```

PostgreSQL data is a bind mount at `rag_app/postgres_data/`. `docker compose down -v` does **not** remove this directory. Uploaded PDFs are stored in `rag_app/backend/uploads/`; both locations are ignored by Git.

## Using the app

1. Open the Streamlit UI.
2. In the sidebar, upload a PDF and select a parser.
3. To compare parsers, ingest the same PDF once with each parser.
4. View indexed documents and chunk/latency metadata in **Documents & Metrics**.
5. Ask document questions in **Query**.
6. Submit thumbs-up/down feedback beneath an answer.
7. For an accurate parser-isolated comparison in the current code, call `/api/compare` directly rather than using the Streamlit comparison tab.

Example API calls:

```bash
# Ingest with Cohere Parse
curl -X POST http://localhost:8000/api/ingest \
  -F "file=@report.pdf" \
  -F "parser=cohere" \
  -F "force=false"

# Query the knowledge base
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What was total revenue?","session_id":"demo-session"}'

# Compare all three parser indexes
curl -X POST http://localhost:8000/api/compare \
  -H "Content-Type: application/json" \
  -d '{"questions":["What was total revenue?","What are the main risks?"]}'
```

On PowerShell, use `curl.exe` for the examples above because `curl` may resolve to `Invoke-WebRequest` in older PowerShell versions.

## API reference

| Method | Route | Purpose | Notes |
| --- | --- | --- | --- |
| `GET` | `/health` | Process liveness | Does not check dependencies |
| `GET` | `/ready` | Dependency readiness | Checks PostgreSQL, Cohere, and guardrails |
| `GET` | `/api/documents` | List indexed documents | Includes parser, status, chunk count, parse time, and configuration |
| `POST` | `/api/ingest` | Upload and index a PDF | Multipart; `parser` is `cohere`, `llamaparse`, or `docling`; limited to 5/minute/IP |
| `POST` | `/api/query` | Guarded agentic question answering | JSON request; limited to 20/minute/IP |
| `POST` | `/api/compare` | Stateless three-parser comparison | Always attempts all three parsers; no rate-limit decorator |
| `POST` | `/api/feedback` | Store a rating | `rating` must be `0` or `1` |
| `GET` | `/api/cache/stats` | Inspect semantic cache statistics | Returns entries, hits, misses, threshold, and hit rate |

`POST /api/query` accepts this shape:

```json
{
  "question": "What changed year over year?",
  "parser": "cohere",
  "doc_id": null,
  "filename": null,
  "session_id": "stable-conversation-id"
}
```

The filter fields are defined by the API model but are not currently propagated into the LangGraph state. See [Current limitations](#current-limitations-and-known-issues).

## Database model

The backend creates the schema automatically; there is no migration framework yet.

- `documents`: one row per `(content_hash, parser)` with filename, parser, ingestion status, chunk count, parse time, configuration, and a safe `rag://` file URI.
- `chunks`: extracted content, parser metadata, a Cohere vector, and a generated English `tsvector`. It has HNSW vector, GIN full-text, and document-ID indexes.
- `feedback`: question, answer, optional session ID, binary rating, and creation timestamp.

Document identity is deterministic: SHA-256 content hash + parser name -> UUIDv5. Re-ingesting identical content with the same parser is therefore idempotent unless `force=true`.

## Configuration

The primary settings are in `rag_app/backend/app/config.py`:

| Setting | Current value/default |
| --- | --- |
| Chat model | `command-a-plus-05-2026` |
| Embedding model | `embed-v4.0` |
| Rerank model | `rerank-english-v3.0` |
| Chunk size / overlap | `800` / `200` characters |
| Retrieval candidates / reranked chunks | `15` / `5` |
| Local database URL | `postgresql://rag_user:rag_password@localhost:5433/rag_db` |
| Container database URL | `postgresql://rag_user:rag_password@postgres:5432/rag_db` |
| Frontend API URL | Local: `http://localhost:8000/api`; Compose: `http://backend:8000/api` |

Optional integrations:

- **Logfire:** enabled only when `LOGFIRE_TOKEN` is provided.
- **LangSmith:** environment variables are configured by the backend, with tracing currently defaulting to `true`. Set `LANGSMITH_TRACING=false` if it is not wanted.
- **CORS:** defaults to `*`; use comma-separated `ALLOWED_ORIGINS` outside local development.

## Local development without Docker

The most reliable workflow is to keep PostgreSQL in Docker and run the Python services locally.

```bash
cd rag_app
docker compose up -d postgres

cd backend
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

In another terminal:

```bash
cd rag_app/frontend
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
streamlit run app.py
```

When the backend runs on the host, its default database URL already targets host port `5433`. Put API keys in `rag_app/.env`; `config.py` searches that location before the current working directory.

## Notebooks and evaluation tools

There are two related experimentation paths:

1. `cohere_parser_rag_exercise_1.ipynb` at the repository root is a parser-concepts exercise.
2. `rag_app/notebooks/` contains parser-specific walkthroughs, a reusable in-memory pipeline, saved parsed output, benchmark questions, and evaluation scripts.

The evaluation scripts assume the backend is running:

```bash
cd rag_app/notebooks
pip install -r requirements.txt
python eval.py
```

`eval.py` calls `/api/query` and uses a Cohere model as a relevance/faithfulness judge. `eval_ragas.py` is an additional RAGAS experiment, but its required RAGAS/LangChain packages are not declared in `notebooks/requirements.txt`.

## Current limitations and known issues

These findings come from the current implementation, not only from the existing prose docs:

1. **Parser/document filters are ignored by the agentic query path.** `QueryRequest` accepts `parser`, `doc_id`, and `filename`, but `main.py` does not add them to the LangGraph input and the retriever does not receive them. This affects both the Query filters and the Streamlit parser comparison.
2. **The Streamlit comparison is not currently a fair parser comparison.** It calls `/api/query` for each parser instead of `/api/compare`, and the filter issue above means each request searches the combined index.
3. **Streamlit does not send a stable `session_id`.** The backend creates a new UUID for each call, so LangGraph's `MemorySaver` does not provide cross-turn memory in the UI. The UI displays local history, but that history is not included in API requests.
4. **Conversation memory and the semantic cache are process-local.** Both disappear on restart and are not shared across multiple backend workers/replicas.
5. **Docker database overrides are inconsistent.** Compose allows custom `POSTGRES_USER`, `POSTGRES_PASSWORD`, and `POSTGRES_DB`, while the backend container URL is hard-coded to the defaults. Changing only the Postgres variables will break backend connectivity.
6. **The Office loader dependency is missing.** `office.py` imports `unstructured`, but `backend/requirements.txt` does not declare it. The web UI accepts only PDFs, so this is mainly relevant to the directory-ingestion CLI.
7. **Some direct imports are only transitively installed.** For example, the Cohere parser imports `requests`, but the backend requirements do not list it explicitly.
8. **Docling is configured with `OcrMacOptions` while the production image is Linux-based.** This may fail or behave unexpectedly in Docker and should be replaced with a platform-appropriate OCR configuration.
9. **Parsed-block caches are not persisted by Compose.** `processed_data/` is created inside the backend container and is not mounted, so it is lost when the container is recreated. Uploads and PostgreSQL data are mounted.
10. **Schema management uses startup SQL rather than migrations.** Existing `documents`/`chunks` tables cause `ensure_schema` to return early after ensuring only the feedback table, so later column/index changes are not migrated.
11. **The test coverage is minimal.** `backend/test_llamaparse.py` is a manual integration script with a default local file path, not an isolated automated test suite.
12. **Error handling can hide retrieval failures.** `search_enterprise_knowledge` catches database/search exceptions and returns an empty list, which can look like “no relevant context” rather than an infrastructure error.
13. **Security defaults are development-oriented.** CORS defaults to all origins, uploads keep the client-supplied filename, there is no authentication, and API rate limits are in-process/IP-based.
14. **Uploads are local files.** They are unsuitable for horizontally scaled or ephemeral deployments without object storage.

## Troubleshooting

### Backend exits during startup

Guardrails intentionally fail fast. Confirm `COHERE_API_KEY` is set and valid, inspect `docker compose logs backend`, and verify the configured Cohere chat model is available to the account.

### `/ready` returns 503

Read the Boolean fields in the response. Common causes are PostgreSQL still starting, a missing/invalid Cohere key, or guardrail initialization failure.

### PostgreSQL connection refused

- From the host, PostgreSQL is exposed on `localhost:5433`.
- From the Compose backend, the hostname is `postgres` and the port is `5432`.
- Check that host port `5433` is free and avoid overriding only one side of the database credentials.

### Docling is slow or runs out of memory

The first use initializes local models on CPU. Allocate more Docker memory and avoid concurrent Docling ingestion. The code serializes converter initialization, but parsing itself is still expensive.

### A document does not reparse

Identical content/parser pairs are deduplicated by hash. Enable **Force Re-parse** in Streamlit or send `force=true` to `/api/ingest`.

### UI cannot reach the API

Inside Compose, `API_BASE_URL` must use `http://backend:8000/api`. When running Streamlit directly on the host, its default `http://localhost:8000/api` is correct.

## Further documentation

The `rag_app/docs/` directory contains focused guides:

- `01-project-overview.md` - goals and feature summary
- `02-architecture.md` - architectural decisions
- `03-setup-guide.md` - short setup guide
- `04-module-walkthrough.md` - important modules
- `05-onboarding-plan.md` - suggested learning path
- `06-glossary-runbook.md` - terminology and operations
- `rag.md`, `cohere_parse.md`, `llama-parse.md` - background material

Where those documents disagree with the code, this root README describes the current observed implementation.

## License

MIT License. See [`LICENSE`](LICENSE).
