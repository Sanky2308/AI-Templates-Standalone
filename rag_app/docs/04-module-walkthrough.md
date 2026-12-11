# Module Walkthrough

This section breaks down the core components of the `rag_app` and explains how they interact.

## 1. `backend/main.py`
**Responsibility**: The primary entry point for the FastAPI backend.
**Key Features**:
- Initializes the FastAPI app and configures `SlowAPI` for rate limiting (e.g., 5 requests/min for ingestion).
- Loads NeMo Guardrails on startup (fails fast if initialization fails).
- Defines the REST API endpoints: `/api/ingest`, `/api/query`, `/api/compare`, `/api/feedback`.
- Wires the API layer to the LangGraph agents and Ingestion processors.

## 2. `backend/app/ingestion/loaders/pdf.py`
**Responsibility**: Parsing PDF documents into standardized text and metadata blocks.
**Key Features**:
- Implements the `ParserProtocol` and `Block` schema for strict type adherence.
- Contains three concrete strategies:
  - `CohereParseParser`: Uses Cohere's v5 Parse API. Implements thread-safe retries and backoff.
  - `LlamaParseParser`: Uses LlamaCloud API.
  - `DoclingParser`: Local parsing using IBM Docling on CPU. Secured by a `threading.Lock()` to prevent OOM errors from parallel model loading.

## 3. `backend/app/ingestion/processor.py`
**Responsibility**: Orchestrates the ingestion pipeline.
**Flow**: Takes an uploaded file → routes it to the selected parser (`pdf.py`) → chunks the text using Langchain → generates embeddings via Cohere → saves to Postgres via `pgvector`.
**Gotchas**: Unhandled exceptions here are raised directly to `main.py`, which translates them into HTTP 500s.

## 4. `backend/app/agents/graph.py`
**Responsibility**: Defines the reasoning engine using LangGraph.
**Flow**: A state machine that plans the query, retrieves context from Postgres, and generates an answer. If context is missing, it can loop back.

## 5. `frontend/app.py`
**Responsibility**: Streamlit user interface.
**Key Features**:
- Two main tabs: Chat (for agentic querying) and Compare (side-by-side parser evaluation).
- State management for conversation history and metrics display.
- Communicates exclusively via HTTP requests to `backend/main.py`.
