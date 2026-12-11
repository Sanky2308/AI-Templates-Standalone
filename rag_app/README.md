# Production RAG Pipeline App

A modular architecture for a Production RAG Pipeline, composed of a **FastAPI Backend** and a **Streamlit Frontend**.

## Prerequisites

- Docker and Docker Compose installed
- Cohere API Key
- LlamaCloud API Key (if using LlamaParse)

## Setup and Run

1. From the repository root, enter `rag_app` and copy the environment template.

   ```powershell
   cd rag_app
   Copy-Item .env.example .env
   ```

   On macOS or Linux, use `cp .env.example .env` from the same directory. Open `.env` and enter your Cohere API key. Set `LLAMA_CLOUD_API_KEY` to use LlamaParse and `GROQ_API_KEY` to use Groq extraction. Leave unused service keys blank.

2. Start the application with Docker Compose.

   ```bash
   docker compose up --build
   ```

3. **Access the App**:
   - Streamlit Frontend: http://localhost:8501
   - FastAPI Backend Docs: http://localhost:8000/docs

## Architecture

- **`backend/`**: A FastAPI service wrapping the RAG pipeline. It handles document chunking, embedding, querying, and parser comparison. Extracted metadata and indexes are saved in `backend/output`.
- **`frontend/`**: A Streamlit application providing an interactive chat interface, document ingestion controls, and comparison report viewing.
- **`benchmark_runner.py`**: Unified benchmark runner executing ParseBench and ExtractBench against the local RAG backend.
- **`docs/`**: Comprehensive guides, architecture documents, runbooks, and benchmark documentation.

## Benchmarking & Evaluation

The app supports comprehensive parsing and extraction benchmarking using **ParseBench** (evaluating layout, charts, tables, text content, and formatting) and **ExtractBench** (evaluating schema-guided structured extraction and bounding box citations).

For detailed setup, CLI commands, and metric definitions, see the [Benchmark User Guide](docs/07-benchmark-user-guide.md).

