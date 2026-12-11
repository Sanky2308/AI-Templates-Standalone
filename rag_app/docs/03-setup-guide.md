# Setup Guide

This guide covers how to run the RAG Parser Evaluation App locally from scratch.

## Prerequisites
- **Docker** and **Docker Compose** installed.
- API Keys for the required services:
  - **Cohere API Key** (Mandatory for Embeddings and Chat)
  - **LlamaCloud API Key** (Optional, required only if testing LlamaParse)
  - **Logfire Token** (Optional, for tracing)

## 1. Environment Configuration
Clone the repository and set up your environment variables by copying the example file:

```bash
cd rag_app
cp .env.example .env
```
Open `.env` in your text editor and fill in your actual API keys.

## 2. Start the Services
The project uses Docker Compose to orchestrate the FastAPI backend, Streamlit frontend, and Postgres database.

```bash
docker compose up --build
```
*Note: The first build will take several minutes as it downloads large dependencies like PyTorch (for Docling) and sets up the Python environment.*

## 3. Verify Setup
Once the containers are running, verify the backend health probes:

```bash
curl http://localhost:8000/health
# Expected: {"status": "ok"}

curl http://localhost:8000/ready
# Expected: {"ready": true, "postgres": true, "cohere": true, "guardrails": true}
```

You can now access the frontend at: **http://localhost:8501**

## Common Errors & Troubleshooting

- **`Security Blocker: Guardrails failed to start`**:
  If the backend crashes on startup with this error, it means `nemoguardrails` could not initialize. Ensure you have enough memory allocated to Docker (minimum 4GB) and that your Cohere API key is valid.
  
- **Docling Initialization Hangs / Crashes**:
  Docling pulls HuggingFace models on first run. If your network is slow, it might timeout. Ensure your Docker engine has sufficient RAM.

- **Postgres Connection Refused**:
  Ensure port `5433` is not occupied on your host machine. The `docker-compose.yml` maps Postgres to `5433:5432`.
