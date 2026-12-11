# Glossary & Runbook

## Glossary

- **RAG (Retrieval-Augmented Generation)**: Supplying LLMs with external knowledge (PDF chunks) to answer questions accurately.
- **LangGraph**: A library for building stateful, multi-actor applications with LLMs. We use it to build our reasoning agent.
- **NeMo Guardrails**: An open-source toolkit by Nvidia to add programmable safety rails to LLM conversations (prevents jailbreaks, enforces topic).
- **pgvector**: An open-source vector similarity search extension for PostgreSQL. We use it to store and search document embeddings.
- **Docling**: An IBM document parsing model that runs locally to extract layout-aware data from PDFs.
- **LlamaParse**: A cloud API by LlamaIndex specifically tuned for complex document parsing.
- **Logfire**: An observability tool by Pydantic used for tracing and structured logging across the application.

## Runbook: Commands Cheatsheet

### Docker
- **Build and start all services**: `docker compose up --build -d`
- **View logs for backend**: `docker compose logs -f backend`
- **Stop all services**: `docker compose down`
- **Wipe database completely**: `docker compose down -v` (Destroys the `postgres_data` volume)

### Local Development (Without Docker)
If you need to run the backend locally for debugging:
1. Ensure Postgres is running (e.g., via Docker `docker compose up -d postgres`).
2. `cd backend`
3. `pip install -r requirements.txt`
4. `uvicorn main:app --reload`

## Incident Response / Rollbacks

- **Symptom**: Out of Memory (OOM) crashes in the `backend` container.
  - **Cause**: Docling requires heavy memory allocation to load PyTorch models.
  - **Action**: Increase Docker memory limits (Dashboard > Resources) to at least 4-6GB.
- **Symptom**: `Security Blocker: Guardrails failed to start`
  - **Cause**: The NeMo Guardrails configuration is invalid, or the Cohere API key is missing/revoked.
  - **Action**: Check `.env` for valid keys.
- **Rollback**: If a bad deployment occurs on a VPS, SSH into the machine, checkout the previous git commit, and run `docker compose up --build -d`. (Note: Database rollbacks are manual since Alembic is not yet implemented).
