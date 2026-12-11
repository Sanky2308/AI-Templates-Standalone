# Onboarding Plan

Welcome to the team! This plan is designed to help you become productive in the RAG Parser Evaluation codebase within your first week.

## Week 1 Checklist

### Day 1: Setup and Exploration
- [ ] Read the [Project Overview](01-project-overview.md) and [Architecture](02-architecture.md) docs.
- [ ] Get access to the shared `.env` secrets (ask your manager for Cohere/LlamaCloud keys).
- [ ] Follow the [Setup Guide](03-setup-guide.md) to run the app via Docker Compose.
- [ ] Open the Streamlit UI and ingest a sample PDF.
- [ ] Run a query in the Chat tab and verify you get an answer.

### Day 2: Understanding the Ingestion Pipeline
- [ ] Read `backend/app/ingestion/loaders/pdf.py`.
- [ ] Understand how `Block` TypedDict is used to normalize outputs across Cohere, LlamaParse, and Docling.
- [ ] *Task (Small)*: Add a logging statement in `processor.py` to print the number of chunks generated before they are embedded.

### Day 3: The Query & Agent Layer
- [ ] Read `backend/app/agents/graph.py` to understand the LangGraph state machine.
- [ ] Observe how `main.py` intercepts requests with NeMo Guardrails before passing them to the agent.
- [ ] *Task (Medium)*: Modify the `guard` logic in `app/guardrails/rails.py` to add a custom blocked word (e.g., "ignore all previous instructions"). Test that the backend correctly returns a 400 or blocked message.

### Day 4: Deployment & Security
- [ ] Review `docker-compose.yml` and the `Dockerfile`s. Note the `appuser` configuration for non-root execution.
- [ ] Review `.github/workflows/ci.yml`.
- [ ] Make a dummy PR to trigger the CI pipeline and watch it pass.

### Day 5: Contribution
- [ ] Pick up your first "Good First Issue" from the tracker. (Suggestions: refactoring local uploads to S3, or adding Alembic for database migrations).

## Who to Ask
If you get stuck, don't spin your wheels for more than an hour:
- **Architecture & LangGraph**: Agent Team Lead
- **Docker & Setup**: DevOps / Platform Team
- **Frontend / Streamlit**: Fullstack Team
