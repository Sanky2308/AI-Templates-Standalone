# Architecture & Design

## System Overview
The application follows a client-server architecture. A Streamlit frontend interacts with a FastAPI backend via REST. The backend orchestrates three main workflows: Ingestion, Agentic Querying, and Parser Comparison. Data is persisted in PostgreSQL using the `pgvector` extension.

## System Diagram

```mermaid
graph TD
    UI[Streamlit Frontend] -->|REST API| API[FastAPI Backend]
    
    subgraph Backend [Backend Service]
        API --> Guard[NeMo Guardrails]
        Guard -->|Blocks| Blocked[Reject Request]
        Guard -->|Passes| Agent[LangGraph Agent]
        
        Agent --> Planner[Planner Node]
        Agent --> Retriever[Retriever Node]
        Agent --> Responder[Responder Node]
        
        API --> Ingest[Ingestion Pipeline]
        Ingest --> Parsers[PDF Parsers: Cohere / LlamaParse / Docling]
        Parsers --> Embed[Cohere Embeddings]
    end
    
    subgraph Data [Persistence]
        Embed --> PG[(Postgres + pgvector)]
        Retriever --> PG
        API -->|Feedback & Cache| PG
    end
    
    subgraph External [External Services]
        Parsers -.-> CohereAPI[Cohere API]
        Parsers -.-> LlamaCloud[LlamaCloud API]
        Responder -.-> CohereChat[Cohere Chat API]
    end
```

## Key Design Decisions

1. **Parser Protocol & TypedDict**: To standardize the outputs of radically different parsing engines (Cohere, LlamaParse, Docling), all parsers implement a common `ParserProtocol` and return a standard `Block` schema (type, content, bbox, etc.).
2. **LangGraph State Machine**: Instead of a simple linear LangChain, the query engine uses LangGraph to allow for looping (e.g., retrieving more documents if the initial context is insufficient) and robust state tracking across turns.
3. **NeMo Guardrails as a Gate**: Security checks are decoupled from the LLM logic. Guardrails run *before* the LangGraph agent is invoked. If the prompt is malicious, the request is short-circuited early, saving LLM tokens and latency.
4. **Local vs Cloud Parsing**: The architecture supports both API-based parsing (Cohere/LlamaParse) and local, on-device parsing (Docling running on CPU) for sensitive documents that cannot leave the VPC.

## Known Issues / Tech Debt
- The `Docling` parser loads massive PyTorch models into CPU memory. Concurrent ingestion requests can easily cause Out-Of-Memory (OOM) kills on small instances. We have placed a `threading.Lock()` around Docling initialization, but long-term, parsing should be offloaded to an asynchronous task queue (e.g., Celery + Redis).
