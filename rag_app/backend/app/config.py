import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables (try parent dir first, then current)
env_path = Path(__file__).resolve().parent.parent.parent / ".env"
if env_path.exists():
    load_dotenv(env_path)
else:
    load_dotenv()

class Settings:
    # --- COHERE ---
    COHERE_API_KEY = os.getenv("COHERE_API_KEY")
    COHERE_CHAT_MODEL = "command-a-plus-05-2026"
    COHERE_EXTRACTION_MODEL = "command-r-plus-08-2024"
    COHERE_EMBED_MODEL = "embed-v4.0"
    COHERE_RERANK_MODEL = "rerank-english-v3.0"

    # --- LLAMACLOUD ---
    LLAMA_CLOUD_API_KEY = os.getenv("LLAMA_CLOUD_API_KEY")

    # --- VECTOR DB (PGVECTOR) ---
    PG_CONN_STRING = os.getenv("PG_CONN_STRING", "postgresql://rag_user:rag_password@localhost:5433/rag_db")
    PG_TABLE_NAME = "enterprise_rag"

    # --- OBSERVABILITY (LangSmith) ---
    LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "true")
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "rag_scale_test")
    LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

    # --- OBSERVABILITY (Langfuse) ---
    LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
    LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
    LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

# Apply LangChain environment variables for automatic tracing
os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGSMITH_TRACING", "true")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGSMITH_API_KEY", "")
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "rag_scale_test")
os.environ["LANGCHAIN_ENDPOINT"] = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

settings = Settings()
