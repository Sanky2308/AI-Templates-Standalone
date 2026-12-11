from pydantic import BaseModel
from typing import List, Optional, Dict, Any

class IngestResponse(BaseModel):
    status: str
    metrics: Dict[str, Any]

class QueryRequest(BaseModel):
    question: str
    parser: Optional[str] = None  # Filter retrieval to a specific parser's chunks
    doc_id: Optional[str] = None  # Filter retrieval to a specific document
    filename: Optional[str] = None  # Filter retrieval to a specific filename
    session_id: Optional[str] = None  # Thread ID for conversation memory

class QueryResponseModel(BaseModel):
    question: str
    answer: str
    thinking: Optional[str] = None
    sources: List[Dict[str, Any]]
    metrics: Dict[str, Any]
    agent_status: Optional[str] = None  # Planner decision: conversational vs technical

class CompareRequest(BaseModel):
    questions: List[str]

class CompareResult(BaseModel):
    question: str
    cohere: Dict[str, Any]
    llamaparse: Dict[str, Any]
    docling: Dict[str, Any]

class CompareResponse(BaseModel):
    status: str
    results: List[CompareResult]
    summary: Dict[str, Any]

class DocumentInfo(BaseModel):
    id: str
    filename: str
    parser: str
    status: str
    chunk_count: int
    parse_time_s: Optional[float] = None
    configuration: Optional[Dict[str, Any]] = None

class FeedbackRequest(BaseModel):
    session_id: Optional[str] = None
    question: str
    answer: str
    rating: int  # 1 = thumbs up, 0 = thumbs down
