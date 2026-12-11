from typing import TypedDict, List, Annotated, Optional
import operator


class AgentState(TypedDict):
    # Using Annotated with operator.add ensures that messages 
    # are appended to the history rather than replaced.
    messages: Annotated[List[dict], operator.add]
    current_query: str
    documents: List[dict]
    plan: List[str]
    status: str
    final_answer: str
    thinking: str
    metadata_filter: dict
    parser: str
    doc_id: str
    filename: str
    sources: List[dict]
    stage_metrics: dict  # Per-stage latency breakdown from retriever + responder
