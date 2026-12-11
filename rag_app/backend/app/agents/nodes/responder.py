import time
import logfire
from app.agents.state import AgentState
from app.config import settings
from app.services.llm import get_client


def generate_node(state: AgentState):
    """
    Synthesizes a response using both Documentation Context AND Conversation History.
    """
    query = state["current_query"]

    history = []
    for msg in state["messages"][:-1]:
        role = "user" if msg["role"] == "user" else "assistant"
        history.append({"role": role, "content": msg["content"]})

    user_msg = state["messages"][-1]["content"] if state["messages"] else ""

    if query == "CONVERSATIONAL":
        logfire.info("Generating conversational response using memory.")
        messages = history + [{"role": "user", "content": user_msg}]
        documents = []
    else:
        logfire.info("Generating technical RAG response.")
        messages = history + [{"role": "user", "content": user_msg}]
        documents = [{"data": {"id": str(i), "snippet": doc["content"]}} for i, doc in enumerate(state["documents"])]

    with logfire.span("✍️ LLM Synthesis"):
        kwargs = {
            "model": settings.COHERE_CHAT_MODEL,
            "messages": messages,
            "temperature": 0.1,
        }
        if documents:
            kwargs["documents"] = documents

        t0 = time.perf_counter()
        response = get_client().chat(**kwargs)
        generation_time = round(time.perf_counter() - t0, 3)

        content = "No text response generated."
        thinking_text = None
        for item in response.message.content:
            if hasattr(item, "type"):
                if item.type == "thinking" and hasattr(item, "thinking"):
                    thinking_text = item.thinking
                elif item.type == "text" and hasattr(item, "text"):
                    content = item.text

        extracted_sources = []
        # Optionally add citations if documents exist
        if getattr(response.message, "citations", None) and documents:
            sorted_citations = sorted(response.message.citations, key=lambda c: c.start, reverse=True)
            for citation in sorted_citations:
                source_ids = [source.id.split(":")[-1] for source in citation.sources]
                citation_text = f"[{','.join(source_ids)}]"
                content = content[:citation.end] + citation_text + content[citation.end:]
                
                for source in citation.sources:
                    s_id = source.id.split(":")[-1]
                    idx = int(s_id)
                    original_doc = state["documents"][idx]
                    if not any(s["id"] == s_id for s in extracted_sources):
                        extracted_sources.append({
                            "id": s_id,
                            "source": original_doc["source"],
                            "snippet": original_doc["content"]
                        })

        logfire.info(f"✅ Response synthesised via LLM in {generation_time}s.")

        # Merge generation time with retrieval stage metrics
        existing_metrics = state.get("stage_metrics") or {}
        merged_metrics = {
            **existing_metrics,
            "generation_time_s": generation_time,
            "total_time_s": round(
                existing_metrics.get("retrieval_time_s", 0)
                + existing_metrics.get("rerank_time_s", 0)
                + generation_time,
                3,
            ),
        }

        return {
            "final_answer": content,
            "thinking": thinking_text,
            "status": "Response generated.",
            "plan": state["plan"],
            "messages": [{"role": "assistant", "content": content}],
            "sources": extracted_sources,
            "stage_metrics": merged_metrics,
        }
