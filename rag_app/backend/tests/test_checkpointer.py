import os
os.environ.setdefault("COHERE_API_KEY", "test-key")

from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from app.config import settings

class State(TypedDict):
    messages: str

def dummy_node(state: State):
    return {"messages": "hi"}

import uuid

def test_checkpointer_persists_across_instances(pg_conn):
    """Simulated restart: two savers on fresh connections, same thread."""
    thread_id = str(uuid.uuid4())
    
    builder = StateGraph(State)
    builder.add_node("n", dummy_node)
    builder.add_edge(START, "n")
    builder.add_edge("n", END)
    
    with PostgresSaver.from_conn_string(settings.PG_CONN_STRING) as saver:
        saver.setup()
        graph = builder.compile(checkpointer=saver)
        config = {"configurable": {"thread_id": thread_id}}
        graph.invoke({"messages": "hello"}, config)
        
    with PostgresSaver.from_conn_string(settings.PG_CONN_STRING) as saver2:
        graph2 = builder.compile(checkpointer=saver2)
        state = graph2.get_state(config)
        
    assert state is not None
    assert state.values["messages"] == "hi"
