import streamlit as st
import requests
import json
import os
import pandas as pd
import time

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000/api")

DEFAULT_EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": ["string", "null"], "description": "Invoice identifier"},
        "invoice_date": {"type": ["string", "null"], "description": "Invoice date"},
        "vendor": {"type": ["string", "null"], "description": "Vendor or supplier name"},
        "line_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "description": {"type": ["string", "null"]},
                    "quantity": {"type": ["number", "null"]},
                    "amount": {"type": ["number", "null"]},
                },
                "required": ["description", "quantity", "amount"],
            },
        },
        "total": {"type": ["number", "null"], "description": "Final invoice total"},
    },
    "required": ["invoice_number", "invoice_date", "vendor", "line_items", "total"],
}

st.set_page_config(
    page_title="POC - Parser Evaluation",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Dark theme overrides */
    .stApp { background-color: #0e1117; }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1a1f2e 0%, #0e1117 100%);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 20px;
        margin: 8px 0;
    }
    .metric-card h3 { color: #a0aec0; font-size: 0.85rem; margin: 0; }
    .metric-card .value { color: #e2e8f0; font-size: 1.8rem; font-weight: 700; }
    
    /* Parser badges */
    .badge-cohere {
        background: #2563eb; color: white; padding: 4px 12px;
        border-radius: 20px; font-size: 0.75rem; font-weight: 600;
    }
    .badge-llama {
        background: #7c3aed; color: white; padding: 4px 12px;
        border-radius: 20px; font-size: 0.75rem; font-weight: 600;
    }
    .badge-docling {
        background: #059669; color: white; padding: 4px 12px;
        border-radius: 20px; font-size: 0.75rem; font-weight: 600;
    }
    
    /* Comparison result cards */
    .answer-card {
        background: #1a1f2e;
        border-radius: 10px;
        padding: 16px;
        border-left: 4px solid;
        margin-bottom: 12px;
    }
    .answer-cohere { border-left-color: #2563eb; }
    .answer-llama { border-left-color: #7c3aed; }
    .answer-docling { border-left-color: #059669; }
    
    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #1a1f2e;
        border-radius: 8px;
        padding: 8px 20px;
        color: #a0aec0;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2563eb !important;
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
header_title, header_action = st.columns([4, 1])
with header_title:
    st.markdown("# 🔬 POC - Parser Evaluation")
    st.markdown("Compare **Cohere Parse** vs **LlamaParse** vs **IBM Docling** — same document, same pipeline, fair metrics.")
with header_action:
    st.markdown("<div style='margin-top: 12px;'></div>", unsafe_allow_html=True)
    st.button(
        "Logout",
        key="logout_button",
        width="stretch",
        help="Visual placeholder; authentication is not connected.",
    )


# ── Helper functions ──────────────────────────────────────────────────────────

def fetch_documents():
    """Fetch list of ingested documents."""
    try:
        resp = requests.get(f"{API_BASE_URL}/documents", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"Failed to fetch documents: {e}")
        return []


def fetch_benchmark_runs():
    """Fetch completed ExtractBench summaries without exposing filesystem paths."""
    try:
        resp = requests.get(f"{API_BASE_URL}/benchmarks/runs", timeout=15)
        resp.raise_for_status()
        return resp.json().get("runs", [])
    except Exception as e:
        st.error(f"Failed to load benchmark reports: {e}")
        return []


def fetch_benchmark_run(run_id):
    """Fetch one full report using its opaque backend identifier."""
    try:
        resp = requests.get(f"{API_BASE_URL}/benchmarks/runs/{run_id}", timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"Failed to load the selected benchmark report: {e}")
        return None


def display_extraction_run(label, run):
    """Render one side of the JSON/TOON comparison."""
    st.markdown(f"#### {label}")
    metrics = run.get("metrics", {})
    mcols = st.columns(4)
    mcols[0].metric("Input tokens", metrics.get("input_tokens", "—"))
    mcols[1].metric("Total time", f"{metrics.get('total_time_s', '—')}s")
    mcols[2].metric("Batches", metrics.get("batch_count", "—"))
    mcols[3].metric("Schema valid", "Yes" if metrics.get("schema_valid") else "No")
    if "citation_coverage" in metrics:
        st.caption(
            f"Citation coverage: {metrics.get('citation_coverage', 0):.1%} · "
            f"Bounding-box coverage: {metrics.get('bbox_coverage', 0):.1%} · "
            f"Dropped citations: {metrics.get('orphan_citations_dropped', 0)}"
        )
    if run.get("warnings"):
        for warning in run["warnings"]:
            st.warning(warning)
    st.json(run.get("data", {}), expanded=True)
    st.download_button(
        f"Download {label} result",
        json.dumps(run.get("data", {}), ensure_ascii=False, indent=2),
        file_name=f"extraction-{label.lower()}.json",
        mime="application/json",
        key=f"download_{label.lower()}",
    )
    citations = run.get("field_citations", [])
    if citations:
        evidence_rows = []
        for citation in citations:
            evidence_rows.append(
                {
                    "Field": citation.get("field_path"),
                    "Page": citation.get("page"),
                    "Block": citation.get("block_id"),
                    "Bounding box": json.dumps(citation.get("bbox")) if citation.get("bbox") else "Page only",
                    "Box level": citation.get("bbox_level", "unavailable"),
                    "Evidence check": citation.get("evidence_verification", "—"),
                }
            )
        with st.expander(f"{label} evidence ({len(evidence_rows)})"):
            st.dataframe(pd.DataFrame(evidence_rows), width="stretch", hide_index=True)
    else:
        st.caption("No field evidence was returned.")

def load_benchmark_questions():
    """Load benchmark questions from CSV."""
    csv_path = os.path.join(os.path.dirname(__file__), "../notebooks/Questions.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        # Handle cases where 'answerable' might not exist, default to True
        if 'answerable' in df.columns:
            df = df[df['answerable'].astype(str).str.lower() == 'true']
        return df.to_dict('records')
    return []


def render_metric(label, value, unit=""):
    """Render a styled metric card."""
    display = f"{value}{unit}" if value is not None else "—"
    st.markdown(f"""
    <div class="metric-card">
        <h3>{label}</h3>
        <div class="value">{display}</div>
    </div>
    """, unsafe_allow_html=True)


# ── Sidebar: Ingestion ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📄 Document Ingestion")
    
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
    parser = st.selectbox(
        "Parser",
        ["cohere", "llamaparse", "docling"],
        format_func=lambda x: {"cohere": "Cohere Parse", "llamaparse": "LlamaParse", "docling": "IBM Docling"}.get(x, x),
        key="ingest_parser",
    )
    
    force_reparse = st.checkbox("Force Re-parse (Overwrite existing)", value=False)
    
    if st.button("🚀 Ingest Document", width="stretch", type="primary"):
        if uploaded_file is not None:
            with st.spinner(f"Parsing with { {'cohere': 'Cohere Parse', 'llamaparse': 'LlamaParse', 'docling': 'IBM Docling'}.get(parser, parser) }..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                data = {"parser": parser, "force": "true" if force_reparse else "false"}
                try:
                    # Local Docling OCR is CPU-intensive and can take longer than
                    # ten minutes for image-heavy PDFs.
                    resp = requests.post(f"{API_BASE_URL}/ingest", files=files, data=data, timeout=1800)
                    resp.raise_for_status()
                    result = resp.json()
                    metrics = result.get("metrics", {})
                    if result.get("status") == "success":
                        st.success(f"✅ Ingested with {parser}")
                        st.metric("Chunks", metrics.get("total_chunks", "—"))
                        st.metric("Parse Time", f"{metrics.get('parse_latency_s', '—')}s")
                    else:
                        st.error(f"Error: {metrics.get('error', 'Unknown error')}")
                except requests.exceptions.ReadTimeout:
                    st.warning(
                        "Ingestion is still processing in the backend. Do not submit it again; "
                        "refresh Documents & Metrics later to see the completed result."
                    )
                except Exception as e:
                    st.error(f"Failed: {e}")
        else:
            st.warning("Upload a PDF first.")
    
    st.divider()
    
    st.divider()
    st.markdown("## 📊 Status")
    st.info("Ingestion ready. View indexed documents in the **Documents & Metrics** tab.")


# ── Main Content ──────────────────────────────────────────────────────────────
tab_docs, tab_query, tab_compare, tab_extraction = st.tabs(
    ["📚 Documents & Metrics", "💬 Query", "⚖️ Parser Benchmark", "🧪 Extraction Evaluation"]
)

# ── Tab 1: Documents & Metrics ───────────────────────────────────────────────
with tab_docs:
    st.markdown("### 📚 Indexed Documents & Configuration")
    st.markdown("Detailed breakdown of indexed documents, parser latency, and semantic chunking configurations.")
    
    docs = fetch_documents()
    if docs:
        df_data = []
        for d in docs:
            config_str = json.dumps(d.get("configuration", {})) if d.get("configuration") else "N/A"
            df_data.append({
                "Filename": d["filename"],
                "Parser": {"cohere": "Cohere Parse", "llamaparse": "LlamaParse", "docling": "IBM Docling"}.get(d["parser"], d["parser"]),
                "Status": d["status"],
                "Chunks": d["chunk_count"],
                "Parse Time (s)": round(d.get("parse_time_s") or 0.0, 2),
                "Configuration": config_str,
                "ID": d["id"]
            })
        st.dataframe(pd.DataFrame(df_data), width="stretch", hide_index=True)
    else:
        st.info("No documents indexed yet.")

# ── Tab 1: Query ──────────────────────────────────────────────────────────────
with tab_query:
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    col_doc_filter, col_parser_filter = st.columns(2)
    with col_doc_filter:
        docs = fetch_documents()
        doc_options = {"all": "All documents"}
        for d in docs:
            doc_options[d["id"]] = f"{d['filename']} ({'Cohere' if d['parser'] == 'cohere' else 'Llama' if d['parser'] == 'llamaparse' else 'Docling'})"
        
        selected_doc = st.selectbox(
            "Retrieve from Document",
            list(doc_options.keys()),
            format_func=lambda x: doc_options[x],
            key="query_doc_filter",
        )
        query_doc_id = None if selected_doc == "all" else selected_doc

    with col_parser_filter:
        # Use a horizontal radio for a sleeker pill-like UI
        selected_filter = st.radio(
            "Retrieve from Parser",
            ["all", "cohere", "llamaparse", "docling"],
            format_func=lambda x: {"all": "All parsers", "cohere": "Cohere", "llamaparse": "LlamaParse", "docling": "Docling"}.get(x, x),
            key="query_parser_filter",
            horizontal=True,
        )
        query_parser = None if selected_filter == "all" else selected_filter
        
    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            content = msg["content"]
            if msg["role"] == "assistant":
                # Escape dollar signs followed by numbers to prevent LaTeX math rendering issues
                import re
                content = re.sub(r'\$(?=\d)', r'\\$', content)
                
                if msg.get("thinking"):
                    with st.expander("🧠 IQ"):
                        st.markdown(msg["thinking"])
                        
            st.markdown(content)
            if msg.get("sources"):
                with st.expander("📚 References"):
                    for source in msg["sources"]:
                        st.markdown(f"**[{source['id']}] {source['source']}**")
                        st.caption(f'"{source["snippet"]}"')

            if "metrics" in msg:
                with st.expander("📊 Metrics"):
                    mcols = st.columns(4)
                    m = msg["metrics"]
                    mcols[0].metric("Retrieval", f"{m.get('retrieval_time_s', '—')}s")
                    mcols[1].metric("Rerank", f"{m.get('rerank_time_s', '—')}s")
                    mcols[2].metric("Generation", f"{m.get('generation_time_s', '—')}s")
                    mcols[3].metric("Total", f"{m.get('total_time_s', '—')}s")
                    cache_hit = m.get('cache_hit')
                    cache_badge = " 🟢 Cache Hit" if cache_hit else " 🔴 Cache Miss" if cache_hit is not None else ""
                    st.caption(f"Candidates: {m.get('candidates_retrieved', '—')} → Reranked: {m.get('chunks_after_rerank', '—')}{cache_badge}")
            
            # Show a disabled feedback widget for history (already rated)
            if "feedback" in msg:
                st.radio("Feedback", options=["👍", "👎"], key=f"hist_fb_{msg.get('msg_id', id(msg))}", disabled=True, horizontal=True)
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            error_occurred = False
            with st.status("Analyzing and synthesizing...", expanded=True) as status:
                try:
                    payload = {"question": prompt, "parser": query_parser, "doc_id": query_doc_id}
                    resp = requests.post(f"{API_BASE_URL}/query", json=payload, timeout=120)
                    resp.raise_for_status()
                    data = resp.json()
                    
                    answer = data.get("answer", "No answer returned.")
                    metrics = data.get("metrics", {})
                    thinking = data.get("thinking")
                    sources = data.get("sources", [])
                    
                    # Update status when complete
                    status.update(
                        label=f"Completed in {metrics.get('total_time_s', '—')}s", 
                        state="complete", 
                        expanded=False
                    )
                except Exception as e:
                    status.update(label="Failed", state="error")
                    st.error(f"Query failed: {e}")
                    error_occurred = True

            if not error_occurred:
                # Escape dollar signs followed by numbers to prevent LaTeX math rendering issues
                import re
                display_answer = re.sub(r'\$(?=\d)', r'\\$', answer)
                
                if thinking:
                    with st.expander("🧠 IQ"):
                        st.markdown(thinking)
                        
                st.markdown(display_answer)
                
                if sources:
                    with st.expander("📚 References"):
                        for source in sources:
                            st.markdown(f"**[{source['id']}] {source['source']}**")
                            st.caption(f'"{source["snippet"]}"')
                
                with st.expander("📊 Metrics"):
                    mcols = st.columns(4)
                    mcols[0].metric("Retrieval", f"{metrics.get('retrieval_time_s', '—')}s")
                    mcols[1].metric("Rerank", f"{metrics.get('rerank_time_s', '—')}s")
                    mcols[2].metric("Generation", f"{metrics.get('generation_time_s', '—')}s")
                    mcols[3].metric("Total", f"{metrics.get('total_time_s', '—')}s")
                    cache_hit = metrics.get('cache_hit')
                    cache_badge = " 🟢 Cache Hit" if cache_hit else " 🔴 Cache Miss" if cache_hit is not None else ""
                    st.caption(f"Candidates: {metrics.get('candidates_retrieved', '—')} → Reranked: {metrics.get('chunks_after_rerank', '—')}{cache_badge}")
                
                msg_id = f"msg_{len(st.session_state.messages)}"
                
                # Feedback widget — wired to POST /api/feedback for persistence
                fb_str = st.radio("Was this helpful?", options=["👍", "👎"], index=None, key=f"fb_{msg_id}", horizontal=True)
                if fb_str is not None:
                    fb_value = 1 if fb_str == "👍" else 0
                    try:
                        requests.post(
                            f"{API_BASE_URL}/feedback",
                            json={
                                "question": prompt,
                                "answer": answer,
                                "rating": fb_value,  # 0 = down, 1 = up
                            },
                            timeout=5,
                        )
                    except Exception as e:
                        print(f"Feedback call failed: {e}")  # Don't block the UI if feedback call fails
                
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "thinking": thinking,
                    "metrics": metrics,
                    "sources": sources,
                    "msg_id": msg_id,
                    "feedback": True
                })


# ── Tab 2: Compare Parsers ───────────────────────────────────────────────────
with tab_compare:
    st.markdown("### Parser Performance Benchmark")
    st.markdown("Run the **same questions** against all three parser indexes. Identical retrieval, reranking, and generation — only the parsed chunks differ.")
    
    # Check which parsers have data
    docs = fetch_documents()
    cohere_docs = [d for d in docs if d["parser"] == "cohere" and d["status"] == "indexed"]
    llama_docs = [d for d in docs if d["parser"] == "llamaparse" and d["status"] == "indexed"]
    docling_docs = [d for d in docs if d["parser"] == "docling" and d["status"] == "indexed"]
    
    col_status_c, col_status_l, col_status_d = st.columns(3)
    with col_status_c:
        if cohere_docs:
            total_chunks = sum(d["chunk_count"] for d in cohere_docs)
            st.success(f"✅ Cohere Parse: {len(cohere_docs)} docs, {total_chunks} chunks")
        else:
            st.warning("⚠️ No Cohere-parsed documents. Ingest a PDF with Cohere Parse first.")
    with col_status_l:
        if llama_docs:
            total_chunks = sum(d["chunk_count"] for d in llama_docs)
            st.success(f"✅ LlamaParse: {len(llama_docs)} docs, {total_chunks} chunks")
        else:
            st.warning("⚠️ No LlamaParse documents. Ingest a PDF with LlamaParse first.")
    with col_status_d:
        if docling_docs:
            total_chunks = sum(d["chunk_count"] for d in docling_docs)
            st.success(f"✅ IBM Docling: {len(docling_docs)} docs, {total_chunks} chunks")
        else:
            st.warning("⚠️ No Docling documents. Ingest a PDF with IBM Docling first.")
    
    st.divider()
    
    unique_filenames = list(set([d["filename"] for d in docs if d["status"] == "indexed"]))
    compare_file_options = {"all": "All documents"}
    for f in unique_filenames:
        compare_file_options[f] = f

    selected_compare_file = st.selectbox(
        "Evaluate on Document",
        list(compare_file_options.keys()),
        format_func=lambda x: compare_file_options[x],
        key="compare_doc_filter",
    )
    compare_filename = None if selected_compare_file == "all" else selected_compare_file
    
    benchmark_data = load_benchmark_questions()
    selected_questions_data = []

    if benchmark_data:
        st.markdown("#### 📋 Select Benchmark Questions")
        options = {q['id']: f"[{q.get('type', 'Unknown')}] {q['question']}" for q in benchmark_data}
        selected_ids = st.multiselect(
            "Select questions from Questions.csv to evaluate:",
            list(options.keys()),
            format_func=lambda x: options[x],
            default=list(options.keys())[:2] if len(options) >= 2 else list(options.keys())
        )
        selected_questions_data = [q for q in benchmark_data if q['id'] in selected_ids]
    else:
        st.warning("Could not find Questions.csv benchmark file.")

    st.markdown("#### Or Enter Custom Questions")
    questions_input = st.text_area(
        "Custom Evaluation Questions (one per line, ground truth will be empty)",
        value="",
        height=100,
    )
    
    # Allow comparison even if only 2 of 3 parsers have data
    has_at_least_two = sum([bool(cohere_docs), bool(llama_docs), bool(docling_docs)]) >= 2
    if st.button("🔬 Run Comparison", width="stretch", type="primary", disabled=not has_at_least_two):
        
        # Combine selected benchmark questions with custom questions
        custom_qs = [q.strip() for q in questions_input.strip().split("\n") if q.strip()]
        for cq in custom_qs:
            selected_questions_data.append({"question": cq, "ground_truth": "N/A (Custom Question)"})
            
        if not selected_questions_data:
            st.warning("Select at least one question from the benchmark or enter a custom question.")
        else:
            # Determine which parsers to run
            active_parsers = []
            if cohere_docs:
                active_parsers.append(("cohere", "Cohere Parse"))
            if llama_docs:
                active_parsers.append(("llamaparse", "LlamaParse"))
            if docling_docs:
                active_parsers.append(("docling", "IBM Docling"))

            progress = st.progress(0, text="Starting comparison...")
            all_results = []
            
            for i, q_data in enumerate(selected_questions_data):
                question = q_data["question"]
                ground_truth = q_data.get("ground_truth", "N/A")
                progress.progress((i) / len(selected_questions_data), text=f"Question {i+1}/{len(selected_questions_data)}: {question[:60]}...")
                
                try:
                    result_row = {"question": question, "ground_truth": ground_truth}
                    for parser_key, parser_label in active_parsers:
                        max_retries = 5
                        for attempt in range(max_retries):
                            try:
                                resp = requests.post(
                                    f"{API_BASE_URL}/query",
                                    json={"question": question, "parser": parser_key, "filename": compare_filename},
                                    timeout=300,
                                )
                                if resp.status_code in [429, 500]:
                                    raise requests.exceptions.HTTPError(f"Rate limit or server error: {resp.status_code}")
                                resp.raise_for_status()
                                result_row[parser_key] = resp.json()
                                break
                            except requests.exceptions.RequestException as e:
                                if attempt < max_retries - 1:
                                    wait_time = (attempt + 1) * 20
                                    progress.progress(i / len(selected_questions_data), text=f"Timeout or error. Waiting {wait_time}s to retry {parser_label}...")
                                    time.sleep(wait_time)
                                    progress.progress(i / len(selected_questions_data), text=f"Question {i+1}/{len(selected_questions_data)}: {question[:60]}...")
                                    continue
                                else:
                                    raise
                    
                    all_results.append(result_row)
                except Exception as e:
                    st.error(f"Failed on question: {question[:50]}... — {e}")
            
            progress.progress(1.0, text="✅ Comparison complete!")
            
            if all_results:
                # ── Summary metrics table ─────────────────────────────
                st.markdown("### 📊 Performance Summary")
                
                summary_rows = []
                for r in all_results:
                    row = {"Question": r["question"][:60] + ("..." if len(r["question"]) > 60 else "")}
                    for parser_key, parser_label in active_parsers:
                        pm = r.get(parser_key, {}).get("metrics", {})
                        row[f"{parser_label} Retrieval (s)"] = pm.get("retrieval_time_s", "—")
                        row[f"{parser_label} Total (s)"] = pm.get("total_time_s", "—")
                    summary_rows.append(row)
                
                st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
                
                # ── Averages ──────────────────────────────────────────
                avg_cols = st.columns(len(active_parsers) * 2)
                for idx, (parser_key, parser_label) in enumerate(active_parsers):
                    totals = [r.get(parser_key, {}).get("metrics", {}).get("total_time_s", 0) for r in all_results]
                    retrievals = [r.get(parser_key, {}).get("metrics", {}).get("retrieval_time_s", 0) for r in all_results]
                    avg_cols[idx * 2].metric(f"{parser_label} Avg Total", f"{sum(totals)/len(totals):.2f}s" if totals else "—")
                    avg_cols[idx * 2 + 1].metric(f"{parser_label} Avg Retrieval", f"{sum(retrievals)/len(retrievals):.3f}s" if retrievals else "—")
                
                st.divider()
                
                # ── Per-question answer comparison ────────────────────
                st.markdown("### 📝 Answer Comparison")
                
                parser_colors = {"cohere": ("🔵", "answer-cohere"), "llamaparse": ("🟣", "answer-llama"), "docling": ("🟢", "answer-docling")}
                
                for i, r in enumerate(all_results):
                    st.markdown(f"#### Q{i+1}: {r['question']}")
                    
                    st.info(f"**🎯 Ground Truth:** {r.get('ground_truth', 'N/A')}")
                    
                    cols = st.columns(len(active_parsers))
                    
                    for col, (parser_key, parser_label) in zip(cols, active_parsers):
                        emoji, css_class = parser_colors.get(parser_key, ("⚪", ""))
                        with col:
                            st.markdown(f'<div class="answer-card {css_class}"><strong>{emoji} {parser_label}</strong></div>', unsafe_allow_html=True)
                            st.markdown(r.get(parser_key, {}).get("answer", "No answer"))
                            pm = r.get(parser_key, {}).get("metrics", {})
                            st.caption(f"⏱️ {pm.get('total_time_s', '—')}s total | {pm.get('candidates_retrieved', '—')} candidates → {pm.get('chunks_after_rerank', '—')} reranked")
                    
                    st.divider()


# ── Tab 4: Extraction Evaluation ─────────────────────────────────────────────
with tab_extraction:
    st.markdown("### JSON vs TOON Extraction Evaluation")
    st.caption(
        "The document is parsed once, then the identical parser blocks are sent to Cohere in JSON and TOON. "
        "Matching outputs show consistency, not correctness; ExtractBench provides ground-truth accuracy scores."
    )

    lab_tab, results_tab = st.tabs(["JSON vs TOON Lab", "ExtractBench Results"])

    with lab_tab:
        extraction_file = st.file_uploader(
            "Upload a PDF for structured extraction",
            type=["pdf"],
            key="extraction_pdf",
        )
        lab_col_parser, lab_col_force = st.columns([2, 1])
        with lab_col_parser:
            extraction_parser = st.selectbox(
                "Parser",
                ["cohere", "llamaparse", "docling"],
                format_func=lambda value: {
                    "cohere": "Cohere Parse",
                    "llamaparse": "LlamaParse",
                    "docling": "IBM Docling",
                }[value],
                key="extraction_parser",
            )
        with lab_col_force:
            extraction_force = st.checkbox("Force re-parse", value=False, key="extraction_force")

        extraction_schema = st.text_area(
            "JSON Schema",
            value=json.dumps(DEFAULT_EXTRACTION_SCHEMA, indent=2),
            height=360,
            key="extraction_schema",
            help="Describe the fields and data types that must be extracted.",
        )

        if st.button("Compare JSON vs TOON", type="primary", width="stretch", key="compare_formats"):
            if extraction_file is None:
                st.warning("Upload a PDF first.")
            else:
                try:
                    json.loads(extraction_schema)
                except json.JSONDecodeError as exc:
                    st.error(f"The schema is not valid JSON: {exc}")
                else:
                    with st.spinner("Parsing once and running both extraction formats..."):
                        try:
                            response = requests.post(
                                f"{API_BASE_URL}/extract/compare-formats",
                                files={
                                    "file": (
                                        extraction_file.name,
                                        extraction_file.getvalue(),
                                        "application/pdf",
                                    )
                                },
                                data={
                                    "schema": extraction_schema,
                                    "parser": extraction_parser,
                                    "force_reparse": str(extraction_force).lower(),
                                },
                                timeout=3600,
                            )
                            response.raise_for_status()
                            st.session_state.extraction_comparison = response.json()
                        except requests.HTTPError as exc:
                            detail = ""
                            try:
                                detail = response.json().get("detail", "")
                            except Exception:
                                pass
                            st.error(f"Extraction failed: {detail or exc}")
                        except Exception as exc:
                            st.error(f"Extraction failed: {exc}")

        comparison_result = st.session_state.get("extraction_comparison")
        if comparison_result:
            comparison = comparison_result.get("comparison", {})
            st.markdown("#### Comparison summary")
            summary_cols = st.columns(4)
            summary_cols[0].metric("Matching fields", comparison.get("matching_fields", 0))
            summary_cols[1].metric("Different fields", comparison.get("different_fields", 0))
            summary_cols[2].metric(
                "Token reduction",
                f"{comparison.get('token_reduction_percent', 0)}%",
            )
            summary_cols[3].metric(
                "TOON input tokens",
                comparison.get("toon_input_tokens", "—"),
                delta=(
                    comparison.get("toon_input_tokens", 0)
                    - comparison.get("json_input_tokens", 0)
                ),
                delta_color="inverse",
            )

            differences = comparison.get("field_differences", [])
            if differences:
                display_differences = []
                for row in differences:
                    display_differences.append(
                        {
                            "Field": row.get("field_path"),
                            "JSON value": json.dumps(row.get("json_value"), ensure_ascii=False),
                            "TOON value": json.dumps(row.get("toon_value"), ensure_ascii=False),
                            "Matches": row.get("matches"),
                        }
                    )
                st.dataframe(pd.DataFrame(display_differences), width="stretch", hide_index=True)

            json_column, toon_column = st.columns(2)
            with json_column:
                display_extraction_run("JSON", comparison_result.get("json_run", {}))
            with toon_column:
                display_extraction_run("TOON", comparison_result.get("toon_run", {}))

    with results_tab:
        results_header, refresh_col = st.columns([4, 1])
        with results_header:
            st.markdown("#### Completed ExtractBench reports")
            st.caption(
                "Confidence scoring is not implemented for LlamaParse or Cohere Parse. "
                "ExtractBench may display confidence metrics as 0; treat them as Not supported."
            )
        with refresh_col:
            if st.button("Refresh", width="stretch", key="refresh_benchmarks"):
                st.rerun()

        benchmark_runs = fetch_benchmark_runs()
        if not benchmark_runs:
            st.info("No completed ExtractBench reports were found.")
            st.code(
                "python -m benchmarks.extractbench.runner run-all --test --max-concurrent 1",
                language="powershell",
            )
        else:
            selected_run_id = st.selectbox(
                "Completed run",
                options=[run["run_id"] for run in benchmark_runs],
                format_func=lambda run_id: next(
                    (
                        f"{run['pipeline']} · {run.get('split', 'all')} · {run.get('run_time', '')}"
                        for run in benchmark_runs
                        if run["run_id"] == run_id
                    ),
                    run_id,
                ),
                key="benchmark_run_selector",
            )
            selected_run = fetch_benchmark_run(selected_run_id)
            if selected_run:
                with st.expander("Selected report details"):
                    st.json(selected_run.get("raw_report", {}), expanded=False)

            filter_col_parser, filter_col_format = st.columns(2)
            with filter_col_parser:
                parser_filter = st.selectbox(
                    "Parser filter",
                    ["all", "cohere", "llamaparse", "docling"],
                    key="benchmark_parser_filter",
                )
            with filter_col_format:
                format_filter = st.selectbox(
                    "Format filter", ["all", "json", "toon"], key="benchmark_format_filter"
                )

            filtered_runs = [
                run
                for run in benchmark_runs
                if (parser_filter == "all" or run.get("parser") == parser_filter)
                and (format_filter == "all" or run.get("context_format") == format_filter)
            ]
            benchmark_df = pd.DataFrame(filtered_runs)
            visible_columns = [
                "pipeline",
                "parser",
                "context_format",
                "split",
                "document_count",
                "value_f1",
                "page_grounding_f1",
                "word_grounding_f1",
                "failures",
                "schema_validity_rate",
                "input_tokens",
                "median_input_tokens",
                "latency_s",
                "median_latency_s",
                "run_time",
            ]
            visible_columns = [column for column in visible_columns if column in benchmark_df.columns]
            st.dataframe(benchmark_df[visible_columns], width="stretch", hide_index=True)

            chart_metrics = [
                metric
                for metric in (
                    "value_f1",
                    "page_grounding_f1",
                    "word_grounding_f1",
                    "failures",
                    "latency_s",
                    "input_tokens",
                )
                if metric in benchmark_df.columns and benchmark_df[metric].notna().any()
            ]
            if chart_metrics:
                selected_metric = st.selectbox("Chart metric", chart_metrics, key="benchmark_chart_metric")
                chart_df = benchmark_df[["pipeline", selected_metric]].dropna().set_index("pipeline")
                st.bar_chart(chart_df)

            delta_rows = []
            for parser_name in ("cohere", "llamaparse", "docling"):
                parser_runs = (
                    benchmark_df[benchmark_df["parser"] == parser_name]
                    if "parser" in benchmark_df.columns
                    else pd.DataFrame()
                )
                for split_name in parser_runs.get("split", pd.Series(dtype=str)).dropna().unique():
                    split_runs = parser_runs[parser_runs["split"] == split_name]
                    json_rows = split_runs[split_runs["context_format"] == "json"]
                    toon_rows = split_runs[split_runs["context_format"] == "toon"]
                    if json_rows.empty or toon_rows.empty:
                        continue
                    json_row, toon_row = json_rows.iloc[0], toon_rows.iloc[0]
                    json_tokens = json_row.get("median_input_tokens")
                    toon_tokens = toon_row.get("median_input_tokens")
                    token_reduction = (
                        ((json_tokens - toon_tokens) / json_tokens) * 100
                        if pd.notna(json_tokens) and pd.notna(toon_tokens) and json_tokens
                        else None
                    )
                    required_values = (
                        token_reduction,
                        json_row.get("value_f1"),
                        toon_row.get("value_f1"),
                        json_row.get("page_grounding_f1"),
                        toon_row.get("page_grounding_f1"),
                        json_row.get("failures"),
                        toon_row.get("failures"),
                        json_row.get("schema_validity_rate"),
                        toon_row.get("schema_validity_rate"),
                        json_row.get("median_latency_s"),
                        toon_row.get("median_latency_s"),
                    )
                    if all(pd.notna(value) for value in required_values):
                        recommend_toon = (
                            token_reduction >= 15
                            and toon_row.get("value_f1") >= json_row.get("value_f1") - 0.01
                            and toon_row.get("page_grounding_f1")
                            >= json_row.get("page_grounding_f1") - 0.01
                            and toon_row.get("failures") <= json_row.get("failures")
                            and toon_row.get("schema_validity_rate")
                            >= json_row.get("schema_validity_rate")
                            and toon_row.get("median_latency_s")
                            <= json_row.get("median_latency_s") * 1.10
                        )
                        recommendation = "Recommend TOON" if recommend_toon else "Keep JSON"
                    else:
                        recommendation = "Insufficient data"
                    delta_rows.append(
                        {
                            "Parser": parser_name,
                            "Split": split_name,
                            "Value F1 Δ": (
                                toon_row.get("value_f1") - json_row.get("value_f1")
                                if pd.notna(toon_row.get("value_f1")) and pd.notna(json_row.get("value_f1"))
                                else None
                            ),
                            "Page grounding Δ": (
                                toon_row.get("page_grounding_f1") - json_row.get("page_grounding_f1")
                                if pd.notna(toon_row.get("page_grounding_f1"))
                                and pd.notna(json_row.get("page_grounding_f1"))
                                else None
                            ),
                            "Word grounding Δ": (
                                toon_row.get("word_grounding_f1") - json_row.get("word_grounding_f1")
                                if pd.notna(toon_row.get("word_grounding_f1"))
                                and pd.notna(json_row.get("word_grounding_f1"))
                                else None
                            ),
                            "Median token reduction %": (
                                round(token_reduction, 2) if token_reduction is not None else None
                            ),
                            "Input-token Δ": (
                                toon_row.get("input_tokens") - json_row.get("input_tokens")
                                if pd.notna(toon_row.get("input_tokens"))
                                and pd.notna(json_row.get("input_tokens"))
                                else None
                            ),
                            "Latency Δ (s)": (
                                toon_row.get("latency_s") - json_row.get("latency_s")
                                if pd.notna(toon_row.get("latency_s")) and pd.notna(json_row.get("latency_s"))
                                else None
                            ),
                            "Recommendation": recommendation,
                        }
                    )
            if delta_rows:
                st.markdown("#### TOON minus JSON")
                st.dataframe(pd.DataFrame(delta_rows), width="stretch", hide_index=True)
