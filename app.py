"""
app.py
======
Streamlit frontend for the GraphRAG pipeline.

Tabs
----
  Pipeline  – Upload PDFs, run ingestion, view stats
  Query     – Ask questions, get answers with source attribution
  Settings  – Edit credentials and model config (saved to settings.json)

Run
---
    streamlit run app.py
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import streamlit as st

# ------------------------------------------------------------------ #
# Page config (must be first Streamlit call)
# ------------------------------------------------------------------ #
st.set_page_config(
    page_title="GraphRAG",
    page_icon="🔗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #
SETTINGS_PATH = Path(__file__).parent / "settings.json"
DATA_DIR      = Path(__file__).parent / "data"

_DEFAULT_SETTINGS: dict = {
    "aws": {
        "region": "us-east-1",
        "access_key_id": "",
        "secret_access_key": "",
    },
    "neo4j": {
        "uri": "bolt://localhost:7687",
        "username": "neo4j",
        "password": "password",
    },
    "qdrant": {
        "url": "http://localhost:6333",
        "collection_name": "csr_chunks",
    },
    "models": {
        "extraction_model": "amazon.nova-pro-v1:0",
        "qa_model": "amazon.nova-micro-v1:0",
        "embedding_model": "BAAI/bge-small-en-v1.5",
    },
    "pipeline": {
        "window_size": 5,
        "stride": 2,
        "max_paragraph_tokens": 500,
        "chunk_overlap": 50,
        "embed": False,
    },
}


def _load_settings() -> dict:
    if SETTINGS_PATH.exists():
        try:
            return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return json.loads(json.dumps(_DEFAULT_SETTINGS))  # deep copy


def _save_settings(s: dict) -> None:
    SETTINGS_PATH.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")


def _data_ready() -> bool:
    return (DATA_DIR / "resolved_graph.json").exists() and (DATA_DIR / "chunks.json").exists()


# ------------------------------------------------------------------ #
# Session-state init
# ------------------------------------------------------------------ #
if "pipeline_summary" not in st.session_state:
    st.session_state.pipeline_summary = None
if "query_components" not in st.session_state:
    st.session_state.query_components = None   # cached (client, model, linker, retriever, store, driver)
if "settings" not in st.session_state:
    st.session_state.settings = _load_settings()

# ------------------------------------------------------------------ #
# Header
# ------------------------------------------------------------------ #
st.title("🔗 GraphRAG Pipeline")
st.caption("Multi-document knowledge graph ingestion and Q&A · powered by AWS Bedrock Nova")

tab_pipeline, tab_query, tab_settings = st.tabs(["📄 Pipeline", "❓ Query", "⚙️ Settings"])


# ================================================================== #
# PIPELINE TAB
# ================================================================== #
with tab_pipeline:
    st.header("Ingest PDF Documents")

    uploaded_files = st.file_uploader(
        "Upload one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="All uploaded PDFs are ingested together into one knowledge graph.",
    )

    col_opts1, col_opts2 = st.columns(2)
    with col_opts1:
        skip_extract = st.checkbox(
            "Skip extraction (reuse existing raw_graph.json)",
            value=False,
            help="Skips PDF parsing and LLM extraction; re-runs entity resolution and Neo4j load only.",
        )
    with col_opts2:
        clear_cache = st.checkbox(
            "Clear query cache after pipeline",
            value=True,
            help="Forces the Query tab to reload components after ingestion.",
        )

    run_btn = st.button(
        "▶ Run Pipeline",
        type="primary",
        disabled=not uploaded_files and not skip_extract,
    )

    if uploaded_files:
        st.write(f"**{len(uploaded_files)} file(s) selected:**")
        for f in uploaded_files:
            st.write(f"  • {f.name} ({f.size / 1024:.1f} KB)")

    if run_btn:
        settings = st.session_state.settings
        log_lines: list[str] = []

        def _streamlit_log(msg: str) -> None:
            # Strip rich markup for display
            import re
            clean = re.sub(r"\[/?[^\]]*\]", "", msg)
            log_lines.append(clean)
            log_placeholder.text("\n".join(log_lines[-30:]))

        with st.status("Running pipeline…", expanded=True) as status:
            log_placeholder = st.empty()

            try:
                # ---- Save uploaded files to a temp directory ----
                tmp_dir = tempfile.mkdtemp()
                pdf_paths: list[str] = []

                if uploaded_files:
                    st.write("💾 Saving uploaded files…")
                    for uf in uploaded_files:
                        dest = os.path.join(tmp_dir, uf.name)
                        with open(dest, "wb") as fh:
                            fh.write(uf.read())
                        pdf_paths.append(dest)

                # ---- Import here to avoid slow startup on every rerun ----
                from pipeline import run_pipeline

                st.write("⚙️ Running ingestion stages…")
                summary = run_pipeline(
                    pdf_paths=pdf_paths,
                    settings=settings,
                    skip_extract=skip_extract,
                    log_fn=_streamlit_log,
                )

                st.session_state.pipeline_summary = summary
                if clear_cache:
                    # Force query components to reload
                    if st.session_state.query_components is not None:
                        try:
                            st.session_state.query_components[5].close()  # driver
                        except Exception:
                            pass
                    st.session_state.query_components = None

                status.update(label="Pipeline complete!", state="complete")

            except Exception as exc:
                status.update(label=f"Pipeline failed: {exc}", state="error")
                st.exception(exc)

        # ---- Summary metrics ----
        if st.session_state.pipeline_summary:
            sm = st.session_state.pipeline_summary
            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Chunks",        sm["chunks"])
            m2.metric("Entities",      sm["entities"])
            m3.metric("Relationships", sm["relationships"])
            m4.metric("Time (s)",      sm["elapsed_s"])

    elif st.session_state.pipeline_summary and _data_ready():
        sm = st.session_state.pipeline_summary
        st.divider()
        st.subheader("Last run summary")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Chunks",        sm["chunks"])
        m2.metric("Entities",      sm["entities"])
        m3.metric("Relationships", sm["relationships"])
        m4.metric("Time (s)",      sm["elapsed_s"])

    elif _data_ready():
        st.info(
            "Existing ingested data detected (`data/` folder). "
            "You can run the Query tab without re-ingesting, or upload new PDFs and run again."
        )


# ================================================================== #
# QUERY TAB
# ================================================================== #
with tab_query:
    st.header("Ask Questions")

    if not _data_ready():
        st.warning("No ingested data found. Run the Pipeline tab first.")
    else:
        # ---- Lazy-load query components ----
        def _ensure_components():
            if st.session_state.query_components is not None:
                return True
            with st.spinner("Loading query components (entity linker, Neo4j, Bedrock)…"):
                try:
                    from query import load_components
                    comps = load_components(st.session_state.settings)
                    st.session_state.query_components = comps
                    return True
                except Exception as exc:
                    st.error(f"Failed to load components: {exc}")
                    return False

        # ---- Query form ----
        with st.form("query_form"):
            question = st.text_input(
                "Question",
                placeholder="What is the total CSR expenditure?",
            )
            col_q1, col_q2, col_q3 = st.columns(3)
            top_chunks   = col_q1.slider("Top chunks",   min_value=3,  max_value=30, value=10)
            top_entities = col_q2.slider("Top entities", min_value=1,  max_value=10, value=3)
            hops         = col_q3.slider("Graph hops",   min_value=1,  max_value=3,  value=2)
            submit       = st.form_submit_button("Ask", type="primary")

        if submit and question.strip():
            if _ensure_components():
                bedrock_client, qa_model_id, linker, retriever, store, _ = \
                    st.session_state.query_components

                with st.spinner("Searching knowledge graph…"):
                    from query import answer_question
                    result = answer_question(
                        question=question.strip(),
                        bedrock_client=bedrock_client,
                        qa_model_id=qa_model_id,
                        linker=linker,
                        retriever=retriever,
                        store=store,
                        top_chunks=top_chunks,
                        top_entities=top_entities,
                        hops=hops,
                    )

                # ---- Answer ----
                st.divider()
                st.subheader("Answer")
                st.markdown(result["answer"])

                # ---- Metadata ----
                st.divider()
                col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                col_m1.metric("Chunks used",  result["chunks_used"])
                col_m2.metric("Latency (s)",  result["latency_s"])

                entities_str = ", ".join(
                    f"{n} ({s:.2f})" for n, s in result["linked_entities"]
                ) or "none"
                col_m3.caption("Linked entities")
                col_m3.write(entities_str)

                files = result.get("source_files", [])
                pages = result.get("source_pages", [])
                col_m4.caption("Sources")
                if files:
                    for f in files:
                        pgs = ", ".join(str(p) for p in pages) if pages else "?"
                        col_m4.write(f"📄 {f} · pages {pgs}")
                else:
                    col_m4.write("—")

        elif submit:
            st.warning("Please enter a question.")


# ================================================================== #
# SETTINGS TAB
# ================================================================== #
with tab_settings:
    st.header("Settings")
    st.caption("Changes are saved to `settings.json`. Sensitive fields are stored locally — do not commit this file to a public repo.")

    s = st.session_state.settings  # mutable reference

    # ---- AWS ----
    with st.expander("AWS Bedrock", expanded=True):
        s["aws"]["region"]           = st.text_input("Region",            value=s["aws"]["region"])
        s["aws"]["access_key_id"]    = st.text_input(
            "Access Key ID",
            value=s["aws"]["access_key_id"],
            help="Leave empty to use the default boto3 credential chain (env vars / ~/.aws / IAM role).",
        )
        s["aws"]["secret_access_key"] = st.text_input(
            "Secret Access Key",
            value=s["aws"]["secret_access_key"],
            type="password",
            help="Leave empty to use the default boto3 credential chain.",
        )

    # ---- Models ----
    with st.expander("Model IDs", expanded=True):
        s["models"]["extraction_model"] = st.text_input(
            "Extraction model (Nova Pro)",
            value=s["models"]["extraction_model"],
            help="Used for entity/relationship extraction. Requires tool-use support.",
        )
        s["models"]["qa_model"] = st.text_input(
            "Q&A model (Nova Micro)",
            value=s["models"]["qa_model"],
            help="Used for answering questions. Lighter and faster.",
        )
        s["models"]["embedding_model"] = st.text_input(
            "Embedding model (local HuggingFace)",
            value=s["models"]["embedding_model"],
        )

    # ---- Neo4j ----
    with st.expander("Neo4j", expanded=False):
        s["neo4j"]["uri"]      = st.text_input("URI",      value=s["neo4j"]["uri"])
        s["neo4j"]["username"] = st.text_input("Username", value=s["neo4j"]["username"])
        s["neo4j"]["password"] = st.text_input("Password", value=s["neo4j"]["password"], type="password")

    # ---- Qdrant ----
    with st.expander("Qdrant (optional vector store)", expanded=False):
        s["qdrant"]["url"]             = st.text_input("URL",             value=s["qdrant"]["url"])
        s["qdrant"]["collection_name"] = st.text_input("Collection name", value=s["qdrant"]["collection_name"])
        s["pipeline"]["embed"]         = st.checkbox("Enable Qdrant embedding", value=bool(s["pipeline"].get("embed", False)))

    # ---- Pipeline ----
    with st.expander("Pipeline parameters", expanded=False):
        col_p1, col_p2, col_p3, col_p4 = st.columns(4)
        s["pipeline"]["window_size"]          = col_p1.number_input("Window size",          min_value=1, max_value=20,   value=int(s["pipeline"]["window_size"]))
        s["pipeline"]["stride"]               = col_p2.number_input("Stride",               min_value=1, max_value=10,   value=int(s["pipeline"]["stride"]))
        s["pipeline"]["max_paragraph_tokens"] = col_p3.number_input("Max paragraph tokens", min_value=100, max_value=2000, value=int(s["pipeline"]["max_paragraph_tokens"]))
        s["pipeline"]["chunk_overlap"]        = col_p4.number_input("Chunk overlap (tokens)", min_value=0, max_value=200, value=int(s["pipeline"]["chunk_overlap"]))

    st.divider()
    if st.button("💾 Save settings", type="primary"):
        _save_settings(s)
        st.session_state.settings = s
        st.success("Settings saved to settings.json.")
