"""
pipeline.py
===========

Full GraphRAG ingestion pipeline:

    PDFs (one or more)
     -> pages (read_pdfs)
     -> records + chunks (chunk)
     -> raw graph (extract_triples + Nova Pro via Bedrock)
     -> resolved graph (entity_resolution)
     -> Neo4j (add_neo4j)
     -> Qdrant vectors (embedding)          [optional, toggle in settings.json]

Configuration
-------------
    All credentials and model IDs live in settings.json.
    boto3 also honours AWS_* env vars / ~/.aws if key fields are empty.

Run (CLI)
---------
    python pipeline.py report.pdf
    python pipeline.py report1.pdf report2.pdf
    python pipeline.py report.pdf --skip-extract
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from rich import print as printf

from read_pdfs import extract_pdf_structure
from chunk import create_chunk_records, chunk_records
from extract_triples import extract_graph, save_graph
from entity_resolution import resolve_entities
from add_neo4j import Neo4jGraphLoader
from bedrock_llm import make_bedrock_client, make_extraction_callable
from config import load_settings


# ============================================================
# PATHS
# ============================================================
DATA_DIR       = Path("data")
CHUNKS_PATH    = DATA_DIR / "chunks.json"
RAW_GRAPH_PATH = DATA_DIR / "raw_graph.json"
RESOLVED_PATH  = DATA_DIR / "resolved_graph.json"


# ============================================================
# PIPELINE STAGES
# ============================================================

def stage_chunks(
    pdf_paths: list[str],
    settings: dict,
    log_fn=None,
) -> list:
    """
    PDF(s) -> records -> chunks -> data/chunks.json

    Each PDF gets a unique chunk-ID prefix derived from its filename so IDs
    never collide when multiple documents are ingested together.
    """
    _log = log_fn or printf
    _log(f"[bold cyan]Stage: PDF → chunks ({len(pdf_paths)} file(s))[/bold cyan]")

    pipeline_cfg = settings["pipeline"]
    all_records: list = []

    for pdf_path in pdf_paths:
        prefix = Path(pdf_path).stem[:30].replace(" ", "_")
        _log(f"  Parsing [yellow]{pdf_path}[/yellow]")
        pages   = extract_pdf_structure(pdf_path)
        records = create_chunk_records(pages, source_name=pdf_path, chunk_id_prefix=prefix)
        all_records.extend(records)

    chunks = chunk_records(
        all_records,
        max_paragraph_tokens=pipeline_cfg["max_paragraph_tokens"],
        overlap=pipeline_cfg["chunk_overlap"],
    )

    DATA_DIR.mkdir(exist_ok=True)
    CHUNKS_PATH.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _log(f"  Saved [green]{len(chunks)}[/green] chunks → {CHUNKS_PATH}")
    return chunks


def stage_embed(chunks: list, settings: dict, log_fn=None) -> None:
    """Push chunk vectors to Qdrant (optional, controlled by settings.json)."""
    _log = log_fn or printf
    if not settings["pipeline"].get("embed", False):
        _log("[dim]Stage: embed — skipped (embed=false in settings.json)[/dim]")
        return
    _log("[bold cyan]Stage: embed → Qdrant[/bold cyan]")
    from embedding import embed_and_store
    qdrant_cfg = settings["qdrant"]
    embed_and_store(
        chunks=chunks,
        collection_name=qdrant_cfg["collection_name"],
        qdrant_url=qdrant_cfg["url"],
    )
    _log("  Stored embeddings in Qdrant")


def stage_extract(
    bedrock_client,
    chunks: list,
    settings: dict,
    log_fn=None,
) -> dict:
    """Chunks -> raw knowledge graph -> data/raw_graph.json (Nova Pro)."""
    _log = log_fn or printf
    _log("[bold cyan]Stage: extract triples (Nova Pro)[/bold cyan]")

    pipeline_cfg = settings["pipeline"]
    llm = make_extraction_callable(
        client=bedrock_client,
        model_id=settings["models"]["extraction_model"],
    )
    graph = extract_graph(
        chunks=chunks,
        llm_callable=llm,
        window_size=pipeline_cfg["window_size"],
        stride=pipeline_cfg["stride"],
    )
    save_graph(graph, str(RAW_GRAPH_PATH))
    _log(
        f"  Raw graph: [green]{len(graph['entities'])}[/green] entities, "
        f"[green]{len(graph['relationships'])}[/green] relationships"
    )
    return graph


def stage_resolve(log_fn=None) -> dict:
    """Raw graph -> entity-resolved graph -> data/resolved_graph.json"""
    _log = log_fn or printf
    _log("[bold cyan]Stage: entity resolution[/bold cyan]")
    resolved = resolve_entities(graph_path=str(RAW_GRAPH_PATH))
    save_graph(resolved, str(RESOLVED_PATH))
    _log(
        f"  Resolved graph: [green]{len(resolved['entities'])}[/green] entities, "
        f"[green]{len(resolved['relationships'])}[/green] relationships"
    )
    return resolved


def stage_neo4j(resolved: dict, settings: dict, log_fn=None) -> None:
    """Resolved graph -> Neo4j"""
    _log = log_fn or printf
    _log("[bold cyan]Stage: load Neo4j[/bold cyan]")
    neo4j_cfg = settings["neo4j"]
    loader = Neo4jGraphLoader(
        uri=neo4j_cfg["uri"],
        username=neo4j_cfg["username"],
        password=neo4j_cfg["password"],
    )
    try:
        loader.clear_database()
        loader.create_constraints()
        loader.load_graph(str(RESOLVED_PATH))
        _log(
            f"  Loaded [green]{len(resolved['entities'])}[/green] entities and "
            f"[green]{len(resolved['relationships'])}[/green] relationships into Neo4j"
        )
    finally:
        loader.close()


# ============================================================
# TOP-LEVEL ORCHESTRATOR (used by CLI and Streamlit app)
# ============================================================

def run_pipeline(
    pdf_paths: list[str],
    settings: dict,
    skip_extract: bool = False,
    log_fn=None,
) -> dict:
    """
    Orchestrate the full ingestion pipeline.

    Parameters
    ----------
    pdf_paths    : list of paths to PDF files to ingest
    settings     : dict loaded from settings.json (via config.load_settings)
    skip_extract : if True and raw_graph.json exists, skip chunking + LLM extraction
    log_fn       : optional callable(str) for progress messages

    Returns a summary dict with chunk / entity / relationship counts.
    """
    _log = log_fn or printf
    t0 = time.time()

    aws_cfg = settings["aws"]
    bedrock_client = make_bedrock_client(
        region=aws_cfg["region"],
        access_key_id=aws_cfg.get("access_key_id", ""),
        secret_access_key=aws_cfg.get("secret_access_key", ""),
    )

    # 1. Chunks
    if skip_extract and CHUNKS_PATH.exists():
        _log(f"[dim]Chunks: loading existing {CHUNKS_PATH}[/dim]")
        chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    else:
        chunks = stage_chunks(pdf_paths, settings, log_fn=log_fn)

    # 2. Embeddings (optional)
    stage_embed(chunks, settings, log_fn=log_fn)

    # 3. Triple extraction
    if skip_extract and RAW_GRAPH_PATH.exists():
        _log(f"[dim]Extract: skipped — using existing {RAW_GRAPH_PATH}[/dim]")
    else:
        stage_extract(bedrock_client, chunks, settings, log_fn=log_fn)

    # 4. Entity resolution
    resolved = stage_resolve(log_fn=log_fn)

    # 5. Neo4j
    stage_neo4j(resolved, settings, log_fn=log_fn)

    elapsed = time.time() - t0
    _log(f"\n[bold green]Pipeline complete in {elapsed:.1f}s[/bold green]")

    return {
        "chunks": len(chunks),
        "entities": len(resolved["entities"]),
        "relationships": len(resolved["relationships"]),
        "elapsed_s": round(elapsed, 1),
    }


# ============================================================
# CLI ENTRY POINT
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="GraphRAG ingestion pipeline")
    parser.add_argument(
        "pdfs",
        nargs="+",
        metavar="PDF",
        help="One or more PDF files to ingest",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Skip PDF parsing and LLM extraction; use existing raw_graph.json",
    )
    args = parser.parse_args()

    settings = load_settings()
    run_pipeline(
        pdf_paths=args.pdfs,
        settings=settings,
        skip_extract=args.skip_extract,
    )


if __name__ == "__main__":
    main()