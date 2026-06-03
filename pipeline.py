"""
pipeline.py
===========

Full GraphRAG ingestion pipeline:

    PDF
     -> pages (read_pdfs)
     -> records + chunks (chunk)
     -> raw graph (extract_triples + OpenAI)
     -> resolved graph (entity_resolution)
     -> Neo4j (add_neo4j)
     -> Qdrant vectors (embedding)          [optional, toggle EMBED below]

Environment
-----------
    OPENAI_API_KEY   required
    NEO4J_URI        default bolt://localhost:7687
    NEO4J_USER       default neo4j
    NEO4J_PASSWORD   default password

Run
---
    python pipeline.py                   # full run
    python pipeline.py --skip-extract    # re-resolve + reload without re-extracting
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from rich import print as printf

from openai import OpenAI, RateLimitError, APIError

from read_pdfs import extract_pdf_structure
from chunk import create_chunk_records, chunk_records
from extract_triples import (
    GraphExtraction,
    SYSTEM_INSTRUCTIONS,
    build_extraction_prompt,
    extract_graph,
    save_graph,
)
from entity_resolution import resolve_entities
from add_neo4j import Neo4jGraphLoader
# from embedding import embed_and_store  # uncomment to enable Qdrant


# ============================================================
# CONFIG  (no secrets in source — use environment variables)
# ============================================================

EMBED = False                                  # set True to also push to Qdrant
PDF_PATH        = "report.pdf"
DATA_DIR        = Path("data")
CHUNKS_PATH     = DATA_DIR / "chunks.json"
RAW_GRAPH_PATH  = DATA_DIR / "raw_graph.json"
RESOLVED_PATH   = DATA_DIR / "resolved_graph.json"

OPENAI_MODEL    = "gpt-4o-mini"               # must support structured outputs
WINDOW_SIZE     = 5
STRIDE          = 2

NEO4J_URI       = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER      = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD  = os.getenv("NEO4J_PASSWORD", "password")


# ============================================================
# OPENAI LLM CALLABLE
# ============================================================

def _make_llm_callable(client: OpenAI):
    """
    Returns a callable that extract_graph can call per window.

    The window text is sent as the user message; the extraction
    instructions live in the system message. This separation gives
    the model a cleaner context and avoids repeating the long
    instruction block in every token budget.

    Retries on rate-limit with exponential backoff (up to 3 attempts).
    """
    def llm_callable(prompt: str) -> GraphExtraction:
        # build_extraction_prompt returns SYSTEM_INSTRUCTIONS + "\n\nTEXT:\n\n" + window_text
        # Split them back so OpenAI gets proper system / user roles.
        marker = "\n\nTEXT:\n\n"
        if marker in prompt:
            window_text = prompt.split(marker, 1)[1].rstrip("\n")
        else:
            window_text = prompt

        for attempt in range(3):
            try:
                response = client.beta.chat.completions.parse(
                    model=OPENAI_MODEL,
                    messages=[
                        {"role": "system", "content": SYSTEM_INSTRUCTIONS},
                        {"role": "user",   "content": window_text},
                    ],
                    response_format=GraphExtraction,
                    temperature=0,
                )
                return response.choices[0].message.parsed

            except RateLimitError:
                wait = 2 ** (attempt + 2)   # 4s, 8s, 16s
                printf(f"[yellow]Rate limit hit — retrying in {wait}s...[/yellow]")
                time.sleep(wait)

            except APIError as e:
                printf(f"[red]OpenAI API error: {e}[/red]")
                raise

        raise RuntimeError("LLM callable: max retries exceeded (rate limit)")

    return llm_callable


# ============================================================
# PIPELINE STAGES
# ============================================================

def stage_chunks() -> list:
    """PDF -> records -> chunks -> data/chunks.json"""
    printf("[bold cyan]Stage: PDF -> chunks[/bold cyan]")
    pages   = extract_pdf_structure(PDF_PATH)
    records = create_chunk_records(pages, source_name=PDF_PATH)
    chunks  = chunk_records(records, max_paragraph_tokens=500, overlap=50)

    DATA_DIR.mkdir(exist_ok=True)
    CHUNKS_PATH.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    printf(f"  Saved [green]{len(chunks)}[/green] chunks -> {CHUNKS_PATH}")
    return chunks


def stage_embed(chunks: list) -> None:
    """Push chunk vectors to Qdrant (optional)."""
    if not EMBED:
        printf("[dim]Stage: embed — skipped (EMBED=False)[/dim]")
        return
    printf("[bold cyan]Stage: embed -> Qdrant[/bold cyan]")
    from embedding import embed_and_store
    embed_and_store(chunks=chunks, collection_name="csr_chunks")
    printf("  Stored embeddings in Qdrant")


def stage_extract(client: OpenAI, chunks: list) -> dict:
    """Chunks -> raw knowledge graph -> data/raw_graph.json"""
    printf("[bold cyan]Stage: extract triples[/bold cyan]")
    llm = _make_llm_callable(client)
    graph = extract_graph(
        chunks=chunks,
        llm_callable=llm,
        window_size=WINDOW_SIZE,
        stride=STRIDE,
    )
    save_graph(graph, str(RAW_GRAPH_PATH))
    printf(
        f"  Raw graph: [green]{len(graph['entities'])}[/green] entities, "
        f"[green]{len(graph['relationships'])}[/green] relationships"
    )
    return graph


def stage_resolve() -> dict:
    """Raw graph -> entity-resolved graph -> data/resolved_graph.json"""
    printf("[bold cyan]Stage: entity resolution[/bold cyan]")
    resolved = resolve_entities(graph_path=str(RAW_GRAPH_PATH))
    save_graph(resolved, str(RESOLVED_PATH))
    printf(
        f"  Resolved graph: [green]{len(resolved['entities'])}[/green] entities, "
        f"[green]{len(resolved['relationships'])}[/green] relationships"
    )
    return resolved


def stage_neo4j(resolved: dict) -> None:
    """Resolved graph -> Neo4j"""
    printf("[bold cyan]Stage: load Neo4j[/bold cyan]")
    loader = Neo4jGraphLoader(uri=NEO4J_URI, username=NEO4J_USER, password=NEO4J_PASSWORD)
    try:
        loader.clear_database()
        loader.create_constraints()
        loader.load_graph(str(RESOLVED_PATH))
        printf(
            f"  Loaded [green]{len(resolved['entities'])}[/green] entities and "
            f"[green]{len(resolved['relationships'])}[/green] relationships into Neo4j"
        )
    finally:
        loader.close()


# ============================================================
# MAIN
# ============================================================

def main(skip_extract: bool = False) -> None:
    # api_key = os.getenv("OPENAI_API_KEY")
    # if not api_key:
    #     raise EnvironmentError(
    #         "OPENAI_API_KEY is not set.\n"
    #         "  export OPENAI_API_KEY='sk-...'"
    #     )

    client = OpenAI()
    t0 = time.time()

    # ---- 1. Chunks -------------------------------------------------------
    if CHUNKS_PATH.exists() and skip_extract:
        printf(f"[dim]Chunks: loading existing {CHUNKS_PATH}[/dim]")
        chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    else:
        chunks = stage_chunks()

    # ---- 2. Embeddings (optional) ----------------------------------------
    stage_embed(chunks)

    # ---- 3. Triple extraction --------------------------------------------
    if skip_extract and RAW_GRAPH_PATH.exists():
        printf(f"[dim]Extract: skipped — using existing {RAW_GRAPH_PATH}[/dim]")
    else:
        stage_extract(client, chunks)

    # ---- 4. Entity resolution --------------------------------------------
    resolved = stage_resolve()

    # ---- 5. Neo4j load ---------------------------------------------------
    stage_neo4j(resolved)

    printf(f"\n[bold green]Pipeline complete in {time.time() - t0:.1f}s[/bold green]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Skip PDF parsing and LLM extraction; use existing raw_graph.json",
    )
    args = parser.parse_args()
    main(skip_extract=args.skip_extract)