"""
query.py
========

Ask questions against an already-ingested GraphRAG pipeline.

Run pipeline.py first to ingest. Then:

    python query.py                               # interactive loop
    python query.py --question "What is Sony's CSR budget?"
    python query.py --question "..." --top-chunks 15 --hops 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from neo4j import GraphDatabase
from rich import print as printf
from rich.panel import Panel
from rich.prompt import Prompt

from retrievers.graph_retriever import EntityLinker, GraphRetriever, ChunkStore, local_search
from bedrock_llm import make_bedrock_client, answer_with_nova
from config import load_settings


# ============================================================
# PATHS
# ============================================================

RESOLVED_PATH = Path("data/resolved_graph.json")
CHUNKS_PATH   = Path("data/chunks.json")

# Defaults (overridden by settings.json at runtime)
TOP_CHUNKS   = 10
TOP_ENTITIES = 3
HOPS         = 2


# ============================================================
# ANSWER GENERATION
# ============================================================

ANSWER_SYSTEM = """You are a precise assistant answering questions about
corporate CSR reports and policies.

Rules:
- Answer only from the provided context.
- If the context does not contain enough information, say so clearly.
- Keep answers concise and factual.
- When relevant, mention the source file and page number the information comes from."""


def build_answer_prompt(question: str, context_chunks: list) -> str:
    context_parts = []
    for i, chunk in enumerate(context_chunks, start=1):
        page        = chunk.get("page_no", "?")
        source_file = chunk.get("source_file") or chunk.get("source", "?")
        text        = chunk.get("chunk_text", "").strip()
        context_parts.append(f"[Chunk {i} | {source_file} | Page {page}]\n{text}")

    context = "\n\n---\n\n".join(context_parts)
    return f"Context:\n\n{context}\n\nQuestion: {question}"


def answer_question(
    question: str,
    bedrock_client,
    qa_model_id: str,
    linker: EntityLinker,
    retriever: GraphRetriever,
    store: ChunkStore,
    top_chunks: int = TOP_CHUNKS,
    top_entities: int = TOP_ENTITIES,
    hops: int = HOPS,
) -> dict:
    """
    Full query pipeline:
        question -> entity linking -> subgraph -> chunks -> Nova Micro -> answer

    Returns a dict with answer, linked entities, and source chunk metadata.
    """
    t0 = time.time()

    result = local_search(
        query=question,
        linker=linker,
        retriever=retriever,
        store=store,
        top_entities=top_entities,
        top_chunks=top_chunks,
        hops=hops,
    )

    if not result.chunks:
        return {
            "answer": (
                "I could not find relevant information in the knowledge graph "
                "for this question. Try rephrasing or check that the document "
                "was ingested."
            ),
            "linked_entities": result.linked_entities,
            "chunks_used": 0,
            "source_pages": [],
            "source_files": [],
            "latency_s": round(time.time() - t0, 2),
        }

    prompt = build_answer_prompt(question, result.chunks)
    answer = answer_with_nova(
        client=bedrock_client,
        model_id=qa_model_id,
        system_prompt=ANSWER_SYSTEM,
        user_prompt=prompt,
    )

    source_files = sorted({
        c.get("source_file") or c.get("source", "")
        for c in result.chunks
        if c.get("source_file") or c.get("source")
    })

    return {
        "answer": answer,
        "linked_entities": result.linked_entities,
        "chunks_used": len(result.chunks),
        "source_pages": sorted({c.get("page_no") for c in result.chunks if c.get("page_no")}),
        "source_files": source_files,
        "latency_s": round(time.time() - t0, 2),
    }


# ============================================================
# STARTUP: load everything once
# ============================================================

def load_components(settings: dict):
    """
    Load all query components from settings.json.
    Returns (bedrock_client, qa_model_id, linker, retriever, store, driver).
    """
    printf("[cyan]Loading resolved graph...[/cyan]")
    resolved = json.loads(RESOLVED_PATH.read_text(encoding="utf-8"))

    printf("[cyan]Building entity linker...[/cyan]")
    linker = EntityLinker.from_resolved(resolved["entities"])

    neo4j_cfg = settings["neo4j"]
    printf("[cyan]Connecting to Neo4j...[/cyan]")
    driver    = GraphDatabase.driver(
        neo4j_cfg["uri"], auth=(neo4j_cfg["username"], neo4j_cfg["password"])
    )
    retriever = GraphRetriever(driver)

    printf("[cyan]Loading chunk store...[/cyan]")
    store = ChunkStore(str(CHUNKS_PATH))

    aws_cfg = settings["aws"]
    printf("[cyan]Connecting to Bedrock (Nova Micro)...[/cyan]")
    bedrock_client = make_bedrock_client(
        region=aws_cfg["region"],
        access_key_id=aws_cfg.get("access_key_id", ""),
        secret_access_key=aws_cfg.get("secret_access_key", ""),
    )
    qa_model_id = settings["models"]["qa_model"]

    printf("[bold green]Ready.[/bold green]\n")
    return bedrock_client, qa_model_id, linker, retriever, store, driver


def print_result(question: str, result: dict) -> None:
    entity_str = ", ".join(
        f"{name} ({score:.2f})"
        for name, score in result["linked_entities"]
    ) or "none"

    pages      = result.get("source_pages", [])
    page_str   = ", ".join(str(p) for p in pages) if pages else "—"
    files      = result.get("source_files", [])
    file_str   = ", ".join(files) if files else "—"

    printf(Panel(
        result["answer"],
        title="[bold]Answer[/bold]",
        border_style="green",
    ))
    printf(
        f"[dim]Entities linked: {entity_str} | "
        f"Chunks used: {result['chunks_used']} | "
        f"Files: {file_str} | "
        f"Pages: {page_str} | "
        f"{result['latency_s']}s[/dim]"
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Query the CSR GraphRAG pipeline.")
    parser.add_argument("--question",    "-q", type=str, default=None)
    parser.add_argument("--top-chunks",  "-k", type=int, default=TOP_CHUNKS)
    parser.add_argument("--top-entities",      type=int, default=TOP_ENTITIES)
    parser.add_argument("--hops",              type=int, default=HOPS)
    args = parser.parse_args()

    settings = load_settings()
    bedrock_client, qa_model_id, linker, retriever, store, driver = load_components(settings)

    try:
        if args.question:
            result = answer_question(
                args.question,
                bedrock_client, qa_model_id,
                linker, retriever, store,
                top_chunks=args.top_chunks,
                top_entities=args.top_entities,
                hops=args.hops,
            )
            print_result(args.question, result)

        else:
            printf("[bold]CSR GraphRAG — ask questions about the ingested documents.[/bold]")
            printf("[dim]Type 'exit' or press Ctrl-C to quit.[/dim]\n")

            while True:
                question = Prompt.ask("[bold cyan]Question[/bold cyan]").strip()
                if not question or question.lower() in {"exit", "quit", "q"}:
                    break

                result = answer_question(
                    question,
                    bedrock_client, qa_model_id,
                    linker, retriever, store,
                    top_chunks=args.top_chunks,
                    top_entities=args.top_entities,
                    hops=args.hops,
                )
                print_result(question, result)
                printf()

    finally:
        driver.close()


if __name__ == "__main__":
    main()