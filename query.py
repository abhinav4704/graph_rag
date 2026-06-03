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
import os
import time
from pathlib import Path

from neo4j import GraphDatabase
from openai import OpenAI
from rich import print as printf
from rich.panel import Panel
from rich.prompt import Prompt

from retrievers.graph_retriever import EntityLinker, GraphRetriever, ChunkStore, local_search


# ============================================================
# CONFIG
# ============================================================

RESOLVED_PATH = Path("data/resolved_graph.json")
CHUNKS_PATH   = Path("data/chunks.json")

NEO4J_URI      = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

OPENAI_MODEL   = "gpt-4o-mini"
TOP_CHUNKS     = 10
TOP_ENTITIES   = 3
HOPS           = 2


# ============================================================
# ANSWER GENERATION
# ============================================================

ANSWER_SYSTEM = """You are a precise assistant answering questions about
corporate CSR reports and policies.

Rules:
- Answer only from the provided context.
- If the context does not contain enough information, say so clearly.
- Keep answers concise and factual.
- When relevant, mention which page or section the information comes from."""


def build_answer_prompt(question: str, context_chunks: list) -> str:
    context_parts = []
    for i, chunk in enumerate(context_chunks, start=1):
        page = chunk.get("page_no", "?")
        text = chunk.get("chunk_text", "").strip()
        context_parts.append(f"[Chunk {i} | Page {page}]\n{text}")

    context = "\n\n---\n\n".join(context_parts)
    return f"Context:\n\n{context}\n\nQuestion: {question}"


def answer_question(
    question: str,
    client: OpenAI,
    linker: EntityLinker,
    retriever: GraphRetriever,
    store: ChunkStore,
    top_chunks: int = TOP_CHUNKS,
    top_entities: int = TOP_ENTITIES,
    hops: int = HOPS,
) -> dict:
    """
    Full query pipeline:
        question -> entity linking -> subgraph -> chunks -> LLM -> answer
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
            "latency_s": round(time.time() - t0, 2),
        }

    prompt = build_answer_prompt(question, result.chunks)

    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user",   "content": prompt},
        ],
        temperature=0,
    )
    answer = response.choices[0].message.content.strip()

    return {
        "answer": answer,
        "linked_entities": result.linked_entities,
        "chunks_used": len(result.chunks),
        "source_pages": sorted({c.get("page_no") for c in result.chunks if c.get("page_no")}),
        "latency_s": round(time.time() - t0, 2),
    }


# ============================================================
# STARTUP: load everything once
# ============================================================

def load_components():
    """Load all components once. Reused across every question."""
    printf("[cyan]Loading resolved graph...[/cyan]")
    resolved = json.loads(RESOLVED_PATH.read_text(encoding="utf-8"))

    printf("[cyan]Building entity linker...[/cyan]")
    linker = EntityLinker.from_resolved(resolved["entities"])

    printf("[cyan]Connecting to Neo4j...[/cyan]")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    retriever = GraphRetriever(driver)

    printf("[cyan]Loading chunk store...[/cyan]")
    store = ChunkStore(str(CHUNKS_PATH))

    printf("[cyan]Connecting to OpenAI...[/cyan]")
  
    client = OpenAI(api_key=api_key)

    printf("[bold green]Ready.[/bold green]\n")
    return client, linker, retriever, store, driver


def print_result(question: str, result: dict) -> None:
    entity_str = ", ".join(
        f"{name} ({score:.2f})"
        for name, score in result["linked_entities"]
    ) or "none"

    pages = result.get("source_pages", [])
    page_str = ", ".join(str(p) for p in pages) if pages else "—"

    printf(Panel(
        result["answer"],
        title="[bold]Answer[/bold]",
        border_style="green",
    ))
    printf(
        f"[dim]Entities linked: {entity_str} | "
        f"Chunks used: {result['chunks_used']} | "
        f"Pages: {page_str} | "
        f"{result['latency_s']}s[/dim]"
    )


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Query the CSR GraphRAG pipeline.")
    parser.add_argument("--question",   "-q", type=str, default=None)
    parser.add_argument("--top-chunks", "-k", type=int, default=TOP_CHUNKS)
    parser.add_argument("--top-entities",     type=int, default=TOP_ENTITIES)
    parser.add_argument("--hops",             type=int, default=HOPS)
    args = parser.parse_args()

    client, linker, retriever, store, driver = load_components()

    try:
        if args.question:
            # Single question mode
            result = answer_question(
                args.question, client, linker, retriever, store,
                top_chunks=args.top_chunks,
                top_entities=args.top_entities,
                hops=args.hops,
            )
            print_result(args.question, result)

        else:
            # Interactive loop
            printf("[bold]CSR GraphRAG — ask questions about the ingested document.[/bold]")
            printf("[dim]Type 'exit' or press Ctrl-C to quit.[/dim]\n")

            while True:
                question = Prompt.ask("[bold cyan]Question[/bold cyan]").strip()
                if not question or question.lower() in {"exit", "quit", "q"}:
                    break

                result = answer_question(
                    question, client, linker, retriever, store,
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