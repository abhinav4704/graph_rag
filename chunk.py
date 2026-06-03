from __future__ import annotations

import re
from pathlib import Path

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# TOKENIZER
# ============================================================

enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(enc.encode(text))


# ============================================================
# RECORD CREATION
# ============================================================

def _safe_prefix(source_name: str) -> str:
    """Derive a filesystem-safe chunk ID prefix from a PDF path/name."""
    stem = Path(source_name).stem
    safe = re.sub(r"[^\w]", "_", stem)[:30].strip("_")
    return safe or "chunk"


def create_chunk_records(
    pages,
    source_name,
    chunk_id_prefix: str | None = None,
):
    """
    Convert page blocks into linear records while preserving document order.

    Parameters
    ----------
    pages          : output of read_pdfs.extract_pdf_structure
    source_name    : original PDF path/filename (stored as ``source``)
    chunk_id_prefix: optional prefix for chunk IDs (e.g. PDF stem).
                     Defaults to a sanitized version of source_name.
                     Use an explicit prefix when processing multiple PDFs
                     to guarantee ID uniqueness across documents.

    Each record includes:
        chunk_id    – "<prefix>_00001"
        source      – full source_name (path)
        source_file – just the filename (e.g. "report.pdf")
        page_no     – 1-based page number
        chunk_type  – "paragraph" | "table"
        token_count – tiktoken cl100k_base token count
        chunk_text  – raw text content
    """
    if chunk_id_prefix is None:
        chunk_id_prefix = _safe_prefix(source_name)

    source_file = Path(source_name).name

    records = []
    chunk_counter = 1

    for page in pages:

        page_no = page["page_no"]

        for block in page["blocks"]:

            text = block["content"]

            records.append(
                {
                    "chunk_id": f"{chunk_id_prefix}_{chunk_counter:05d}",
                    "source": source_name,
                    "source_file": source_file,
                    "page_no": page_no,
                    "chunk_type": block["type"],
                    "token_count": count_tokens(text),
                    "chunk_text": text,
                }
            )

            chunk_counter += 1

    return records


# ============================================================
# CHUNK LARGE PARAGRAPHS
# ============================================================

def chunk_records(
    records,
    max_paragraph_tokens=500,
    overlap=50
):
    """
    Tables:
        - remain unchanged

    Paragraphs:
        - split only if larger than max_paragraph_tokens
        - uses RecursiveCharacterTextSplitter
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_paragraph_tokens,
        chunk_overlap=overlap,
        length_function=count_tokens,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    final_chunks = []

    for record in records:

        # ----------------------------------
        # TABLES
        # ----------------------------------

        if record["chunk_type"] == "table":

            final_chunks.append(record)
            continue

        # ----------------------------------
        # SMALL PARAGRAPHS
        # ----------------------------------

        if record["token_count"] <= max_paragraph_tokens:

            final_chunks.append(record)
            continue

        # ----------------------------------
        # LARGE PARAGRAPHS
        # ----------------------------------

        parts = splitter.split_text(
            record["chunk_text"]
        )

        for idx, part in enumerate(parts, start=1):

            final_chunks.append(
                {
                    **record,

                    "chunk_id":
                        f"{record['chunk_id']}_{idx}",

                    "parent_chunk_id":
                        record["chunk_id"],

                    "chunk_text":
                        part,

                    "token_count":
                        count_tokens(part)
                }
            )

    return final_chunks