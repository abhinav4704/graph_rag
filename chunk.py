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

def create_chunk_records(
    pages,
    source_name
):
    """
    Convert page blocks into linear records while
    preserving document order.

    Input:

    [
        {
            "page_no": 1,
            "blocks": [
                {
                    "type": "paragraph",
                    "content": "..."
                },
                {
                    "type": "table",
                    "content": "..."
                }
            ]
        }
    ]

    Output:

    [
        {
            "chunk_id": "chunk_00001",
            ...
        }
    ]
    """

    records = []

    chunk_counter = 1

    for page in pages:

        page_no = page["page_no"]

        for block in page["blocks"]:

            text = block["content"]

            records.append(
                {
                    "chunk_id": f"chunk_{chunk_counter:05d}",
                    "source": source_name,
                    "page_no": page_no,
                    "chunk_type": block["type"],
                    "token_count": count_tokens(text),
                    "chunk_text": text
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