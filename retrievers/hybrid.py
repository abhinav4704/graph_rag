# hybrid.py

import json

from rank_bm25 import BM25Okapi

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

from sentence_transformers import CrossEncoder


# ============================================================
# CONFIG
# ============================================================

CHUNKS_FILE = "data/chunks.json"

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "csr_chunks"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# ============================================================
# LOAD CHUNKS
# ============================================================

def load_chunks():

    with open(
        CHUNKS_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


# ============================================================
# DENSE RETRIEVER
# ============================================================

def get_vector_store():

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True
        },
    )

    return QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME,
    )


# ============================================================
# BM25
# ============================================================

def bm25_search(
    chunks,
    query,
    k=20
):

    tokenized_corpus = [
        chunk["chunk_text"].lower().split()
        for chunk in chunks
    ]

    bm25 = BM25Okapi(
        tokenized_corpus
    )

    scores = bm25.get_scores(
        query.lower().split()
    )

    ranked = sorted(
        zip(chunks, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked[:k]


# ============================================================
# RRF
# ============================================================

def rrf_fusion(
    dense_results,
    bm25_results,
    k=60
):

    scores = {}

    chunk_map = {}

    # --------------------------
    # Dense
    # --------------------------

    for rank, (doc, _) in enumerate(
        dense_results
    ):

        chunk_id = doc.metadata[
            "chunk_id"
        ]

        chunk_map[chunk_id] = {
            "chunk_id": chunk_id,
            "chunk_text":
                doc.page_content,
            "metadata":
                doc.metadata,
        }

        scores[chunk_id] = (
            scores.get(chunk_id, 0)
            + 1 / (k + rank + 1)
        )

    # --------------------------
    # BM25
    # --------------------------

    for rank, (chunk, _) in enumerate(
        bm25_results
    ):

        chunk_id = chunk["chunk_id"]

        chunk_map[chunk_id] = chunk

        scores[chunk_id] = (
            scores.get(chunk_id, 0)
            + 1 / (k + rank + 1)
        )

    ranked = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return [
        chunk_map[chunk_id]
        for chunk_id, _ in ranked
    ]


# ============================================================
# RERANKER
# ============================================================

def rerank(
    query,
    chunks,
    top_k=5
):

    model = CrossEncoder(
        RERANKER_MODEL
    )

    pairs = [
        (
            query,
            chunk["chunk_text"]
        )
        for chunk in chunks
    ]

    scores = model.predict(
        pairs
    )

    ranked = sorted(
        zip(chunks, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked[:top_k]


# ============================================================
# MAIN HYBRID FUNCTION
# ============================================================

def hybrid_retrieve(
    query,
    dense_k=20,
    bm25_k=20,
    final_k=5
):

    chunks = load_chunks()

    vector_store = get_vector_store()

    # --------------------------
    # Dense Search
    # --------------------------

    dense_results = (
        vector_store
        .similarity_search_with_score(
            query=query,
            k=dense_k
        )
    )

    # --------------------------
    # BM25 Search
    # --------------------------

    bm25_results = bm25_search(
        chunks,
        query,
        k=bm25_k
    )

    # --------------------------
    # RRF Fusion
    # --------------------------

    fused_chunks = rrf_fusion(
        dense_results,
        bm25_results
    )

    # --------------------------
    # Cross Encoder
    # --------------------------

    reranked = rerank(
        query,
        fused_chunks[:20],
        top_k=final_k
    )

    return reranked


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    results = hybrid_retrieve(
        "What are the responsibilities of the CSR committee?"
    )

    for rank, (chunk, score) in enumerate(
        results,
        start=1
    ):

        print("\n" + "=" * 80)
        print(f"Rank: {rank}")
        print(f"Reranker Score: {score:.4f}")

        print("\nMetadata:")
        print(
            chunk.get(
                "metadata",
                {}
            )
        )

        print("\nContent:")
        print(
            chunk["chunk_text"][:1000]
        )