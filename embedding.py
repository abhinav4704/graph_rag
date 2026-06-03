from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def build_documents(chunks):

    documents = []

    for chunk in chunks:

        metadata = {
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "page_no": chunk["page_no"],
            "chunk_type": chunk["chunk_type"],
            "token_count": chunk["token_count"],
        }

        if chunk.get("parent_chunk_id"):
            metadata["parent_chunk_id"] = chunk["parent_chunk_id"]

        documents.append(
            Document(
                page_content=chunk["chunk_text"],
                metadata=metadata,
            )
        )

    return documents


def embed_and_store(
    chunks,
    collection_name: str,
    qdrant_url: str = "http://localhost:6333",
):

    documents = build_documents(chunks)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    vector_store = QdrantVectorStore.from_documents(
        documents=documents,
        embedding=embeddings,
        url=qdrant_url,
        collection_name=collection_name,
    )

    return vector_store