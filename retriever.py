from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    encode_kwargs={"normalize_embeddings": True},
)

vector_store = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    url="http://localhost:6333",
    collection_name="csr_chunks",
)

retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)

results = retriever.invoke(
    "What CSR activities were conducted?"
)

for i, doc in enumerate(results, start=1):
    print(f"\nResult {i}")
    print(doc.metadata)
    print(doc.page_content[:500])