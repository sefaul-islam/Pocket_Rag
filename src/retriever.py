from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from src.bm25 import BM25Index
from src.config import settings
from src.formatters import format_source_label
from src.vectorstore import vector_store

_bm25_index: BM25Index | None = None


def _chunk_key(doc: Document) -> tuple:
    """Unique identifier to merge the same chunk across Vector & BM25 results."""
    return (doc.metadata.get("source"), doc.metadata.get("chunk_index"))


def _get_bm25_index() -> BM25Index:
    """Build the BM25 index lazily from chunks already stored in ChromaDB."""
    global _bm25_index
    if _bm25_index is None:
        raw = vector_store.get(include=["documents", "metadatas"])
        docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(raw["documents"], raw["metadatas"])
        ]
        _bm25_index = BM25Index(docs)
    return _bm25_index


def hybrid_search(query: str, top_k: int = settings.top_k) -> list[tuple[Document, float]]:
    """Run Vector + BM25 search and combine rankings with Reciprocal Rank Fusion."""
    candidate_k = top_k * 2

    # 1. Dense vector search (filtered by distance threshold)
    raw_vector = vector_store.similarity_search_with_score(query=query, k=candidate_k)
    vector_docs = [
        doc for doc, distance in raw_vector
        if distance <= settings.distance_threshold
    ]

    # 2. Sparse BM25 keyword search (already filtered to score > 0)
    bm25_hits = _get_bm25_index().search(query=query, k=candidate_k)
    bm25_docs = [doc for doc, _ in bm25_hits]

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_scores: dict[tuple, float] = {}
    docs_by_key: dict[tuple, Document] = {}

    for rank, doc in enumerate(vector_docs, start=1):
        key = _chunk_key(doc)
        docs_by_key[key] = doc
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (settings.rrf_k + rank)

    for rank, doc in enumerate(bm25_docs, start=1):
        key = _chunk_key(doc)
        docs_by_key[key] = doc
        rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (settings.rrf_k + rank)

    ranked_keys = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)
    return [(docs_by_key[key], rrf_scores[key]) for key in ranked_keys[:top_k]]


def retrieve(query: str) -> list[Document]:
    return [doc for doc, _ in hybrid_search(query)]


retriever = RunnableLambda(retrieve)


def inspect_query(query: str) -> None:
    """Print raw Vector distances, BM25 scores, and final Hybrid RRF ranking."""
    print(f"\n=== Query: {query!r} ===")

    vec_results = vector_store.similarity_search_with_score(query=query, k=settings.top_k)
    print("  Vector (lower distance = better):")
    for doc, dist in vec_results:
        status = "PASS" if dist <= settings.distance_threshold else "DROP"
        print(f"    [{status}] dist={dist:.3f} | {format_source_label(doc)}")

    bm25_results = _get_bm25_index().search(query=query, k=settings.top_k)
    print("  BM25 (higher score = better):")
    if not bm25_results:
        print("    (no keyword matches)")
    for doc, score in bm25_results:
        print(f"    score={score:.3f} | {format_source_label(doc)}")

    fused = hybrid_search(query)
    print("  Hybrid RRF Top Results:")
    if not fused:
        print("    (none -> will abstain)")
    for rank, (doc, score) in enumerate(fused, start=1):
        print(f"    #{rank} rrf={score:.4f} | {format_source_label(doc)}")


if __name__ == "__main__":
    sample_queries = [
        "What is a Pod in Kubernetes?",                 # standard in-doc
        "How do I keep database files after container stops?",  # synonym (Volumes!)
        "What does ClusterIP or NodePort do?",          # exact technical terms
        "docker compose up",                            # exact CLI command
        "What is the capital of France?",               # out-of-scope
    ]
    for q in sample_queries:
        inspect_query(q)