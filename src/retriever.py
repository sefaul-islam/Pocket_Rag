from langchain_core.runnables import RunnableLambda
from src.config import settings
from src.vectorstore import vector_store


def retrieve(query: str):
    results = vector_store.similarity_search_with_score(
        query=query,
        k=settings.top_k,
    )

    return [
        doc for doc, score in results
        if score <= settings.distance_threshold
    ]


retriever = RunnableLambda(retrieve)