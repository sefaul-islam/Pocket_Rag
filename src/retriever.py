from src.vectorstore import vector_store
from langchain_core.runnables import RunnableLambda

DISTANCE_THRESHOLD = 1.0

def retrieve(query):
    results = vector_store.similarity_search_with_score(
        query=query,
        k=2
    )

    documents = []

    for doc, score in results:
        if score<=DISTANCE_THRESHOLD:
            documents.append(doc)
    return documents

retriever = RunnableLambda(retrieve)