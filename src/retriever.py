from src.similarity import cosine_similarity
from src.embeddings import embeddings

def retrieve(query, chunks, vectors, k=3):
    query_vector = embeddings.embed_query(query)

    results = []

    for chunk, vector in zip(chunks, vectors):
        score = cosine_similarity(query_vector, vector)
        results.append((score, chunk))

    results.sort(key=lambda item: item[0], reverse=True)

    return results[:k]