from src.loaders import load_document
from src.splitters import split_documents
from src.embeddings import embeddings
from src.retriever import retrieve

documents = load_document("data/kubernetes.txt")
chunks = split_documents(documents)

texts = [chunk.page_content for chunk in chunks]
vectors = embeddings.embed_documents(texts)

results = retrieve(
    query="How do pods communicate?",
    chunks=chunks,
    vectors=vectors,
    k=2
)

for score, chunk in results:
    print(f"Similarity: {score:.4f}")
    print(chunk.page_content)
    print()