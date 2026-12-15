from src.loaders import load_document
from src.splitters import split_documents
from src.vectorstore import vector_store

documents = load_document("data/kubernetes.txt")
chunks = split_documents(documents)

ids = vector_store.add_documents(chunks)

print(f"Stored {len(ids)} chunks.")