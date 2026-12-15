from src.vectorstore import vector_store

data = vector_store.get()

print(data["ids"])
print(data["documents"])
print(data["metadatas"])