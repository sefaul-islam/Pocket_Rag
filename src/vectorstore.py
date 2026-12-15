from langchain_chroma import Chroma
from src.embeddings import embeddings

vector_store = Chroma(
    collection_name="pocketrag",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)