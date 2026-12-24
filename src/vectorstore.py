from langchain_chroma import Chroma
from src.embeddings import embeddings
from src.config import settings

vector_store = Chroma(
    collection_name= settings.collection_name,
    embedding_function=embeddings,
    persist_directory= settings.chroma_dir
)