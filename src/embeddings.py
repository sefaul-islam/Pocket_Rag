from langchain_ollama import OllamaEmbeddings
from src.config import settings

embeddings = OllamaEmbeddings(
    model= settings.embedding_model,
    base_url= settings.ollama_base_url
)