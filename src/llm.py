from langchain_ollama import ChatOllama
from src.config import settings

llm = ChatOllama(
    model=settings.llm_model,
    base_url= settings.ollama_base_url,
    temperature= settings.temperature,
    num_ctx= settings.num_ctx,
    num_predict= settings.num_predict,
    reasoning=False,
)