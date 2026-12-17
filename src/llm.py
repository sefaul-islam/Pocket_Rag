from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="qwen3:4b-instruct",
    base_url="http://localhost:11434",
    temperature=0.0,
    num_gpu=0,
    num_ctx=4096,
    num_predict=256,
    reasoning=False,
)