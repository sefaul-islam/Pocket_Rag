from src.llm import llm

response = llm.invoke("What is Kubernetes?")

print(response.content)
