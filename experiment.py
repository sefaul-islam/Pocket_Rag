from src.llm import llm
from pydantic import BaseModel


class RagResponse(BaseModel):
    answer: str
    sources: list[int]
    answered: bool


structured_llm = llm.with_structured_output(
    RagResponse,
    method="json_schema"
)

result = structured_llm.invoke("""
Use only the provided context.
If the context is insufficient, set answered to false
and sources to an empty list.

Context:
[1] Kubernetes is a container orchestration platform.

Question: What is Kubernetes?
""")

print(result)
print(type(result))
print(result.answer)