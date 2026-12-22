from langchain_core.tools import tool
from src.retriever import retriever
from src.formatters import formatter


@tool
def search_documents(query: str) -> str:
    """Search local documents for information relevant to a question."""

    documents = retriever.invoke(query)
    print("Searching documents:", query)

    if not documents:
        return "No relevant documents found."

    return formatter.invoke(documents)


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


tools = [search_documents, multiply, add]