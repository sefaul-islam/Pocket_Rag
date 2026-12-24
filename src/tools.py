from langchain_core.tools import tool
from src.calculator import safe_calculate
from src.formatters import format_docs
from src.retriever import retrieve


@tool
def search_documents(query: str) -> str:
    """Search local documents for information relevant to a question."""
    documents = retrieve(query)
    if not documents:
        return "No relevant documents found."
    return format_docs(documents)


@tool
def calculate(expression: str) -> str:
    """Evaluate a basic arithmetic expression like '(125 * 32) + 50'."""
    try:
        result = safe_calculate(expression)
        return str(result)
    except ValueError as err:
        return f"Calculation error: {err}"


tools = [search_documents, calculate]