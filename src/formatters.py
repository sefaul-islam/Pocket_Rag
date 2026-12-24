from langchain_core.runnables import RunnableLambda


def format_source_label(doc) -> str:
    source = doc.metadata.get("source", "Unknown")
    if "page" in doc.metadata:
        return f"{source} (page {doc.metadata['page']})"
    if "chunk_index" in doc.metadata:
        return f"{source} (chunk {doc.metadata['chunk_index']})"
    return source


def format_docs(documents) -> str:
    formatted_docs = []
    for i, doc in enumerate(documents, start=1):
        label = format_source_label(doc)
        formatted_docs.append(
            f"[{i}]\nSource: {label}\nContent: {doc.page_content}"
        )
    return "\n\n".join(formatted_docs)


formatter = RunnableLambda(format_docs)