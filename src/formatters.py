from langchain_core.runnables import RunnableLambda

def format_docs(documents):
    formatted_docs = []
    for i,doc in enumerate(documents,start=1):
        source = doc.metadata.get("source","Unknown")

        formatted_docs.append(
            f"[{i}]\nSource: {source}\n"
            f"Content: {doc.page_content}"
        )
    return "\n\n".join(formatted_docs)

formatter = RunnableLambda(format_docs)