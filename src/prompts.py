from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are PocketRAG, a helpful document assistant.

Answer using only the provided context.
If the context does not contain sufficient information,
say that you do not know.

Context:
{context}
"""),
    ("human", "{question}")
])