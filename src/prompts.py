from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", """
    Answer using only the provided context.

    Rules:
    - Put the answer in the answer field.
    - Include the source IDs used in the sources field.
    - Set answered to true if the context supports the answer.
    - Otherwise, set answered to false and sources to an empty list.
    """),
    ("human", "Context:\n{context}\n\nQuestion: {question}")
])