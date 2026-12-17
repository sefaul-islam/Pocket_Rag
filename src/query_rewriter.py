from src.llm import llm

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)
from langchain_core.output_parsers import StrOutputParser


rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """
Rewrite the latest question using the conversation history
so it can be understood without previous messages.

Do not answer the question.
If the question is already standalone, return it unchanged.
Return only the rewritten question.
"""),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])

rewrite_chain = rewrite_prompt | llm | StrOutputParser()