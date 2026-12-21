from src.llm import llm

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)
from langchain_core.output_parsers import StrOutputParser


rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a search query rewriter.

Convert the latest question into a standalone question
that can be understood without conversation history.

Rules:
- Resolve pronouns using the conversation history.
- Replace ambiguous references with the relevant entity.
- Never answer the question.
- Return only the rewritten question.
- If already standalone, preserve the question.

Example 1:
Previous topic: Kubernetes
Question: What is its smallest unit?
Output: What is the smallest unit in Kubernetes?

Example 2:
Previous topic: Kubernetes Pods
Question: What is its purpose?
Output: What is the purpose of a Pod in Kubernetes?
"""),
    MessagesPlaceholder(variable_name="history"),
    ("human", "Rewrite this question: {question}")
])

rewrite_chain = rewrite_prompt | llm | StrOutputParser()