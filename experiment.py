from src.llm import llm
from langchain_core.messages import (
    HumanMessage,
    SystemMessage
)

messages = [
    SystemMessage(content="""
Use previous conversation messages to answer questions.
Give short and direct answers.
"""),
    HumanMessage(content="My name is Sefa.")
]

response = llm.invoke(messages)
messages.append(response)

messages.append(
    HumanMessage(content="What is my name?")
)

response = llm.invoke(messages)

print(response.content)