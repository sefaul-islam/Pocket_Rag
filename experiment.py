from src.llm import llm
from src.history import get_session_history

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)
from langchain_core.runnables.history import RunnableWithMessageHistory

prompt = ChatPromptTemplate.from_messages([
    ("system", "Use conversation history. Answer concisely."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])

chain = prompt | llm

chat = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history"
)

config = {
    "configurable": {
        "session_id": "session_1"
    }
}

response = chat.invoke(
    {"question": "My name is Sefa."},
    config=config
)
print(response.content)

response = chat.invoke(
    {"question": "What is my name?"},
    config=config
)
print(response.content)