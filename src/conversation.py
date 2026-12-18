from src.chains import chain
from src.query_rewriter import rewrite_chain

from langgraph.graph import (
    StateGraph, MessagesState, START, END
)
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import AIMessage


class State(MessagesState):
    standalone_question: str


def rewrite_query(state: State):
    question = state["messages"][-1].content
    history = state["messages"][:-1]
    history = history[-6:]

    if not history:
        return {"standalone_question": question}

    rewritten = rewrite_chain.invoke({
        "history": history,
        "question": question
    })

    return {"standalone_question": rewritten.strip() or question}


def answer_question(state: State):
    answer = chain.invoke(
        state["standalone_question"]
    )

    return {"messages": [AIMessage(content=answer)]}


builder = StateGraph(State)

builder.add_node("rewrite", rewrite_query)
builder.add_node("answer", answer_question)

builder.add_edge(START, "rewrite")
builder.add_edge("rewrite", "answer")
builder.add_edge("answer", END)

conversation_graph = builder.compile(
    checkpointer=InMemorySaver()
)