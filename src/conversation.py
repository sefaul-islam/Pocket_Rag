from src.chains import chain
from src.query_rewriter import rewrite_chain

from langgraph.graph import (
    StateGraph, MessagesState, START, END
)
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import ( AIMessage,
                                     trim_messages,
)
from langchain_core.messages.utils import count_tokens_approximately


class State(MessagesState):
    standalone_question: str
    response: dict

def rewrite_query(state: State):
    question = state["messages"][-1].content
    history = state["messages"][:-1]

    history = trim_messages(
        history,
        max_tokens=1000,
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",
        allow_partial=False
    )

    print("History size:", len(history))
    print("History tokens:", count_tokens_approximately(history))

    if not history:
        return {"standalone_question": question}

    rewritten = rewrite_chain.invoke({
        "history": history,
        "question": question
    })

    print("Raw rewrite:", repr(rewritten))

    rewritten = rewritten.strip()

    if not rewritten.endswith("?"):
        rewritten = question

    return {"standalone_question": rewritten}

def answer_question(state: State):
    response = chain.invoke(
        state["standalone_question"]
    )

    return {"messages": [AIMessage(content=response.answer)],
            "response": response.model_dump()
            }


builder = StateGraph(State)

builder.add_node("rewrite", rewrite_query)
builder.add_node("answer", answer_question)

builder.add_edge(START, "rewrite")
builder.add_edge("rewrite", "answer")
builder.add_edge("answer", END)

conversation_graph = builder.compile(
    checkpointer=InMemorySaver()
)