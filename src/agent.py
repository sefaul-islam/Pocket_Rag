from src.llm import llm
from src.tools import tools

from uuid import uuid4
from langchain_core.messages import SystemMessage, AIMessage , HumanMessage
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver


llm_with_tools = llm.bind_tools(tools)

system_message = SystemMessage(content="""
You are PocketRAG, a local document assistant.

Rules:
- Always call search_documents before answering factual
  or technical questions.
- Never ask the user for permission to search documents.
- Use arithmetic tools for calculations.
- Answer greetings and conversation-related questions directly.
- Resolve follow-up questions using conversation history.
- If retrieved documents contain insufficient information,
  say you don't know.
- Cite the document source for factual answers.
- Never invent tool results.
""")


def call_model(state: MessagesState):
    latest = state["messages"][-1]

    if isinstance(latest, HumanMessage):
        if latest.content.startswith("/docs "):

            query = latest.content[6:].strip()

            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{
                            "name": "search_documents",
                            "args": {"query": query},
                            "id": str(uuid4()),
                            "type": "tool_call"
                        }]
                    )
                ]
            }

    messages = [system_message] + state["messages"]
    response = llm_with_tools.invoke(messages)

    print("Tool calls:", response.tool_calls)

    return {"messages": [response]}


builder = StateGraph(MessagesState)

builder.add_node("llm", call_model)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "llm")
builder.add_conditional_edges("llm", tools_condition)
builder.add_edge("tools", "llm")

agent_graph = builder.compile(
    checkpointer=InMemorySaver()
)