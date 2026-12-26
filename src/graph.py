from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.calculator import safe_calculate
from src.formatters import format_docs, format_source_label
from src.llm import llm
from src.memory import recent_history
from src.prompts import prompt as rag_prompt
from src.retriever import retrieve
from src.router import route_request
from src.schemas import RagResponse
from src.tools import tools


class AppState(MessagesState):
    intent: str
    standalone_query: str
    expression: str | None
    sources: list[str]
    answered: bool


CHAT_SYSTEM_PROMPT = SystemMessage(content=(
    "You are PocketRAG, a friendly local document assistant with persistent memory "
    "of earlier messages in this conversation thread. "
    "Respond concisely to greetings and conversation questions using chat history, "
    "and never claim you lack memory of details already present in the history. "
    "Do not invent facts about external documents."
))

AGENT_SYSTEM_PROMPT = SystemMessage(content=(
    "You are PocketRAG, a local document assistant handling a multi-step request.\n"
    "Rules:\n"
    "- Always use `search_documents` for facts from local documents.\n"
    "- Always use `calculate` for arithmetic.\n"
    "- Cite the document source names in your final answer.\n"
    "- If the documents don't have the answer, say you don't know."
))

structured_rag_llm = llm.with_structured_output(RagResponse, method="json_schema")
rag_chain = rag_prompt | structured_rag_llm
llm_with_tools = llm.bind_tools(tools)


def route_node(state: AppState):
    decision = route_request(state["messages"])
    intent = decision.intent
    expression = decision.expression

    if intent == "calculation":
        try:
            safe_calculate(expression or "")
        except ValueError:
            intent = "complex"
            expression = None
    return {
        "intent": decision.intent,
        "standalone_query": decision.query,
        "expression": decision.expression,
        "sources": [],
        "answered": True,
    }


def select_route(state: AppState) -> str:
    intent = state["intent"]
    # If router chose calculation without a clean expression, fall back to agent
    if intent == "calculation" and not state.get("expression"):
        return "agent"
    if intent in {"chat", "documents", "calculation"}:
        return intent
    return "agent"


def chat_node(state: AppState):
    history = recent_history(state["messages"][:-1])
    latest = state["messages"][-1]
    response = llm.invoke([CHAT_SYSTEM_PROMPT, *history, latest])
    return {"messages": [response], "sources": [], "answered": True}


def documents_node(state: AppState):
    docs = retrieve(state["standalone_query"])

    if not docs:
        return {
            "messages": [AIMessage(content="I don't know based on the available documents.")],
            "sources": [],
            "answered": False,
        }

    context = format_docs(docs)

    try:
        result = rag_chain.invoke({
            "context": context,
            "question": state["standalone_query"],
        })
        if result is None:
            raise ValueError("Structured output returned None")
    except Exception as err:
        print(f"[RAG error: {type(err).__name__}]")
        return {
            "messages": [AIMessage(content="Sorry, I couldn't format a grounded answer right now.")],
            "sources": [],
            "answered": False,
        }

    # Map numeric IDs like [1, 2] back to real filenames & chunk/page labels
    cited_sources: list[str] = []
    if result.answered:
        for idx in result.sources:
            if 1 <= idx <= len(docs):
                label = format_source_label(docs[idx - 1])
                if label not in cited_sources:
                    cited_sources.append(label)

    return {
        "messages": [AIMessage(content=result.answer)],
        "sources": cited_sources,
        "answered": result.answered,
    }


def calculation_node(state: AppState):
    expr = state.get("expression") or ""
    try:
        value = safe_calculate(expr)
        formatted = int(value) if isinstance(value, float) and value.is_integer() else value
        return {
            "messages": [AIMessage(content=f"{expr} = {formatted}")],
            "sources": [],
            "answered": True,
        }
    except ValueError as err:
        return {
            "messages": [AIMessage(content=f"Could not evaluate '{expr}': {err}")],
            "sources": [],
            "answered": False,
        }


def agent_node(state: AppState):
    messages = state["messages"]

    # Trim old turns while preserving the current turn's active tool calls/results
    last_human_idx = 0
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            last_human_idx = i
            break

    past = recent_history(messages[:last_human_idx])
    current_turn = messages[last_human_idx:]

    response = llm_with_tools.invoke([AGENT_SYSTEM_PROMPT, *past, *current_turn])
    return {"messages": [response]}


builder = StateGraph(AppState)

builder.add_node("route", route_node)
builder.add_node("chat", chat_node)
builder.add_node("documents", documents_node)
builder.add_node("calculation", calculation_node)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "route")
builder.add_conditional_edges(
    "route",
    select_route,
    {
        "chat": "chat",
        "documents": "documents",
        "calculation": "calculation",
        "agent": "agent",
    },
)
builder.add_edge("chat", END)
builder.add_edge("documents", END)
builder.add_edge("calculation", END)
builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")

def build_graph(checkpointer=None):
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


app_graph = build_graph()