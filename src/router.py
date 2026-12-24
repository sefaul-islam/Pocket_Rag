from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage

from src.llm import llm
from src.memory import recent_history


class RouteDecision(BaseModel):
    intent: Literal["chat", "documents", "calculation", "complex"]
    query: str = Field(min_length=1)
    expression: str | None = None


router_model = llm.with_structured_output(
    RouteDecision,
    method="json_schema"
)


router_prompt = SystemMessage(content="""
Classify the latest user request into one intent:

chat:
Greetings, personal introductions and conversation memory.

documents:
Factual or technical questions requiring document retrieval.

calculation:
Arithmetic where all necessary operands are provided.

complex:
Requests requiring multiple document searches or
calculations using information from documents.

Rewrite the request into a standalone question using history.

For calculation requests, provide the arithmetic expression.
Preserve the original operands. If unclear, leave expression null.

For other requests, expression must be null.

When uncertain, choose documents.
Do not answer the question.
""")


def route_request(messages):
    question = messages[-1].content
    history = recent_history(messages[:-1])

    try:
        decision = router_model.invoke([
            router_prompt,
            *history,
            HumanMessage(content=question)
        ])

        if decision is None or not decision.query.strip():
            raise ValueError("Empty rewritten query")

        return decision

    except Exception as error:
        print(f"Router error: {type(error).__name__}: {error}")

        return RouteDecision(
            intent="documents",
            query=question
        )