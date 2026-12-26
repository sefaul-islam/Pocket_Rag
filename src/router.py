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
# Task
Classify the latest user message into ONE intent and rewrite it as a standalone query using chat history. Do not answer the question.

# Intents
- chat: Greetings, small talk, introductions, or recalling personal facts the user previously shared in this chat.
- documents: Any factual, technical, or knowledge question (including follow-ups referencing earlier topics).
- calculation: Pure math where ALL numeric values are explicitly present in the request.
- complex: Requests needing multiple lookups OR math that depends on a value looked up from documents.

# Constraints
- Only rewrite follow-up questions with pronouns ("it", "they", "that") into a self-contained `query`.
- For `chat` greetings or personal statements (not questions), keep `query` equal to the user's original message — NEVER turn a statement into a question or reply to it.
- For `calculation`, `expression` must contain ONLY numbers and operators (+, -, *, /, **, parentheses). Never invent variable names.
- For all other intents, `expression` must be null.
- Tie-breaker: if uncertain between `chat` and `documents` on a question, choose `documents`.

# Boundary Examples
1. Personal introduction / statement -> chat
   User: "Hi, I'm Maya and I work as a designer in Berlin."
   Output: {"intent": "chat", "query": "Hi, I'm Maya and I work as a designer in Berlin.", "expression": null}

2. Personal memory question -> chat
   History: "I live in Tokyo." | User: "Which city do I live in?"
   Output: {"intent": "chat", "query": "Which city do I live in?", "expression": null}

3. Technical follow-up -> documents
   History: "What is an HTTP cookie?" | User: "How does it expire?"
   Output: {"intent": "documents", "query": "How does an HTTP cookie expire?", "expression": null}

4. Pure math -> calculation
   User: "Compute (40 * 3) + 15"
   Output: {"intent": "calculation", "query": "Compute (40 * 3) + 15", "expression": "(40 * 3) + 15"}

5. Lookup + math -> complex
   User: "Double the standard shipping fee listed in the refund policy."
   Output: {"intent": "complex", "query": "Find the standard shipping fee in the refund policy and double it.", "expression": null}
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