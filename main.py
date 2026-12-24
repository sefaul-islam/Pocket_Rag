from langchain_core.messages import HumanMessage
from src.config import settings
from src.graph import app_graph


def main():
    config = {
        "configurable": {"thread_id": "pocketrag_session"},
        "recursion_limit": settings.recursion_limit,
    }

    print("Welcome to PocketRAG!")
    print("Type 'exit' to quit.")

    while True:
        query = input("\nYou: ").strip()

        if query.lower() == "exit":
            break
        if not query:
            continue

        try:
            result = app_graph.invoke(
                {"messages": [HumanMessage(content=query)]},
                config=config,
            )
        except Exception as err:
            print(f"Error: {type(err).__name__}: {err}")
            continue

        print(f"\n[Intent: {result['intent']} | Query: {result['standalone_query']}]")
        print("PocketRAG:", result["messages"][-1].content)

        if result.get("sources"):
            print("Sources:", ", ".join(result["sources"]))

    print("Goodbye!")


if __name__ == "__main__":
    main()