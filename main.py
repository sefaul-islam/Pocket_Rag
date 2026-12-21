from src.conversation import conversation_graph
from langchain_core.messages import HumanMessage


def main():
    config = {
        "configurable": {
            "thread_id": "conversation_1"
        }
    }

    print("Welcome to PocketRAG!")
    print("Type 'exit' to quit.")

    while True:
        query = input("\nYou: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        result = conversation_graph.invoke({
            "messages": [HumanMessage(content=query)]
        }, config=config)

        print("Rewritten:", result["standalone_question"])
        print("PocketRAG:", result["messages"][-1].content)

        # New additions
        print("Sources:", result["response"]["sources"])
        print("Answered:", result["response"]["answered"])

    print("Goodbye!")


if __name__ == "__main__":
    main()