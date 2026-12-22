import argparse

from src.conversation import conversation_graph
from src.agent import agent_graph
from langchain_core.messages import HumanMessage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", action="store_true")
    args = parser.parse_args()

    graph = agent_graph if args.agent else conversation_graph

    config = {
        "configurable": {
            "thread_id": "agent_1" if args.agent else "conversation_1"
        },
        "recursion_limit": 12
    }

    print("Welcome to PocketRAG!")
    print("Mode:", "Agentic RAG" if args.agent else "Traditional RAG")
    print("Type 'exit' to quit.")

    while True:
        query = input("\nYou: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        result = graph.invoke({
            "messages": [HumanMessage(content=query)]
        }, config=config)

        print("PocketRAG:", result["messages"][-1].content)

        if not args.agent:
            print("Sources:", result["response"]["sources"])
            print("Answered:", result["response"]["answered"])

    print("Goodbye!")


if __name__ == "__main__":
    main()