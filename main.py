import argparse
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from ingest import get_indexed_sources, ingest_directory
from src.config import settings
from src.graph import build_graph


def print_help() -> None:
    print(
        "\nCommands:\n"
        "  /sources  - list indexed documents and chunk counts\n"
        "  /new      - start a fresh conversation thread\n"
        "  /debug    - toggle intent/query debug output\n"
        "  /help     - show this help message\n"
        "  exit      - quit PocketRAG"
    )


def print_sources() -> None:
    indexed = get_indexed_sources()
    if not indexed:
        print("No documents indexed yet. Run: python main.py ingest")
        return
    print("\nIndexed documents:")
    for source, entry in sorted(indexed.items()):
        print(f"  - {source} ({len(entry['ids'])} chunks)")


def run_chat(thread_id: str) -> None:
    db_path = Path(settings.memory_db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    show_debug = True
    current_thread = thread_id

    print("Welcome to PocketRAG!")
    print(f"Thread: {current_thread} (persistent memory: {db_path})")
    print("Type '/help' for commands or 'exit' to quit.")

    with SqliteSaver.from_conn_string(str(db_path)) as checkpointer:
        graph = build_graph(checkpointer=checkpointer)

        while True:
            try:
                query = input("\nYou: ").strip()
            except (KeyboardInterrupt, EOFError):
                break

            if not query:
                continue
            if query.lower() in {"exit", "quit"}:
                break
            if query == "/help":
                print_help()
                continue
            if query == "/sources":
                print_sources()
                continue
            if query == "/debug":
                show_debug = not show_debug
                print(f"Debug output: {'ON' if show_debug else 'OFF'}")
                continue
            if query == "/new":
                current_thread = f"thread_{uuid4().hex[:8]}"
                print(f"Started new thread: {current_thread}")
                continue

            config = {
                "configurable": {"thread_id": current_thread},
                "recursion_limit": settings.recursion_limit,
            }

            try:
                result = graph.invoke(
                    {"messages": [HumanMessage(content=query)]},
                    config=config,
                )
            except Exception as err:
                print(f"Error: {type(err).__name__}: {err}")
                continue

            if show_debug:
                print(f"\n[Intent: {result['intent']} | Query: {result['standalone_query']}]")
            print("PocketRAG:", result["messages"][-1].content)

            if result.get("sources"):
                print("Sources:", ", ".join(result["sources"]))

    print("\nGoodbye!")


def main() -> None:
    parser = argparse.ArgumentParser(description="PocketRAG: Local Hybrid & Agentic RAG CLI")
    subparsers = parser.add_subparsers(dest="command")

    chat_parser = subparsers.add_parser("chat", help="Start interactive chat (default)")
    chat_parser.add_argument("--thread", default="default", help="Conversation thread ID")

    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents into ChromaDB")
    ingest_parser.add_argument("--dir", default=settings.data_dir, help="Documents folder")
    ingest_parser.add_argument("--reset", action="store_true", help="Clear DB and rebuild")

    subparsers.add_parser("eval", help="Run the automated AI evaluation suite")

    args = parser.parse_args()

    if args.command == "ingest":
        ingest_directory(data_dir=args.dir, reset=args.reset)
    elif args.command == "eval":
        from tests.run_eval import run_eval
        run_eval()
    else:
        thread = getattr(args, "thread", "default")
        run_chat(thread_id=thread)


if __name__ == "__main__":
    main()