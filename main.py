from src.retriever import retriever
from src.chains import chain


def main():
    query = input("Ask a question: ")

    documents = retriever.invoke(query)

    context = "\n\n".join(
        doc.page_content for doc in documents
    )

    for chunk in chain.stream({
        "context": context,
        "question": query
    }):
        print(chunk, end="", flush=True)

    print()


if __name__ == "__main__":
    main()