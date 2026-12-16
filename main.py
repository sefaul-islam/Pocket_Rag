from src.chains import chain


def main():
    query = input("Ask a question: ")

    for chunk in chain.stream(query):
        print(chunk,end="",flush=True)
    print()


if __name__ == "__main__":
    main()