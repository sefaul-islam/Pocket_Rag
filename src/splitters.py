from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_documents(documents):
    splitter= RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
        length_function=len
    )
    return splitter.split_documents(documents)