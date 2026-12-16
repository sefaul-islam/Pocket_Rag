from src.llm import llm
from src.prompts import prompt
from src.retriever import retriever
from src.formatters import formatter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableBranch
)

parser = StrOutputParser()

parallel = RunnableParallel(
    context = retriever | formatter,
    question = RunnablePassthrough()
)

generation_chain = prompt | llm | parser

branch = RunnableBranch(
    (
        lambda data: not data["context"].strip(),
        lambda data: "I don't know based on the available documents"
    ),
    generation_chain
)

chain = parallel | branch