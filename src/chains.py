from src.llm import llm
from src.prompts import prompt
from src.retriever import retriever
from src.formatters import formatter
from src.schemas import RagResponse
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableBranch
)

structured_llm = llm.with_structured_output(
    RagResponse,
    method="json_schema"
)

parallel = RunnableParallel(
    context = retriever | formatter,
    question = RunnablePassthrough()
)

generation_chain = prompt | structured_llm

branch = RunnableBranch(
    (
        lambda data : not data["context"].strip(),
        lambda data: RagResponse(
            answer="I don't know based on the available documents.",
            sources=[],
            answered=False
        )
    ),
    generation_chain
)

chain = parallel | branch