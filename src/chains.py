from src.llm import llm
from src.prompts import prompt
from langchain_core.output_parsers import StrOutputParser

parser = StrOutputParser()

chain = prompt | llm | parser