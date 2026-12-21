from pydantic import BaseModel


class RagResponse(BaseModel):
    answer: str
    sources: list[int]
    answered: bool