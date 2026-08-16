from pydantic import BaseModel, Field


class ChunkRef(BaseModel):
  content: str
  source: str | None = None
  score: float | None = None


class EvalResult(BaseModel):
  score: int = Field(ge=0, le=10)
  justification: str


class QueryResult(BaseModel):
  user_question: str
  system_answer: str
  chunks_related: list[ChunkRef]
  evaluation: EvalResult | None = None
