from pydantic import BaseModel
from typing import List, Optional

class QueryRequest(BaseModel):
    query: str
    prompt_version: Optional[str] = "v1"

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    retries: int
    status: str
