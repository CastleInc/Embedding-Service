"""
Data models for the embedding service.
"""
from pydantic import BaseModel
from typing import List, Union


class Metadata(BaseModel):
    page: int
    file_path: str
    file_name: str
    score: float = 0.0
    text: str = ""
    count: int


class UserQuery(BaseModel):
    input: Union[str, List[str]]


class UserQueryResponse(BaseModel):
    metadata: List[Metadata]
    prompt: str
