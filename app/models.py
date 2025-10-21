"""
Pydantic models for request/response validation.
All data models in a single file.
"""
from typing import List, Dict, Any
from pydantic import BaseModel, Field


class Metadata(BaseModel):
    """Metadata for a retrieved document."""
    page: int = Field(default=0, description="Page number in the document")
    file_path: str = Field(default="", description="Full path to the file")
    file_name: str = Field(default="", description="Name of the file")
    score: float = Field(default=0.0, description="Relevance score")
    text: str = Field(default="", description="Document text content")
    raw_text: str = Field(default="", description="Raw unprocessed text")
    type: str = Field(default="", description="Type of document (pdf, cve, etc.)")
    others: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class UserQuery(BaseModel):
    """User query request model."""
    query: str = Field(..., description="The user's query text")
    summary: str = Field(default="", description="Optional summary context")


class UserQueryResponse(BaseModel):
    """Response model for RAG queries."""
    response: str = Field(..., description="The generated response text")
    metadata_list: List[Metadata] = Field(default_factory=list, description="List of retrieved documents")
    prompt: str = Field(..., description="The formatted prompt sent to LLM")
    system_message: str = Field(..., description="System message used")
    has_context: bool = Field(default=True, description="Whether context was found")
    retrievers_list: List[str] = Field(default_factory=list, description="List of retrievers used")


class EmbeddingRequest(BaseModel):
    """Request model for embedding generation."""
    texts: List[str] = Field(..., description="List of texts to embed", min_items=1)


class EmbeddingResponse(BaseModel):
    """Response model for embedding generation."""
    embeddings: List[List[float]] = Field(..., description="Generated embeddings")
    model: str = Field(..., description="Model used for embeddings")
    dimensions: int = Field(..., description="Dimension of each embedding")


class RetrievalResponse(BaseModel):
    """Response model for document retrieval."""
    query: str = Field(..., description="The original query")
    documents: List[Dict[str, Any]] = Field(default_factory=list, description="Retrieved documents")
    count: int = Field(default=0, description="Number of documents retrieved")
    has_context: bool = Field(default=False, description="Whether context was found")


class HealthResponse(BaseModel):
    """Health check response model."""
    status: str = Field(..., description="Overall service status")
    embedding_model: bool = Field(..., description="Embedding model availability")
    vector_stores: bool = Field(..., description="Vector stores availability")
    mongodb: bool = Field(..., description="MongoDB availability")

