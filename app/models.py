"""
Pydantic models for API requests and responses
"""
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class Metadata(BaseModel):
    """Metadata for retrieved documents"""
    page: int = 0
    file_path: str = ""
    file_name: str = ""
    score: float = 0.0
    text: str = ""
    raw_text: str = ""
    type: str = ""
    others: Dict[str, Any] = {}


class UserQuery(BaseModel):
    """User query request"""
    query: str = Field(..., description="The query text")
    summary: str = Field("", description="Optional summary of the query")


class UserQueryResponse(BaseModel):
    """Response for user query with RAG context"""
    response: str = Field(..., description="The context-enhanced response")
    metadata_list: List[Metadata] = Field(..., description="List of retrieved document metadata")
    prompt: str = Field(..., description="The formatted prompt with context")
    system_message: str = Field(..., description="System message/instructions")
    has_context: bool = Field(True, description="Whether context was found")
    retrievers_list: List[str] = Field([], description="List of retrievers used")


class EmbeddingRequest(BaseModel):
    """Request to generate embeddings"""
    texts: List[str] = Field(..., description="List of texts to embed", min_length=1)


class EmbeddingResponse(BaseModel):
    """Response with generated embeddings"""
    embeddings: List[List[float]] = Field(..., description="List of embedding vectors")
    model: str = Field(..., description="Model name used for embeddings")
    dimensions: int = Field(..., description="Dimension of each embedding vector")


class RetrievalResponse(BaseModel):
    """Response for document retrieval"""
    query: str = Field(..., description="Original query")
    documents: List[Metadata] = Field(..., description="Retrieved documents")
    count: int = Field(..., description="Number of documents retrieved")
    has_context: bool = Field(..., description="Whether context was found")


class HealthResponse(BaseModel):
    """Health check response"""
    status: str = Field(..., description="Service status")
    embedding_model: bool = Field(..., description="Embedding model availability")
    vector_stores: bool = Field(..., description="Vector stores availability")
    mongodb: bool = Field(..., description="MongoDB availability")


class IngestionRequest(BaseModel):
    """Request to trigger ingestion from MongoDB to Elasticsearch"""
    collection_type: str = Field(..., description="Type of collection to ingest (e.g., 'assessments')")
    batch_size: int = Field(100, description="Number of documents to process in batch", ge=1, le=1000)
    limit: Optional[int] = Field(None, description="Maximum number of documents to process (None for all)")


class IngestionResponse(BaseModel):
    """Response from ingestion process"""
    collection_type: str = Field(..., description="Type of collection ingested")
    total: int = Field(..., description="Total documents to process")
    processed: int = Field(..., description="Number of documents processed")
    succeeded: int = Field(..., description="Number of documents successfully indexed")
    failed: int = Field(..., description="Number of documents that failed")
    duration_seconds: float = Field(..., description="Duration of ingestion in seconds")
    status: str = Field(..., description="Overall status")


class SingleDocumentIngestionRequest(BaseModel):
    """Request to ingest a single document"""
    collection_type: str = Field(..., description="Type of collection processor to use")
    document: Dict[str, Any] = Field(..., description="The document to ingest")


class SingleDocumentIngestionResponse(BaseModel):
    """Response from single document ingestion"""
    success: bool = Field(..., description="Whether ingestion was successful")
    document_id: str = Field(..., description="ID of the ingested document")
    message: str = Field(..., description="Status message")
