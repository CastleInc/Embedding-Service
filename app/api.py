"""
API endpoints for the Embedding Service.
All routes consolidated in a single file.
"""
from contextlib import asynccontextmanager
from typing import List
from fastapi import FastAPI, HTTPException

from llama_index.core.schema import NodeWithScore, QueryBundle

from app.models import (
    UserQuery, UserQueryResponse, EmbeddingRequest, EmbeddingResponse,
    RetrievalResponse, HealthResponse
)
from app.services import service_manager
from app.config import config
from app.core.logging import logger


# ===== Lifespan Management =====
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifecycle.
    Initialize resources on startup and cleanup on shutdown.
    """
    # Startup
    logger.info("Starting Embedding Service...")
    await service_manager.initialize()
    logger.info("Embedding Service ready to accept requests")

    yield

    # Shutdown
    logger.info("Shutting down Embedding Service...")
    await service_manager.shutdown()
    logger.info("Embedding Service stopped")


# ===== FastAPI Application =====
app = FastAPI(
    title="Embedding Service API",
    description="A comprehensive FastAPI service for embeddings and RAG operations",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)


# ===== Root Endpoint =====
@app.get("/", summary="Root endpoint")
async def root():
    """Root endpoint with service information."""
    return {
        "service": "Embedding Service API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "docs": "/docs",
            "embeddings": "/v1/embeddings",
            "prompt": "/v1/prompt",
            "retrieve": "/v1/retrieve"
        }
    }


# ===== Health Check Endpoints =====
@app.get("/health", response_model=HealthResponse, summary="Service health check", tags=["Health"])
async def health_check():
    """Check the health and availability of all service components."""
    return HealthResponse(
        status="healthy" if service_manager.is_ready else "degraded",
        embedding_model=service_manager.embed_model is not None,
        vector_stores=service_manager.hybrid_retriever is not None,
        mongodb=service_manager.mongo_service is not None
    )


# ===== Embedding Endpoints =====
@app.post("/v1/embeddings", response_model=EmbeddingResponse, summary="Generate embeddings", tags=["Embeddings"])
async def create_embeddings(request: EmbeddingRequest):
    """Generate embeddings for the provided texts."""
    if service_manager.embed_model is None:
        raise HTTPException(status_code=503, detail="Embedding model not initialized")

    try:
        embeddings = service_manager.embed_model._get_embeddings(request.texts)
        return EmbeddingResponse(
            embeddings=embeddings,
            model=config.EMBEDDING_MODEL_NAME,
            dimensions=service_manager.embed_model.embedding_dim
        )
    except Exception as e:
        logger.error(f"Error generating embeddings: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to generate embeddings: {str(e)}")


# ===== Retrieval Helper Function =====
async def retrieve_relevant_data(retriever_input: UserQuery) -> List[NodeWithScore]:
    """Asynchronously retrieve relevant data nodes using the hybrid retriever."""
    if service_manager.hybrid_retriever is None:
        return []

    try:
        response = await service_manager.hybrid_retriever.aretrieve(retriever_input.query)
        return response
    except Exception as e:
        logger.error(f"Error retrieving response: {e}", exc_info=True)
        return []


# ===== Retrieval Endpoints =====
@app.post("/v1/retrieve", response_model=RetrievalResponse, summary="Retrieve documents", tags=["Retrieval"])
async def retrieve_documents(request: UserQuery):
    """Retrieve relevant documents without generating a response."""
    if service_manager.hybrid_retriever is None:
        raise HTTPException(status_code=503, detail="Retrieval system not initialized")

    try:
        retrieved_nodes = await retrieve_relevant_data(request)

        if not retrieved_nodes:
            return RetrievalResponse(query=request.query, documents=[], count=0, has_context=False)

        if service_manager.reranker:
            query_bundle = QueryBundle(query_str=request.query)
            ranked_nodes = service_manager.reranker.postprocess_nodes(retrieved_nodes, query_bundle=query_bundle)
        else:
            ranked_nodes = retrieved_nodes

        processed_data = service_manager.retrieval_service.process_retrieved_nodes(ranked_nodes, request)

        return RetrievalResponse(
            query=request.query,
            documents=[m.dict() for m in processed_data["metadata_list"]],
            count=len(processed_data["metadata_list"]),
            has_context=processed_data["has_context"]
        )
    except Exception as e:
        logger.error(f"Error in retrieval: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {str(e)}")


@app.post("/v1/prompt", response_model=UserQueryResponse, summary="Generate RAG prompt", tags=["Retrieval"])
async def get_prompt(request: UserQuery):
    """Generate a RAG-enhanced prompt with retrieved context."""
    if service_manager.hybrid_retriever is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")

    try:
        retrieved_nodes = await retrieve_relevant_data(request)

        if not retrieved_nodes:
            return UserQueryResponse(
                response="No relevant information found.",
                metadata_list=[],
                prompt=request.query,
                system_message=service_manager.retrieval_service.DEFAULT_SYSTEM_PROMPT,
                has_context=False,
                retrievers_list=[]
            )

        if service_manager.reranker:
            query_bundle = QueryBundle(query_str=request.query)
            ranked_nodes = service_manager.reranker.postprocess_nodes(retrieved_nodes, query_bundle=query_bundle)
        else:
            ranked_nodes = retrieved_nodes

        processed_data = service_manager.retrieval_service.process_retrieved_nodes(ranked_nodes, request)

        return UserQueryResponse(
            response=processed_data["content_str"],
            metadata_list=processed_data["metadata_list"],
            prompt=processed_data["formatted_prompt"],
            system_message=processed_data["system_message"],
            has_context=processed_data["has_context"],
            retrievers_list=["security_reports", "cve_store"]
        )
    except Exception as e:
        logger.error(f"Error in prompt processing: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to process query: {str(e)}")
