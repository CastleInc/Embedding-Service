"""
FastAPI application and route handlers
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.models import (
    EmbeddingRequest, EmbeddingResponse,
    UserQuery, UserQueryResponse,
    RetrievalResponse, HealthResponse,
    IngestionRequest, IngestionResponse,
    SingleDocumentIngestionRequest, SingleDocumentIngestionResponse
)
from app.config import config
from app.services import service_manager
from app.retrieval import retrieve_relevant_data, rerank_nodes, process_retrieved_nodes

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifecycle
    Initialize resources on startup and cleanup on shutdown
    """
    # Startup
    await service_manager.initialize()

    yield

    # Shutdown
    await service_manager.shutdown()


# Create FastAPI application
app = FastAPI(
    title="Embedding Service API",
    description="A comprehensive FastAPI service for embeddings and RAG",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
async def root():
    """Root endpoint with service information"""
    return {
        "service": "Embedding Service API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "embeddings": "/v1/embeddings",
            "prompt": "/v1/prompt",
            "retrieve": "/v1/retrieve"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        embedding_model=service_manager.embed_model is not None,
        vector_stores=service_manager.hybrid_retriever is not None,
        mongodb=service_manager.mongo_service is not None
    )


@app.post("/v1/embeddings", response_model=EmbeddingResponse)
async def create_embeddings(request: EmbeddingRequest):
    """
    Generate embeddings for the provided texts

    Args:
        request: List of texts to embed

    Returns:
        Embedding vectors for each text
    """
    if service_manager.embed_model is None:
        raise HTTPException(
            status_code=503,
            detail="Embedding model not initialized"
        )

    try:
        embeddings = service_manager.embed_model._get_embeddings(request.texts)
        logger.info(f"Generated embeddings for {len(request.texts)} texts")

        return EmbeddingResponse(
            embeddings=embeddings,
            model=config.EMBEDDING_MODEL_NAME,
            dimensions=service_manager.embed_model.embedding_dim
        )
    except Exception as e:
        logger.error(f"Error generating embeddings: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate embeddings: {str(e)}"
        )


@app.post("/v1/retrieve", response_model=RetrievalResponse)
async def retrieve_documents(request: UserQuery):
    """
    Retrieve relevant documents without generating a response

    Args:
        request: User query

    Returns:
        Retrieved and ranked documents
    """
    if service_manager.hybrid_retriever is None:
        raise HTTPException(
            status_code=503,
            detail="Retrieval system not initialized"
        )

    try:
        # Retrieve documents
        retrieved_nodes = await retrieve_relevant_data(request)

        if not retrieved_nodes:
            return RetrievalResponse(
                query=request.query,
                documents=[],
                count=0,
                has_context=False
            )

        # Rerank documents
        ranked_nodes = rerank_nodes(retrieved_nodes, request.query)

        # Process nodes to extract metadata
        processed_data = process_retrieved_nodes(ranked_nodes, request)

        return RetrievalResponse(
            query=request.query,
            documents=processed_data["metadata_list"],
            count=len(processed_data["metadata_list"]),
            has_context=processed_data["has_context"]
        )
    except Exception as e:
        logger.error(f"Error in retrieval: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Retrieval failed: {str(e)}"
        )


@app.post("/v1/prompt", response_model=UserQueryResponse)
async def get_prompt(request: UserQuery):
    """
    Handle user queries and return RAG-processed response elements

    Args:
        request: User query

    Returns:
        Context-enhanced prompt and metadata
    """
    if service_manager.hybrid_retriever is None:
        raise HTTPException(
            status_code=503,
            detail="RAG system not initialized"
        )

    try:
        # Retrieve documents
        retrieved_nodes = await retrieve_relevant_data(request)

        if not retrieved_nodes:
            return UserQueryResponse(
                response="No relevant information found.",
                metadata_list=[],
                prompt=request.query,
                system_message=config.DEFAULT_SYSTEM_PROMPT,
                has_context=False,
                retrievers_list=[]
            )

        # Rerank documents
        ranked_nodes = rerank_nodes(retrieved_nodes, request.query)

        # Process nodes to build context
        processed_data = process_retrieved_nodes(ranked_nodes, request)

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
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process query: {str(e)}"
        )


@app.get("/v1/elasticsearch/indices")
async def list_elasticsearch_indices():
    """
    List all Elasticsearch indices

    Returns:
        List of indices with document counts
    """
    try:
        from elasticsearch import Elasticsearch

        es = Elasticsearch(
            [config.es_url],
            basic_auth=(config.ES_USER, config.ES_PASSWORD),
            verify_certs=False
        )

        if not es.ping():
            raise HTTPException(status_code=503, detail="Elasticsearch not available")

        indices = es.cat.indices(format='json')

        return {
            "total_indices": len(indices),
            "indices": [
                {
                    "name": idx['index'],
                    "docs": idx['docs.count'],
                    "size": idx['store.size']
                }
                for idx in indices
            ]
        }
    except Exception as e:
        logger.error(f"Error listing indices: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/v1/elasticsearch/{index_name}/count")
async def count_documents(index_name: str):
    """
    Count documents in a specific index

    Args:
        index_name: Name of the Elasticsearch index

    Returns:
        Document count
    """
    try:
        from elasticsearch import Elasticsearch

        es = Elasticsearch(
            [config.es_url],
            basic_auth=(config.ES_USER, config.ES_PASSWORD),
            verify_certs=False
        )

        result = es.count(index=index_name)

        return {
            "index": index_name,
            "count": result['count']
        }
    except Exception as e:
        logger.error(f"Error counting documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/v1/elasticsearch/{index_name}/sample")
async def get_sample_documents(index_name: str, size: int = 5):
    """
    Get sample documents from an index (without embeddings)

    Args:
        index_name: Name of the Elasticsearch index
        size: Number of documents to return

    Returns:
        Sample documents
    """
    try:
        from elasticsearch import Elasticsearch

        es = Elasticsearch(
            [config.es_url],
            basic_auth=(config.ES_USER, config.ES_PASSWORD),
            verify_certs=False
        )

        query = {
            "size": size,
            "_source": {
                "excludes": ["embedding"]  # Exclude large embedding arrays
            }
        }

        result = es.search(index=index_name, body=query)

        return {
            "index": index_name,
            "total_documents": result['hits']['total']['value'],
            "returned": len(result['hits']['hits']),
            "documents": [
                {
                    "id": hit['_id'],
                    "score": hit['_score'],
                    "data": hit['_source']
                }
                for hit in result['hits']['hits']
            ]
        }
    except Exception as e:
        logger.error(f"Error getting sample documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/v1/elasticsearch/{index_name}/document/{doc_id}")
async def get_document(index_name: str, doc_id: str, include_embedding: bool = False):
    """
    Get a specific document by ID

    Args:
        index_name: Name of the Elasticsearch index
        doc_id: Document ID
        include_embedding: Whether to include the embedding vector

    Returns:
        Document data
    """
    try:
        from elasticsearch import Elasticsearch

        es = Elasticsearch(
            [config.es_url],
            basic_auth=(config.ES_USER, config.ES_PASSWORD),
            verify_certs=False
        )

        doc = es.get(index=index_name, id=doc_id)

        result = {
            "id": doc['_id'],
            "index": doc['_index'],
            "data": doc['_source']
        }

        # Optionally exclude embedding for readability
        if not include_embedding and 'embedding' in result['data']:
            embedding = result['data'].pop('embedding')
            result['embedding_info'] = {
                "dimensions": len(embedding),
                "sample": embedding[:10]
            }

        return result
    except Exception as e:
        logger.error(f"Error getting document: {e}")
        raise HTTPException(status_code=404, detail=f"Document not found: {str(e)}")


# ============================================================================
# Ingestion API Endpoints
# ============================================================================

@app.post("/v1/ingest/collection", response_model=IngestionResponse)
async def ingest_collection(request: IngestionRequest):
    """
    Trigger ingestion from MongoDB collection to Elasticsearch

    This endpoint processes all documents from a MongoDB collection,
    generates embeddings, and stores them in Elasticsearch.

    Args:
        request: Ingestion configuration

    Returns:
        Ingestion statistics and results
    """
    if service_manager.ingestion_service is None:
        raise HTTPException(
            status_code=503,
            detail="Ingestion service not initialized"
        )

    try:
        logger.info(f"Starting ingestion for collection type: {request.collection_type}")

        stats = service_manager.ingestion_service.ingest_collection(
            collection_type=request.collection_type,
            batch_size=request.batch_size,
            limit=request.limit
        )

        status = "completed" if stats["failed"] == 0 else "completed_with_errors"

        return IngestionResponse(
            collection_type=request.collection_type,
            total=stats["total"],
            processed=stats["processed"],
            succeeded=stats["succeeded"],
            failed=stats["failed"],
            duration_seconds=stats["duration_seconds"],
            status=status
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error during ingestion: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Ingestion failed: {str(e)}"
        )


@app.post("/v1/ingest/document", response_model=SingleDocumentIngestionResponse)
async def ingest_single_document(request: SingleDocumentIngestionRequest):
    """
    Ingest a single document from request body

    This endpoint processes one document, generates its embedding,
    and stores it in Elasticsearch.

    Args:
        request: Document to ingest with collection type

    Returns:
        Ingestion result
    """
    if service_manager.ingestion_service is None:
        raise HTTPException(
            status_code=503,
            detail="Ingestion service not initialized"
        )

    try:
        # Get processor to extract document ID
        processor = service_manager.ingestion_service.processors.get(request.collection_type)
        if not processor:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown collection type: {request.collection_type}"
            )

        doc_id = processor.get_document_id(request.document)

        success = service_manager.ingestion_service.ingest_single_document(
            collection_type=request.collection_type,
            document=request.document
        )

        if success:
            return SingleDocumentIngestionResponse(
                success=True,
                document_id=doc_id,
                message=f"Document {doc_id} successfully indexed"
            )
        else:
            return SingleDocumentIngestionResponse(
                success=False,
                document_id=doc_id,
                message=f"Failed to index document {doc_id}"
            )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error ingesting document: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Document ingestion failed: {str(e)}"
        )


@app.get("/v1/ingest/processors")
async def list_processors():
    """
    List available collection processors

    Returns:
        List of registered collection processors
    """
    if service_manager.ingestion_service is None:
        raise HTTPException(
            status_code=503,
            detail="Ingestion service not initialized"
        )

    processors = list(service_manager.ingestion_service.processors.keys())

    return {
        "available_processors": processors,
        "count": len(processors)
    }
