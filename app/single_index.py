import logging
from pathlib import Path
from dotenv import load_dotenv
import os

from typing import List, Union, Any, Dict
from pydantic import BaseModel

from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.query_engine import RetrieverQueryEngine, BaseQueryEngine
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.vector_stores.elasticsearch import ElasticsearchStore

from llama_index.core.llms import OpenAILike
from llama_index.core.prompts import PromptTemplate
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.schema import Response

from llama_index.core.postprocessor import LLMRerank
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.selectors.types import SelectorResult, SingleSelection
from llama_index.core.tools import QueryEngineTool

from app.triton_nomic_embedding import TritonNomicEmbedding
from app.mongo.mongodbservice import MongoService, PromptRepository
from app.config import config

import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException

# --- Constants and Configuration ---
FINAL_QUESTION_PROMPT = "FINAL_QUESTION_PROMPT"

# --- Pydantic Models ---

class Metadata(BaseModel):
    page: int = 0
    file_path: str = ""
    file_name: str = ""
    score: float = 0.0
    text: str = ""
    raw_text: str = ""
    type: str = ""
    others: Dict[str, Any] = {}


class UserQuery(BaseModel):
    query: str
    summary: str = ""


class UserQueryResponse(BaseModel):
    response: str
    metadata_list: List[Metadata]
    prompt: str
    system_message: str
    has_context: bool = True
    retrievers_list: List[str] = []


class EmbeddingRequest(BaseModel):
    texts: List[str]


class EmbeddingResponse(BaseModel):
    embeddings: List[List[float]]
    model: str
    dimensions: int


# --- Metadata Populators ---

class BaseMetadataPopulator:
    """Base class for metadata population."""

    def __init__(self, metadata_key="metadata"):
        self.metadata_key = metadata_key
        self.metadata = {}

    def populate_metadata(self, node):
        """Populate metadata for a given node."""
        raise NotImplementedError("Subclasses must implement this method.")


class CVEMetadataPopulator(BaseMetadataPopulator):
    def populate_metadata(self, node):
        self.metadata['type'] = 'cve'
        self.metadata['source_link'] = node.metadata.get('IMD_URL', '')


class PDFMetadataPopulator(BaseMetadataPopulator):
    def populate_metadata(self, node):
        self.metadata.update(node.metadata)
        self.metadata['type'] = 'pdf'


class MetadataPopulatorFactory:
    """Factory class to return the appropriate metadata populator."""

    @staticmethod
    def get_metadata_populator(type_of_data):
        if type_of_data == 'CVE':
            return CVEMetadataPopulator()
        elif type_of_data == 'PDF':
            return PDFMetadataPopulator()
        return None


# --- Global Initialization & Setup ---

# Load environment variables
load_dotenv()

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Use centralized configuration from config.py
LLM_MODEL_NAME = config.LLM_MODEL_NAME
LLM_HOST = config.LLM_HOST
LLM_API_KEY = config.LLM_API_KEY
EMBEDDING_MODEL_NAME = config.EMBEDDING_MODEL_NAME
EMBEDDING_API_BASE = config.EMBEDDING_API_BASE

# MongoDB settings
MONGO_DB_URL = config.MONGO_DB_URL
MONGO_DATABASE_NAME = config.MONGO_DATABASE_NAME
MONGO_MIN_POOL_SIZE = config.MONGO_MIN_POOL_SIZE
MONGO_MAX_POOL_SIZE = config.MONGO_MAX_POOL_SIZE

# Elasticsearch settings
ES_HOST = config.ES_HOST
ES_PORT = config.ES_PORT
ES_USER = config.ES_USER
ES_PASSWORD = config.ES_PASSWORD
ES_SCHEME = config.ES_SCHEME
SECURITY_REPORT_INDEX_NAME = config.SECURITY_REPORT_INDEX_NAME
CVE_INDEX_NAME = config.CVE_INDEX_NAME

# Retrieval/Ranking settings
TOP_K_AFTER_RERANK = config.TOP_K_AFTER_RERANK
SIMILARITY_TOP_K = config.SIMILARITY_TOP_K

# Global variables
embed_model = None
security_reports = None
cve_store = None
hybrid_retriever = None
reranker = None
mongo_service = None
prompt_repo = None
llm = None

# Default system prompt
default_system_prompt = (
    "You are an expert Q&A system that is trusted around the world. "
    "Always answer the query using the provided context information, and not prior knowledge. "
    "Some rules to follow: \n"
    "1. Do not explicitly reference the given context in your answer. \n"
    "2. Avoid statements like 'Based on the context...' or 'The context information ...' or anything along those lines."
)

global_system_message = default_system_prompt
template_str = "{context_str}\n\nQuery: {query_str}"
prompt_template = PromptTemplate(template_str)


# --- FastAPI Application ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize resources on startup and cleanup on shutdown."""
    global embed_model, security_reports, cve_store, hybrid_retriever, reranker, mongo_service, prompt_repo, llm

    logger.info("Initializing Embedding Service...")

    try:
        # Initialize LLM
        llm = OpenAILike(
            api_base=LLM_HOST,
            api_key=LLM_API_KEY,
            model=LLM_MODEL_NAME,
            temperature=0.0,
            max_tokens=2048,
            is_chat_model=True,
        )

        # Initialize Embedding Model
        embed_model = TritonNomicEmbedding(
            model_url=EMBEDDING_API_BASE,
            model_name=EMBEDDING_MODEL_NAME,
            embedding_dim=768,
            max_batch_size=128
        )

        # Set global settings
        Settings.llm = llm
        Settings.embed_model = embed_model

        # Initialize Vector Stores if ES is configured
        try:
            security_reports = VectorStoreIndex.from_vector_store(
                vector_store=ElasticsearchStore(
                    index_name=SECURITY_REPORT_INDEX_NAME,
                    es_url=f"https://{ES_HOST}:9200",
                    es_user=ES_USER,
                    es_password=ES_PASSWORD
                ),
                embed_model=embed_model
            )

            cve_store = VectorStoreIndex.from_vector_store(
                vector_store=ElasticsearchStore(
                    index_name=CVE_INDEX_NAME,
                    es_url=f"https://{ES_HOST}:9200",
                    es_user=ES_USER,
                    es_password=ES_PASSWORD
                ),
                embed_model=embed_model
            )

            # Create retrievers
            security_reports_retriever = security_reports.as_retriever(similarity_top_k=SIMILARITY_TOP_K)
            cve_store_retriever = cve_store.as_retriever(similarity_top_k=SIMILARITY_TOP_K)

            # Hybrid Retriever
            hybrid_retriever = QueryFusionRetriever(
                retrievers=[security_reports_retriever, cve_store_retriever],
                similarity_top_k=SIMILARITY_TOP_K,
                num_queries=1,
                mode="reciprocal_rerank",
                use_async=True
            )

            # Reranker
            reranker = LLMRerank(
                llm=llm,
                top_n=TOP_K_AFTER_RERANK
            )

            logger.info("Vector stores and retrievers initialized successfully")
        except Exception as e:
            logger.warning(f"Could not initialize vector stores: {e}. Embeddings-only mode enabled.")

        # Initialize MongoDB
        try:
            mongo_service = MongoService(
                connection_string=MONGO_DB_URL,
                database_name="embedding_service",
                min_pool_size=10,
                max_pool_size=100
            )
            prompt_repo = PromptRepository(mongo_service)
            logger.info("MongoDB initialized successfully")
        except Exception as e:
            logger.warning(f"Could not initialize MongoDB: {e}")

        logger.info("Embedding Service initialization complete")

    except Exception as e:
        logger.error(f"Failed to initialize service: {e}")
        raise

    yield

    # Cleanup
    logger.info("Shutting down Embedding Service...")
    if mongo_service:
        mongo_service.disconnect()


app = FastAPI(
    title="Embedding Service API",
    description="A comprehensive FastAPI service for embeddings and RAG",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
async def root():
    """Root endpoint with service information."""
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


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "embedding_model": embed_model is not None,
        "vector_stores": hybrid_retriever is not None,
        "mongodb": mongo_service is not None
    }


@app.post("/v1/embeddings", response_model=EmbeddingResponse)
async def create_embeddings(request: EmbeddingRequest):
    """
    Generate embeddings for the provided texts.
    """
    if embed_model is None:
        raise HTTPException(status_code=503, detail="Embedding model not initialized")

    try:
        embeddings = embed_model._get_embeddings(request.texts)
        return EmbeddingResponse(
            embeddings=embeddings,
            model=EMBEDDING_MODEL_NAME,
            dimensions=embed_model.embedding_dim
        )
    except Exception as e:
        logger.error(f"Error generating embeddings: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to generate embeddings: {str(e)}")


async def retrieve_relevant_data(retriever_input: UserQuery):
    """Asynchronously retrieves relevant data nodes using the hybrid retriever."""
    if hybrid_retriever is None:
        return []

    try:
        response = await hybrid_retriever.aretrieve(retriever_input.query)
        return response
    except Exception as e:
        logger.error(f"Error retrieving response: {e}", exc_info=True)
        return []


def process_retrieved_nodes(ranked_nodes: List[NodeWithScore], request_input: UserQuery) -> Dict[str, Any]:
    """Processes the retrieved nodes to construct the final context string and metadata list."""
    content_str = ""
    metadata_list: List[Metadata] = []
    has_context = False

    for i, node in enumerate(ranked_nodes):
        # Extract metadata from the node
        node_metadata = node.metadata
        file_path = node_metadata.get('file_path', '')
        file_name = node_metadata.get('file_name', '')
        type_of_data = node_metadata.get('typeOfData', 'unknown')

        # Get the appropriate metadata populator
        populator = MetadataPopulatorFactory.get_metadata_populator(type_of_data)

        metadata_object = Metadata(
            page=node_metadata.get('page', 0),
            file_path=file_path,
            file_name=file_name,
            score=node.score if hasattr(node, 'score') else 0.0,
            text=node.text if hasattr(node, 'text') else "",
            raw_text=node.text if hasattr(node, 'text') else "",
            type=type_of_data,
            others={}
        )

        if populator:
            populator.populate_metadata(node)
            metadata_object.others.update(populator.metadata)
        else:
            metadata_object.others.update({"type": "unknown"})

        metadata_list.append(metadata_object)

        # Build the context string
        node_text = node.text if hasattr(node, 'text') else ""
        content_str += f"Context {i + 1}:\n{node_text.strip()}\n\n"

    if content_str.strip():
        has_context = True
        formatted_prompt = prompt_template.format(context_str=content_str, query_str=request_input.query)
    else:
        has_context = False
        formatted_prompt = request_input.query

    system_message = default_system_prompt
    if prompt_repo:
        try:
            prompt_dict = prompt_repo.get_by_key(FINAL_QUESTION_PROMPT)
            if prompt_dict:
                system_message = prompt_dict.get("content", default_system_prompt)
        except Exception as e:
            logger.warning(f"Could not retrieve prompt from DB: {e}")

    return {
        "content_str": content_str,
        "metadata_list": metadata_list,
        "formatted_prompt": formatted_prompt,
        "has_context": has_context,
        "system_message": system_message
    }


@app.post("/v1/retrieve")
async def retrieve_documents(request: UserQuery):
    """
    Retrieve relevant documents without generating a response.
    """
    if hybrid_retriever is None:
        raise HTTPException(status_code=503, detail="Retrieval system not initialized")

    try:
        # Retrieve data
        retrieved_nodes = await retrieve_relevant_data(request)

        if not retrieved_nodes:
            return {
                "query": request.query,
                "documents": [],
                "count": 0
            }

        # Rerank if available
        if reranker:
            query_bundle = QueryBundle(query_str=request.query)
            ranked_nodes = reranker.postprocess_nodes(retrieved_nodes, query_bundle=query_bundle)
        else:
            ranked_nodes = retrieved_nodes

        # Process nodes
        processed_data = process_retrieved_nodes(ranked_nodes, request)

        return {
            "query": request.query,
            "documents": [m.dict() for m in processed_data["metadata_list"]],
            "count": len(processed_data["metadata_list"]),
            "has_context": processed_data["has_context"]
        }
    except Exception as e:
        logger.error(f"Error in retrieval: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {str(e)}")


@app.post("/v1/prompt", response_model=UserQueryResponse)
async def get_prompt(request: UserQuery):
    """
    API endpoint to handle user queries and return the RAG-processed response elements.
    """
    if hybrid_retriever is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")

    try:
        # Retrieve data
        retrieved_nodes = await retrieve_relevant_data(request)

        if not retrieved_nodes:
            return UserQueryResponse(
                response="No relevant information found.",
                metadata_list=[],
                prompt=request.query,
                system_message=default_system_prompt,
                has_context=False,
                retrievers_list=[]
            )

        # Rerank
        if reranker:
            query_bundle = QueryBundle(query_str=request.query)
            ranked_nodes = reranker.postprocess_nodes(retrieved_nodes, query_bundle=query_bundle)
        else:
            ranked_nodes = retrieved_nodes

        # Process nodes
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
        raise HTTPException(status_code=500, detail=f"Failed to process query: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
