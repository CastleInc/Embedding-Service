"""
Business logic services for the Embedding Service.
All services consolidated in a single file.
"""
from typing import List, Dict, Any, Optional, Iterable
import logging
import numpy as np
import os
import threading

from llama_index.core.embeddings import BaseEmbedding
from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.llms import OpenAILike
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.postprocessor import LLMRerank
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.prompts import PromptTemplate
from llama_index.vector_stores.elasticsearch import ElasticsearchStore

from app.config import config
from app.models import Metadata, UserQuery

logger = logging.getLogger(__name__)


# ===== Utility Functions =====

def batch(iterable: List[str], n: int = 1) -> Iterable[List[str]]:
    """Yield successive n-sized chunks from iterable."""
    length = len(iterable)
    for ndx in range(0, length, n):
        yield iterable[ndx:min(ndx + n, length)]


# ===== Embedding Service =====

class EmbeddingService(BaseEmbedding):
    """
    Nomic embedding client using official Nomic SDK.
    Provides embedding generation with batching and normalization.
    """

    def __init__(
        self,
        model_url: str = None,
        model_name: str = None,
        embedding_dim: int = None,
        max_batch_size: int = None,
        api_key: str = None,
        **kwargs
    ):
        """Initialize the embedding service."""
        super().__init__(**kwargs)
        self.model_url = model_url or config.EMBEDDING_API_BASE
        self.model_name = model_name or config.EMBEDDING_MODEL_NAME
        self.embedding_dim = embedding_dim or config.EMBEDDING_DIM
        self.max_batch_size = max_batch_size or config.EMBEDDING_MAX_BATCH_SIZE
        self.api_key = api_key or os.getenv("NOMIC_API_KEY", config.NOMIC_API_KEY)
        self.nomic_client: Optional[Any] = None
        self._initialize_nomic_client()

    def _initialize_nomic_client(self) -> None:
        """Initialize the Nomic SDK client."""
        try:
            import nomic
            from nomic import embed

            if self.api_key:
                nomic.login(self.api_key)
                self.nomic_client = embed
                logger.info("✅ Nomic SDK initialized successfully")
            else:
                logger.warning("No Nomic API key provided")
                self.nomic_client = None
        except ImportError:
            logger.warning("Nomic SDK not installed. Install with: pip install nomic")
            self.nomic_client = None
        except Exception as e:
            logger.error(f"Failed to initialize Nomic SDK: {e}")
            self.nomic_client = None

    def _infer_once(self, texts: List[str]) -> np.ndarray:
        """Perform a single inference request using the Nomic SDK."""
        if self.nomic_client is None:
            raise RuntimeError("Nomic SDK not initialized. Install with: pip install nomic")

        try:
            logger.info(f"Generating embeddings for {len(texts)} texts using Nomic SDK")
            result = self.nomic_client.text(
                texts=texts,
                model=self.model_name,
                task_type="search_document"
            )
            embeddings = result['embeddings']
            arr = np.asarray(embeddings, dtype=np.float32)
            logger.info(f"✅ Generated {len(embeddings)} embeddings of dimension {arr.shape[1]}")
            return arr
        except Exception as e:
            logger.error(f"Error generating embeddings with Nomic SDK: {e}")
            raise

    def _normalize_embeddings(self, arr: np.ndarray) -> np.ndarray:
        """Normalize embeddings using L2 normalization."""
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        norm = np.linalg.norm(arr, axis=1, keepdims=True)
        norm[norm == 0] = 1e-12
        arr = arr / norm
        return arr.astype(np.float32)

    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for texts, handling batching."""
        if not texts:
            return []

        results = []
        for batch_texts in batch(texts, self.max_batch_size):
            arr = self._infer_once(batch_texts)
            normalized_arr = self._normalize_embeddings(arr)
            results.append(normalized_arr.tolist())

        return [item for sublist in results for item in sublist]

    # LlamaIndex Interface Methods
    def _get_text_embedding(self, text: str) -> List[float]:
        return self._get_embeddings([text])[0]

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._get_text_embedding(query)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._get_embeddings(texts)

    async def _aget_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._get_text_embeddings(texts)

    def get_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)


# ===== Metadata Populators =====

class MetadataPopulator:
    """Base class for metadata population."""

    def __init__(self, metadata_key: str = "metadata"):
        self.metadata_key = metadata_key
        self.metadata: Dict[str, Any] = {}

    def populate_metadata(self, node: NodeWithScore) -> None:
        """Populate metadata for a given node."""
        raise NotImplementedError("Subclasses must implement this method")


class CVEMetadataPopulator(MetadataPopulator):
    """Populator for CVE data metadata."""

    def populate_metadata(self, node: NodeWithScore) -> None:
        self.metadata['type'] = 'cve'
        self.metadata['source_link'] = node.metadata.get('IMD_URL', '')


class PDFMetadataPopulator(MetadataPopulator):
    """Populator for PDF document metadata."""

    def populate_metadata(self, node: NodeWithScore) -> None:
        self.metadata.update(node.metadata)
        self.metadata['type'] = 'pdf'


class MetadataPopulatorFactory:
    """Factory class to return the appropriate metadata populator."""

    @staticmethod
    def get_metadata_populator(type_of_data: str) -> Optional[MetadataPopulator]:
        """Get the appropriate metadata populator for data type."""
        populators = {
            'CVE': CVEMetadataPopulator,
            'PDF': PDFMetadataPopulator
        }
        populator_class = populators.get(type_of_data)
        return populator_class() if populator_class else None


# ===== Retrieval Service =====

class RetrievalService:
    """Service for handling document retrieval and processing."""

    DEFAULT_SYSTEM_PROMPT = (
        "You are an expert Q&A system that is trusted around the world. "
        "Always answer the query using the provided context information, and not prior knowledge. "
        "Some rules to follow: \n"
        "1. Do not explicitly reference the given context in your answer. \n"
        "2. Avoid statements like 'Based on the context...' or 'The context information ...' "
        "or anything along those lines."
    )

    FINAL_QUESTION_PROMPT_KEY = "FINAL_QUESTION_PROMPT"

    def __init__(
        self,
        prompt_repo = None,
        template_str: str = "{context_str}\n\nQuery: {query_str}"
    ):
        """Initialize the retrieval service."""
        self.prompt_repo = prompt_repo
        self.prompt_template = PromptTemplate(template_str)

    def process_retrieved_nodes(
        self,
        ranked_nodes: List[NodeWithScore],
        request_input: UserQuery
    ) -> Dict[str, Any]:
        """Process retrieved nodes to construct context and metadata."""
        content_str = ""
        metadata_list: List[Metadata] = []
        has_context = False

        for i, node in enumerate(ranked_nodes):
            node_metadata = node.metadata
            file_path = node_metadata.get('file_path', '')
            file_name = node_metadata.get('file_name', '')
            type_of_data = node_metadata.get('typeOfData', 'unknown')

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

            node_text = node.text if hasattr(node, 'text') else ""
            content_str += f"Context {i + 1}:\n{node_text.strip()}\n\n"

        if content_str.strip():
            has_context = True
            formatted_prompt = self.prompt_template.format(
                context_str=content_str,
                query_str=request_input.query
            )
        else:
            has_context = False
            formatted_prompt = request_input.query

        system_message = self._get_system_message()

        return {
            "content_str": content_str,
            "metadata_list": metadata_list,
            "formatted_prompt": formatted_prompt,
            "has_context": has_context,
            "system_message": system_message
        }

    def _get_system_message(self) -> str:
        """Get system message from database or use default."""
        system_message = self.DEFAULT_SYSTEM_PROMPT

        if self.prompt_repo:
            try:
                prompt_dict = self.prompt_repo.get_by_key(self.FINAL_QUESTION_PROMPT_KEY)
                if prompt_dict:
                    system_message = prompt_dict.get("content", self.DEFAULT_SYSTEM_PROMPT)
            except Exception as e:
                logger.warning(f"Could not retrieve prompt from DB: {e}")

        return system_message


# ===== Service Manager =====

class ServiceManager:
    """
    Manages initialization and lifecycle of all services.
    Singleton pattern ensures only one instance exists.
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Initialize the service manager."""
        if self._initialized:
            return

        self.embed_model: Optional[EmbeddingService] = None
        self.llm: Optional[OpenAILike] = None
        self.security_reports_index: Optional[VectorStoreIndex] = None
        self.cve_store_index: Optional[VectorStoreIndex] = None
        self.hybrid_retriever: Optional[QueryFusionRetriever] = None
        self.reranker: Optional[LLMRerank] = None
        self.mongo_service = None
        self.prompt_repo = None
        self.retrieval_service: Optional[RetrievalService] = None

        self._initialized = True

    async def initialize(self) -> None:
        """Initialize all services asynchronously."""
        logger.info("Initializing Embedding Service...")

        try:
            # Initialize LLM
            self._initialize_llm()

            # Initialize Embedding Model
            self._initialize_embedding_model()

            # Set global settings
            Settings.llm = self.llm
            Settings.embed_model = self.embed_model

            # Initialize Vector Stores
            self._initialize_vector_stores()

            # Initialize MongoDB
            self._initialize_mongodb()

            # Initialize Retrieval Service
            self._initialize_retrieval_service()

            logger.info("✅ Embedding Service initialization complete")

        except Exception as e:
            logger.error(f"Failed to initialize service: {e}")
            raise

    def _initialize_llm(self) -> None:
        """Initialize the LLM."""
        logger.info("Initializing LLM...")
        self.llm = OpenAILike(
            api_base=config.LLM_HOST,
            api_key=config.LLM_API_KEY,
            model=config.LLM_MODEL_NAME,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
            is_chat_model=True,
        )
        logger.info(f"✅ LLM initialized: {config.LLM_MODEL_NAME}")

    def _initialize_embedding_model(self) -> None:
        """Initialize the embedding model."""
        logger.info("Initializing embedding model...")
        self.embed_model = EmbeddingService(
            model_url=config.EMBEDDING_API_BASE,
            model_name=config.EMBEDDING_MODEL_NAME,
            embedding_dim=config.EMBEDDING_DIM,
            max_batch_size=config.EMBEDDING_MAX_BATCH_SIZE
        )
        logger.info(f"✅ Embedding model initialized: {config.EMBEDDING_MODEL_NAME}")

    def _initialize_vector_stores(self) -> None:
        """Initialize Elasticsearch vector stores."""
        try:
            logger.info("Initializing vector stores...")

            es_url = f"{config.ES_SCHEME}://{config.ES_HOST}:{config.ES_PORT}"

            # Security reports index
            self.security_reports_index = VectorStoreIndex.from_vector_store(
                vector_store=ElasticsearchStore(
                    index_name=config.SECURITY_REPORT_INDEX_NAME,
                    es_url=es_url,
                    es_user=config.ES_USER,
                    es_password=config.ES_PASSWORD
                ),
                embed_model=self.embed_model
            )

            # CVE index
            self.cve_store_index = VectorStoreIndex.from_vector_store(
                vector_store=ElasticsearchStore(
                    index_name=config.CVE_INDEX_NAME,
                    es_url=es_url,
                    es_user=config.ES_USER,
                    es_password=config.ES_PASSWORD
                ),
                embed_model=self.embed_model
            )

            # Create retrievers
            security_reports_retriever = self.security_reports_index.as_retriever(
                similarity_top_k=config.SIMILARITY_TOP_K
            )
            cve_store_retriever = self.cve_store_index.as_retriever(
                similarity_top_k=config.SIMILARITY_TOP_K
            )

            # Hybrid Retriever
            self.hybrid_retriever = QueryFusionRetriever(
                retrievers=[security_reports_retriever, cve_store_retriever],
                similarity_top_k=config.SIMILARITY_TOP_K,
                num_queries=1,
                mode="reciprocal_rerank",
                use_async=True
            )

            # Reranker
            self.reranker = LLMRerank(
                llm=self.llm,
                top_n=config.TOP_K_AFTER_RERANK
            )

            logger.info("✅ Vector stores and retrievers initialized")

        except Exception as e:
            logger.warning(f"Could not initialize vector stores: {e}. Embeddings-only mode enabled.")
            self.hybrid_retriever = None
            self.reranker = None

    def _initialize_mongodb(self) -> None:
        """Initialize MongoDB connection."""
        try:
            logger.info("Initializing MongoDB...")
            # Import here to avoid circular dependency
            from app.database import MongoService, PromptRepository

            self.mongo_service = MongoService(
                connection_string=config.MONGO_DB_URL,
                database_name=config.MONGO_DATABASE_NAME,
                min_pool_size=config.MONGO_MIN_POOL_SIZE,
                max_pool_size=config.MONGO_MAX_POOL_SIZE
            )
            self.prompt_repo = PromptRepository(self.mongo_service)
            logger.info("✅ MongoDB initialized")
        except Exception as e:
            logger.warning(f"Could not initialize MongoDB: {e}")
            self.mongo_service = None
            self.prompt_repo = None

    def _initialize_retrieval_service(self) -> None:
        """Initialize the retrieval service."""
        self.retrieval_service = RetrievalService(prompt_repo=self.prompt_repo)
        logger.info("✅ Retrieval service initialized")

    async def shutdown(self) -> None:
        """Cleanup all resources."""
        logger.info("Shutting down Embedding Service...")
        if self.mongo_service:
            self.mongo_service.disconnect()
        logger.info("✅ Shutdown complete")

    @property
    def is_ready(self) -> bool:
        """Check if all critical services are ready."""
        return (
            self.embed_model is not None and
            self.llm is not None
        )


# Global service manager instance
service_manager = ServiceManager()

