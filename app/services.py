"""
Service initialization and management
Handles startup and shutdown of all components
"""
import logging
from typing import Optional

from llama_index.core import Settings
from llama_index.llms.openai import OpenAI
from llama_index.core.postprocessor import LLMRerank
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.vector_stores.elasticsearch import ElasticsearchStore
from llama_index.core import VectorStoreIndex

from app.config import config
from app.triton_nomic_embedding import TritonNomicEmbedding
from app.mongo.mongodbservice import MongoService, PromptRepository
from app.ingestion import IngestionService, initialize_ingestion_service

logger = logging.getLogger(__name__)


class ServiceManager:
    """Manages initialization and lifecycle of all services"""

    def __init__(self):
        # Core components
        self.llm: Optional[OpenAI] = None
        self.embed_model: Optional[TritonNomicEmbedding] = None

        # Vector stores
        self.security_reports: Optional[VectorStoreIndex] = None
        self.cve_store: Optional[VectorStoreIndex] = None

        # Retrievers
        self.hybrid_retriever: Optional[QueryFusionRetriever] = None
        self.reranker: Optional[LLMRerank] = None

        # MongoDB
        self.mongo_service: Optional[MongoService] = None
        self.prompt_repo: Optional[PromptRepository] = None

        # Ingestion service
        self.ingestion_service: Optional[IngestionService] = None

    async def initialize(self) -> None:
        """Initialize all services"""
        logger.info("Initializing Embedding Service components...")

        try:
            await self._initialize_llm()
            await self._initialize_embedding_model()
            await self._initialize_vector_stores()
            await self._initialize_mongodb()
            await self._initialize_ingestion_service()

            logger.info("✅ Embedding Service initialization complete")
        except Exception as e:
            logger.error(f"❌ Failed to initialize service: {e}")
            raise

    async def _initialize_llm(self) -> None:
        """Initialize OpenAI LLM for reranking"""
        logger.info("Initializing OpenAI LLM...")
        self.llm = OpenAI(
            api_key=config.OPENAI_API_KEY,
            api_base=config.OPENAI_API_BASE,
            model=config.LLM_MODEL_NAME,
            temperature=0.0,
            max_tokens=2048,
        )
        Settings.llm = self.llm
        logger.info(f"✅ OpenAI LLM initialized: {config.LLM_MODEL_NAME} at {config.OPENAI_API_BASE}")

    async def _initialize_embedding_model(self) -> None:
        """Initialize embedding model"""
        logger.info("Initializing Embedding Model...")
        self.embed_model = TritonNomicEmbedding(
            model_url=config.EMBEDDING_API_BASE,
            model_name=config.EMBEDDING_MODEL_NAME,
            embedding_dim=config.EMBEDDING_DIM,
            max_batch_size=config.EMBEDDING_MAX_BATCH_SIZE
        )
        Settings.embed_model = self.embed_model
        logger.info(f"✅ Embedding Model initialized: {config.EMBEDDING_MODEL_NAME}")

    async def _initialize_vector_stores(self) -> None:
        """Initialize Elasticsearch vector stores and retrievers"""
        try:
            logger.info("Initializing Vector Stores...")

            # Security Reports Index
            self.security_reports = VectorStoreIndex.from_vector_store(
                vector_store=ElasticsearchStore(
                    index_name=config.SECURITY_REPORT_INDEX_NAME,
                    es_url=config.es_url,
                    es_user=config.ES_USER,
                    es_password=config.ES_PASSWORD
                ),
                embed_model=self.embed_model
            )
            logger.info(f"✅ Security Reports index connected: {config.SECURITY_REPORT_INDEX_NAME}")

            # CVE Store Index
            self.cve_store = VectorStoreIndex.from_vector_store(
                vector_store=ElasticsearchStore(
                    index_name=config.CVE_INDEX_NAME,
                    es_url=config.es_url,
                    es_user=config.ES_USER,
                    es_password=config.ES_PASSWORD
                ),
                embed_model=self.embed_model
            )
            logger.info(f"✅ CVE Store index connected: {config.CVE_INDEX_NAME}")

            # Create retrievers
            security_reports_retriever = self.security_reports.as_retriever(
                similarity_top_k=config.SIMILARITY_TOP_K
            )
            cve_store_retriever = self.cve_store.as_retriever(
                similarity_top_k=config.SIMILARITY_TOP_K
            )

            # Hybrid Retriever with Query Fusion
            self.hybrid_retriever = QueryFusionRetriever(
                retrievers=[security_reports_retriever, cve_store_retriever],
                similarity_top_k=config.SIMILARITY_TOP_K,
                num_queries=1,
                mode="reciprocal_rerank",
                use_async=True
            )
            logger.info("✅ Hybrid Retriever initialized")

            # LLM Reranker
            self.reranker = LLMRerank(
                llm=self.llm,
                top_n=config.TOP_K_AFTER_RERANK
            )
            logger.info("✅ LLM Reranker initialized")

        except Exception as e:
            logger.warning(
                f"⚠️  Could not initialize vector stores: {e}. "
                "Service will run in embeddings-only mode."
            )

    async def _initialize_mongodb(self) -> None:
        """Initialize MongoDB connection"""
        try:
            logger.info("Initializing MongoDB...")
            self.mongo_service = MongoService(
                connection_string=config.MONGO_DB_URL,
                database_name=config.MONGO_DATABASE_NAME,
                min_pool_size=config.MONGO_MIN_POOL_SIZE,
                max_pool_size=config.MONGO_MAX_POOL_SIZE
            )
            self.prompt_repo = PromptRepository(self.mongo_service)
            logger.info("✅ MongoDB initialized")
        except Exception as e:
            logger.warning(f"⚠️  Could not initialize MongoDB: {e}")

    async def _initialize_ingestion_service(self) -> None:
        """Initialize the ingestion service for MongoDB to Elasticsearch"""
        if self.mongo_service and self.embed_model:
            logger.info("Initializing Ingestion Service...")
            self.ingestion_service = initialize_ingestion_service(
                mongo_service=self.mongo_service,
                embed_model=self.embed_model
            )
            logger.info("✅ Ingestion Service initialized")
        else:
            logger.warning("⚠️  Ingestion Service not initialized (MongoDB or embedding model missing)")

    async def shutdown(self) -> None:
        """Cleanup resources on shutdown"""
        logger.info("Shutting down Embedding Service...")

        if self.mongo_service:
            self.mongo_service.disconnect()
            logger.info("✅ MongoDB connection closed")

        logger.info("✅ Shutdown complete")


# Global service manager instance
service_manager = ServiceManager()
