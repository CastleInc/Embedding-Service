"""
Service initialization and retriever setup.
"""
import logging

# Monkey-patch nest_asyncio to handle uvloop
import nest_asyncio
_original_apply = nest_asyncio.apply

def _patched_apply(loop=None):
    """Patched version of nest_asyncio.apply that handles uvloop gracefully."""
    try:
        _original_apply(loop)
    except ValueError as e:
        if "uvloop" in str(e):
            # Silently ignore the error when uvloop is detected
            # ElasticsearchStore will still work fine without the patch
            logger.debug(f"Skipping nest_asyncio patch due to uvloop: {e}")
        else:
            raise

nest_asyncio.apply = _patched_apply

from llama_index.llms.openai_like import OpenAILike
from llama_index.core import VectorStoreIndex, Settings
from llama_index.vector_stores.elasticsearch import ElasticsearchStore
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.postprocessor import LLMRerank
from llama_index.core.prompts import PromptTemplate
from app.triton_nomic_embedding import TritonNomicEmbedding
from app.mongo.mongodbservice import MongoDBService, PromptRepository
from .config import Config

logger = logging.getLogger(__name__)


class ServiceManager:
    """Manages initialization of all services and retrievers."""

    def __init__(self):
        self.hybrid_retriever = None
        self.reranker = None
        self.prompt_repo = None
        self.prompt_template = None
        self.system_message = None

    def initialize(self, config: Config):
        """Initialize all services with the given configuration."""
        # Setup LLM
        llm = OpenAILike(
            model=config.llm_model_name,
            api_key=config.openai_api_key,
            max_tokens=2048,
            temperature=0.1,
            is_chat_model=True,
            api_base=config.openai_api_base
        )

        Settings.llm = llm
        Settings.openai_api_key = config.openai_api_key

        # Setup embedding model
        embedding_model = TritonNomicEmbedding(
            model=config.embedding_model_name,
            embed_model_api_base=config.embedding_api_base
        )

        # Set the embedding model in Settings to avoid default lookup
        Settings.embed_model = embedding_model

        # Build Elasticsearch URL
        es_url = f"{config.es_scheme}://{config.es_host}:{config.es_port}"

        # Setup Elasticsearch vector stores
        security_reports = VectorStoreIndex.from_vector_store(
            ElasticsearchStore(
                index_name=config.security_report_index_name,
                es_url=es_url,
                es_user=config.es_user,
                es_password=config.es_password,
                retriever_mode="hybrid",
                embed_model=embedding_model
            )
        )

        cve_store_bm25 = VectorStoreIndex.from_vector_store(
            ElasticsearchStore(
                index_name=config.cve_index_name,
                es_url=es_url,
                es_user=config.es_user,
                es_password=config.es_password,
                retriever_mode="bm25",
                embed_model=embedding_model
            )
        )

        # Setup retrievers
        reports_retriever = security_reports.as_retriever(similarity_top_k=config.similarity_top_k)
        cve_bm25_retriever = cve_store_bm25.as_retriever(similarity_top_k=config.similarity_top_k)

        self.hybrid_retriever = QueryFusionRetriever(
            retrievers=[cve_bm25_retriever, reports_retriever],
            similarity_top_k=config.similarity_top_k,
            num_queries=4,
            mode=FUSION_MODES.RECIPROCAL_RANK
        )

        # Setup reranker
        self.reranker = LLMRerank(llm=llm, top_n=config.top_k_after_rerank)

        # Setup MongoDB
        mongo_service = MongoDBService(
            connection_string=config.mongo_db_url,
            database_name=config.mongo_database_name,
            min_pool_size=config.mongo_min_pool_size,
            max_pool_size=config.mongo_max_pool_size
        )

        logger.info(f"Connecting to MongoDB at {config.mongo_db_url}, database={config.mongo_database_name}")
        self.prompt_repo = PromptRepository(mongo_service)

        # Setup default prompts
        default_system_prompt = """You are an expert Q&A system that is trusted around the world.
Always answer the query using the provided context, and not prior knowledge.
Some rules to follow:
1. Never directly reference the given context in your answer.
2. Avoid statements like "Based on the context...", "The context states...".
"""
        self.system_message = default_system_prompt

        template_str = "{context_str}\n\n{query_str}"
        self.prompt_template = PromptTemplate(template_str)

        logger.info("Initialization complete. The service is ready.")
