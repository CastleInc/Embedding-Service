"""
Configuration management for the embedding service.
"""
import os
from dotenv import load_dotenv
from dataclasses import dataclass


@dataclass
class Config:
    """Application configuration."""
    # Server
    host: str
    port: int

    # Elasticsearch
    es_host: str
    es_port: int
    es_scheme: str
    es_user: str
    es_password: str
    security_report_index_name: str
    cve_index_name: str

    # LLM
    openai_api_key: str
    openai_api_base: str
    llm_model_name: str

    # Embedding
    embedding_model_name: str
    embedding_api_base: str
    nomic_api_key: str

    # MongoDB
    mongo_db_url: str
    mongo_database_name: str
    mongo_min_pool_size: int
    mongo_max_pool_size: int

    # Retrieval
    top_k_after_rerank: int
    similarity_top_k: int


def load_config() -> Config:
    """Load configuration from environment variables."""
    # Load .env file from project root
    load_dotenv()

    # Server Configuration
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    vault_path=os.getenv("VAULT_PATH")

    # Elasticsearch Configuration
    es_host = os.getenv("ES_HOST", "localhost")
    es_port = int(os.getenv("ES_PORT", "9200"))
    es_scheme = os.getenv("ES_SCHEME", "http")
    es_user = os.getenv("ES_USER", "elastic")
    es_password = os.getenv("ES_PASSWORD", "changeme")
    security_report_index_name = os.getenv("SECURITY_REPORT_INDEX_NAME", "security_reports")
    cve_index_name = os.getenv("CVE_INDEX_NAME", "cve_data")

    # LLM Configuration
    openai_api_key = os.getenv("OPENAI_API_KEY", "")
    openai_api_base = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    llm_model_name = os.getenv("LLM_MODEL_NAME", "gpt-3.5-turbo")

    # Embedding Configuration
    embedding_model_name = os.getenv("EMBEDDING_MODEL_NAME", "nomic-embed-text-v1.5")
    embedding_api_base = os.getenv("EMBEDDING_API_BASE", "https://api-atlas.nomic.ai/v1")
    nomic_api_key = os.getenv("NOMIC_API_KEY", "")

    # MongoDB Configuration
    mongo_db_url = os.getenv("MONGO_DB_URL", "mongodb://localhost:27017/")
    mongo_database_name = os.getenv("MONGO_DATABASE_NAME", "genai_kb")
    mongo_min_pool_size = int(os.getenv("MONGO_MIN_POOL_SIZE", "10"))
    mongo_max_pool_size = int(os.getenv("MONGO_MAX_POOL_SIZE", "100"))

    # Retrieval Configuration
    top_k_after_rerank = int(os.getenv("TOP_K_AFTER_RERANK", "5"))
    similarity_top_k = int(os.getenv("SIMILARITY_TOP_K", "10"))

    return Config(
        host=host,
        port=port,
        es_host=es_host,
        es_port=es_port,
        es_scheme=es_scheme,
        es_user=es_user,
        es_password=es_password,
        security_report_index_name=security_report_index_name,
        cve_index_name=cve_index_name,
        openai_api_key=openai_api_key,
        openai_api_base=openai_api_base,
        llm_model_name=llm_model_name,
        embedding_model_name=embedding_model_name,
        embedding_api_base=embedding_api_base,
        nomic_api_key=nomic_api_key,
        mongo_db_url=mongo_db_url,
        mongo_database_name=mongo_database_name,
        mongo_min_pool_size=mongo_min_pool_size,
        mongo_max_pool_size=mongo_max_pool_size,
        top_k_after_rerank=top_k_after_rerank,
        similarity_top_k=similarity_top_k,
    )
