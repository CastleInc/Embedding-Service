"""
Configuration management for the Embedding Service.
Centralized configuration using environment variables with sensible defaults.
"""
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Server Configuration
    HOST: str = Field(default="0.0.0.0", env="HOST")
    PORT: int = Field(default=8000, env="PORT")

    # LLM Configuration
    LLM_MODEL_NAME: str = Field(default="gpt-3.5-turbo", env="LLM_MODEL_NAME")
    LLM_HOST: str = Field(default="https://api.openai.com/v1", env="LLM_HOST")
    LLM_API_KEY: str = Field(default="", env="OPENAI_API_KEY")
    LLM_TEMPERATURE: float = Field(default=0.0, env="LLM_TEMPERATURE")
    LLM_MAX_TOKENS: int = Field(default=2048, env="LLM_MAX_TOKENS")

    # Embedding Model Configuration
    EMBEDDING_MODEL_NAME: str = Field(
        default="nomic-embed-text-v1.5",
        env="EMBEDDING_MODEL_NAME",
    )
    EMBEDDING_API_BASE: str = Field(
        default="https://api-atlas.nomic.ai/v1",
        env="EMBEDDING_API_BASE",
    )
    EMBEDDING_DIM: int = Field(default=768, env="EMBEDDING_DIM")
    EMBEDDING_MAX_BATCH_SIZE: int = Field(default=128, env="EMBEDDING_MAX_BATCH_SIZE")
    NOMIC_API_KEY: str = Field(default="", env="NOMIC_API_KEY")

    # MongoDB Configuration
    MONGO_HOST: str = Field(default="localhost", env="MONGO_HOST")
    MONGO_PORT: int = Field(default=27017, env="MONGO_PORT")
    MONGO_USERNAME: str = Field(default="admin", env="MONGO_USERNAME")
    MONGO_PASSWORD: str = Field(default="password", env="MONGO_PASSWORD")
    MONGO_DATABASE_NAME: str = Field(default="embedding_service", env="MONGO_DATABASE_NAME")
    MONGO_MIN_POOL_SIZE: int = Field(default=10, env="MONGO_MIN_POOL_SIZE")
    MONGO_MAX_POOL_SIZE: int = Field(default=100, env="MONGO_MAX_POOL_SIZE")

    # Elasticsearch Configuration
    ES_HOST: str = Field(default="localhost", env="ES_HOST")
    ES_PORT: int = Field(default=9200, env="ES_PORT")
    ES_SCHEME: str = Field(default="http", env="ES_SCHEME")
    ES_USER: str = Field(default="elastic", env="ES_USER")
    ES_PASSWORD: str = Field(default="changeme", env="ES_PASSWORD")
    SECURITY_REPORT_INDEX_NAME: str = Field(
        default="security_reports", env="SECURITY_REPORT_INDEX_NAME"
    )
    CVE_INDEX_NAME: str = Field(default="cve_data", env="CVE_INDEX_NAME")

    # Retrieval Settings
    TOP_K_AFTER_RERANK: int = Field(default=5, env="TOP_K_AFTER_RERANK")
    SIMILARITY_TOP_K: int = Field(default=10, env="SIMILARITY_TOP_K")

    # Chunking Configuration
    CHUNKING_ENABLED: bool = Field(default=False, env="CHUNKING_ENABLED")
    CHUNKING_STRATEGY: str = Field(default="semantic", env="CHUNKING_STRATEGY")
    CHUNK_SIZE: int = Field(default=512, env="CHUNK_SIZE")
    CHUNK_OVERLAP: int = Field(default=50, env="CHUNK_OVERLAP")

    # Logging
    LOG_LEVEL: str = Field(default="INFO", env="LOG_LEVEL")

    @property
    def MONGO_DB_URL(self) -> str:
        """Construct MongoDB connection URL."""
        return f"mongodb://{self.MONGO_USERNAME}:{self.MONGO_PASSWORD}@{self.MONGO_HOST}:{self.MONGO_PORT}"

    @property
    def es_url(self) -> str:
        """Construct Elasticsearch URL."""
        return f"{self.ES_SCHEME}://{self.ES_HOST}:{self.ES_PORT}"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True


# Global configuration instance
config = Settings()
