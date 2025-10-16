from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()


class Config:
    """Application configuration"""

    # Service Configuration
    PORT: int = int(os.getenv("PORT", 8000))
    HOST: str = os.getenv("HOST", "0.0.0.0")

    # OpenAI Configuration
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_API_BASE: str = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    LLM_MODEL_NAME: str = os.getenv("LLM_MODEL_NAME", "gpt-3.5-turbo")

    # Legacy LLM Configuration (kept for compatibility)
    LLM_HOST: str = os.getenv("LLM_HOST", "http://localhost:8000/v1")
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "fake-key")

    # Embedding Model Configuration
    EMBEDDING_MODEL_NAME: str = os.getenv("EMBEDDING_MODEL_NAME", "nomic-embed-text-v1.5")
    EMBEDDING_API_BASE: str = os.getenv("EMBEDDING_API_BASE", "http://localhost:8000")
    EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", 768))
    EMBEDDING_MAX_BATCH_SIZE: int = int(os.getenv("EMBEDDING_MAX_BATCH_SIZE", 128))

    # Chunking Configuration
    CHUNKING_ENABLED: bool = os.getenv("CHUNKING_ENABLED", "true").lower() == "true"
    CHUNKING_STRATEGY: str = os.getenv("CHUNKING_STRATEGY", "recursive")  # recursive, sentence, semantic
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", 512))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", 50))

    # MongoDB Configuration
    MONGO_HOST: str = os.getenv("MONGO_HOST", "localhost")
    MONGO_USERNAME: str = os.getenv("MONGO_USERNAME", "admin")
    MONGO_PASSWORD: str = os.getenv("MONGO_PASSWORD", "password")
    MONGO_DB_URL: str = os.getenv(
        "MONGO_DB_URL",
        f"mongodb://{os.getenv('MONGO_USERNAME', 'admin')}:{os.getenv('MONGO_PASSWORD', 'password')}@{os.getenv('MONGO_HOST', 'localhost')}:27017"
    )
    MONGO_DATABASE_NAME: str = os.getenv("MONGO_DATABASE_NAME", "embedding_service")
    MONGO_MIN_POOL_SIZE: int = int(os.getenv("MONGO_MIN_POOL_SIZE", 10))
    MONGO_MAX_POOL_SIZE: int = int(os.getenv("MONGO_MAX_POOL_SIZE", 100))

    # Elasticsearch Configuration
    ES_HOST: str = os.getenv("ES_HOST", "localhost")
    ES_PORT: int = int(os.getenv("ES_PORT", 9200))
    ES_USER: str = os.getenv("ES_USER", "elastic")
    ES_PASSWORD: str = os.getenv("ES_PASSWORD", "password")
    ES_SCHEME: str = os.getenv("ES_SCHEME", "https")
    SECURITY_REPORT_INDEX_NAME: str = os.getenv("SECURITY_REPORT_INDEX_NAME", "security_reports")
    CVE_INDEX_NAME: str = os.getenv("CVE_INDEX_NAME", "cve_data")

    # Retrieval Configuration
    SIMILARITY_TOP_K: int = int(os.getenv("SIMILARITY_TOP_K", 10))
    TOP_K_AFTER_RERANK: int = int(os.getenv("TOP_K_AFTER_RERANK", 5))

    # Prompts
    FINAL_QUESTION_PROMPT: str = "FINAL_QUESTION_PROMPT"
    DEFAULT_SYSTEM_PROMPT: str = (
        "You are an expert Q&A system that is trusted around the world. "
        "Always answer the query using the provided context information, and not prior knowledge. "
        "Some rules to follow: \n"
        "1. Do not explicitly reference the given context in your answer. \n"
        "2. Avoid statements like 'Based on the context...' or 'The context information ...' or anything along those lines."
    )

    @property
    def es_url(self) -> str:
        """Get full Elasticsearch URL"""
        return f"{self.ES_SCHEME}://{self.ES_HOST}:{self.ES_PORT}"


# Global config instance
config = Config()
