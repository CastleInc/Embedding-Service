import uvicorn
import logging
from dotenv import load_dotenv
from app.config import config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main entry point for the embedding service."""
    load_dotenv()

    # Get configuration from centralized config
    port = config.PORT
    host = config.HOST

    logger.info(f"🚀 Starting Embedding Service on {host}:{port}")
    logger.info(f"⚙️  Chunking: {'enabled' if config.CHUNKING_ENABLED else 'disabled'}")
    if config.CHUNKING_ENABLED:
        logger.info(f"📄 Chunk strategy: {config.CHUNKING_STRATEGY}, size: {config.CHUNK_SIZE}, overlap: {config.CHUNK_OVERLAP}")

    # Run the FastAPI app
    uvicorn.run(
        "app.api:app",
        host=host,
        port=port,
        reload=False,
        log_level="info"
    )


if __name__ == "__main__":
    main()
