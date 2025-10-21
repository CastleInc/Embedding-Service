"""
Application entry point for the Embedding Service.
Run this file to start the server.
"""
import logging
import uvicorn
from dotenv import load_dotenv
from app.config import config



def main():
    """Main entry point for the embedding service."""
    load_dotenv()

    # Get configuration
    port = config.PORT
    host = config.HOST

    logger.info("=" * 80)
    logger.info(f"🚀 Starting Embedding Service on {host}:{port}")
    logger.info("=" * 80)
    logger.info(f"⚙️  LLM Model: {config.LLM_MODEL_NAME}")
    logger.info(f"🧠 Embedding Model: {config.EMBEDDING_MODEL_NAME}")
    logger.info(f"📊 Chunking: {'enabled' if config.CHUNKING_ENABLED else 'disabled'}")
    if config.CHUNKING_ENABLED:
        logger.info(f"📄 Chunk strategy: {config.CHUNKING_STRATEGY}, size: {config.CHUNK_SIZE}, overlap: {config.CHUNK_OVERLAP}")
    logger.info(f"🔍 Retrieval: top_k={config.SIMILARITY_TOP_K}, rerank_top_k={config.TOP_K_AFTER_RERANK}")
    logger.info("=" * 80)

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
