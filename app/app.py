import uvicorn
import os
import sys
import logging
from dotenv import load_dotenv
from pathlib import Path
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

    # Get SSL configuration if available (optional)
   # ssl_keyfile = os.getenv("SSL_KEYFILE")
    #ssl_certfile = os.getenv("SSL_CERTFILE")

    logger.info(f"Starting Embedding Service on {host}:{port}")

    # Run the FastAPI app
    uvicorn.run(
        "app.api:app",  # Updated to use the new api module
        host=host,
        port=port,
        ssl_keyfile=ssl_keyfile,
        ssl_certfile=ssl_certfile,
        reload=False,
        log_level="info"
    )


if __name__ == "__main__":
    main()
