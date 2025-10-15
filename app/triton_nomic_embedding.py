import os
import logging
from typing import List, Iterable, Optional, Any

import numpy as np

from llama_index.core.embeddings import BaseEmbedding

from dotenv import load_dotenv
from .config import config

load_dotenv()

# Setup logging
logger = logging.getLogger(__name__)


# --- Utility Functions ---

def batch(iterable: Iterable, n: int = 1) -> Iterable[List[str]]:
    """Yield successive n-sized chunks from iterable."""
    l = len(iterable)
    for ndx in range(0, l, n):
        yield iterable[ndx:min(ndx + n, l)]


# --- Main Embedding Class ---

class TritonNomicEmbedding(BaseEmbedding):
    """
    Nomic embedding client using official Nomic SDK (required for free tier).
    """
    model_url: str = config.EMBEDDING_API_BASE
    model_name: str = config.EMBEDDING_MODEL_NAME
    embedding_dim: int = config.EMBEDDING_DIM
    max_batch_size: int = config.EMBEDDING_MAX_BATCH_SIZE
    api_key: str = os.getenv("NOMIC_API_KEY", "")
    nomic_client: Optional[Any] = None

    def __init__(self,
                 model_url: str = None,
                 model_name: str = None,
                 embedding_dim: int = None,
                 max_batch_size: int = None,
                 api_key: str = None,
                 **kwargs):
        super().__init__(**kwargs)
        self.model_url = model_url or config.EMBEDDING_API_BASE
        self.model_name = model_name or config.EMBEDDING_MODEL_NAME
        self.embedding_dim = embedding_dim if embedding_dim is not None else config.EMBEDDING_DIM
        self.max_batch_size = max_batch_size or config.EMBEDDING_MAX_BATCH_SIZE
        self.api_key = api_key or os.getenv("NOMIC_API_KEY", "")
        self._initialize_nomic_client()

    def _initialize_nomic_client(self):
        """Initialize the Nomic SDK client (required for free tier)."""
        try:
            import nomic
            from nomic import embed

            # Login with API key
            nomic.login(self.api_key)
            self.nomic_client = embed
            logger.info("✅ Nomic SDK initialized successfully")
        except ImportError:
            logger.warning("Nomic SDK not installed. Install with: pip install nomic")
            self.nomic_client = None
        except Exception as e:
            logger.error(f"Failed to initialize Nomic SDK: {e}")
            self.nomic_client = None

    def _infer_once(self, texts: List[str]) -> np.ndarray:
        """
        Performs a single inference request using the Nomic SDK.
        """
        if self.nomic_client is None:
            raise RuntimeError("Nomic SDK not initialized. Install with: pip install nomic")

        try:
            # Use Nomic SDK for embeddings (free tier compatible)
            logger.info(f"Generating embeddings for {len(texts)} texts using Nomic SDK...")

            # Call Nomic embed API through SDK
            result = self.nomic_client.text(
                texts=texts,
                model=self.model_name,
                task_type="search_document"
            )

            # Extract embeddings from result
            embeddings = result['embeddings']

            # Convert to numpy array [B, D]
            arr = np.asarray(embeddings, dtype=np.float32)
            logger.info(f"✅ Generated {len(embeddings)} embeddings of dimension {arr.shape[1]}")
            return arr

        except Exception as e:
            logger.error(f"Error generating embeddings with Nomic SDK: {e}")
            raise

    def _normalize_embeddings(self, arr: np.ndarray) -> np.ndarray:
        """
        Normalize embeddings using L2 normalization.
        """
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]

        # L2 Normalization
        norm = np.linalg.norm(arr, axis=1, keepdims=True)
        norm[norm == 0] = 1e-12  # Avoid division by zero
        arr = arr / norm

        return arr.astype(np.float32)

    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        The main method to get embeddings, handling batching.
        """
        if not texts:
            return []

        results = []
        # Batch texts to respect max_batch_size
        for batch_texts in batch(texts, self.max_batch_size):
            # Generate embeddings using Nomic SDK
            arr = self._infer_once(batch_texts)

            # Normalize embeddings
            normalized_arr = self._normalize_embeddings(arr)

            # Convert to list and append
            results.append(normalized_arr.tolist())

        # Flatten the list of lists
        return [item for sublist in results for item in sublist]

    # --- LlamaIndex Hooks ---

    def _get_text_embedding(self, text: str) -> List[float]:
        """Get text embedding."""
        return self._get_embeddings([text])[0]

    def _get_query_embedding(self, query: str) -> List[float]:
        """Get query embedding."""
        return self._get_text_embedding(query)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        """Asynchronously get query embedding (uses sync method for simplicity)."""
        return self._get_query_embedding(query)

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get batch text embeddings."""
        return self._get_embeddings(texts)

    async def _aget_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Asynchronously get batch text embeddings (uses sync method for simplicity)."""
        return self._get_text_embeddings(texts)

    def _create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Create embeddings (alias for _get_text_embeddings)."""
        return self._get_text_embeddings(texts)

    def get_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)

    __all__ = ["TritonNomicEmbedding", "batch"]
