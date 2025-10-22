"""
Nomic Embedding adapter for LlamaIndex BaseEmbedding.
"""
from typing import List
import requests
from pydantic import BaseModel, Field
from llama_index.core.embeddings import BaseEmbedding
from .config import load_config


class NomicEmbedding(BaseEmbedding, BaseModel):
    api_base: str = Field(default="https://api-atlas.nomic.ai/v1")
    api_key: str = Field(default="")
    model: str = Field(default="nomic-embed-text-v1.5")
    timeout: int = Field(default=60)

    model_config = {
        "arbitrary_types_allowed": True,
        "extra": "allow",
        "validate_assignment": True,
    }

    @classmethod
    def from_config(cls) -> "NomicEmbedding":
        cfg = load_config()
        return cls(
            api_base=getattr(cfg, "embedding_api_base", "https://api-atlas.nomic.ai/v1"),
            api_key=getattr(cfg, "nomic_api_key", ""),
            model=getattr(cfg, "embedding_model_name", "nomic-embed-text-v1.5"),
        )

    def _embed(self, texts: List[str]) -> List[List[float]]:
        """Embed texts using Nomic API."""
        if not texts:
            return []

        # Use the nomic Python package directly
        try:
            import nomic
            from nomic import embed

            # The nomic package handles auth automatically if NOMIC_API_KEY is set
            result = embed.text(
                texts=texts,
                model=self.model,
                task_type="search_document"
            )

            # Extract embeddings from result
            if hasattr(result, 'embeddings'):
                return result.embeddings
            elif isinstance(result, dict) and 'embeddings' in result:
                return result['embeddings']
            else:
                raise ValueError(f"Unexpected Nomic result format: {type(result)}")

        except ImportError:
            # Fallback: if nomic package not available, use REST API
            pass
        except Exception as e:
            # If nomic package fails, try REST
            pass

        # REST API fallback with correct endpoint
        url = f"{self.api_base.rstrip('/')}/embedding/text"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "texts": texts,
            "task_type": "search_document"
        }

        r = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
        if r.status_code >= 400:
            raise requests.HTTPError(
                f"Nomic API error: ({r.status_code}) {r.text[:500]}"
            )
        out = r.json()

        # Parse Nomic response format
        if isinstance(out, dict):
            if "embeddings" in out:
                return out["embeddings"]
            elif "data" in out:
                # OpenAI-compatible format
                embeddings = []
                for item in out["data"]:
                    if isinstance(item, dict) and "embedding" in item:
                        embeddings.append(item["embedding"])
                if embeddings:
                    return embeddings

        raise ValueError(f"Unexpected Nomic response format: {list(out.keys()) if isinstance(out, dict) else type(out)}")

    # LlamaIndex hooks
    def _get_text_embedding(self, text: str) -> List[float]:
        return self._embed([text])[0]

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts)

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._get_text_embedding(query)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)

    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts)


__all__ = ["NomicEmbedding"]
