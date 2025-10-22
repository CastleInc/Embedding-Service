"""
Nomic Embedding adapter for LlamaIndex BaseEmbedding.
"""
from typing import List
import requests
from pydantic import BaseModel, Field
from llama_index.core.embeddings import BaseEmbedding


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

    def _headers(self):
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        url = f"{self.api_base.rstrip('/')}/embeddings"
        payload = {"model": self.model, "input": texts}
        r = requests.post(url, json=payload, headers=self._headers(), timeout=self.timeout)
        if r.status_code >= 400:
            raise requests.HTTPError(f"Nomic embeddings error: ({r.status_code}) {r.text}")
        out = r.json()
        # Expecting { data: [ { embedding: [...], index: i }, ... ] }
        data = out.get("data") or out.get("embeddings") or []
        embeddings: List[List[float]] = []
        for item in data:
            emb = item.get("embedding") if isinstance(item, dict) else None
            if emb is None:
                raise ValueError("Unexpected Nomic response format; missing 'embedding'")
            embeddings.append(emb)
        if len(embeddings) != len(texts):
            # Some APIs may return in-order without 'index'
            embeddings = embeddings[: len(texts)]
        return embeddings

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
