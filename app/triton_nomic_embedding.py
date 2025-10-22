# fast_pipeline_option_a_sync_v2.py
# Sync ElasticSearch client + direct bulk() call with modern API (no helpers)
# HTTP compression, and detailed timing to pinpoint where time is spent.

import base64
from typing import List, Iterable
import numpy as np
from pydantic import BaseModel, Field
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from llama_index.core.embeddings import BaseEmbedding

import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Triton client (BYTES base64 + shape fallback + mean pooling)


def _batched(iterable: List[str], n: int) -> Iterable[List[str]]:
    for i in range(0, len(iterable), n):
        yield iterable[i:i + n]


class TritonNomicEmbedding(BaseEmbedding, BaseModel):
    host: str = Field(default="http://localhost:8000", description="Triton base URL, e.g. http://host:8000")
    timeout: int = Field(default=60)
    embedding_dim: int = 768
    max_batch: int = 128
    _session: requests.Session = None

    model_config = {
        "arbitrary_types_allowed": True,
        "extra": "allow",
        "validate_assignment": True
    }

    def _ensure_session(self):
        if self._session is None:
            s = requests.Session()
            retries = Retry(total=3, backoff_factor=0.2,
                            status_forcelist=(429, 500, 502, 503, 504))
            adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=retries)
            s.mount("http://", adapter)
            s.mount("https://", adapter)
            s.headers.update({"Connection": "keep-alive"})
            self._session = s
        return self._session

    @staticmethod
    def _to_b64_bytes(texts: List[str]) -> List[str]:
        return [base64.b64encode(t.encode("utf-8")).decode("ascii") for t in texts]

    def _post_and_parse(self, texts: List[str], shape: List[int] = None) -> np.ndarray:
        s = self._ensure_session()
        embed_url = f"{self.host}/v2/models/{self.model}/infer"
        payload = {
            "inputs": [{
                "name": "TEXT",
                "datatype": "BYTES",
                "shape": [len(texts), 1],
                "data": self._to_b64_bytes(texts)
            }]
        }

        r = s.post(embed_url, json=payload, timeout=self.timeout, verify=False)
        if r.status_code >= 400:
            raise requests.HTTPError(f"Triton error for input shape {shape}: ({r.status_code}) {r.reason}\n{r.text}")

        out = r.json()
        data = out["outputs"][0]
        data_out = data["data"]
        out_shape = data.get("shape")

        arr = np.asarray(data_out, dtype=np.float32)
        try:
            arr = arr.reshape(out_shape)
        except Exception:
            pass
        return arr

    def _normalize_to_batch768(self, arr: np.ndarray, batch_size: int) -> np.ndarray:
        """
        Normalize Triton output to shape [batch_size, embedding_dim].

        Handles:
          - [batch, seq, dim]  -> mean over seq
          - [batch, dim]       -> return / pool / tile to batch_size
          - [dim]              -> tile to batch_size
        """
        dim = self.embedding_dim
        if arr.ndim == 3 and arr.shape[-1] == dim:
            return arr.mean(axis=1).astype(np.float32)
        if arr.ndim == 2 and arr.shape[-1] == dim:
            if arr.shape[0] == batch_size:
                return arr.astype(np.float32)
            if arr.shape[0] < batch_size:
                return np.tile(arr, (batch_size // arr.shape[0] + (batch_size % arr.shape[0] > 0), 1))[
                       :batch_size].astype(np.float32)
            seg = arr.shape[0] // batch_size
            if seg > 0:
                return arr.reshape(batch_size, seg, dim).mean(axis=1).astype(np.float32)
            return arr[:batch_size].astype(np.float32)
        if arr.ndim == 1 and arr.size == dim:
            return np.tile(arr.reshape(1, dim), (batch_size, 1)).astype(np.float32)
        raise ValueError(f"Unexpected Triton output shape {arr.shape}; cannot normalize to [batch, {dim}]")

    def _infer_once(self, texts: List[str]) -> np.ndarray:
        try:
            arr = self._post_and_parse(texts, [len(texts)])
        except requests.HTTPError:
            arr = self._post_and_parse(texts, [1])
        return self._normalize_to_batch768(arr, len(texts))

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        arrays = []
        for batch in _batched(texts, self.max_batch):
            arrays.append(self._infer_once(batch))
        return np.vstack(arrays).tolist()

    # LlamaIndex hooks
    def _get_text_embedding(self, text: str) -> List[float]:
        return self.get_embeddings([text])[0]

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self.get_embeddings(texts)

    def _get_query_embedding(self, query: str) -> List[float]:
        return self.get_text_embedding(query)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self.get_query_embedding(query)

    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self.get_embeddings(texts)


__all__ = ["TritonNomicEmbedding"]
