"""
FastAPI application for the embedding service.
"""
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from pathlib import Path

from .models import UserQuery, UserQueryResponse
from .config import load_config
from .service_manager import ServiceManager
from .retrieval_service import RetrievalService
from .chunking_service import ChunkingService, ChunkingConfig
from .ingest_pdfs import ingest_documents
from .nomic_embedding import NomicEmbedding
from .triton_nomic_embedding import TritonNomicEmbedding

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Global service manager
service_manager = ServiceManager()
retrieval_service = None
chunking_service: Optional[ChunkingService] = None


class IngestRequest(BaseModel):
    input_dir: str
    index: Optional[str] = None
    max_chars: int = 1200
    overlap: int = 200


class IngestResponse(BaseModel):
    index: str
    documents_indexed: int
    used_embeddings: bool
    provider: Optional[str] = None


class EmbeddingRequest(BaseModel):
    texts: List[str]


class EmbeddingResponse(BaseModel):
    embeddings: List[List[float]]
    model: str
    provider: str


class ProviderStatus(BaseModel):
    nomic: dict
    triton: dict


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for FastAPI application."""
    global service_manager, retrieval_service, chunking_service

    # Load configuration
    config = load_config()
    try:
        has_key = bool(getattr(config, "nomic_api_key", ""))
        logger.info(
            f"Config loaded: Nomic base={getattr(config,'embedding_api_base',None)}, model={getattr(config,'embedding_model_name',None)}, key_present={has_key}"
        )
    except Exception:
        pass

    # Initialize services
    service_manager.initialize(config)

    # Create retrieval service
    retrieval_service = RetrievalService(
        hybrid_retriever=service_manager.hybrid_retriever,
        reranker=service_manager.reranker,
        prompt_template=service_manager.prompt_template,
        prompt_repo=service_manager.prompt_repo
    )

    # Chunking service
    chunking_service = ChunkingService(ChunkingConfig(max_chars=1200, overlap=200))

    print("Initialization complete. The app is ready to handle requests.")
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/")
def root():
    """Root endpoint."""
    return {"message": "Welcome to the Retrieval API"}


@app.post("/v1/prompt")
async def create_prompt(request: UserQuery) -> UserQueryResponse:
    """Create a prompt from the user query."""
    if retrieval_service is None:
        return UserQueryResponse(
            metadata=[],
            prompt="Error: Retrieval service not initialized"
        )
    return retrieval_service.process_query(request)


@app.post("/v1/ingest-pdfs", response_model=IngestResponse)
async def ingest_pdfs_endpoint(body: IngestRequest):
    """Ingest PDFs from a directory path into Elasticsearch (chunk + embed)."""
    global chunking_service
    if chunking_service is None:
        raise HTTPException(status_code=500, detail="Chunking service not initialized")

    cfg = load_config()
    index_name = body.index or cfg.security_report_index_name

    input_path = Path(body.input_dir)
    if not input_path.exists() or not input_path.is_dir():
        raise HTTPException(status_code=400, detail=f"input_dir does not exist or is not a directory: {body.input_dir}")

    # Build docs using chunking service
    docs = chunking_service.build_documents_from_dir(input_path)

    # Override chunking settings per request if different
    if body.max_chars != chunking_service.cfg.max_chars or body.overlap != chunking_service.cfg.overlap:
        temp_chunker = ChunkingService(ChunkingConfig(max_chars=body.max_chars, overlap=body.overlap))
        docs = temp_chunker.build_documents_from_dir(input_path)

    # Ingest docs (embedding preference and fallback is inside ingest_documents)
    result = ingest_documents(docs, index_name=index_name)
    used_embeddings = bool(result.get("used_embeddings"))
    provider: Optional[str] = result.get("provider")

    return IngestResponse(index=index_name, documents_indexed=len(docs), used_embeddings=used_embeddings, provider=provider)


@app.post("/v1/embeddings", response_model=EmbeddingResponse)
async def get_embeddings_endpoint(body: EmbeddingRequest):
    """Generate embeddings for provided texts for verification purposes."""
    cfg = load_config()
    texts = body.texts or []
    if not texts:
        raise HTTPException(status_code=400, detail="'texts' cannot be empty")

    # Prefer Nomic if key is present
    if cfg.nomic_api_key:
        try:
            nomic = NomicEmbedding.from_config()
            embs = nomic.create_embeddings(texts)
            return EmbeddingResponse(embeddings=embs, model=nomic.model, provider="nomic")
        except Exception as e:
            logger.warning(f"Nomic embeddings failed: {e}")
            # fall through to Triton

    # Next, try Triton if TRITON_HOST is configured
    import os as _os
    triton_host = _os.getenv("TRITON_HOST")
    if triton_host:
        try:
            model_name = cfg.embedding_model_name
            triton = TritonNomicEmbedding(host=triton_host, model=model_name)
            embs = triton.create_embeddings(texts)
            return EmbeddingResponse(embeddings=embs, model=model_name, provider="triton")
        except Exception as e:
            logger.warning(f"Triton embeddings failed: {e}")

    raise HTTPException(status_code=503, detail="No working embedding provider (Nomic or Triton) is configured or reachable.")


@app.get("/v1/provider-status", response_model=ProviderStatus)
async def provider_status():
    cfg = load_config()
    status = {"nomic": {"configured": bool(cfg.nomic_api_key), "ok": False, "error": None},
              "triton": {"configured": False, "ok": False, "error": None}}

    # Nomic test
    if cfg.nomic_api_key:
        try:
            nomic = NomicEmbedding.from_config()
            _ = nomic.create_embeddings(["ping"])  # tiny test
            status["nomic"]["ok"] = True
        except Exception as e:
            status["nomic"]["error"] = str(e)[:500]

    # Triton test
    import os as _os
    triton_host = _os.getenv("TRITON_HOST")
    status["triton"]["configured"] = bool(triton_host)
    if triton_host:
        try:
            triton = TritonNomicEmbedding(host=triton_host, model=cfg.embedding_model_name)
            _ = triton.create_embeddings(["ping"])  # tiny test
            status["triton"]["ok"] = True
        except Exception as e:
            status["triton"]["error"] = str(e)[:500]

    return ProviderStatus(**status)
