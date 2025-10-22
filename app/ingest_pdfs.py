"""
PDF ingestion script: chunk PDFs, create embeddings, and index into Elasticsearch.
"""
import os
import logging
from dataclasses import dataclass
from typing import List, Iterator, Tuple, Optional, Dict
from pathlib import Path

from PyPDF2 import PdfReader
from llama_index.core import Document, VectorStoreIndex
from llama_index.vector_stores.elasticsearch import ElasticsearchStore

from .config import load_config
from .triton_nomic_embedding import TritonNomicEmbedding
from .nomic_embedding import NomicEmbedding

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@dataclass
class IngestConfig:
    input_dir: Path
    index_name: str
    max_chars: int = 1200
    overlap: int = 200


def _chunk_text(text: str, max_chars: int, overlap: int) -> List[str]:
    """Simple character-based chunking with overlap.

    - Splits text into chunks of up to max_chars, overlapping by overlap characters.
    - Skips empty/whitespace-only chunks.
    """
    if not text:
        return []
    text = " ".join(text.split())  # normalize whitespace
    if not text:
        return []

    chunks: List[str] = []
    start = 0
    n = len(text)
    step = max(1, max_chars - overlap)
    while start < n:
        end = min(n, start + max_chars)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start += step
    return chunks


def _extract_pdf_pages(file_path: Path) -> Iterator[Tuple[int, str]]:
    """Yield (page_number, text) for each page of the PDF (1-based page numbers)."""
    try:
        reader = PdfReader(str(file_path))
    except Exception as e:
        logger.error(f"Failed to read PDF {file_path}: {e}")
        return iter(())

    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as e:
            logger.warning(f"Failed to extract text from {file_path} page {i}: {e}")
            text = ""
        yield i, text


def build_documents_from_dir(input_dir: Path, max_chars: int, overlap: int) -> List[Document]:
    """Walk input_dir for PDFs and return chunked LlamaIndex Documents with metadata."""
    docs: List[Document] = []
    input_dir = input_dir.expanduser().resolve()
    for root, _dirs, files in os.walk(input_dir):
        for name in files:
            if not name.lower().endswith(".pdf"):
                continue
            file_path = Path(root) / name
            logger.info(f"Processing PDF: {file_path}")
            for page_num, page_text in _extract_pdf_pages(file_path):
                chunks = _chunk_text(page_text, max_chars=max_chars, overlap=overlap)
                for idx, chunk in enumerate(chunks):
                    metadata = {
                        "file_path": str(file_path),
                        "file_name": name,
                        "page": page_num,
                        "chunk": idx,
                        "type": "pdf",
                    }
                    docs.append(Document(text=chunk, metadata=metadata))
    logger.info(f"Built {len(docs)} documents from directory {input_dir}")
    return docs


def ensure_es_store(index_name: str, config) -> ElasticsearchStore:
    """Create an ElasticsearchStore client using project config."""
    es_url = f"{config.es_scheme}://{config.es_host}:{config.es_port}"
    store = ElasticsearchStore(
        index_name=index_name,
        es_url=es_url,
        es_user=config.es_user,
        es_password=config.es_password,
        retriever_mode="hybrid",  # enable BM25 + vector for better retrieval
    )
    return store


def _bm25_fallback_index(index_name: str, docs: List[Document]) -> None:
    """Index documents to Elasticsearch without embeddings (BM25-only)."""
    from elasticsearch import Elasticsearch
    from elasticsearch.helpers import bulk

    cfg = load_config()
    es = Elasticsearch(
        hosts=[{"host": cfg.es_host, "port": cfg.es_port, "scheme": cfg.es_scheme}],
        basic_auth=(cfg.es_user, cfg.es_password),
        verify_certs=False,
    )

    # Create index with simple mapping if not exists
    if not es.indices.exists(index=index_name):
        es.indices.create(index=index_name, mappings={
            "properties": {
                "text": {"type": "text"},
                "file_path": {"type": "keyword"},
                "file_name": {"type": "keyword"},
                "page": {"type": "integer"},
                "chunk": {"type": "integer"},
                "type": {"type": "keyword"}
            }
        })

    actions = []
    for d in docs:
        meta = d.metadata or {}
        doc_id = f"{meta.get('file_path','')}#{meta.get('page',0)}#{meta.get('chunk',0)}"
        body = {
            "text": d.text,
            "file_path": meta.get("file_path"),
            "file_name": meta.get("file_name"),
            "page": meta.get("page"),
            "chunk": meta.get("chunk"),
            "type": meta.get("type", "pdf"),
        }
        actions.append({"_op_type": "index", "_index": index_name, "_id": doc_id, "_source": body})

    success, _ = bulk(es, actions)
    logger.info(f"BM25 fallback indexed {success} documents into '{index_name}'")
    # Force refresh so that subsequent count/search see the documents immediately
    try:
        es.indices.refresh(index=index_name)
    except Exception:
        pass


def ingest_documents(docs: List[Document], index_name: str) -> Dict[str, Optional[str]]:
    """Embed and index documents into Elasticsearch using LlamaIndex.

    Prefers Nomic embeddings when configured; tries Triton next; finally falls
    back to BM25-only indexing if no embedding path is available.

    Returns: {"used_embeddings": bool, "provider": "nomic"|"triton"|None}
    """
    if not docs:
        logger.warning("No documents to ingest. Skipping.")
        return {"used_embeddings": False, "provider": None}

    config = load_config()

    # 1) Try Nomic embeddings if API key present (from config only)
    nomic_key = getattr(config, "nomic_api_key", "")
    if nomic_key:
        try:
            nomic_model = getattr(config, "embedding_model_name", "nomic-embed-text-v1.5")
            nomic_api_base = getattr(config, "embedding_api_base", "https://api-atlas.nomic.ai/v1")
            embed_model = NomicEmbedding(api_base=nomic_api_base, api_key=nomic_key, model=nomic_model)
            store = ensure_es_store(index_name=index_name, config=config)
            logger.info(
                f"Indexing {len(docs)} docs into '{index_name}' with Nomic embeddings (base={nomic_api_base}, model={nomic_model}) ..."
            )
            VectorStoreIndex.from_documents(docs, vector_store=store, embed_model=embed_model)
            logger.info("Ingestion complete (with Nomic embeddings).")
            return {"used_embeddings": True, "provider": "nomic"}
        except Exception as e:
            logger.warning(
                f"Nomic embedding path failed (base={getattr(config,'embedding_api_base',None)}, "
                f"model={getattr(config,'embedding_model_name',None)}): {e}"
            )

    # 2) Try Triton (self-hosted) embeddings if TRITON_HOST present
    triton_host = os.getenv("TRITON_HOST")
    if triton_host:
        try:
            model_name = getattr(config, "embedding_model_name", "nomic-embed-text-v1.5")
            embed_model = TritonNomicEmbedding(host=triton_host, model=model_name)
            store = ensure_es_store(index_name=index_name, config=config)
            logger.info(f"Indexing {len(docs)} documents into index '{index_name}' with Triton embeddings at {triton_host} (model={model_name}) ...")
            VectorStoreIndex.from_documents(docs, vector_store=store, embed_model=embed_model)
            logger.info("Ingestion complete (with Triton embeddings).")
            return {"used_embeddings": True, "provider": "triton"}
        except Exception as e:
            logger.warning(f"Triton embedding path failed (host={triton_host}, model={model_name}): {e}")

    # 3) Fallback: BM25-only indexing
    _bm25_fallback_index(index_name=index_name, docs=docs)
    return {"used_embeddings": False, "provider": None}


def run_ingest(cfg: IngestConfig) -> None:
    docs = build_documents_from_dir(cfg.input_dir, max_chars=cfg.max_chars, overlap=cfg.overlap)
    ingest_documents(docs, index_name=cfg.index_name)


def _parse_args() -> IngestConfig:
    import argparse

    config = load_config()
    parser = argparse.ArgumentParser(description="Ingest PDFs into Elasticsearch (chunk + embed)")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory containing PDF files")
    parser.add_argument("--index", type=str, default=config.security_report_index_name,
                        help=f"Elasticsearch index name (default: {config.security_report_index_name})")
    parser.add_argument("--max-chars", type=int, default=1200, help="Max characters per chunk")
    parser.add_argument("--overlap", type=int, default=200, help="Character overlap between chunks")
    args = parser.parse_args()

    return IngestConfig(input_dir=Path(args.input_dir), index_name=args.index,
                        max_chars=args.max_chars, overlap=args.overlap)


if __name__ == "__main__":
    cfg = _parse_args()
    run_ingest(cfg)
