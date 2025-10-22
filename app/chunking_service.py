"""
Chunking service: extract text from PDFs and chunk into documents.
"""
from dataclasses import dataclass
from typing import Iterator, List, Tuple, Optional
from pathlib import Path
import os
from PyPDF2 import PdfReader
from llama_index.core import Document
import logging

logger = logging.getLogger(__name__)


@dataclass
class ChunkingConfig:
    max_chars: int = 1200
    overlap: int = 200


class ChunkingService:
    def __init__(self, cfg: Optional[ChunkingConfig] = None):
        self.cfg = cfg or ChunkingConfig()

    def _chunk_text(self, text: str) -> List[str]:
        if not text:
            return []
        text = " ".join(text.split())
        if not text:
            return []
        chunks: List[str] = []
        start = 0
        n = len(text)
        step = max(1, self.cfg.max_chars - self.cfg.overlap)
        while start < n:
            end = min(n, start + self.cfg.max_chars)
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= n:
                break
            start += step
        return chunks

    def _extract_pdf_pages(self, file_path: Path) -> Iterator[Tuple[int, str]]:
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

    def build_documents_from_dir(self, input_dir: Path) -> List[Document]:
        docs: List[Document] = []
        input_dir = input_dir.expanduser().resolve()
        for root, _dirs, files in os.walk(input_dir):
            for name in files:
                if not name.lower().endswith(".pdf"):
                    continue
                file_path = Path(root) / name
                logger.info(f"Processing PDF: {file_path}")
                for page_num, page_text in self._extract_pdf_pages(file_path):
                    for idx, chunk in enumerate(self._chunk_text(page_text)):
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
