"""
Base processor class for MongoDB to Elasticsearch ingestion
"""
import logging
from typing import Dict, Any
from datetime import datetime
import requests
from requests.auth import HTTPBasicAuth

from app.config import config
from app.triton_nomic_embedding import TritonNomicEmbedding
from app.chunking import get_chunker, TextChunk

logger = logging.getLogger(__name__)


class BaseCollectionProcessor:
    """Base class for processing MongoDB collections and generating embeddings"""

    def __init__(self, embed_model: TritonNomicEmbedding, es_url: str, es_user: str, es_password: str):
        self.embed_model = embed_model
        self.es_url = es_url
        self.es_user = es_user
        self.es_password = es_password

        # Initialize chunker if enabled
        self.chunking_enabled = config.CHUNKING_ENABLED
        if self.chunking_enabled:
            self.chunker = get_chunker(
                strategy=config.CHUNKING_STRATEGY,
                chunk_size=config.CHUNK_SIZE,
                chunk_overlap=config.CHUNK_OVERLAP
            )
            logger.info(f"✅ Chunking enabled: strategy={config.CHUNKING_STRATEGY}, "
                       f"size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP}")
        else:
            self.chunker = None
            logger.info("ℹ️  Chunking disabled - processing full documents")

    def get_collection_name(self) -> str:
        """Get MongoDB collection name"""
        raise NotImplementedError("Subclasses must implement get_collection_name")

    def get_index_name(self) -> str:
        """Get Elasticsearch index name"""
        raise NotImplementedError("Subclasses must implement get_index_name")

    def get_index_mapping(self) -> Dict:
        """Get Elasticsearch index mapping"""
        raise NotImplementedError("Subclasses must implement get_index_mapping")

    def extract_text(self, document: Dict) -> str:
        """Extract text from document for embedding"""
        raise NotImplementedError("Subclasses must implement extract_text")

    def transform_document(self, document: Dict) -> Dict:
        """Transform MongoDB document to Elasticsearch format"""
        raise NotImplementedError("Subclasses must implement transform_document")

    def get_document_id(self, document: Dict) -> str:
        """Get unique ID for the document"""
        raise NotImplementedError("Subclasses must implement get_document_id")

    def create_index_if_not_exists(self) -> bool:
        """Create Elasticsearch index if it doesn't exist"""
        index_name = self.get_index_name()
        check_url = f"{self.es_url}/{index_name}"

        response = requests.head(check_url, auth=HTTPBasicAuth(self.es_user, self.es_password))

        if response.status_code == 200:
            logger.info(f"✅ Index '{index_name}' already exists")
            return True

        mapping = self.get_index_mapping()
        response = requests.put(
            check_url,
            json=mapping,
            auth=HTTPBasicAuth(self.es_user, self.es_password),
            headers={"Content-Type": "application/json"}
        )

        if response.status_code in [200, 201]:
            logger.info(f"✅ Created index '{index_name}'")
            return True
        else:
            logger.error(f"❌ Failed to create index: {response.text}")
            return False

    def index_document(self, doc: Dict, doc_id: str) -> bool:
        """Index a document in Elasticsearch"""
        url = f"{self.es_url}/{self.get_index_name()}/_doc/{doc_id}"

        response = requests.post(
            url,
            json=doc,
            auth=HTTPBasicAuth(self.es_user, self.es_password),
            headers={"Content-Type": "application/json"}
        )

        if response.status_code in [200, 201]:
            logger.debug(f"✅ Indexed document: {doc_id}")
            return True
        else:
            logger.error(f"❌ Failed to index document {doc_id}: {response.text}")
            return False

    def process_document(self, document: Dict) -> bool:
        """Process a single document: generate embedding and index"""
        try:
            text = self.extract_text(document)

            if not text or not text.strip():
                logger.warning(f"No text extracted from document")
                return False

            doc_id = self.get_document_id(document)

            if self.chunking_enabled and self.chunker:
                return self._process_with_chunks(document, text, doc_id)
            else:
                return self._process_without_chunks(document, text, doc_id)

        except Exception as e:
            logger.error(f"❌ Error processing document: {e}", exc_info=True)
            return False

    def _process_without_chunks(self, document: Dict, text: str, doc_id: str) -> bool:
        """Process document without chunking"""
        try:
            embedding = self.embed_model._get_text_embedding(text)

            es_doc = self.transform_document(document)
            es_doc.update({
                "text": text,
                "embedding": embedding,
                "created_at": datetime.now().isoformat(),
                "is_chunk": False
            })

            return self.index_document(es_doc, doc_id)
        except Exception as e:
            logger.error(f"❌ Error processing document: {e}", exc_info=True)
            return False

    def _process_with_chunks(self, document: Dict, text: str, doc_id: str) -> bool:
        """Process document with chunking"""
        try:
            chunks = self.chunker.chunk_text(text, metadata={
                "document_id": doc_id,
                "total_text_length": len(text)
            })

            if not chunks:
                logger.warning(f"No chunks created for document {doc_id}")
                return False

            logger.info(f"📄 Created {len(chunks)} chunks for document {doc_id}")

            success_count = sum(
                1 for chunk in chunks
                if self._index_chunk(document, chunk, doc_id)
            )

            if success_count > 0:
                logger.info(f"✅ Indexed {success_count}/{len(chunks)} chunks for {doc_id}")
                return True
            else:
                logger.error(f"❌ Failed to index any chunks for {doc_id}")
                return False

        except Exception as e:
            logger.error(f"❌ Error chunking document: {e}", exc_info=True)
            return False

    def _index_chunk(self, document: Dict, chunk: TextChunk, parent_doc_id: str) -> bool:
        """Process and index a single chunk"""
        try:
            embedding = self.embed_model._get_text_embedding(chunk.text)
            es_doc = self.transform_document(document)

            es_doc.update({
                "text": chunk.text,
                "embedding": embedding,
                "created_at": datetime.now().isoformat(),
                "is_chunk": True,
                "chunk_index": chunk.chunk_index,
                "chunk_start_char": chunk.start_char,
                "chunk_end_char": chunk.end_char,
                "parent_document_id": parent_doc_id
            })

            chunk_id = f"{parent_doc_id}_chunk_{chunk.chunk_index}"
            return self.index_document(es_doc, chunk_id)

        except Exception as e:
            logger.error(f"❌ Error indexing chunk {chunk.chunk_index}: {e}")
            return False

