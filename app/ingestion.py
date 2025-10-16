"""
Ingestion service - simplified and clean
Manages MongoDB to Elasticsearch ingestion with embeddings
"""
import logging
from typing import Dict, Any, Optional
from datetime import datetime

from app.config import config
from app.triton_nomic_embedding import TritonNomicEmbedding
from app.mongo.mongodbservice import MongoService
from app.processors import AssessmentCollectionProcessor, BaseCollectionProcessor

logger = logging.getLogger(__name__)


class IngestionService:
    """Service to manage ingestion from MongoDB to Elasticsearch with embeddings"""

    def __init__(self, mongo_service: MongoService, embed_model: TritonNomicEmbedding):
        self.mongo_service = mongo_service
        self.embed_model = embed_model
        self.es_url = config.es_url
        self.es_user = config.ES_USER
        self.es_password = config.ES_PASSWORD

        # Registry of processors
        self.processors = {
            "assessments": AssessmentCollectionProcessor(
                embed_model=self.embed_model,
                es_url=self.es_url,
                es_user=self.es_user,
                es_password=self.es_password
            )
        }

        logger.info(f"✅ Ingestion service initialized with {len(self.processors)} processor(s)")

    def register_processor(self, key: str, processor: BaseCollectionProcessor):
        """Register a new collection processor"""
        self.processors[key] = processor
        logger.info(f"Registered processor for collection type: {key}")

    def ingest_collection(
        self,
        collection_type: str,
        batch_size: int = 100,
        limit: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Ingest documents from MongoDB collection to Elasticsearch

        Args:
            collection_type: Type of collection (must be registered)
            batch_size: Number of documents to process at once
            limit: Maximum number of documents to process (None for all)

        Returns:
            Dictionary with ingestion statistics
        """
        if collection_type not in self.processors:
            raise ValueError(
                f"Unknown collection type: {collection_type}. "
                f"Available: {list(self.processors.keys())}"
            )

        processor = self.processors[collection_type]
        collection_name = processor.get_collection_name()

        logger.info(f"🚀 Starting ingestion for collection: {collection_name}")
        logger.info(f"⚙️  Chunking: {'enabled' if processor.chunking_enabled else 'disabled'}")

        # Create index if needed
        if not processor.create_index_if_not_exists():
            raise Exception(f"Failed to create index for {collection_type}")

        # Get collection from MongoDB
        collection = self.mongo_service.get_collection(collection_name)
        total_docs = collection.count_documents({})

        logger.info(f"📊 Total documents in {collection_name}: {total_docs}")

        if limit:
            total_docs = min(total_docs, limit)
            logger.info(f"⚠️  Processing limited to {limit} documents")

        # Process documents
        stats = self._process_documents(collection, processor, total_docs, limit)

        logger.info(
            f"✅ Ingestion complete: {stats['succeeded']} succeeded, "
            f"{stats['failed']} failed in {stats['duration_seconds']:.2f}s"
        )

        return stats

    def _process_documents(
        self,
        collection,
        processor: BaseCollectionProcessor,
        total_docs: int,
        limit: Optional[int]
    ) -> Dict[str, Any]:
        """Process documents and return statistics"""
        stats = {
            "total": total_docs,
            "processed": 0,
            "succeeded": 0,
            "failed": 0,
            "start_time": datetime.now()
        }

        cursor = collection.find().limit(limit) if limit else collection.find()

        for document in cursor:
            stats["processed"] += 1

            if processor.process_document(document):
                stats["succeeded"] += 1
            else:
                stats["failed"] += 1

            # Log progress every 10 documents
            if stats["processed"] % 10 == 0:
                logger.info(f"📈 Progress: {stats['processed']}/{stats['total']} documents processed")

        stats["end_time"] = datetime.now()
        stats["duration_seconds"] = (stats["end_time"] - stats["start_time"]).total_seconds()

        return stats

    def ingest_single_document(self, collection_type: str, document: Dict) -> bool:
        """
        Ingest a single document

        Args:
            collection_type: Type of collection processor to use
            document: The document to ingest

        Returns:
            True if successful, False otherwise
        """
        if collection_type not in self.processors:
            raise ValueError(f"Unknown collection type: {collection_type}")

        processor = self.processors[collection_type]
        processor.create_index_if_not_exists()

        return processor.process_document(document)


# Global ingestion service instance
ingestion_service: Optional[IngestionService] = None


def initialize_ingestion_service(
    mongo_service: MongoService,
    embed_model: TritonNomicEmbedding
) -> IngestionService:
    """Initialize the global ingestion service"""
    global ingestion_service
    ingestion_service = IngestionService(mongo_service, embed_model)
    logger.info("✅ Ingestion service initialized")
    return ingestion_service

