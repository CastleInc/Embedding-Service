"""
Data ingestion service for generating embeddings from MongoDB collections
Handles multiple collection types with different schemas
"""
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
import requests
from requests.auth import HTTPBasicAuth

from app.config import config
from app.triton_nomic_embedding import TritonNomicEmbedding
from app.mongo.mongodbservice import MongoService

logger = logging.getLogger(__name__)


class BaseCollectionProcessor:
    """Base class for processing MongoDB collections and generating embeddings"""

    def __init__(self, embed_model: TritonNomicEmbedding, es_url: str, es_user: str, es_password: str):
        self.embed_model = embed_model
        self.es_url = es_url
        self.es_user = es_user
        self.es_password = es_password

    def get_collection_name(self) -> str:
        """Get the MongoDB collection name"""
        raise NotImplementedError("Subclasses must implement get_collection_name")

    def get_index_name(self) -> str:
        """Get the Elasticsearch index name"""
        raise NotImplementedError("Subclasses must implement get_index_name")

    def get_index_mapping(self) -> Dict:
        """Get the Elasticsearch index mapping"""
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
            logger.info(f"✅ Indexed document: {doc_id}")
            return True
        else:
            logger.error(f"❌ Failed to index document {doc_id}: {response.text}")
            return False

    def process_document(self, document: Dict) -> bool:
        """Process a single document: generate embedding and index"""
        try:
            # Extract text for embedding
            text = self.extract_text(document)

            # Generate embedding
            logger.debug(f"Generating embedding for document...")
            embedding = self.embed_model._get_text_embedding(text)

            # Transform document
            es_doc = self.transform_document(document)
            es_doc["text"] = text
            es_doc["embedding"] = embedding
            es_doc["created_at"] = datetime.utcnow().isoformat()

            # Get document ID
            doc_id = self.get_document_id(document)

            # Index in Elasticsearch
            return self.index_document(es_doc, doc_id)

        except Exception as e:
            logger.error(f"❌ Error processing document: {e}", exc_info=True)
            return False


class AssessmentCollectionProcessor(BaseCollectionProcessor):
    """Processor for assessment collection"""

    def get_collection_name(self) -> str:
        return "assessments"

    def get_index_name(self) -> str:
        return config.SECURITY_REPORT_INDEX_NAME

    def get_index_mapping(self) -> Dict:
        return {
            "mappings": {
                "properties": {
                    "text": {"type": "text"},
                    "embedding": {
                        "type": "dense_vector",
                        "dims": config.EMBEDDING_DIM,
                        "index": True,
                        "similarity": "cosine"
                    },
                    "assessment_id": {"type": "keyword"},
                    "uuid": {"type": "keyword"},
                    "application_id": {"type": "keyword"},
                    "alert": {"type": "keyword"},
                    "customer": {"type": "keyword"},
                    "summary": {"type": "text"},
                    "application_desc": {"type": "text"},
                    "last_updated": {"type": "date", "format": "dd/MM/yyyy||epoch_millis"},
                    "assessor": {"type": "keyword"},
                    "coordinator": {"type": "keyword"},
                    "assigned_user": {"type": "keyword"},
                    "apm_owner_name": {"type": "keyword"},
                    "detailed_report_path": {"type": "keyword"},
                    "metadata": {"type": "object", "enabled": True},
                    "created_at": {"type": "date"}
                }
            },
            "settings": {
                "number_of_shards": 1,
                "number_of_replicas": 0
            }
        }

    def extract_text(self, document: Dict) -> str:
        """Extract meaningful text from assessment document"""
        text_parts = []

        if document.get("a.summary"):
            text_parts.append(f"Summary: {document['a.summary']}")

        if document.get("a.applicationdesc"):
            text_parts.append(f"Application: {document['a.applicationdesc']}")

        if document.get("a.linedescription"):
            text_parts.append(f"Line: {document['a.linedescription']}")

        if document.get("a.solutionname"):
            text_parts.append(f"Solution: {document['a.solutionname']}")

        if document.get("a.changedescription"):
            text_parts.append(f"Change: {document['a.changedescription']}")

        if document.get("a.prerequisitetaskpackage"):
            text_parts.append(f"Notes: {document['a.prerequisitetaskpackage']}")

        if document.get("a.assessmentid"):
            text_parts.append(f"Assessment ID: {document['a.assessmentid']}")

        if document.get("a.alert"):
            text_parts.append(f"Alert: {document['a.alert']}")

        return " | ".join(text_parts)

    def transform_document(self, document: Dict) -> Dict:
        """Transform assessment document to Elasticsearch format"""
        return {
            "assessment_id": document.get("a.assessmentid"),
            "uuid": document.get("a.uuid"),
            "application_id": document.get("a.applicationid"),
            "alert": document.get("a.alert"),
            "customer": document.get("a.customer"),
            "summary": document.get("a.summary"),
            "application_desc": document.get("a.applicationdesc"),
            "last_updated": document.get("a.lastupdated"),
            "assessor": document.get("a.assessor"),
            "coordinator": document.get("a.coordinator"),
            "assigned_user": document.get("a.assigneduser"),
            "apm_owner_name": document.get("a.apmownername"),
            "detailed_report_path": document.get("a.detailedreportpath"),
            "metadata": {
                "apm_team_hierarchy": document.get("a.apmteamhierarchy"),
                "apm_manager_name": document.get("a.apmmanagername"),
                "apm_manager_email": document.get("a.apmmanageremail"),
                "line_description": document.get("a.linedescription"),
                "solution_name": document.get("a.solutionname"),
                "initiated_from": document.get("a.initiatedfrom"),
                "change_description": document.get("a.changedescription"),
                "prerequisite_task_package": document.get("a.prerequisitetaskpackage"),
                "remediation_contact": document.get("a.remediationcontact"),
                "remediation_team_id": document.get("a.remediationteamid")
            }
        }

    def get_document_id(self, document: Dict) -> str:
        """Get unique ID for the document"""
        return str(document.get("a.assessmentid", document.get("_id")))


class IngestionService:
    """Service to manage ingestion from MongoDB to Elasticsearch with embeddings"""

    def __init__(self, mongo_service: MongoService, embed_model: TritonNomicEmbedding):
        self.mongo_service = mongo_service
        self.embed_model = embed_model
        self.es_url = config.es_url
        self.es_user = config.ES_USER
        self.es_password = config.ES_PASSWORD

        # Registry of processors for different collection types
        self.processors = {
            "assessments": AssessmentCollectionProcessor(
                embed_model=self.embed_model,
                es_url=self.es_url,
                es_user=self.es_user,
                es_password=self.es_password
            )
        }

    def register_processor(self, key: str, processor: BaseCollectionProcessor):
        """Register a new collection processor"""
        self.processors[key] = processor
        logger.info(f"Registered processor for collection type: {key}")

    def ingest_collection(self, collection_type: str, batch_size: int = 100, limit: Optional[int] = None) -> Dict[str, Any]:
        """
        Ingest documents from a MongoDB collection to Elasticsearch

        Args:
            collection_type: Type of collection (must be registered)
            batch_size: Number of documents to process at once
            limit: Maximum number of documents to process (None for all)

        Returns:
            Dictionary with ingestion statistics
        """
        if collection_type not in self.processors:
            raise ValueError(f"Unknown collection type: {collection_type}. Available: {list(self.processors.keys())}")

        processor = self.processors[collection_type]
        collection_name = processor.get_collection_name()

        logger.info(f"Starting ingestion for collection: {collection_name}")

        # Create index if needed
        if not processor.create_index_if_not_exists():
            raise Exception(f"Failed to create index for {collection_type}")

        # Get collection from MongoDB
        collection = self.mongo_service.get_collection(collection_name)

        # Count total documents
        total_docs = collection.count_documents({})
        logger.info(f"Total documents in {collection_name}: {total_docs}")

        if limit:
            total_docs = min(total_docs, limit)
            logger.info(f"Processing limited to {limit} documents")

        # Process documents in batches
        stats = {
            "total": total_docs,
            "processed": 0,
            "succeeded": 0,
            "failed": 0,
            "start_time": datetime.utcnow()
        }

        cursor = collection.find().limit(limit) if limit else collection.find()

        for document in cursor:
            stats["processed"] += 1

            if processor.process_document(document):
                stats["succeeded"] += 1
            else:
                stats["failed"] += 1

            # Log progress
            if stats["processed"] % 10 == 0:
                logger.info(f"Progress: {stats['processed']}/{stats['total']} documents processed")

        stats["end_time"] = datetime.utcnow()
        stats["duration_seconds"] = (stats["end_time"] - stats["start_time"]).total_seconds()

        logger.info(f"✅ Ingestion complete: {stats['succeeded']} succeeded, {stats['failed']} failed")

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

        # Create index if needed
        processor.create_index_if_not_exists()

        # Process the document
        return processor.process_document(document)


# Global ingestion service instance (initialized by service_manager)
ingestion_service: Optional[IngestionService] = None


def initialize_ingestion_service(mongo_service: MongoService, embed_model: TritonNomicEmbedding) -> IngestionService:
    """Initialize the global ingestion service"""
    global ingestion_service
    ingestion_service = IngestionService(mongo_service, embed_model)
    logger.info("✅ Ingestion service initialized")
    return ingestion_service

