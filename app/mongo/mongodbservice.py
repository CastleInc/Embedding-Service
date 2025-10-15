import logging
import threading
from typing import Optional, Dict, List

try:
    from pymongo import MongoClient
    from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
except ImportError:
    # If pymongo is not installed, define placeholder to avoid import errors
    MongoClient = None
    ConnectionFailure = Exception
    ServerSelectionTimeoutError = Exception
    logging.warning("pymongo not installed. MongoDB functionality will be disabled.")
from app.config import config

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class MongoService:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            with cls._lock:
                if not cls._instance:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, connection_string: str = None,
                 database_name: str = None,
                 min_pool_size: int = None,
                 max_pool_size: int = None,
                 max_idle_time_ms: int = 30000,
                 server_selection_timeout_ms: int = 30000):
        if not hasattr(self, "_initialized"):
            self.connection_string = connection_string or config.MONGO_DB_URL
            self.database_name = database_name or config.MONGO_DATABASE_NAME
            self.client = None
            self.database = None
            self.pool_settings = {
                'minPoolSize': min_pool_size or config.MONGO_MIN_POOL_SIZE,
                'maxPoolSize': max_pool_size or config.MONGO_MAX_POOL_SIZE,
                'maxIdleTimeMS': max_idle_time_ms,
                'serverSelectionTimeoutMS': server_selection_timeout_ms,
                'retryWrites': True,
                'retryReads': True
            }
            self._initialized = True
            self.connect()

    def connect(self):
        try:
            self.client = MongoClient(self.connection_string, **self.pool_settings)
            self.database = self.client[self.database_name]
        except (ConnectionFailure, ServerSelectionTimeoutError) as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise

    def disconnect(self):
        if self.client:
            self.client.close()
            logger.info("MongoDB connection closed")

    def get_collection(self, collection_name: str):
        return self.database[collection_name]

    def insert_one(self, collection_name: str, document: Dict) -> str:
        try:
            collection = self.get_collection(collection_name)
            result = collection.insert_one(document)
            logger.info(f"Inserted document with ID: {result.inserted_id}")
            return str(result.inserted_id)
        except Exception as e:
            logger.error(f"Error inserting document: {e}")
            raise

    def insert_many(self, collection_name: str, documents: List[Dict]) -> List[str]:
        try:
            collection = self.get_collection(collection_name)
            result = collection.insert_many(documents)
            logger.info(f"Inserted {len(result.inserted_ids)} documents")
            return [str(id) for id in result.inserted_ids]
        except Exception as e:
            logger.error(f"Error inserting documents: {e}")
            raise

    def find_one(self, collection_name: str, filter_query: Dict = None,
                 projection: Dict = None) -> Optional[Dict]:
        try:
            collection = self.get_collection(collection_name)
            result = collection.find_one(filter_query, projection)
            return result
        except Exception as e:
            logger.error(f"Error finding document: {e}")
            raise

    def delete_one(self, collection_name: str, filter_query: Dict) -> int:
        try:
            collection = self.get_collection(collection_name)
            result = collection.delete_one(filter_query)
            logger.info(f"Deleted {result.deleted_count} document(s)")
            return result.deleted_count
        except Exception as e:
            logger.error(f"Error deleting document: {e}")
            raise

    def aggregate(self, collection_name: str, pipeline: List[Dict]) -> List[Dict]:
        try:
            collection = self.get_collection(collection_name)
            return list(collection.aggregate(pipeline))
        except Exception as e:
            logger.error(f"Error in aggregation: {e}")
            raise


class PromptRepository:
    def __init__(self, mongo_service: MongoService):
        self.mongo_service = mongo_service
        self.collection_name = "prompts"

    def get_by_key(self, key: str) -> Optional[Dict]:
        key = str(key) # Assuming key is a simple string for filtering
        filter_query = {"key": key}
        return self.mongo_service.find_one(self.collection_name, filter_query)

# Note: The code snippet shows definitions for additional methods in a service (e.g., in a different part of the file
# that wasn't fully captured, or an associated file) but the captured code ends with a `PromptRepository` class
# that uses the `MongoService`.