"""
Embedding Service Package
A comprehensive FastAPI service for embeddings and RAG

Refactored into modular components for better maintainability
"""

__version__ = "1.0.0"

# Import key components for easy access
from app.api import app
from app.config import config
from app.services import service_manager

__all__ = ["app", "config", "service_manager"]
