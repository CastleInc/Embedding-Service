"""
Processors package - organized collection processors
"""
from app.processors.base import BaseCollectionProcessor
from app.processors.assessment import AssessmentCollectionProcessor
from app.processors.mappings import get_assessment_index_mapping

__all__ = [
    'BaseCollectionProcessor',
    'AssessmentCollectionProcessor',
    'get_assessment_index_mapping'
]

