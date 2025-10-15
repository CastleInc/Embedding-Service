"""
Metadata population logic for different document types
"""
from abc import ABC, abstractmethod
from typing import Optional


class BaseMetadataPopulator(ABC):
    """Base class for metadata population"""

    def __init__(self, metadata_key: str = "metadata"):
        self.metadata_key = metadata_key
        self.metadata = {}

    @abstractmethod
    def populate_metadata(self, node) -> None:
        """Populate metadata for a given node"""
        raise NotImplementedError("Subclasses must implement this method.")


class CVEMetadataPopulator(BaseMetadataPopulator):
    """Populator for CVE (Common Vulnerabilities and Exposures) data"""

    def populate_metadata(self, node) -> None:
        self.metadata['type'] = 'cve'
        self.metadata['source_link'] = node.metadata.get('IMD_URL', '')
        self.metadata['cve_id'] = node.metadata.get('cve_id', '')


class PDFMetadataPopulator(BaseMetadataPopulator):
    """Populator for PDF document data"""

    def populate_metadata(self, node) -> None:
        self.metadata.update(node.metadata)
        self.metadata['type'] = 'pdf'


class SecurityReportMetadataPopulator(BaseMetadataPopulator):
    """Populator for security report data"""

    def populate_metadata(self, node) -> None:
        self.metadata.update(node.metadata)
        self.metadata['type'] = 'security_report'
        self.metadata['severity'] = node.metadata.get('severity', 'unknown')


class MetadataPopulatorFactory:
    """Factory class to return the appropriate metadata populator"""

    @staticmethod
    def get_metadata_populator(type_of_data: str) -> Optional[BaseMetadataPopulator]:
        """
        Get the appropriate metadata populator based on data type

        Args:
            type_of_data: Type of data (e.g., 'CVE', 'PDF', 'SecurityReport')

        Returns:
            Appropriate metadata populator or None
        """
        populator_map = {
            'CVE': CVEMetadataPopulator,
            'PDF': PDFMetadataPopulator,
            'SecurityReport': SecurityReportMetadataPopulator,
        }

        populator_class = populator_map.get(type_of_data)
        return populator_class() if populator_class else None

