"""
Metadata populators for different document types.
"""


class BaseMetadataPopulator:
    """Base class for metadata population."""

    def __init__(self):
        self.metadata = {}

    def populate_metadata(self, node):
        raise NotImplementedError("Subclasses must implement this method.")


class CVEMetadataPopulator(BaseMetadataPopulator):
    """Populates metadata for CVE documents."""

    def populate_metadata(self, node):
        self.metadata["type"] = "cve"
        self.metadata["source-link"] = node.metadata.get("NVD_URL", "")


class ImageMetadataPopulator(BaseMetadataPopulator):
    """Populates metadata for image documents."""

    def populate_metadata(self, node):
        self.metadata["type"] = "image"
        self.metadata["resolution"] = node.metadata.get("resolution", "unknown")
        self.metadata["format"] = node.metadata.get("format", "unknown")


class PDFMetadataPopulator(BaseMetadataPopulator):
    """Populates metadata for PDF documents."""

    def populate_metadata(self, node):
        self.metadata["type"] = "pdf"


class MetadataPopulatorFactory:
    """Factory class to return the appropriate metadata populator."""

    @staticmethod
    def get_metadata_populator(typeofdata):
        if typeofdata == "cve":
            return CVEMetadataPopulator()
        else:
            return PDFMetadataPopulator()

