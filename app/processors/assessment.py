"""
Assessment collection processor aligned with new MongoDB schema
No 'a.' prefix - uses direct field names
"""
import logging
from typing import Dict

from app.config import config
from app.processors.base import BaseCollectionProcessor
from app.processors.mappings import get_assessment_index_mapping

logger = logging.getLogger(__name__)


class AssessmentCollectionProcessor(BaseCollectionProcessor):
    """Processor for assessment collection - aligned with new schema"""

    def get_collection_name(self) -> str:
        return "assessments"

    def get_index_name(self) -> str:
        return config.SECURITY_REPORT_INDEX_NAME

    def get_index_mapping(self) -> Dict:
        return get_assessment_index_mapping()

    def extract_text(self, document: Dict) -> str:
        """
        Extract text for chunking - prioritizes high-value fields
        Aligned with new schema (no 'a.' prefix)
        """
        parts = []

        # High priority fields
        if document.get("summaryreportname"):
            parts.append(f"Summary: {document['summaryreportname']}")

        if document.get("appdescription"):
            parts.append(f"Application: {document['appdescription']}")

        if document.get("lineofbusiness"):
            parts.append(f"Line of Business: {document['lineofbusiness']}")

        if document.get("appearssynergy"):
            parts.append(f"Findings: {document['appearssynergy']}")

        if document.get("assessmentdetails"):
            parts.append(f"Details: {document['assessmentdetails']}")

        if document.get("workflowcomments"):
            parts.append(f"Workflow: {document['workflowcomments']}")

        if document.get("changedbycomments"):
            parts.append(f"Changes: {document['changedbycomments']}")

        # Context metadata
        metadata = []
        if document.get("assessmentid"):
            metadata.append(f"ID: {document['assessmentid']}")
        if document.get("appname"):
            metadata.append(f"App: {document['appname']}")
        if document.get("assessmenttype"):
            metadata.append(f"Type: {document['assessmenttype']}")

        if metadata:
            parts.append(" | ".join(metadata))

        return " | ".join(parts) if parts else ""

    def transform_document(self, document: Dict) -> Dict:
        """
        Transform MongoDB document to Elasticsearch format
        Aligned with new schema (direct field names, no prefix)
        """
        return {
            # Identifiers
            "assessment_id": document.get("assessmentid"),
            "application_id": document.get("applicationid"),
            "pms_id": document.get("pmsid"),

            # Application info
            "app_name": document.get("appname"),
            "application_desc": document.get("appdescription"),
            "line_of_business": document.get("lineofbusiness"),

            # Assessment details
            "assessment_type": document.get("assessmenttype"),
            "assessment_status": document.get("assessmentstatus"),
            "assessment_score": document.get("assessmentscore"),
            "assessment_tool": document.get("assessmenttoolname"),
            "summary_report": document.get("summaryreportname"),

            # Findings and details
            "findings": document.get("appearssynergy"),
            "assessment_details": document.get("assessmentdetails"),
            "workflow_comments": document.get("workflowcomments"),

            # People
            "assessor": document.get("assessor"),
            "assessor_name": document.get("assessorname"),
            "coordinator_name": document.get("coordinatorname"),
            "app_owner_contact": document.get("appownercontact"),
            "app_sec_contact": document.get("appseccontact"),
            "remediation_contact": document.get("remediationcontact"),

            # Dates
            "last_updated": document.get("lastupdated"),
            "requested_start_date": document.get("requestedstartdate"),

            # Campaign
            "campaign_id": document.get("campaignid"),
            "campaign_name": document.get("campaignname"),

            # Links
            "assessment_link": document.get("assessmentlink"),
            "report_link": document.get("reportlink"),
            "prerequisite_intake_link": document.get("prerequisiiteintakeformlink"),

            # Metadata
            "metadata": {
                "target_date_impact": self._safe_float(document.get("targetdateimpact")),
                "is_external": document.get("isexternal"),
                "validator_id": document.get("validatorid"),
                "preferred_provider": document.get("preferredproviderdetail"),
                "submit_to": document.get("submitto"),
                "prerequisite_docs_id": document.get("prerequisitedocumentsid"),
                "changed_by_comments": document.get("changedbycomments")
            }
        }

    def get_document_id(self, document: Dict) -> str:
        """Get unique document ID"""
        return str(document.get("assessmentid") or document.get("_id"))

    @staticmethod
    def _safe_float(value) -> float:
        """Safely convert value to float"""
        if value is None:
            return None
        try:
            return float(value)
        except (ValueError, TypeError):
            return None

