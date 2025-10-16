"""
Elasticsearch index mappings for assessment data
"""
from app.config import config


def get_assessment_index_mapping():
    """Get optimized Elasticsearch mapping for assessment documents with chunking support"""
    return {
        "mappings": {
            "properties": {
                # Core fields
                "text": {
                    "type": "text",
                    "analyzer": "standard",
                    "fields": {"keyword": {"type": "keyword", "ignore_above": 256}}
                },
                "embedding": {
                    "type": "dense_vector",
                    "dims": config.EMBEDDING_DIM,
                    "index": True,
                    "similarity": "cosine"
                },

                # Chunking metadata
                "is_chunk": {"type": "boolean"},
                "chunk_index": {"type": "integer"},
                "chunk_start_char": {"type": "integer"},
                "chunk_end_char": {"type": "integer"},
                "parent_document_id": {"type": "keyword"},

                # Identifiers
                "assessment_id": {"type": "keyword"},
                "application_id": {"type": "keyword"},
                "pms_id": {"type": "keyword"},

                # Application info
                "app_name": {"type": "keyword"},
                "application_desc": {"type": "text"},
                "line_of_business": {"type": "keyword"},

                # Assessment details
                "assessment_type": {"type": "keyword"},
                "assessment_status": {"type": "keyword"},
                "assessment_score": {"type": "keyword"},
                "assessment_tool": {"type": "keyword"},
                "summary_report": {"type": "keyword"},

                # Findings and details
                "findings": {"type": "text"},
                "assessment_details": {"type": "text"},
                "workflow_comments": {"type": "text"},

                # People
                "assessor": {"type": "keyword"},
                "assessor_name": {"type": "keyword"},
                "coordinator_name": {"type": "keyword"},
                "app_owner_contact": {"type": "keyword"},
                "app_sec_contact": {"type": "keyword"},
                "remediation_contact": {"type": "keyword"},

                # Dates
                "last_updated": {
                    "type": "date",
                    "format": "yyyy-MM-dd HH:mm:ss.SSS||epoch_millis||strict_date_optional_time",
                    "ignore_malformed": True
                },
                "requested_start_date": {
                    "type": "date",
                    "format": "MM/dd/yyyy||yyyy-MM-dd||epoch_millis||strict_date_optional_time",
                    "ignore_malformed": True
                },
                "created_at": {"type": "date"},

                # Campaign
                "campaign_id": {"type": "keyword"},
                "campaign_name": {"type": "keyword"},

                # Links
                "assessment_link": {"type": "keyword"},
                "report_link": {"type": "keyword"},
                "prerequisite_intake_link": {"type": "keyword"},

                # Additional metadata
                "metadata": {
                    "type": "object",
                    "properties": {
                        "target_date_impact": {"type": "float"},
                        "is_external": {"type": "keyword"},
                        "validator_id": {"type": "keyword"},
                        "preferred_provider": {"type": "keyword"},
                        "submit_to": {"type": "keyword"},
                        "prerequisite_docs_id": {"type": "keyword"},
                        "changed_by_comments": {"type": "text"}
                    }
                }
            }
        },
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "analysis": {
                "analyzer": {
                    "default": {"type": "standard"}
                }
            }
        }
    }

