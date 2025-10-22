"""
Retrieval service for processing user queries and generating prompts.
"""
import logging
from .models import UserQuery, UserQueryResponse, Metadata

logger = logging.getLogger(__name__)


class RetrievalService:
    """Handles query processing and retrieval operations."""

    def __init__(self, hybrid_retriever, reranker, prompt_template, prompt_repo):
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.prompt_template = prompt_template
        self.prompt_repo = prompt_repo

    def process_query(self, request: UserQuery) -> UserQueryResponse:
        """Process a user query and return the response with metadata and prompt."""
        try:
            # Get the query string
            query_str = request.input if isinstance(request.input, str) else request.input[0]

            logger.info(f"Processing query: {query_str}")

            # Retrieve nodes using the hybrid retriever (synchronous call)
            retrieved_nodes = self.hybrid_retriever.retrieve(query_str)

            logger.info(f"Retrieved {len(retrieved_nodes)} nodes")

            # Apply reranking if available
            if self.reranker:
                retrieved_nodes = self.reranker.postprocess_nodes(
                    retrieved_nodes,
                    query_str=query_str
                )
                logger.info(f"After reranking: {len(retrieved_nodes)} nodes")

            context_str = ""
            metadata_list = []

            for i, node in enumerate(retrieved_nodes):
                page = 0
                file_path = ""
                file_name = ""
                score = node.score if hasattr(node, 'score') else 0.0
                text = node.text if hasattr(node, 'text') else ""

                # Extract text from node
                if hasattr(node, 'node'):
                    if hasattr(node.node, 'text'):
                        text = node.node.text

                    # Extract metadata from node
                    if hasattr(node.node, 'metadata'):
                        node_metadata = node.node.metadata
                        file_path = node_metadata.get("file_path", "")
                        file_name = node_metadata.get("file_name", "")
                        page = node_metadata.get("page", 0)

                    # Also check relationships
                    if hasattr(node.node, 'relationships'):
                        for rel_name, rel_value in node.node.relationships.items():
                            if isinstance(rel_value, dict) and "metadata" in rel_value:
                                rel_metadata = rel_value.get("metadata", {})
                                file_path = rel_metadata.get("file_path", file_path)
                                file_name = rel_metadata.get("file_name", file_name)
                                page = rel_metadata.get("page", page)

                metadata_list.append(Metadata(
                    page=page,
                    file_path=file_path,
                    file_name=file_name,
                    score=score,
                    text=text,
                    count=len(retrieved_nodes),
                ))

                # Build context string
                node_text = node.node.text if hasattr(node, 'node') and hasattr(node.node, 'text') else str(text)
                context_str = context_str + "\n\n" + node_text.strip()

            # Format the prompt
            if context_str.strip():
                formatted_prompt = self.prompt_template.format(
                    context_str=context_str.strip(),
                    query_str=query_str,
                )
            else:
                formatted_prompt = query_str

            logger.info(f"Successfully processed query with {len(metadata_list)} results")

            return UserQueryResponse(
                metadata=metadata_list,
                prompt=formatted_prompt
            )

        except Exception as e:
            logger.error(f"Error processing query: {e}", exc_info=True)
            # Return empty response on error
            query_str = request.input if isinstance(request.input, str) else request.input[0]
            return UserQueryResponse(
                metadata=[],
                prompt=query_str
            )
