"""
Business logic for retrieval and processing
"""
import logging
from typing import List, Dict, Any

from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.prompts import PromptTemplate

from app.models import UserQuery, Metadata
from app.metadata_populators import MetadataPopulatorFactory
from app.config import config
from app.services import service_manager

logger = logging.getLogger(__name__)

# Prompt template
template_str = "{context_str}\n\nQuery: {query_str}"
prompt_template = PromptTemplate(template_str)


async def retrieve_relevant_data(retriever_input: UserQuery) -> List[NodeWithScore]:
    """
    Asynchronously retrieves relevant data nodes using the hybrid retriever

    Args:
        retriever_input: User query

    Returns:
        List of retrieved nodes with scores
    """
    if service_manager.hybrid_retriever is None:
        logger.warning("Hybrid retriever not initialized")
        return []

    try:
        response = await service_manager.hybrid_retriever.aretrieve(retriever_input.query)
        logger.info(f"Retrieved {len(response)} documents for query: {retriever_input.query[:50]}...")
        return response
    except Exception as e:
        logger.error(f"Error retrieving documents: {e}", exc_info=True)
        return []


def rerank_nodes(nodes: List[NodeWithScore], query: str) -> List[NodeWithScore]:
    """
    Rerank retrieved nodes using LLM

    Args:
        nodes: List of retrieved nodes
        query: Original query

    Returns:
        Reranked list of nodes
    """
    if not service_manager.reranker or not nodes:
        return nodes

    try:
        query_bundle = QueryBundle(query_str=query)
        ranked_nodes = service_manager.reranker.postprocess_nodes(
            nodes,
            query_bundle=query_bundle
        )
        logger.info(f"Reranked {len(nodes)} nodes to top {len(ranked_nodes)}")
        return ranked_nodes
    except Exception as e:
        logger.error(f"Error reranking nodes: {e}", exc_info=True)
        return nodes


def process_retrieved_nodes(
    ranked_nodes: List[NodeWithScore],
    request_input: UserQuery
) -> Dict[str, Any]:
    """
    Processes retrieved nodes to construct context and metadata

    Args:
        ranked_nodes: List of ranked nodes
        request_input: Original user query

    Returns:
        Dictionary with processed data
    """
    content_str = ""
    metadata_list: List[Metadata] = []
    has_context = False

    for i, node in enumerate(ranked_nodes):
        # Extract metadata from the node
        node_metadata = node.metadata
        file_path = node_metadata.get('file_path', '')
        file_name = node_metadata.get('file_name', '')
        type_of_data = node_metadata.get('typeOfData', 'unknown')

        # Get appropriate metadata populator
        populator = MetadataPopulatorFactory.get_metadata_populator(type_of_data)

        # Create metadata object
        metadata_object = Metadata(
            page=node_metadata.get('page', 0),
            file_path=file_path,
            file_name=file_name,
            score=node.score if hasattr(node, 'score') else 0.0,
            text=node.text if hasattr(node, 'text') else "",
            raw_text=node.text if hasattr(node, 'text') else "",
            type=type_of_data,
            others={}
        )

        # Populate additional metadata
        if populator:
            populator.populate_metadata(node)
            metadata_object.others.update(populator.metadata)
        else:
            metadata_object.others.update({"type": "unknown"})

        metadata_list.append(metadata_object)

        # Build context string
        node_text = node.text if hasattr(node, 'text') else ""
        content_str += f"Context {i + 1}:\n{node_text.strip()}\n\n"

    # Format prompt
    if content_str.strip():
        has_context = True
        formatted_prompt = prompt_template.format(
            context_str=content_str,
            query_str=request_input.query
        )
    else:
        has_context = False
        formatted_prompt = request_input.query

    # Get system message
    system_message = get_system_message()

    return {
        "content_str": content_str,
        "metadata_list": metadata_list,
        "formatted_prompt": formatted_prompt,
        "has_context": has_context,
        "system_message": system_message
    }


def get_system_message() -> str:
    """
    Get system message from MongoDB or use default

    Returns:
        System message string
    """
    if not service_manager.prompt_repo:
        return config.DEFAULT_SYSTEM_PROMPT

    try:
        prompt_dict = service_manager.prompt_repo.get_by_key(config.FINAL_QUESTION_PROMPT)
        if prompt_dict:
            return prompt_dict.get("content", config.DEFAULT_SYSTEM_PROMPT)
    except Exception as e:
        logger.warning(f"Could not retrieve prompt from DB: {e}")

    return config.DEFAULT_SYSTEM_PROMPT

