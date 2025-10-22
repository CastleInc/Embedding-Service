"""
Custom query engines and selectors.
"""
from typing import List
from llama_index.core.query_engine import BaseQueryEngine
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.tools.utils import ToolMetadata
from llama_index.core.base.base_selector import SelectorResult, SingleSelection
from llama_index.core.schema import QueryBundle
from llama_index.core.base.response.schema import Response
from llama_index.core.prompts.mixin import PromptMixinType
from llama_index.core.utils import print_text


class SafeLLMSingleSelector(LLMSingleSelector):
    """LLM selector with error handling."""

    def select(self, selectors: List[ToolMetadata], query: str) -> SelectorResult:
        try:
            return super().select(selectors, query)
        except Exception as e:
            print_text(f"Error selecting query: {e}", color="red")
            selections = [
                SingleSelection(index=-1, reason="No valid selection")
            ]
            return SelectorResult(selections=selections)


class FallbackEngine(BaseQueryEngine):
    """Fallback query engine when no relevant information is found."""

    def query(self, query_bundle: QueryBundle) -> Response:
        return Response(
            source_nodes=[],
            response="No relevant information found.",
            metadata=None
        )

    async def _query(self, query_bundle: QueryBundle) -> Response:
        return self.query(query_bundle)

    def get_prompt_modules(self) -> PromptMixinType:
        return super().get_prompt_modules()

