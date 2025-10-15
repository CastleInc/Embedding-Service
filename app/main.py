import time
from fastapi import FastAPI, Request
from pydantic import BaseModel
import json
import logging
from typing import List, Union, Any, Dict
import numpy as np
import os
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.vector_stores.elasticsearch import ElasticsearchStore
from pathlib import Path
from llama_index.core import VectorStoreIndex
from contextlib import asynccontextmanager
from llama_index.core.prompts import PromptTemplate
from dotenv import load_dotenv
from app.config import config
from app.triton_nomic_embedding import TritonNomicEmbedding

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

index = None
prompt_template = None


class Metadata(BaseModel):
    page: int
    file_path: str
    file_name: str
    score: float = 0.0
    text: str = ""  # Added raw_text field
    count: int


class UserQuery(BaseModel):
    input: Union[str, List[str]]


class UserQueryResponse(BaseModel):
    metadata: List[Metadata]
    prompt: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    global index, prompt_template

    load_dotenv()

    # Use centralized configuration
    ES_USER = config.ES_USER
    ES_PASSWORD = config.ES_PASSWORD
    ELASTIC_URL = config.es_url
    ELASTIC_INDEX = config.SECURITY_REPORT_INDEX_NAME

    vector_store = ElasticsearchStore(
        url=ELASTIC_URL,
        index_name=ELASTIC_INDEX,
        es_user=ES_USER,
        es_password=ES_PASSWORD,
    )

    embedding_model = TritonNomicEmbedding(
        model_name=config.EMBEDDING_MODEL_NAME,
        url=config.EMBEDDING_API_BASE,
    )

    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embedding_model
    )

    template_str = (
        "Given <|end_of_text|>{context_header_id}<|end_header_id|>"
        "<context_str>"
    )

    prompt_template = PromptTemplate(template_str)

    print("Initialization complete. The app is ready to handle requests.")
    yield


app = FastAPI(lifespan=lifespan)


def get_prompt(request: UserQuery) -> UserQueryResponse:
    retriever = index.as_retriever(similarity_top_k=3)
    retrieved_nodes = retriever.retrieve(request.input)

    context_str = ""
    metadata_list = []

    for i, node in enumerate(retrieved_nodes):
        page = 0
        file_path = ""
        file_name = ""
        score = node.score
        text = node.text

        for rel_name in node.node.relationships.values():
            rel_metadata = rel_name.get("page", {})
            file_path = rel_metadata.get("file_path", "")
            file_name = rel_metadata.get("file_name", "")

        metadata_list.append(Metadata(
            page=page,
            file_path=file_path,
            file_name=file_name,
            score=score,
            text=text,
            count=len(retrieved_nodes),
        ))

        context_str = context_str + "\n\n" + node.node.text.strip()

    if context_str.strip():  # Only format the prompt if context_str is not empty
        formatted_prompt = prompt_template.format(
            context_str=context_str.strip(),
            query_str=request.input,
        )
    else:
        formatted_prompt = request.input

    return UserQueryResponse(
        metadata=metadata_list,
        prompt=formatted_prompt
    )


@app.get("/")
def root():
    return {"message": "Welcome to the Retrieval API!"}


@app.post("/v1/prompt")
async def create_prompt(request: UserQuery) -> UserQueryResponse:
    start_time = time.time()
    return get_prompt(request)
