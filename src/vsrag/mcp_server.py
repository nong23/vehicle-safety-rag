"""MCP server: lets an AI client (Claude Desktop, an IDE) use this project as tools.

    python -m vsrag.mcp_server

The client starts this program and talks to it over stdin/stdout. It's a thin layer: both
tools call the same search and pipeline as the web page, so `ask` abstains the same way.
"""

import os
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from vsrag.api import ABSTAIN_MESSAGES, MAX_QUESTION_CHARS, OLLAMA_DOWN
from vsrag.db import get_conn
from vsrag.documents import fetch_documents
from vsrag.embed import embed_query
from vsrag.llm import LLMUnavailableError, OllamaLLM
from vsrag.pipeline import DEFAULT_CONFIG
from vsrag.pipeline import ask as ask_pipeline
from vsrag.search import SearchFilters, vector_search

Question = Annotated[str, Field(min_length=1, max_length=MAX_QUESTION_CHARS)]

server = MCPServer(
    "vehicle-safety",
    instructions=(
        "NHTSA complaints and recalls for Ford, Honda, Toyota, Hyundai and Kia, model years "
        "2018-2023. Complaints are unverified owner reports; recalls are official."
    ),
)


# The docstrings below are what the AI client reads to decide when to call each tool.
@server.tool()
def ask(question: Question) -> dict[str, Any]:
    """Answer a vehicle safety question with claims cited to NHTSA documents.

    Status is "abstained", with a reason, when the documents don't support an answer.
    """
    try:
        with get_conn() as conn:
            result = ask_pipeline(conn, question, SearchFilters(), OllamaLLM())
    except LLMUnavailableError as error:
        raise ToolError(OLLAMA_DOWN) from error  # a ToolError's text reaches the client
    return {
        "status": result.status,
        "reason": result.abstain_reason,
        "message": result.message or ABSTAIN_MESSAGES.get(result.abstain_reason or ""),
        "claims": [asdict(claim) for claim in result.claims],
        "sources": [asdict(doc) for doc in result.documents],
    }


@server.tool()
def search_complaints(
    query: Question, make: str | None = None, model: str | None = None, year: int | None = None
) -> list[dict[str, Any]]:
    """Find the 5 owner complaints closest in meaning to the query, best first.

    These are unverified owner reports. Optional filters: make, model, model year.
    """
    filters = SearchFilters(
        make=make.upper() if make else None,  # NHTSA stores names in uppercase
        model=model.upper() if model else None,
        year=year,
        source="complaint",
    )
    variant = DEFAULT_CONFIG.variant
    with get_conn() as conn:
        hits = vector_search(conn, embed_query(query, variant), variant, filters, DEFAULT_CONFIG.k)
        return [asdict(doc) for doc in fetch_documents(conn, [hit.document_id for hit in hits])]


if __name__ == "__main__":
    # A client starts this from its own folder, but the embedding model is looked up relative to
    # the project folder (data/models). Relies on the editable install the README asks for.
    os.chdir(Path(__file__).parents[2])
    server.run()
