"""The MCP tools, called the way an AI client calls them: through an in-process MCP client."""

import asyncio
from contextlib import nullcontext
from typing import Any

import psycopg
import pytest
from mcp import Client

from tests.fake_llm import FakeLLM
from tests.sample_docs import BRAKES, STALL
from tests.test_pipeline import QUESTION, STALL_CLAIM, scripted
from vsrag import mcp_server
from vsrag.llm import LLMUnavailableError


def call(tool: str, **arguments: Any) -> Any:
    async def run() -> Any:
        async with Client(mcp_server.server) as client:
            return await client.call_tool(tool, arguments)

    return asyncio.run(run())


@pytest.fixture
def use_llm(docs: psycopg.Connection, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Point the tools at the sample documents, and return a way to choose the LLM."""
    # nullcontext: the test's connection stays open after the tool finishes with it.
    monkeypatch.setattr(mcp_server, "get_conn", lambda: nullcontext(docs))
    return lambda llm: monkeypatch.setattr(mcp_server, "OllamaLLM", lambda: llm)


def test_ask_tool_returns_claims_and_sources(use_llm: Any) -> None:
    use_llm(scripted([STALL_CLAIM]))

    result = call("ask", question=QUESTION)

    assert not result.is_error
    answer = result.structured_content
    assert answer["status"] == "answered"
    assert answer["claims"] == [STALL_CLAIM]
    assert [(s["id"], s["source"]) for s in answer["sources"]] == [(STALL, "complaint")]


def test_ask_tool_returns_abstention_reason(use_llm: Any) -> None:
    use_llm(scripted([]))

    answer = call("ask", question=QUESTION).structured_content

    assert answer["status"] == "abstained"
    assert answer["reason"] == "no_evidence"
    assert answer["message"]
    assert answer["claims"] == []


def test_ask_tool_says_when_ollama_is_down(use_llm: Any) -> None:
    use_llm(FakeLLM(LLMUnavailableError("connection refused")))

    result = call("ask", question=QUESTION)

    assert result.is_error
    assert "Ollama" in result.content[0].text


def test_ask_tool_rejects_a_question_over_the_limit(use_llm: Any) -> None:
    llm = scripted([STALL_CLAIM])
    use_llm(llm)

    assert call("ask", question="x" * 501).is_error
    assert llm.calls == []


def test_search_tool_filters_by_vehicle_in_any_case(use_llm: Any) -> None:
    result = call("search_complaints", query="brakes failed", make="honda", model="accord")

    found = result.structured_content["result"]
    assert [doc["id"] for doc in found] == [BRAKES, STALL]  # not the Civic


def test_search_tool_returns_complaints_only(use_llm: Any) -> None:
    found = call("search_complaints", query="seat belt may not latch").structured_content["result"]

    assert {doc["source"] for doc in found} == {"complaint"}
