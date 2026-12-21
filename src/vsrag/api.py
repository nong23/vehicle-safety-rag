"""The web app: a page to ask a question, plus a health check.

Run it from the project folder with:  uvicorn vsrag.api:app
then open http://127.0.0.1:8000
"""

import logging
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import psycopg
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from vsrag.config import settings
from vsrag.db import get_conn
from vsrag.documents import Document, fetch_documents
from vsrag.llm import LLMUnavailableError, OllamaLLM
from vsrag.pipeline import DEFAULT_CONFIG, AskResult, PipelineConfig, Trace, ask
from vsrag.scope import known_models
from vsrag.search import SearchFilters

HERE = Path(__file__).parent
logger = logging.getLogger(__name__)
MAX_QUESTION_CHARS = 500

SOURCE_LABELS = {"complaint": "Owner complaint (unverified)", "recall": "Official recall"}
ABSTAIN_MESSAGES = {
    "weak_retrieval": "No documents closely match this question.",
    "no_evidence": "The closest documents don't answer this question.",
    "unsupported_claims": "The draft answer wasn't supported by its sources, so it isn't shown.",
}
EMPTY_OR_LONG = f"Please enter a question of 1 to {MAX_QUESTION_CHARS} characters."
OLLAMA_DOWN = (
    "The local language model isn't responding. Make sure Ollama is running "
    "(open the Ollama app, or run `ollama serve`), then try again."
)

AskQuestion = Callable[[str], AskResult]
GetDocument = Callable[[str], Document | None]


def create_app(
    ask_question: AskQuestion | None = None,
    get_document: GetDocument | None = None,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> FastAPI:
    """Build the app. Tests pass fakes for `ask_question` and `get_document`; the real ones
    use the database and Ollama. `config` holds the gate thresholds the page shows."""
    app = FastAPI(title="Vehicle Safety RAG")
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")  # escapes HTML by default
    answer_question = ask_question or _real_ask_question(config)
    find_document = get_document or _real_get_document

    def result_page(request: Request, status_code: int = 200, **context: object) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "result.html", {"labels": SOURCE_LABELS, **context}, status_code=status_code
        )

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "index.html", {"max_chars": MAX_QUESTION_CHARS})

    # A plain `def` (not `async def`): FastAPI runs it in a worker thread, so a 10-second
    # LLM call doesn't freeze the server for other requests.
    @app.post("/ask", response_class=HTMLResponse)
    def ask_endpoint(request: Request, question: Annotated[str, Form()] = "") -> HTMLResponse:
        question = question.strip()
        if not question or len(question) > MAX_QUESTION_CHARS:
            return result_page(request, 422, error=EMPTY_OR_LONG)
        try:
            result = answer_question(question)
        except LLMUnavailableError as error:
            logger.error("Ollama unavailable: %s", error)  # the details, for the server console
            return result_page(request, 503, error=OLLAMA_DOWN)
        message = result.message or ABSTAIN_MESSAGES.get(result.abstain_reason or "")
        numbers = {doc.id: n for n, doc in enumerate(result.documents, start=1)}
        return result_page(
            request,
            result=result,
            message=message,
            numbers=numbers,
            gates=gate_checks(result.trace, config),
            filters=filters_text(result.trace.filters),
        )

    # The citation viewer: one source document, shown when a citation is clicked.
    # {doc_id} in the path names the function's `doc_id` parameter; its type (str) says what
    # FastAPI accepts. IDs look like "recall:20V314000", so an int would reject them (422).
    @app.get("/documents/{doc_id}", response_class=HTMLResponse)
    def document_page(request: Request, doc_id: str) -> HTMLResponse:
        document = find_document(doc_id)  # one lookup: each call is a database query
        if document is None:
            return result_page(request, 404, error=f"No document with id {doc_id}.")
        return templates.TemplateResponse(
            request, "document.html", {"doc": document, "labels": SOURCE_LABELS}
        )

    @app.get("/health")
    def health() -> JSONResponse:
        checks = {"database": database_ok(), "ollama": ollama_ok()}
        return JSONResponse(
            {name: "ok" if ok else "down" for name, ok in checks.items()},
            status_code=200 if all(checks.values()) else 503,
        )

    return app


def gate_checks(trace: Trace, config: PipelineConfig) -> list[str]:
    """One line per gate that ran: its number against its threshold, and the outcome.

    The comparisons mirror gates.py (retrieval_gate, claim_gate): change one, change both.
    A gate that never ran (no similarity, or no judged claims) gets no line.
    """

    def outcome(passed: bool) -> str:
        return "passed" if passed else "failed"

    lines = []
    top = trace.top_similarity
    if top is not None:
        lines.append(
            f"Retrieval gate: best match {top:.2f}, needs at least {config.min_similarity:.2f}"
            f" → {outcome(top >= config.min_similarity)}"
        )
    if trace.verdicts:
        kept, total = sum(trace.verdicts), len(trace.verdicts)
        ratio = config.min_supported_ratio
        lines.append(
            f"Claim gate: {kept} of {total} claims supported, needs at least {ratio:.0%}"
            f" → {outcome(kept >= 1 and kept / total >= ratio)}"
        )
    return lines


def filters_text(filters: SearchFilters | None) -> str:
    """The scope check's filters in plain words, e.g. "HYUNDAI IONIQ 5 2023"; "" if none."""
    if filters is None:
        return ""
    year = str(filters.year) if filters.year else None
    source = f"{filters.source}s only" if filters.source else None
    return " ".join(part for part in (filters.make, filters.model, year, source) if part)


def _real_ask_question(config: PipelineConfig) -> AskQuestion:
    llm = OllamaLLM()
    models: dict[str, set[str]] = {}  # loaded on the first question, then reused

    def ask_question(question: str) -> AskResult:
        with get_conn() as conn:
            if not models:
                models.update(known_models(conn))
            return ask(conn, question, SearchFilters(), llm, config, models=models)

    return ask_question


def _real_get_document(doc_id: str) -> Document | None:
    with get_conn() as conn:
        found = fetch_documents(conn, [doc_id])
    return found[0] if found else None


def database_ok() -> bool:
    try:
        with get_conn() as conn:
            conn.execute("SELECT 1")
        return True
    except psycopg.Error:
        return False


def ollama_ok() -> bool:
    try:
        with urllib.request.urlopen(f"{settings.ollama_url}/api/version", timeout=3):
            return True
    except OSError:
        return False


app = create_app()
