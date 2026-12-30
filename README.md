# Vehicle Safety RAG

Ask a question about car safety problems and get an answer built only from NHTSA's owner
complaints and recalls, with a citation on every claim. When the records don't support an
answer, it says "not enough evidence" instead of guessing.

It covers 49,224 documents (48,423 complaints, 801 recalls) for Ford, Honda, Toyota, Hyundai
and Kia, model years 2018–2023. Everything runs locally and costs $0: Postgres with pgvector,
local embeddings, and an 8B model in Ollama.

https://github.com/user-attachments/assets/0b83d219-e437-461b-8685-9c20264f774e

## How it works

```mermaid
flowchart LR
    Q[Question] --> S[Scope check<br/>make, model, year]
    S --> V[Vector search<br/>pgvector, bge-small]
    V --> G1{Gate 1<br/>best match ≥ 0.82?}
    G1 -- no --> R[Not enough evidence]
    G1 -- yes --> A[Answer<br/>qwen3:8b writes cited claims]
    A --> J[Judge<br/>checks each claim against its sources]
    J --> G2{Gate 2<br/>most claims supported?}
    G2 -- no --> R
    G2 -- yes --> OUT[Cited answer]
```

- **Two gates decide when to refuse.** Gate 1 runs before the language model: if no document
  is close enough in meaning, the model never runs. Gate 2 runs after a second pass of the
  model checks every claim against the documents it cites; unsupported claims are dropped,
  and the answer is refused if most of them fail.
- **Recall IDs are looked up directly.** Embeddings capture meaning, and an ID like 23V035 has
  none, so the evaluation refused questions that named one. They now skip vector search; an ID
  that isn't in the data is still refused. Added after the evaluation, so the results below
  don't include it.
- **Complaints are labeled unverified.** An owner complaint is one person's report, so a claim
  from one must say who reported it ("owners report…"). Recalls are official.
- **The page shows its work.** "How this was answered" lists each gate's number against its
  threshold, and clicking a citation opens the source document.

## Results

Measured on 75 hand-checked questions: 25 used for every design decision, then 50 held out
and run once at the end. Full method, tables and limits: [evals/REPORT.md](evals/REPORT.md).

| Test set (50 questions, run once) | Result |
|---|---|
| Accuracy of shown answers | 0.897 (26 of 29) |
| Questions that should be refused, refused | 18 of 18 (0 unsafe answers) |
| Refusal rate | 0.42 |
| Median time per question | 8.2 s (laptop GPU) |

Decisions the measurements drove:

- **Vector search only.** It beat hybrid search (keyword + vector, merged with reciprocal
  rank fusion) by 16 MRR points on the dev questions: 0.590 vs. 0.427.
- **A vehicle prefix on each embedded document** (naming the vehicles and components) raised
  MRR from 0.206 to 0.590.
- **Refusal threshold 0.82**, picked on dev as the setting with the highest accuracy and no
  unsafe answers.
- **The judge was checked against hand labels** on 50 claims: it never passed a claim that was
  wrong.

## Run it

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) and
[Ollama](https://ollama.com/download). A GPU with 6 GB or more makes answers fast; on CPU
alone they are much slower.

```
ollama pull qwen3:8b
git clone https://github.com/nong23/vehicle-safety-rag.git
cd vehicle-safety-rag
docker compose up
```

Then open http://127.0.0.1:8000.

The first `docker compose up` downloads NHTSA's files (~90 MB), loads them and embeds every
document, which takes about 25 minutes. Later starts take seconds. `/health` reports whether
the database and Ollama are reachable.

The document counts above are from the snapshot the evals ran on. A fresh install pulls NHTSA's
current files, so its counts drift slightly (49,233 documents on 2026-12-22).

## Use it from an AI client (MCP)

An [MCP](https://modelcontextprotocol.io) server exposes the project as two tools: `ask` (the
same cited answers and refusals as the page) and `search_complaints` (the closest owner
complaints, filtered by make, model or year). With the database loaded and Ollama running,
install it in a virtual environment (`pip install -e ".[mcp]"`) and add it to your client's
config, using the full path to that environment's Python:

```json
{
  "mcpServers": {
    "vehicle-safety": {
      "command": "/path/to/vehicle-safety-rag/.venv/bin/python",
      "args": ["-m", "vsrag.mcp_server"]
    }
  }
}
```

On Windows the path ends in `.venv\\Scripts\\python.exe`.

## Develop

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
docker compose up -d db
pytest
ruff check . && mypy
```

CI runs the same checks on every pull request. To reproduce the evaluation, see the
commands at the end of [evals/REPORT.md](evals/REPORT.md).

## How this was built

I built this with an AI coding assistant, and split the work so that I wrote the core search,
refusal and scoring logic.

- **I wrote:** keyword search, the rank fusion behind hybrid search, both refusal gates, and the
  abstention, accuracy and judge-agreement metrics, with hints and code review from the assistant.
  I also graded the answers, labeled the 50 claims used to check the judge, chose the thresholds,
  and wrote the analysis in the evaluation report.
- **We wrote together:** vector search. I got stuck on my version, and the assistant helped me
  correct it.
- **The assistant wrote:** data loading, embedding, the prompts and judge call, the web page, the
  evaluation scripts, Docker and CI setup, the recall ID lookup and the MCP server, along with
  most of the tests.
- **The test questions** were drafted by the assistant. I checked all 75 against the source records.

AI output was checked, not trusted:

- Tests were written before the code, and CI runs them with linting and type checks on every
  pull request.
- The report's results tables are computed by a script from saved results.
- Measurements overruled the plan: hybrid search was the original design, and it was dropped when
  vector search scored higher.

## Limits

- **Correct isn't always useful.** Many answers restate the question as a claim. They're
  accurate, but thin; the 3 wrong test answers all missed recall details the question asked
  for.
- **Small test set, one grader.** One answer moves test accuracy by about 3.4 points, so only
  large differences are claimed.
- **The threshold was tuned on 25 questions**, in a band only 0.03 wide.

## Data

[NHTSA](https://www.nhtsa.gov/nhtsa-datasets-and-apis) complaint and recall flat files.
Complaints are owners' unverified reports.
