# 🤖 AutoDev — Local-First Multi-Agent Code Reviewer & Autonomous SDLC Pipeline

**AutoDev** is a local-first, multi-agent software engineering and Pull Request review platform powered by **LangGraph**, **Local Ollama (`llama3.1`)**, **GitHub MCP**, **Tree-sitter AST Context Pruning**, and **Hardened Docker Sandboxes**.

It eliminates cloud LLM rate limits by running 100% locally with priority-scheduled inference concurrency, isolates untrusted AI-generated code and tests inside ephemeral network-disabled Docker containers (`pytest` + `ruff` + `bandit`), and supports **Human-in-the-Loop (HITL)** approval/rejection with persistent SQLite state.

---

## Architecture

```mermaid
flowchart TD
    UI["Streamlit UI (frontend.py)<br/>Prompt Mode or GitHub PR URL"] --> API["FastAPI Backend (app.py)<br/>SQLiteTaskStore + SSE Streaming"]
    WH["GitHub Webhook<br/>POST /api/webhooks/github<br/>(HMAC-SHA256 Verified)"] --> API

    API --> MCP["GitHub MCP Client (github_mcp_client.py)<br/>Stdio MCP Server + REST Fallback"]
    MCP --> AST["Tree-sitter AST Pruner (context_pruning.py)<br/>Extracts only modified functions/classes + imports"]

    AST --> LG["LangGraph State Machine (manager.py)"]
    LG --> P["1. Planner Agent (Priority 1)<br/>Local Ollama llama3.1"]
    P --> C["2. Coder Agent (Priority 3)<br/>Local Ollama llama3.1"]
    C --> QA["3. QA Agent (Priority 5)<br/>Hardened Docker Sandbox<br/>pytest + ruff + bandit"]

    QA -->|Failed & retries < 3| C
    QA -->|Passed OR max retries| R["4. Reviewer Agent (Priority 10)<br/>Local Ollama llama3.1"]

    R --> HG["5. Human-in-the-Loop Gate (human_gate.py)<br/>LangGraph interrupt()"]
    HG -->|Approve| OUT["END (FINISHED)<br/>Download code / Post GitHub PR Review"]
    HG -->|Reject + Feedback| C
```

---

## Key Engineering Features

- **100% Local Inference (Zero API Rate Limits)**: Runs on local **Ollama (`llama3.1:latest`)** via [`scheduled_client.py`](scheduled_client.py) with a priority-ordered GPU concurrency controller ([`api_gateway.py`](api_gateway.py)) so concurrent requests never thrash local resources.
- **Hardened Ephemeral Docker Sandbox**: [`sandbox_runner.py`](sandbox_runner.py) + [`Dockerfile.sandbox`](Dockerfile.sandbox) execute `pytest`, `ruff`, and `bandit` inside a non-root (`1000:1000`), network-disabled (`--network=none`), 512 MB RAM / 1 CPU / 64 PIDs container with `cap_drop=["ALL"]`, `no-new-privileges`, and hard timeout kill/cleanup.
- **GitHub MCP + Tree-sitter AST Context Pruning**: [`github_mcp_client.py`](github_mcp_client.py) fetches PR diffs/files via the official GitHub MCP Server (with automatic REST v3 fallback) and [`context_pruning.py`](context_pruning.py) isolates only modified functions/classes and imports before prompting the local model.
- **Persistent Human-in-the-Loop (HITL)**: Tasks and PR metadata persist in SQLite ([`task_store.py`](task_store.py)), and LangGraph interrupts pause cleanly at `human_gate` for single-resume approval or iterative revision.
- **Observability**: Instrumented with **Langfuse** and **LangSmith** tracing across FastAPI endpoints and LangGraph nodes.

---

## Measured Benchmark Results

Evaluated via `python benchmark.py` (full report saved in `benchmark_results.json`):

| Metric | Measured Result |
| --- | --- |
| **Avg. Tree-sitter AST Context Reduction** | **61.7%** (100% modified symbol recall) |
| **Docker Sandbox QA & Security Detection Accuracy** | **100.0%** (4/4: clean pass, logic bug, `eval()` Bandit block, infinite-loop timeout kill) |
| **Median Ephemeral Docker Sandbox Latency** | **5.78s** |

---

## Quickstart

### 1. Prerequisites
- **Ollama** running locally with `llama3.1:latest` (`ollama pull llama3.1:latest`)
- **Docker** daemon running

### 2. Build the Hardened Sandbox Image
```bash
docker build -f Dockerfile.sandbox -t autodev-sandbox:latest .
```

### 3. Configure `.env`
```env
PRIMARY_PROVIDER="ollama"
OLLAMA_BASE_URL="http://127.0.0.1:11434/v1"
OLLAMA_MODEL="llama3.1:latest"
OLLAMA_MAX_CONCURRENCY=2

SANDBOX_IMAGE="autodev-sandbox:latest"
SANDBOX_TIMEOUT=30
SANDBOX_ALLOW_LOCAL_FALLBACK=false

GITHUB_MCP_ENABLED=true
GITHUB_PERSONAL_ACCESS_TOKEN=""
GITHUB_WEBHOOK_SECRET=""
```

### 4. Launch Backend + Frontend
```bash
./run.sh
```
- FastAPI Backend: `http://127.0.0.1:8000` (Swagger UI at `/docs`, health at `/api/health`)
- Streamlit Frontend: `http://localhost:8501`

### 5. Run the Evaluation Benchmark
```bash
./autodev-env/bin/python benchmark.py
```

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Backend, Ollama model, Docker sandbox, and GitHub MCP readiness |
| `POST` | `/api/tasks/create` | Create a pipeline task from a natural-language prompt |
| `POST` | `/api/tasks/from-pr` | Ingest a GitHub PR URL via MCP + Tree-sitter AST pruning |
| `POST` | `/api/webhooks/github` | HMAC-SHA256 verified GitHub `pull_request` webhook receiver |
| `GET` | `/api/tasks/{task_id}/stream` | Stream real-time LangGraph execution events over SSE |
| `POST` | `/api/tasks/{task_id}/approve` | Approve HITL gate (and optionally post review to GitHub PR) |
| `POST` | `/api/tasks/{task_id}/reject` | Persist rejection feedback for clean single-resume re-run |
| `GET` | `/api/tasks` | List recent persisted tasks from SQLite |
