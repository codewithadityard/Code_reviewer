from dotenv import load_dotenv
load_dotenv()

import uuid
import json
import os
import asyncio
from typing import Optional, Dict, Any
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
from langgraph.types import Command
from langfuse.langchain import CallbackHandler
from langfuse import get_client

from manager import (
    run_pipeline_stream,
    get_app_graph,
    init_graph_checkpointer,
    close_graph_checkpointer,
)
from api_gateway import global_gateway
from sandbox_runner import DEFAULT_SANDBOX_IMAGE, is_docker_available
from github_mcp_client import github_mcp_client, parse_pr_url
from context_pruning import prune_pr_files
from webhook import verify_github_signature
from task_store import task_store


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs once when FastAPI starts its event loop to initialize
    the local inference gateway and persistent LangGraph checkpointer.
    """
    await global_gateway._initialize()
    backend = await init_graph_checkpointer()
    print(f"Gateway is active • Checkpointer: {backend}")
    yield
    await close_graph_checkpointer()


app = FastAPI(title="AutoDev Multi-Agent API (LangGraph + Local Ollama + Docker Sandbox + GitHub MCP)", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


class CreateTaskRequest(BaseModel):
    prompt: str
    provider: Optional[str] = "ollama"


class CreatePRTaskRequest(BaseModel):
    pr_url: str
    post_to_github: bool = False


class RejectRequest(BaseModel):
    feedback: str


@app.get("/api/health")
async def health_check():
    """Returns backend, local Ollama model, Docker sandbox, and GitHub MCP readiness."""
    docker_ok = await asyncio.to_thread(is_docker_available)
    return {
        "status": "ok",
        "provider": "ollama",
        "ollama_model": os.environ.get("OLLAMA_MODEL", "llama3.1:latest"),
        "docker_available": docker_ok,
        "sandbox_image": os.environ.get("SANDBOX_IMAGE", DEFAULT_SANDBOX_IMAGE),
        "github_token_configured": bool(github_mcp_client.token),
        "github_mcp_enabled": github_mcp_client.use_mcp,
        "task_store": task_store.db_path,
    }


def _build_pr_prompt(pr_ctx: Dict[str, Any], pruned: Dict[str, Any]) -> str:
    metrics = pruned.get("metrics", {})
    return (
        f"Review, fix bugs/security issues, and write tests for GitHub PR #{pr_ctx['pr_id']}: "
        f"{pr_ctx['title']}\n"
        f"Repository: {pr_ctx['repo_url']} (commit {pr_ctx.get('commit_sha', '')[:8]})\n"
        f"AST Context Pruning: {metrics.get('files_analyzed', 0)} Python file(s), "
        f"{metrics.get('reduction_pct', 0.0)}% context reduced.\n\n"
        f"PR Description:\n{pr_ctx.get('body') or '(no description)'}\n\n"
        f"Modified Python Entities (Tree-sitter AST Extracted):\n{pruned.get('pruned_context', '')}"
    )


# -----------------------------------------------------------------------------
# 1. Create a New Task (Prompt or GitHub PR via MCP + AST Pruning)
# -----------------------------------------------------------------------------
@app.post("/api/tasks/create")
async def create_task(request: CreateTaskRequest):
    task_id = str(uuid.uuid4())
    task_store.save(task_id, {
        "task_id": task_id,
        "prompt": request.prompt,
        "provider": request.provider or "ollama",
        "status": "CREATED",
        "initial_state": "PLANNER",
        "preloaded_context": {},
        "final_code": None
    })
    return {"task_id": task_id, "status": "CREATED", "message": "Task created successfully"}


@app.post("/api/tasks/from-pr")
async def create_task_from_pr(request: CreatePRTaskRequest):
    """
    Fetches a GitHub Pull Request via GitHub MCP (with REST fallback),
    prunes modified Python functions/classes via Tree-sitter AST, and registers a task.
    """
    try:
        owner, repo, pr_number = parse_pr_url(request.pr_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        pr_ctx = await github_mcp_client.fetch_pr_context(owner, repo, pr_number)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch GitHub PR: {exc}")

    pruned = prune_pr_files(pr_ctx.get("files", []))
    if not pruned.get("modified_files"):
        raise HTTPException(status_code=400, detail="No modified Python (.py) files found in this Pull Request.")

    prompt = _build_pr_prompt(pr_ctx, pruned)
    first_file_code = pruned["modified_files"][0].get("pruned_code", "")
    task_id = str(uuid.uuid4())
    pr_meta = {
        "owner": owner,
        "repo": repo,
        "pr_number": pr_number,
        "title": pr_ctx["title"],
        "transport": pr_ctx["transport"],
        "post_to_github": request.post_to_github,
        "ast_metrics": pruned["metrics"],
    }
    task_store.save(task_id, {
        "task_id": task_id,
        "prompt": prompt,
        "provider": "ollama",
        "status": "CREATED",
        "initial_state": "PLANNER",
        "preloaded_context": {
            "saved_code": first_file_code,
            "repo_url": pr_ctx["repo_url"],
            "pr_id": pr_number,
            "commit_sha": pr_ctx.get("commit_sha", ""),
            "modified_files": pruned["modified_files"],
        },
        "pr_meta": pr_meta,
        "final_code": None,
    })
    return {
        "task_id": task_id,
        "status": "CREATED",
        "pr_meta": pr_meta,
        "message": "GitHub PR ingested with Tree-sitter AST pruning.",
    }


@app.post("/api/webhooks/github")
async def github_webhook(request: Request):
    """
    HMAC-SHA256 verified GitHub Webhook endpoint for pull_request events.
    """
    secret = os.environ.get("GITHUB_WEBHOOK_SECRET", "").strip()
    if not secret:
        raise HTTPException(status_code=500, detail="GITHUB_WEBHOOK_SECRET is not configured.")

    raw_body = await verify_github_signature(request, secret)
    event_type = request.headers.get("X-GitHub-Event", "")
    if event_type != "pull_request":
        return {"status": "ignored", "reason": f"Unhandled event '{event_type}'"}

    payload = json.loads(raw_body.decode("utf-8"))
    action = payload.get("action")
    if action not in ("opened", "synchronize", "reopened"):
        return {"status": "ignored", "reason": f"Unhandled pull_request action '{action}'"}

    pr = payload.get("pull_request") or {}
    repo_info = payload.get("repository") or {}
    owner = (repo_info.get("owner") or {}).get("login", "")
    repo = repo_info.get("name", "")
    pr_number = pr.get("number")
    if not (owner and repo and pr_number):
        raise HTTPException(status_code=400, detail="Malformed pull_request webhook payload.")

    pr_ctx = await github_mcp_client.fetch_pr_context(owner, repo, int(pr_number))
    pruned = prune_pr_files(pr_ctx.get("files", []))
    prompt = _build_pr_prompt(pr_ctx, pruned)

    task_id = f"pr-{owner}-{repo}-{pr_number}-{uuid.uuid4().hex[:6]}"
    task_store.save(task_id, {
        "task_id": task_id,
        "prompt": prompt,
        "provider": "ollama",
        "status": "CREATED",
        "initial_state": "PLANNER",
        "preloaded_context": {
            "repo_url": pr_ctx["repo_url"],
            "pr_id": int(pr_number),
            "commit_sha": pr_ctx.get("commit_sha", ""),
            "modified_files": pruned["modified_files"],
        },
        "pr_meta": {
            "owner": owner,
            "repo": repo,
            "pr_number": int(pr_number),
            "title": pr_ctx["title"],
            "transport": pr_ctx["transport"],
            "post_to_github": True,
            "ast_metrics": pruned["metrics"],
        },
        "final_code": None,
    })
    return {"status": "accepted", "task_id": task_id, "ast_metrics": pruned["metrics"]}


# -----------------------------------------------------------------------------
# 2. Stream Task Pipeline over SSE
# -----------------------------------------------------------------------------
@app.get("/api/tasks/{task_id}/stream")
async def stream_task_pipeline(task_id: str):
    """
    Streams the LangGraph execution events over Server-Sent Events (SSE).
    Supports initial execution as well as single-resume after human feedback.
    Traces execution in real-time to Langfuse.
    """
    task = task_store.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task ID not found")

    task["status"] = "RUNNING"
    task_store.save(task_id, task)

    async def event_generator():
        user_prompt = task["prompt"]
        provider = task.get("provider", "ollama")
        initial_state = task.get("initial_state", "PLANNER")
        preloaded_context = task.get("preloaded_context", {})

        async for event_raw in run_pipeline_stream(
            user_request=user_prompt,
            task_id=task_id,
            initial_state=initial_state,
            preloaded_context=preloaded_context,
            provider=provider
        ):
            event = json.loads(event_raw)
            event_type = event.get("type")

            if event_type == "NEEDS_HUMAN_APPROVAL":
                task["status"] = "WAITING_FOR_HUMAN"
                task["saved_code"] = event.get("code_to_review", "")
                task["review_notes"] = event.get("langgraph_notes", "")
                task["preloaded_context"] = {
                    **task.get("preloaded_context", {}),
                    "saved_plan": event.get("context", ""),
                    "saved_code": event.get("code_to_review", ""),
                    "context": event.get("context", ""),
                    "retries": event.get("retries", 0)
                }
                task_store.save(task_id, task)

            elif event_type == "PIPELINE_COMPLETE":
                task["status"] = "FINISHED"
                task["final_code"] = event.get("final_code")
                task_store.save(task_id, task)

            elif event_type == "PIPELINE_FAILED":
                task["status"] = "ABORTED"
                task_store.save(task_id, task)

            yield f"data: {event_raw}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# -----------------------------------------------------------------------------
# 3. Approve Task (Optionally Posts Review to GitHub PR via MCP)
# -----------------------------------------------------------------------------
@app.post("/api/tasks/{task_id}/approve")
async def approve_task(task_id: str):
    """Called by the user to mark the generated code as approved in LangGraph."""
    task = task_store.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task ID not found")

    if task["status"] != "WAITING_FOR_HUMAN":
        raise HTTPException(status_code=400, detail=f"Task is not waiting for approval (Status: {task['status']})")

    langfuse_handler = CallbackHandler()
    config = {
        "configurable": {"thread_id": task_id},
        "callbacks": [langfuse_handler],
        "metadata": {
            "langfuse_session_id": task_id,
            "langfuse_tags": ["autodev", "human-approval"],
            "langfuse_trace_name": f"Approve Task - {task_id[:8]}"
        }
    }
    graph = get_app_graph()
    try:
        graph_state = await graph.aget_state(config)
        if graph_state and graph_state.next:
            await graph.ainvoke(Command(resume={"approved": True}), config=config)
            get_client().flush()
    except Exception as exc:
        print(f"[APPROVE WARNING]: Could not resume LangGraph: {exc}")

    # Post approved review to GitHub PR if enabled
    github_post_result = None
    pr_meta = task.get("pr_meta")
    if pr_meta and pr_meta.get("post_to_github"):
        review_body = (
            f"### 🤖 AutoDev Multi-Agent Code Review (Approved)\n\n"
            f"{task.get('review_notes') or 'Verified in Docker sandbox (pytest + ruff + bandit).'}\n\n"
            f"<details><summary>Verified Implementation</summary>\n\n"
            f"```python\n{task.get('saved_code', '')}\n```\n</details>"
        )
        try:
            github_post_result = await github_mcp_client.post_pr_review(
                owner=pr_meta["owner"],
                repo=pr_meta["repo"],
                pr_number=pr_meta["pr_number"],
                body=review_body,
            )
        except Exception as exc:
            github_post_result = {"posted": False, "reason": str(exc)}

    task["status"] = "FINISHED"
    task_store.save(task_id, task)
    return {
        "status": "SUCCESS",
        "message": "Task approved successfully!",
        "final_code": task.get("saved_code"),
        "github_review": github_post_result,
    }


# -----------------------------------------------------------------------------
# 4. Reject Task with Feedback (Single-Resume Safe: /stream resumes the graph)
# -----------------------------------------------------------------------------
@app.post("/api/tasks/{task_id}/reject")
async def reject_task(task_id: str, request: RejectRequest):
    """
    Records human rejection feedback in SQLite so the subsequent /stream
    reconnect cleanly resumes the halted LangGraph thread exactly once.
    """
    task = task_store.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task ID not found")

    if task["status"] != "WAITING_FOR_HUMAN":
        raise HTTPException(status_code=400, detail="Task is not waiting for approval")

    prev_context = task.get("preloaded_context", {})
    saved_plan = prev_context.get("saved_plan", "")
    saved_code = prev_context.get("saved_code", task.get("saved_code", ""))

    new_context = (
        f"Plan: {saved_plan}\n"
        f"Your Code:\n{saved_code}\n"
        f"Human Feedback / Rejection Reason: {request.feedback}\n"
        f"Fix the code based on the feedback."
    )

    task["status"] = "READY_TO_RESUME"
    task["initial_state"] = "CODER"
    task["preloaded_context"] = {
        **prev_context,
        "saved_plan": saved_plan,
        "saved_code": saved_code,
        "context": new_context,
        "feedback": request.feedback,
        "retries": prev_context.get("retries", 0)
    }
    task_store.save(task_id, task)

    return {
        "status": "SUCCESS",
        "message": "Feedback recorded. Re-connect to the stream endpoint to resume execution."
    }


# -----------------------------------------------------------------------------
# 5. Task Status, History & Direct LangGraph Resume
# -----------------------------------------------------------------------------
@app.get("/api/tasks")
async def list_tasks(limit: int = 20):
    """Lists recent persisted tasks from SQLite."""
    return {"tasks": task_store.list_recent(limit=limit)}


@app.get("/api/tasks/{task_id}")
async def get_task_status(task_id: str):
    """Returns the current state and data for a given task."""
    task = task_store.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task ID not found")
    return task


@app.post("/review/resume/{thread_id}")
async def resume_review(thread_id: str, payload: dict):
    """Direct LangGraph checkpointer resume endpoint for GitHub review threads."""
    langfuse_handler = CallbackHandler()
    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [langfuse_handler],
        "metadata": {
            "langfuse_session_id": thread_id,
            "langfuse_tags": ["autodev", "github-review-resume"],
            "langfuse_trace_name": f"Resume Review - {thread_id[:8]}"
        }
    }
    graph = get_app_graph()
    state = await graph.aget_state(config)
    if not state.next:
        raise HTTPException(status_code=400, detail="Graph is not awaiting interruption/input.")

    resumed_run = await graph.ainvoke(
        Command(resume=payload),
        config=config
    )
    get_client().flush()
    return {"status": "resumed", "state": resumed_run}