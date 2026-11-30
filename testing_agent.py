import ast
import asyncio
import os
import re
import sys
from langchain_core.messages import SystemMessage, HumanMessage
from langsmith import traceable

from sandbox_runner import DEFAULT_SANDBOX_TIMEOUT, run_qa_suite_in_sandbox
from scheduled_client import get_scheduled_chat_client
from state import ReviewerState

QA_SYSTEM_PROMPT = """You are a strict, uncompromising Python QA Automation Engineer.
Your job:
1. Write a complete pytest script (using `pytest` and `assert`) that imports and validates the provided code.
2. Always import functions or classes directly from `solution` (e.g. `from solution import *`).
3. Cover edge cases, typical usage, and type checks concisely.
4. You must write complete, executable test code inside a single standard markdown block:
```python
# Complete pytest test code here
```
5. Do NOT use dummy pass statements, external uninstalled packages, time.sleep delays, or mock the implementation.
6. Keep tests concise and fast without long essay docstrings so that test suites are complete and syntax-valid.
"""


async def _run_local_pytest_fallback(work_dir: str, test_path: str, docker_reason: str) -> dict:
    """Optional opt-in fallback when SANDBOX_ALLOW_LOCAL_FALLBACK=true and Docker is stopped."""
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "pytest", test_path, "-v", "--tb=short",
            cwd=work_dir,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=15.0)
        combined = f"{stdout.decode('utf-8', errors='replace')}\n{stderr.decode('utf-8', errors='replace')}".strip()
        passed = proc.returncode == 0
        report = (
            f"[Execution Mode: Local Subprocess Fallback — Docker unavailable: {docker_reason}]\n\n"
            f"--- PYTEST (exit={proc.returncode}) ---\n{combined}"
        )
        return {
            "exit_code": proc.returncode,
            "qa_passed": passed,
            "pytest_passed": passed,
            "bandit_passed": True,
            "ruff_passed": True,
            "output": report,
            "execution_mode": "local_fallback",
        }
    except asyncio.TimeoutError:
        return {
            "exit_code": -1,
            "qa_passed": False,
            "output": "Local pytest fallback timed out after 15 seconds.",
            "execution_mode": "local_fallback",
        }
    except Exception as exc:
        return {
            "exit_code": -1,
            "qa_passed": False,
            "output": f"Local pytest fallback failed: {exc}",
            "execution_mode": "local_fallback",
        }


@traceable(name="QA Agent Node", run_type="chain")
async def qa_node(state: ReviewerState) -> dict:
    """
    LangGraph node that synthesizes pytest suites and executes pytest + ruff + bandit
    inside an ephemeral, network-isolated Docker sandbox container.
    """
    code = state.get("saved_code", "")
    client = get_scheduled_chat_client(priority=5, temperature=0.0, provider=state.get("provider"), role="qa")

    messages = [
        SystemMessage(content=QA_SYSTEM_PROMPT),
        HumanMessage(content=f"Write pytest tests for this code:\n```python\n{code}\n```")
    ]

    response = await client.ainvoke(messages)
    raw_text = response.content if hasattr(response, "content") else str(response)

    # Extract test code block safely
    match = re.search(r'```(?:python|py)?\s*\n(.*?)(\n```|$)', raw_text, re.DOTALL | re.IGNORECASE)
    test_code = match.group(1).strip() if match else raw_text.strip()
    test_code = re.sub(r'^```(?:python|py)?\s*|```$', '', test_code, flags=re.MULTILINE).strip()

    # Validate solution code syntax before spinning up container
    try:
        ast.parse(code)
    except SyntaxError as e:
        current_retries = state.get("retries", 0)
        return {
            "qa_passed": False,
            "qa_feedback": f"SyntaxError in solution code: {e}",
            "test_results": {"exit_code": -1, "output": f"SyntaxError in solution code: {e}", "execution_mode": "ast_check"},
            "syntax_errors": [str(e)],
            "retries": current_retries + 1,
            "current_state": "QA",
            "iteration_count": state.get("iteration_count", 0) + 1
        }

    # Validate generated test code syntax before spinning up container
    try:
        ast.parse(test_code)
    except SyntaxError as e:
        current_retries = state.get("retries", 0)
        return {
            "qa_passed": False,
            "qa_feedback": f"SyntaxError in generated test code (output was likely truncated): {e}. Regenerating concise tests.",
            "test_results": {"exit_code": -1, "output": f"SyntaxError in test code: {e}", "execution_mode": "ast_check"},
            "retries": current_retries + 1,
            "current_state": "QA",
            "iteration_count": state.get("iteration_count", 0) + 1
        }

    # Prepend sys.path and import of solution if not present
    if "from solution import" not in test_code and "import solution" not in test_code:
        test_file_content = f"import sys, os\nsys.path.insert(0, os.path.dirname(__file__))\nfrom solution import *\n\n{test_code}"
    else:
        test_file_content = f"import sys, os\nsys.path.insert(0, os.path.dirname(__file__))\n{test_code}"

    # Mirror files into working_space for local inspection
    work_dir = os.path.abspath("working_space")
    os.makedirs(work_dir, exist_ok=True)
    solution_path = os.path.join(work_dir, "solution.py")
    test_path = os.path.join(work_dir, "test_solution.py")

    with open(solution_path, "w", encoding="utf-8") as f:
        f.write(code)
    with open(test_path, "w", encoding="utf-8") as f:
        f.write(test_file_content)

    # Execute pytest + ruff + bandit inside hardened ephemeral Docker sandbox
    sandbox_timeout = int(os.environ.get("SANDBOX_TIMEOUT", str(DEFAULT_SANDBOX_TIMEOUT)))
    sandbox_result = await asyncio.to_thread(
        run_qa_suite_in_sandbox,
        code,
        test_file_content,
        sandbox_timeout,
    )

    allow_local_fallback = os.environ.get("SANDBOX_ALLOW_LOCAL_FALLBACK", "false").lower() in ("true", "1", "yes")
    if (
        allow_local_fallback
        and sandbox_result.get("execution_mode") in ("docker_unavailable", "docker_missing_image")
    ):
        sandbox_result = await _run_local_pytest_fallback(
            work_dir=work_dir,
            test_path=test_path,
            docker_reason=sandbox_result.get("output", "unknown"),
        )

    qa_passed = bool(sandbox_result.get("qa_passed", False))
    full_output = sandbox_result.get("output", "")
    exit_code = sandbox_result.get("exit_code", -1)

    current_retries = state.get("retries", 0)
    # Do not burn retries if the Docker host itself is misconfigured/stopped
    infra_error = sandbox_result.get("execution_mode") in ("docker_unavailable", "docker_missing_image")
    if qa_passed:
        new_retries = current_retries
    elif infra_error:
        new_retries = state.get("max_retries", 3)
    else:
        new_retries = current_retries + 1

    return {
        "qa_passed": qa_passed,
        "qa_feedback": "" if qa_passed else full_output,
        "test_results": {
            "exit_code": exit_code,
            "output": full_output,
            "execution_mode": sandbox_result.get("execution_mode", "docker"),
            "pytest_passed": sandbox_result.get("pytest_passed", qa_passed),
            "ruff_passed": sandbox_result.get("ruff_passed", True),
            "bandit_passed": sandbox_result.get("bandit_passed", True),
            "timed_out": sandbox_result.get("timed_out", False),
        },
        "retries": new_retries,
        "current_state": "QA",
        "iteration_count": state.get("iteration_count", 0) + 1
    }


def should_retry_qa(state: ReviewerState) -> str:
    """Conditional edge routing based on Docker sandbox QA pass/fail status."""
    if state.get("qa_passed"):
        return "reviewer"
    if state.get("retries", 0) >= state.get("max_retries", 3):
        return "reviewer"
    return "coder"

