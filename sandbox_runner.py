import json
import os
import tempfile
import textwrap
from typing import Any, Dict, List, Optional

import docker
from docker.errors import ContainerError, DockerException, ImageNotFound
from requests.exceptions import ConnectionError as RequestsConnectionError, ReadTimeout

DEFAULT_SANDBOX_IMAGE = os.environ.get("SANDBOX_IMAGE", "autodev-sandbox:latest")
DEFAULT_SANDBOX_TIMEOUT = int(os.environ.get("SANDBOX_TIMEOUT", "30"))

_RESULT_START = "__SANDBOX_RESULT_START__"
_RESULT_END = "__SANDBOX_RESULT_END__"

_docker_client: Optional[docker.DockerClient] = None


def get_docker_client() -> docker.DockerClient:
    """
    Lazily initialize Docker client.
    Tries docker.from_env() first; on Linux falls back to /var/run/docker.sock
    if a Docker Desktop context is configured but stopped.
    """
    global _docker_client
    if _docker_client is not None:
        try:
            _docker_client.ping()
            return _docker_client
        except Exception:
            _docker_client = None

    last_err: Optional[Exception] = None
    try:
        client = docker.from_env()
        client.ping()
        _docker_client = client
        return _docker_client
    except Exception as exc:
        last_err = exc

    if os.path.exists("/var/run/docker.sock"):
        try:
            client = docker.DockerClient(base_url="unix:///var/run/docker.sock")
            client.ping()
            _docker_client = client
            return _docker_client
        except Exception as exc:
            last_err = exc

    raise DockerException(f"Docker daemon unavailable: {last_err}")


def is_docker_available() -> bool:
    """Returns True if the Docker daemon is reachable."""
    try:
        get_docker_client()
        return True
    except Exception:
        return False


def execute_in_sandbox(
    repo_files: Dict[str, str],
    test_command: List[str],
    timeout: int = DEFAULT_SANDBOX_TIMEOUT,
    image: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes a command against ephemeral files inside a hardened Docker container:
      - No network access (network_disabled=True)
      - 512 MB RAM cap, 1 CPU core, max 64 PIDs (fork-bomb protection)
      - Dropped Linux capabilities & no-new-privileges
      - Non-root UID/GID 1000:1000
      - Hard timeout with guaranteed container kill & removal
    """
    sandbox_image = image or os.environ.get("SANDBOX_IMAGE", DEFAULT_SANDBOX_IMAGE)

    with tempfile.TemporaryDirectory(prefix="autodev_sandbox_") as host_temp_dir:
        os.chmod(host_temp_dir, 0o777)

        for file_path, content in repo_files.items():
            safe_rel = os.path.normpath(file_path).lstrip(os.sep)
            full_path = os.path.join(host_temp_dir, safe_rel)
            os.makedirs(os.path.dirname(full_path), exist_ok=True)
            with open(full_path, "w", encoding="utf-8") as f:
                f.write(content)
            os.chmod(full_path, 0o666)

        container = None
        try:
            client = get_docker_client()
            container = client.containers.run(
                image=sandbox_image,
                command=test_command,
                volumes={host_temp_dir: {"bind": "/workspace", "mode": "rw"}},
                working_dir="/workspace",
                network_disabled=True,
                mem_limit="512m",
                nano_cpus=1_000_000_000,
                pids_limit=64,
                cap_drop=["ALL"],
                security_opt=["no-new-privileges:true"],
                user="1000:1000",
                environment={"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"},
                detach=True,
                stdout=True,
                stderr=True,
            )

            try:
                result = container.wait(timeout=timeout)
                exit_code = int(result.get("StatusCode", -1))
                logs = container.logs(stdout=True, stderr=True).decode("utf-8", errors="replace")
                return {
                    "exit_code": exit_code,
                    "output": logs,
                    "timed_out": False,
                    "execution_mode": "docker",
                    "image": sandbox_image,
                }
            except (ReadTimeout, RequestsConnectionError, Exception) as wait_exc:
                # Timeout or read timeout while waiting for container completion
                is_timeout = isinstance(wait_exc, (ReadTimeout, RequestsConnectionError)) or "timed out" in str(wait_exc).lower()
                if is_timeout:
                    try:
                        container.kill()
                    except Exception:
                        pass
                    partial_logs = ""
                    try:
                        partial_logs = container.logs(stdout=True, stderr=True).decode("utf-8", errors="replace")
                    except Exception:
                        pass
                    return {
                        "exit_code": -1,
                        "output": f"Docker sandbox execution timed out after {timeout}s.\n{partial_logs}".strip(),
                        "timed_out": True,
                        "execution_mode": "docker",
                        "image": sandbox_image,
                    }
                raise

        except ImageNotFound:
            return {
                "exit_code": -1,
                "output": (
                    f"Docker sandbox image '{sandbox_image}' not found. "
                    f"Build it once with:\n  docker build -f Dockerfile.sandbox -t {sandbox_image} ."
                ),
                "timed_out": False,
                "execution_mode": "docker_missing_image",
                "image": sandbox_image,
            }
        except ContainerError as exc:
            err_output = ""
            if getattr(exc, "stderr", None):
                err_output = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else str(exc.stderr)
            else:
                err_output = str(exc)
            return {
                "exit_code": exc.exit_status,
                "output": err_output,
                "timed_out": False,
                "execution_mode": "docker",
                "image": sandbox_image,
            }
        except DockerException as exc:
            return {
                "exit_code": -1,
                "output": f"Docker daemon unavailable: {exc}",
                "timed_out": False,
                "execution_mode": "docker_unavailable",
                "image": sandbox_image,
            }
        except Exception as exc:
            return {
                "exit_code": -1,
                "output": f"Sandbox execution error: {exc}",
                "timed_out": False,
                "execution_mode": "docker_error",
                "image": sandbox_image,
            }
        finally:
            if container is not None:
                try:
                    container.remove(force=True)
                except Exception:
                    pass


_SANDBOX_CHECK_RUNNER = textwrap.dedent(f"""\
    import json
    import shutil
    import subprocess
    import sys

    def run_cmd(cmd, timeout=15):
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd="/workspace",
            )
            combined = (proc.stdout + "\\n" + proc.stderr).strip()
            return {{"exit_code": proc.returncode, "output": combined}}
        except subprocess.TimeoutExpired:
            return {{"exit_code": -1, "output": f"Command timed out after {{timeout}}s: {{' '.join(cmd)}}"}}
        except Exception as exc:
            return {{"exit_code": -1, "output": str(exc)}}

    results = {{}}

    # 1. Ruff static linting
    if shutil.which("ruff"):
        results["ruff"] = run_cmd(["ruff", "check", "/workspace/solution.py", "--output-format", "concise"], timeout=10)
    else:
        results["ruff"] = {{"exit_code": 0, "output": "ruff not installed in sandbox image"}}

    # 2. Bandit static security scan (medium & high severity: -ll)
    if shutil.which("bandit"):
        results["bandit"] = run_cmd(["bandit", "-q", "-ll", "/workspace/solution.py", "-f", "txt"], timeout=10)
    else:
        results["bandit"] = {{"exit_code": 0, "output": "bandit not installed in sandbox image"}}

    # 3. Pytest execution
    results["pytest"] = run_cmd([sys.executable, "-m", "pytest", "/workspace/test_solution.py", "-v", "--tb=short"], timeout=20)

    print("{_RESULT_START}")
    print(json.dumps(results))
    print("{_RESULT_END}")

    # Exit non-zero if pytest failed or bandit found high/medium security vulnerabilities
    overall_ok = (results["pytest"]["exit_code"] == 0) and (results["bandit"]["exit_code"] == 0)
    sys.exit(0 if overall_ok else 1)
""")


def _format_qa_report(parsed: Dict[str, Any], execution_mode: str) -> str:
    """Formats structured pytest + ruff + bandit results into a readable report."""
    pytest_res = parsed.get("pytest", {})
    ruff_res = parsed.get("ruff", {})
    bandit_res = parsed.get("bandit", {})

    sections = [
        f"[Execution Mode: {execution_mode}]",
        f"--- PYTEST (exit={pytest_res.get('exit_code')}) ---\n{pytest_res.get('output') or '(no output)'}",
        f"--- RUFF LINT (exit={ruff_res.get('exit_code')}) ---\n{ruff_res.get('output') or 'All checks passed!'}",
        f"--- BANDIT SECURITY (exit={bandit_res.get('exit_code')}) ---\n{bandit_res.get('output') or 'No medium/high security issues found.'}",
    ]
    return "\n\n".join(sections)


def run_qa_suite_in_sandbox(
    solution_code: str,
    test_code: str,
    timeout: int = DEFAULT_SANDBOX_TIMEOUT,
    image: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Runs ruff lint, bandit security scan, and pytest unit tests inside a single
    ephemeral hardened Docker container.
    """
    repo_files = {
        "solution.py": solution_code,
        "test_solution.py": test_code,
        "_run_checks.py": _SANDBOX_CHECK_RUNNER,
    }

    raw = execute_in_sandbox(
        repo_files=repo_files,
        test_command=["python", "/workspace/_run_checks.py"],
        timeout=timeout,
        image=image,
    )

    execution_mode = raw.get("execution_mode", "docker")
    raw_output = raw.get("output", "")

    if _RESULT_START in raw_output and _RESULT_END in raw_output:
        try:
            payload_str = raw_output.split(_RESULT_START, 1)[1].split(_RESULT_END, 1)[0].strip()
            parsed = json.loads(payload_str)
            pytest_ok = parsed.get("pytest", {}).get("exit_code") == 0
            bandit_ok = parsed.get("bandit", {}).get("exit_code") == 0
            ruff_ok = parsed.get("ruff", {}).get("exit_code") == 0
            formatted = _format_qa_report(parsed, f"Docker Sandbox ({raw.get('image')})")

            return {
                "exit_code": 0 if (pytest_ok and bandit_ok) else 1,
                "qa_passed": bool(pytest_ok and bandit_ok),
                "pytest_passed": pytest_ok,
                "bandit_passed": bandit_ok,
                "ruff_passed": ruff_ok,
                "pytest": parsed.get("pytest", {}),
                "ruff": parsed.get("ruff", {}),
                "bandit": parsed.get("bandit", {}),
                "output": formatted,
                "execution_mode": execution_mode,
                "timed_out": False,
            }
        except Exception:
            pass

    return {
        "exit_code": raw.get("exit_code", -1),
        "qa_passed": False,
        "pytest_passed": False,
        "bandit_passed": False,
        "ruff_passed": False,
        "pytest": {"exit_code": raw.get("exit_code", -1), "output": raw_output},
        "ruff": {"exit_code": -1, "output": "Skipped (sandbox did not complete)"},
        "bandit": {"exit_code": -1, "output": "Skipped (sandbox did not complete)"},
        "output": raw_output,
        "execution_mode": execution_mode,
        "timed_out": raw.get("timed_out", False),
    }