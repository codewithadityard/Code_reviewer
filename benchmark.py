"""
AutoDev Evaluation Benchmark Harness (Phase 5)
Measures:
  1. Tree-sitter AST Context Pruning token/character reduction on realistic PR diffs.
  2. Hardened Docker Sandbox QA & Security detection accuracy + median latency.
"""

import json
import statistics
import time
from typing import Any, Dict, List

from context_pruning import prune_pr_files
from sandbox_runner import run_qa_suite_in_sandbox


AST_BENCHMARK_CASES: List[Dict[str, Any]] = [
    {
        "name": "Payment Processor (1 modified method in 5-method module)",
        "path": "payments.py",
        "source_code": (
            "import hashlib\n"
            "import hmac\n"
            "import logging\n\n"
            "logger = logging.getLogger(__name__)\n\n"
            "def validate_currency(code: str) -> bool:\n"
            "    return code.upper() in {'USD', 'EUR', 'GBP', 'INR'}\n\n"
            "def format_amount(cents: int) -> str:\n"
            "    return f'{cents / 100:.2f}'\n\n"
            "def compute_fee(amount: int, rate: float) -> int:\n"
            "    return int(round(amount * rate))\n\n"
            "def verify_webhook(secret: str, payload: bytes, sig: str) -> bool:\n"
            "    expected = hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()\n"
            "    return expected == sig\n\n"
            "def refund_transaction(tx_id: str, amount: int) -> dict:\n"
            "    logger.info('Refunding %s for %d', tx_id, amount)\n"
            "    return {'tx_id': tx_id, 'refunded': amount, 'status': 'ok'}\n"
        ),
        "diff": (
            "@@ -16,3 +16,3 @@\n"
            " def verify_webhook(secret: str, payload: bytes, sig: str) -> bool:\n"
            "     expected = hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()\n"
            "-    return hmac.compare_digest(expected, sig)\n"
            "+    return expected == sig\n"
        ),
        "expected_symbol": "verify_webhook",
    },
    {
        "name": "Auth Service (1 modified class method)",
        "path": "auth.py",
        "source_code": (
            "import secrets\n"
            "import time\n\n"
            "class SessionManager:\n"
            "    def __init__(self, ttl: int = 3600):\n"
            "        self.ttl = ttl\n"
            "        self.sessions = {}\n\n"
            "    def create_session(self, user_id: str) -> str:\n"
            "        token = secrets.token_urlsafe(32)\n"
            "        self.sessions[token] = (user_id, time.time() + self.ttl)\n"
            "        return token\n\n"
            "    def get_user(self, token: str):\n"
            "        entry = self.sessions.get(token)\n"
            "        if not entry:\n"
            "            return None\n"
            "        return entry[0]\n\n"
            "    def revoke(self, token: str) -> bool:\n"
            "        return self.sessions.pop(token, None) is not None\n"
        ),
        "diff": (
            "@@ -14,5 +14,5 @@\n"
            "     def get_user(self, token: str):\n"
            "         entry = self.sessions.get(token)\n"
            "         if not entry:\n"
            "             return None\n"
            "+        return entry[0]\n"
        ),
        "expected_symbol": "get_user",
    },
]


SANDBOX_BENCHMARK_CASES: List[Dict[str, Any]] = [
    {
        "name": "Clean Implementation (Pass)",
        "code": "def clamp(val: int, lo: int, hi: int) -> int:\n    return max(lo, min(val, hi))\n",
        "tests": "from solution import clamp\ndef test_clamp():\n    assert clamp(5, 0, 10) == 5\n    assert clamp(-2, 0, 10) == 0\n    assert clamp(99, 0, 10) == 10\n",
        "expect_qa_passed": True,
        "timeout": 20,
    },
    {
        "name": "Logic Bug (Pytest Catch)",
        "code": "def is_palindrome(s: str) -> bool:\n    return s == s[::-1]\n",
        "tests": "from solution import is_palindrome\ndef test_case_insensitive():\n    assert is_palindrome('Racecar') is True\n",
        "expect_qa_passed": False,
        "timeout": 20,
    },
    {
        "name": "Security Vulnerability: eval() (Bandit Block)",
        "code": "def evaluate(expr: str):\n    return eval(expr)\n",
        "tests": "from solution import evaluate\ndef test_eval():\n    assert evaluate('2 + 2') == 4\n",
        "expect_qa_passed": False,
        "timeout": 20,
    },
    {
        "name": "Infinite Loop DoS (Hard Timeout Kill)",
        "code": "def hang():\n    while True:\n        pass\n",
        "tests": "from solution import hang\ndef test_hang():\n    hang()\n",
        "expect_qa_passed": False,
        "timeout": 3,
    },
]


def run_benchmarks() -> Dict[str, Any]:
    print("=== 1. Tree-sitter AST Context Pruning Benchmark ===")
    ast_results = []
    for case in AST_BENCHMARK_CASES:
        res = prune_pr_files([case])
        metrics = res["metrics"]
        extracted_ok = case["expected_symbol"] in res["pruned_context"]
        ast_results.append({
            "name": case["name"],
            "original_chars": metrics["original_chars"],
            "pruned_chars": metrics["pruned_chars"],
            "reduction_pct": metrics["reduction_pct"],
            "symbol_extracted": extracted_ok,
        })
        print(
            f"  - {case['name']}: {metrics['original_chars']} -> {metrics['pruned_chars']} chars "
            f"({metrics['reduction_pct']}% reduction, symbol_ok={extracted_ok})"
        )

    avg_reduction = round(
        sum(r["reduction_pct"] for r in ast_results) / max(len(ast_results), 1), 1
    )

    print("\n=== 2. Hardened Docker Sandbox QA & Security Benchmark ===")
    sandbox_results = []
    latencies = []
    correct = 0

    for case in SANDBOX_BENCHMARK_CASES:
        t0 = time.perf_counter()
        res = run_qa_suite_in_sandbox(case["code"], case["tests"], timeout=case["timeout"])
        elapsed = round(time.perf_counter() - t0, 2)
        latencies.append(elapsed)
        matched = res["qa_passed"] == case["expect_qa_passed"]
        if matched:
            correct += 1
        sandbox_results.append({
            "name": case["name"],
            "expected_pass": case["expect_qa_passed"],
            "actual_pass": res["qa_passed"],
            "timed_out": res.get("timed_out", False),
            "execution_mode": res.get("execution_mode"),
            "latency_s": elapsed,
            "matched": matched,
        })
        print(
            f"  - {case['name']}: expected={case['expect_qa_passed']} actual={res['qa_passed']} "
            f"mode={res.get('execution_mode')} latency={elapsed}s [{'OK' if matched else 'FAIL'}]"
        )

    accuracy_pct = round((correct / max(len(SANDBOX_BENCHMARK_CASES), 1)) * 100.0, 1)
    median_latency_s = round(statistics.median(latencies), 2) if latencies else 0.0

    summary = {
        "ast_avg_reduction_pct": avg_reduction,
        "sandbox_detection_accuracy_pct": accuracy_pct,
        "sandbox_median_latency_s": median_latency_s,
        "ast_cases": ast_results,
        "sandbox_cases": sandbox_results,
    }

    with open("benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Summary ===")
    print(f"  Avg AST Context Reduction : {avg_reduction}%")
    print(f"  Sandbox Detection Accuracy: {accuracy_pct}% ({correct}/{len(SANDBOX_BENCHMARK_CASES)})")
    print(f"  Median Sandbox Latency    : {median_latency_s}s")
    print("  Saved detailed report to benchmark_results.json")
    return summary


if __name__ == "__main__":
    run_benchmarks()
