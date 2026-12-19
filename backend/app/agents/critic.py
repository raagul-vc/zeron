"""Adversarial Critic / Safety Verifier Agent."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

from backend.app.schemas import CitationItem, MitigationProposal

_UNSAFE_SQL_RE = re.compile(
    r"\b(?:DROP\s+(?:TABLE|DATABASE|SCHEMA)|DELETE\s+FROM\s+\w+\s*(?:;|$)|TRUNCATE\s+TABLE)\b",
    re.IGNORECASE,
)
_TIMEOUT_REQUIRED_CALLS = ("query", "acquire", "post", "request", "execute")
_HTTP_CLIENT_RECEIVERS = ("client", "http", "httpx", "requests", "session")


@dataclass
class CriticVerdict:
    passed: bool
    issues: list[str] = field(default_factory=list)
    critique_feedback: str = ""
    syntax_valid: bool = True
    safety_passed: bool = True
    citations_valid: bool = True


class CriticVerifier:
    """
    Strictly validates MitigationProposal before Guardrail Gate:
      1. Every citation ID exists in GraphRAG retrieved context or verified telemetry IDs.
      2. Proposed Python patch code passes `ast.parse()` syntax validation.
      3. Static AST + regex safety scan blocks eval/exec/os.system/shell=True/wildcard DROP|DELETE/missing timeouts.
    """

    def evaluate(
        self,
        mitigation: MitigationProposal,
        candidate_patch_code: str,
        retrieved_context: list[CitationItem],
        valid_telemetry_ids: set[str],
    ) -> CriticVerdict:
        issues: list[str] = []
        citations_valid = True
        syntax_valid = True
        safety_passed = True

        # 1. Citation Grounding Check (no hallucinated citations)
        valid_graph_ids = {c.citation_id for c in retrieved_context}
        valid_pool = valid_graph_ids | valid_telemetry_ids
        if not mitigation.citations:
            citations_valid = False
            issues.append("No citations provided; every claim must cite retrieved GraphRAG or telemetry IDs.")
        else:
            hallucinated = [cid for cid in mitigation.citations if cid not in valid_pool]
            if hallucinated:
                citations_valid = False
                issues.append(f"Hallucinated or unretrieved citations detected: {hallucinated}")

        # 2. AST Syntax Validation on candidate patch code
        code_to_check = candidate_patch_code.strip()
        if not code_to_check:
            # Extract '+' lines from unified diff as fallback check
            added = [
                ln[1:]
                for ln in mitigation.fix_diff.splitlines()
                if ln.startswith("+") and not ln.startswith("+++")
            ]
            code_to_check = "\n".join(added)

        tree = None
        try:
            tree = ast.parse(code_to_check)
        except SyntaxError as exc:
            syntax_valid = False
            issues.append(f"Patch syntax validation failed (ast.parse): {exc.msg} at line {exc.lineno}")

        # 3. Static Safety Scan (AST + SQL regex)
        if _UNSAFE_SQL_RE.search(code_to_check) or _UNSAFE_SQL_RE.search(mitigation.fix_diff):
            safety_passed = False
            issues.append("Blocked unsafe wildcard DROP/DELETE/TRUNCATE SQL statement in patch.")

        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    # Block eval(...) and exec(...)
                    if isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec"}:
                        safety_passed = False
                        issues.append(f"Blocked unsafe dynamic execution `{node.func.id}()` in patch.")
                    # Block os.system(...)
                    if isinstance(node.func, ast.Attribute):
                        if (
                            isinstance(node.func.value, ast.Name)
                            and node.func.value.id == "os"
                            and node.func.attr == "system"
                        ):
                            safety_passed = False
                            issues.append("Blocked unsafe `os.system()` shell execution in patch.")
                        # Block subprocess(..., shell=True)
                        if node.func.attr in {"run", "Popen", "call"}:
                            for kw in node.keywords:
                                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                                    safety_passed = False
                                    issues.append("Blocked `subprocess(..., shell=True)` in patch.")
                        # Enforce explicit timeout on DB/HTTP calls when present in patch
                        needs_timeout = node.func.attr in _TIMEOUT_REQUIRED_CALLS or (
                            node.func.attr == "get"
                            and isinstance(node.func.value, ast.Name)
                            and any(h in node.func.value.id.lower() for h in _HTTP_CLIENT_RECEIVERS)
                        )
                        if needs_timeout:
                            kw_names = {kw.arg for kw in node.keywords}
                            if not ({"timeout", "timeout_ms"} & kw_names):
                                safety_passed = False
                                issues.append(
                                    f"Missing explicit `timeout` / `timeout_ms` keyword on `{node.func.attr}()` call."
                                )

        passed = citations_valid and syntax_valid and safety_passed and not issues
        feedback = "; ".join(issues) if issues else "All citation, AST syntax, and static safety checks passed."
        return CriticVerdict(
            passed=passed,
            issues=issues,
            critique_feedback=feedback,
            syntax_valid=syntax_valid,
            safety_passed=safety_passed,
            citations_valid=citations_valid,
        )
