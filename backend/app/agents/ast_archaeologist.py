"""Real Python AST analyzer for sandbox/services/*.py fault localization."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Optional

from sandbox.services import SERVICE_MODULE_MAP


def inspect_service_ast(service: str, target_function: Optional[str] = None) -> dict[str, Any]:
    """
    Parse the real Python AST of the suspected `sandbox/services/*.py` module,
    extract the exact function definition, start/end line numbers, code block,
    and structural anti-pattern indicators.
    """
    entry = SERVICE_MODULE_MAP.get(service)
    if not entry:
        return {"parsed": False, "reason": f"No sandbox module mapped for {service}"}

    path: Path = entry["path"]
    if not path.exists():
        return {"parsed": False, "reason": f"File not found: {path}"}

    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    fn_name = target_function or entry["target_function"]

    lines = source.splitlines()
    matched_node: Optional[ast.FunctionDef | ast.AsyncFunctionDef] = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == fn_name:
            matched_node = node
            break

    if matched_node is None:
        return {
            "parsed": True,
            "file_path": str(path),
            "function_name": fn_name,
            "found": False,
        }

    start_line = matched_node.lineno
    end_line = matched_node.end_lineno or start_line
    code_block = "\n".join(lines[start_line - 1 : end_line])

    # Detect structural AST signatures inside the function
    ast_findings: list[str] = []
    for sub in ast.walk(matched_node):
        if isinstance(sub, ast.For):
            for inner in ast.walk(sub):
                if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute):
                    if inner.func.attr == "query":
                        ast_findings.append("loop_db_query_n_plus_one")
        if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
            if "UNBOUNDED" in sub.value.id:
                ast_findings.append("unbounded_global_cache_write")
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            if sub.func.attr == "acquire_raw":
                ast_findings.append("unmanaged_pool_acquire_raw")

    # Check if module-level fault toggle is currently enabled
    fault_flag = entry.get("fault_flag")
    fault_line: Optional[int] = None
    if fault_flag:
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.target.id == fault_flag:
                    fault_line = node.lineno

    return {
        "parsed": True,
        "found": True,
        "file_path": str(path),
        "relative_path": f"sandbox/services/{path.name}",
        "function_name": matched_node.name,
        "start_line": start_line,
        "end_line": end_line,
        "fault_flag": fault_flag,
        "fault_flag_line": fault_line,
        "ast_patterns": sorted(set(ast_findings)),
        "code_block": code_block,
    }
