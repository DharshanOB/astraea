"""Zero-dependency static analyzer for bad coding standards and anti-patterns."""

from __future__ import annotations

import ast
import os
import re
import textwrap
from pathlib import Path
from typing import Any

from indexer.asset_filter import is_minified_or_built_asset
from indexer.models import Language, UnifiedCodeUnit

_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        "dist",
        "build",
        "tests",
        "test",
    }
)
_CONTAINER_AST_KINDS: frozenset[str] = frozenset(
    {"module", "program", "class_definition", "class_specifier", "struct_specifier", "impl_item"}
)
_N_PLUS_ONE_CALLS: frozenset[str] = frozenset(
    {
        "frappe.get_doc",
        "frappe.db.get_value",
        "frappe.db.get_single_value",
        "frappe.db.get_all",
        "frappe.db.get_list",
        "frappe.db.set_value",
        "frappe.db.exists",
        "frappe.db.sql",
        "requests.get",
        "requests.post",
        "httpx.get",
        "httpx.post",
    }
)
_SETUP_OR_CLI_RE = re.compile(
    r"(?:^|/)(?:cli|__main__|setup|migrations|patches|scripts)(?:/|\.py$)", re.I
)


def audit_coding_standards(
    *,
    repo_root: Path,
    units: list[UnifiedCodeUnit],
    is_test_path_fn: Any,
    rel_path_fn: Any,
) -> list[dict[str, Any]]:
    """Detect structural sizing, error-handling, footgun, and N+1 anti-patterns."""
    findings: list[dict[str, Any]] = []
    findings.extend(_check_oversized_files(repo_root, is_test_path_fn))

    for unit in units:
        chunk = unit.ast_chunk
        if chunk.node_kind in _CONTAINER_AST_KINDS or chunk.has_syntax_error:
            continue
        rel_file = rel_path_fn(chunk.file_path, repo_root)
        if is_test_path_fn(rel_file):
            continue
        sym = chunk.symbol_name or "<anonymous>"
        span = chunk.line_end - chunk.line_start + 1

        if span >= 75 and chunk.symbol_name:
            sev = "MEDIUM" if span >= 120 else "INFO"
            findings.append(
                _finding(
                    sev,
                    "OVERSIZED_FUNCTION",
                    rel_file,
                    chunk.line_start,
                    sym,
                    f"Function `{sym}` spans {span} lines; "
                    "split into smaller single-purpose helpers.",
                )
            )

        if chunk.language == Language.PYTHON:
            findings.extend(
                _inspect_python_standards(chunk.source_text, rel_file, chunk.line_start, sym)
            )
        elif chunk.language == Language.JAVASCRIPT:
            findings.extend(
                _inspect_js_standards(chunk.source_text, rel_file, chunk.line_start, sym)
            )

    return findings


def _check_oversized_files(repo_root: Path, is_test_path_fn: Any) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    exts = (".py", ".js", ".ts", ".tsx", ".jsx", ".c", ".cc", ".cpp", ".rs")
    resolved_root = repo_root.resolve()
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fname in filenames:
            if not fname.endswith(exts):
                continue
            fpath = Path(dirpath) / fname
            try:
                if not fpath.resolve().is_relative_to(resolved_root):
                    continue
            except OSError:
                continue
            rel = str(fpath.relative_to(repo_root))
            if is_test_path_fn(rel) or is_minified_or_built_asset(fpath, rel):
                continue
            try:
                line_count = len(fpath.read_text(encoding="utf-8", errors="ignore").splitlines())
            except OSError:
                continue
            if line_count > 650:
                sev = "MEDIUM" if line_count > 1000 else "INFO"
                findings.append(
                    _finding(
                        sev,
                        "OVERSIZED_FILE",
                        rel,
                        1,
                        fname,
                        f"Module `{fname}` is {line_count} lines long; "
                        "consider splitting by responsibility.",
                    )
                )
    return findings


def _inspect_python_standards(
    source_text: str, rel_file: str, line_start: int, sym: str
) -> list[dict[str, Any]]:
    try:
        tree = ast.parse(textwrap.dedent(source_text))
    except SyntaxError:
        return []

    findings: list[dict[str, Any]] = []
    base_offset = max(0, line_start - 1)
    top_fn = next(
        (n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
        None,
    )
    if top_fn is None:
        return findings

    params = [
        a.arg
        for a in (*top_fn.args.posonlyargs, *top_fn.args.args, *top_fn.args.kwonlyargs)
        if a.arg not in ("self", "cls")
    ]
    if len(params) > 6:
        findings.append(
            _finding(
                "INFO",
                "TOO_MANY_ARGS",
                rel_file,
                line_start,
                sym,
                f"Function `{sym}` accepts {len(params)} parameters (> 6); "
                "consider an options object.",
            )
        )

    for d_node in (*top_fn.args.defaults, *(d for d in top_fn.args.kw_defaults if d is not None)):
        if isinstance(d_node, (ast.List, ast.Dict, ast.Set)) or (
            isinstance(d_node, ast.Call)
            and isinstance(d_node.func, ast.Name)
            and d_node.func.id in ("list", "dict", "set")
        ):
            findings.append(
                _finding(
                    "MEDIUM",
                    "MUTABLE_DEFAULT",
                    rel_file,
                    line_start,
                    sym,
                    f"Mutable default argument in `{sym}()`; default state is shared across calls.",
                )
            )
            break

    max_depth = _max_nesting_depth(top_fn.body)
    if max_depth >= 4:
        findings.append(
            _finding(
                "MEDIUM" if max_depth >= 5 else "INFO",
                "DEEP_NESTING",
                rel_file,
                line_start,
                sym,
                f"Control-flow nesting depth reaches {max_depth} in `{sym}`; use early returns.",
            )
        )

    is_setup_or_cli = bool(_SETUP_OR_CLI_RE.search(rel_file))
    _walk_fn_antipatterns(
        top_fn.body,
        rel_file=rel_file,
        base_offset=base_offset,
        sym=sym,
        is_setup_or_cli=is_setup_or_cli,
        in_loop=False,
        loop_vars=set(),
        findings=findings,
    )
    return findings


def _walk_fn_antipatterns(
    stmts: list[ast.stmt],
    *,
    rel_file: str,
    base_offset: int,
    sym: str,
    is_setup_or_cli: bool,
    in_loop: bool,
    loop_vars: set[str],
    findings: list[dict[str, Any]],
) -> None:
    for stmt in stmts:
        line_no = base_offset + getattr(stmt, "lineno", 1)
        if isinstance(stmt, ast.Assert):
            findings.append(
                _finding(
                    "MEDIUM",
                    "ASSERT_IN_PROD",
                    rel_file,
                    line_no,
                    sym,
                    "`assert` statement in non-test code is stripped under `python -O`; "
                    "raise explicitly.",
                )
            )

        # Inspect expressions shallowly so inner defs do not inherit outer loop flags.
        for expr in _shallow_expressions(stmt):
            if isinstance(expr, ast.Call):
                cname = _dotted_name(expr.func)
                c_line = base_offset + getattr(expr, "lineno", 1)
                if not is_setup_or_cli and cname in ("print", "pprint", "frappe.errprint"):
                    findings.append(
                        _finding(
                            "INFO",
                            "DEBUG_LEFTOVER",
                            rel_file,
                            c_line,
                            sym,
                            f"Debug output `{cname}()` left in production module.",
                        )
                    )
                if in_loop and not is_setup_or_cli and (
                    cname in _N_PLUS_ONE_CALLS or cname.endswith(".execute")
                ):
                    findings.append(
                        _finding(
                            "MEDIUM",
                            "N_PLUS_ONE_QUERY",
                            rel_file,
                            c_line,
                            sym,
                            f"N+1 DB/network call `{cname}()` inside a loop; "
                            "batch queries outside the loop.",
                        )
                    )
            elif in_loop and loop_vars and isinstance(expr, ast.Lambda):
                default_names = _lambda_default_names(expr)
                param_names = {a.arg for a in expr.args.args}
                captured = {
                    n.id
                    for n in ast.walk(expr.body)
                    if isinstance(n, ast.Name) and n.id in loop_vars and n.id not in param_names
                }
                if captured - default_names:
                    names_str = ", ".join(sorted(captured))
                    findings.append(
                        _finding(
                            "MEDIUM",
                            "LOOP_CLOSURE_CAPTURE",
                            rel_file,
                            base_offset + expr.lineno,
                            sym,
                            f"Lambda inside loop late-binds loop variable `{names_str}`.",
                        )
                    )

        if isinstance(stmt, ast.If):
            _walk_fn_antipatterns(
                stmt.body,
                rel_file=rel_file,
                base_offset=base_offset,
                sym=sym,
                is_setup_or_cli=is_setup_or_cli,
                in_loop=in_loop,
                loop_vars=loop_vars,
                findings=findings,
            )
            _walk_fn_antipatterns(
                stmt.orelse,
                rel_file=rel_file,
                base_offset=base_offset,
                sym=sym,
                is_setup_or_cli=is_setup_or_cli,
                in_loop=in_loop,
                loop_vars=loop_vars,
                findings=findings,
            )
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            new_vars = loop_vars | _target_names(stmt.target)
            _walk_fn_antipatterns(
                stmt.body,
                rel_file=rel_file,
                base_offset=base_offset,
                sym=sym,
                is_setup_or_cli=is_setup_or_cli,
                in_loop=True,
                loop_vars=new_vars,
                findings=findings,
            )
            _walk_fn_antipatterns(
                stmt.orelse,
                rel_file=rel_file,
                base_offset=base_offset,
                sym=sym,
                is_setup_or_cli=is_setup_or_cli,
                in_loop=in_loop,
                loop_vars=loop_vars,
                findings=findings,
            )
        elif isinstance(stmt, ast.While):
            _walk_fn_antipatterns(
                stmt.body,
                rel_file=rel_file,
                base_offset=base_offset,
                sym=sym,
                is_setup_or_cli=is_setup_or_cli,
                in_loop=True,
                loop_vars=loop_vars,
                findings=findings,
            )
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            _walk_fn_antipatterns(
                stmt.body,
                rel_file=rel_file,
                base_offset=base_offset,
                sym=sym,
                is_setup_or_cli=is_setup_or_cli,
                in_loop=in_loop,
                loop_vars=loop_vars,
                findings=findings,
            )
        elif isinstance(stmt, ast.Try):
            for block in (stmt.body, stmt.orelse, stmt.finalbody):
                _walk_fn_antipatterns(
                    block,
                    rel_file=rel_file,
                    base_offset=base_offset,
                    sym=sym,
                    is_setup_or_cli=is_setup_or_cli,
                    in_loop=in_loop,
                    loop_vars=loop_vars,
                    findings=findings,
                )
            for handler in stmt.handlers:
                is_bare = handler.type is None
                is_swallow = len(handler.body) == 1 and isinstance(
                    handler.body[0], (ast.Pass, ast.Continue)
                )
                if is_bare or is_swallow:
                    kind_msg = "Bare `except:`" if is_bare else "Broad swallowed exception"
                    findings.append(
                        _finding(
                            "MEDIUM",
                            "BROAD_EXCEPT",
                            rel_file,
                            base_offset + handler.lineno,
                            sym,
                            f"{kind_msg} in `{sym}` hides real failures; "
                            "catch specific types or log/reraise.",
                        )
                    )
                _walk_fn_antipatterns(
                    handler.body,
                    rel_file=rel_file,
                    base_offset=base_offset,
                    sym=sym,
                    is_setup_or_cli=is_setup_or_cli,
                    in_loop=in_loop,
                    loop_vars=loop_vars,
                    findings=findings,
                )


def _inspect_js_standards(
    source_text: str, rel_file: str, line_start: int, sym: str
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    if _SETUP_OR_CLI_RE.search(rel_file):
        return findings
    for idx, line in enumerate(source_text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("//"):
            continue
        if "console.log(" in line or re.search(r"\bdebugger\b", line):
            findings.append(
                _finding(
                    "INFO",
                    "DEBUG_LEFTOVER",
                    rel_file,
                    line_start + idx,
                    sym,
                    "Debug statement (`console.log` / `debugger`) left in frontend code.",
                )
            )
    return findings


def _max_nesting_depth(stmts: list[ast.stmt], cur_depth: int = 0) -> int:
    best = cur_depth
    branch_types = (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            # Flatten `elif` chains so `if / elif / elif` stays depth + 1, not +N.
            best = max(best, _max_nesting_depth(stmt.body, cur_depth + 1))
            orelse = stmt.orelse
            while len(orelse) == 1 and isinstance(orelse[0], ast.If):
                elif_node = orelse[0]
                best = max(best, _max_nesting_depth(elif_node.body, cur_depth + 1))
                orelse = elif_node.orelse
            if orelse:
                best = max(best, _max_nesting_depth(orelse, cur_depth + 1))
        elif isinstance(stmt, branch_types):
            best = max(best, _max_nesting_depth(stmt.body, cur_depth + 1))
            if isinstance(stmt, ast.Try):
                for h in stmt.handlers:
                    best = max(best, _max_nesting_depth(h.body, cur_depth + 1))
                best = max(best, _max_nesting_depth(stmt.orelse, cur_depth + 1))
                best = max(best, _max_nesting_depth(stmt.finalbody, cur_depth + 1))
    return best


def _shallow_expressions(stmt: ast.stmt) -> list[ast.AST]:
    out: list[ast.AST] = []
    stack: list[ast.AST] = list(ast.iter_child_nodes(stmt))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.stmt, ast.ExceptHandler, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        out.append(cur)
        stack.extend(ast.iter_child_nodes(cur))
    return out


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _target_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _lambda_default_names(lam: ast.Lambda) -> set[str]:
    names: set[str] = set()
    args = [*lam.args.posonlyargs, *lam.args.args]
    defaults = lam.args.defaults
    offset = len(args) - len(defaults)
    for idx, arg in enumerate(args):
        if idx >= offset:
            names.add(arg.arg)
    return names


def _finding(
    severity: str, category: str, rel_file: str, line: int, symbol: str, message: str
) -> dict[str, Any]:
    return {
        "severity": severity,
        "category": category,
        "file_path": rel_file,
        "line": max(1, line),
        "symbol_name": symbol,
        "message": message,
    }
