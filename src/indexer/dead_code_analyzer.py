"""AST + CPG static dead-code analyzer (imports, unreachable blocks, locals, functions)."""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path
from typing import Any

from indexer.asset_filter import is_minified_or_built_asset
from indexer.models import CPGEdgeKind, Language, UnifiedCodeUnit
from indexer.semantic_cpg import SemanticCPGBuilder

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
    }
)
_CONTAINER_AST_KINDS: frozenset[str] = frozenset(
    {"class_definition", "class_specifier", "struct_specifier", "impl_item"}
)
_ENTRY_DECORATOR_KEYWORDS: tuple[str, ...] = (
    "whitelist",
    "tool",
    "route",
    "get",
    "post",
    "put",
    "delete",
    "patch",
    "command",
    "callback",
    "fixture",
    "property",
    "setter",
    "deleter",
    "validator",
    "field_validator",
    "model_validator",
    "staticmethod",
    "classmethod",
    "abstractmethod",
    "override",
)


def audit_dead_code(
    *,
    repo_root: Path,
    units: list[UnifiedCodeUnit],
    cpg: SemanticCPGBuilder,
    frappe_lifecycle_methods: frozenset[str],
    hooked_symbols: set[str],
    hooked_dotted: set[str],
    whitelisted_uids: set[str],
    is_test_path_fn: Any,
    rel_path_fn: Any,
) -> list[dict[str, Any]]:
    """Run multi-pass AST + CPG dead-code detection across the repository."""
    findings: list[dict[str, Any]] = []
    py_files = _iter_python_files(repo_root)
    cross_file_refs, all_exports_by_file, imported_by_other = _collect_repo_references(
        py_files, repo_root
    )
    js_token_counts = _collect_js_identifier_counts(repo_root)

    # 1. File-level & intra-function AST checks on non-test Python files.
    for py_path in py_files:
        rel_file = rel_path_fn(py_path, repo_root)
        if is_test_path_fn(rel_file):
            continue
        tree = _parse_py(py_path)
        if tree is None:
            continue
        exports = all_exports_by_file.get(rel_file, set())
        if py_path.name != "__init__.py":
            findings.extend(_find_unused_imports(tree, rel_file, exports))
        findings.extend(_find_function_level_dead_code(tree, rel_file))

    # 2. CPG + repo-reference check across functions/methods.
    for unit in units:
        chunk = unit.ast_chunk
        if chunk.node_kind in _CONTAINER_AST_KINDS or chunk.has_syntax_error:
            continue
        rel_file = rel_path_fn(chunk.file_path, repo_root)
        if is_test_path_fn(rel_file) or unit.scip_symbol is None:
            continue
        sym = chunk.symbol_name
        if not sym or sym.startswith("__") or sym in ("main", "cli"):
            continue
        if (
            unit.unit_id in whitelisted_uids
            or sym in frappe_lifecycle_methods
            or sym in hooked_symbols
            or any(h.endswith(f".{sym}") for h in hooked_dotted)
        ):
            continue
        if sym == "execute" and any(p in rel_file for p in ("patches/", "/report/")):
            continue

        uri = unit.scip_symbol.symbol_uri
        if uri not in cpg.graph:
            continue
        incoming = [
            1
            for _, _, data in cpg.graph.in_edges(uri, data=True)
            if str(data.get("kind", ""))
            in (
                CPGEdgeKind.CALLS.value,
                CPGEdgeKind.FRAMEWORK_CALLS.value,
                CPGEdgeKind.OVERRIDES.value,
            )
        ]
        if incoming:
            continue
        line_span = chunk.line_end - chunk.line_start + 1
        if line_span < 3:
            continue

        if chunk.language == Language.PYTHON:
            if sym in all_exports_by_file.get(rel_file, set()):
                continue
            if _has_entrypoint_decorator(chunk.source_text):
                continue
            # Only class/instance methods may implicitly override base or protocol methods.
            is_class_method = bool(
                chunk.scope_header
                and re.search(
                    r"^\s*(?:class|class_definition|class_declaration)\b",
                    chunk.scope_header,
                    re.MULTILINE,
                )
            )
            has_self_cls = bool(
                re.match(r"^\s*(?:async\s+)?def\s+\w+\s*\(\s*(?:self|cls)\b", chunk.source_text)
            )
            if (is_class_method or has_self_cls) and not sym.startswith("_"):
                continue
            if sym.startswith("_"):
                findings.append(
                    _finding(
                        "INFO",
                        "DEAD_CODE",
                        rel_file,
                        chunk.line_start,
                        sym,
                        f"Private function `{sym}` has 0 incoming CPG callers.",
                    )
                )
            elif (
                sym not in imported_by_other.get(rel_file, set())
                and cross_file_refs.get(sym, 0) <= 1
            ):
                findings.append(
                    _finding(
                        "INFO",
                        "DEAD_CODE",
                        rel_file,
                        chunk.line_start,
                        sym,
                        f"Function `{sym}` has 0 incoming CPG callers "
                        "and no other repo references.",
                    )
                )
        elif chunk.language in (Language.C, Language.CPP):
            # Non-static C/C++ functions are external ABI symbols; flag uncalled `static` ones.
            if re.search(r"\bstatic\b", chunk.source_text.splitlines()[0]):
                findings.append(
                    _finding(
                        "INFO",
                        "DEAD_CODE",
                        rel_file,
                        chunk.line_start,
                        sym,
                        f"Static C/C++ function `{sym}` has 0 incoming CPG callers.",
                    )
                )
        elif chunk.language == Language.JAVASCRIPT:
            if "export " not in chunk.source_text and not chunk.scope_header:
                if js_token_counts.get(sym, 0) <= 1:
                    findings.append(
                        _finding(
                            "INFO",
                            "DEAD_CODE",
                            rel_file,
                            chunk.line_start,
                            sym,
                            f"JavaScript function `{sym}` has 0 callers or references.",
                        )
                    )

    return findings


def _collect_repo_references(
    py_files: list[Path], repo_root: Path
) -> tuple[dict[str, int], dict[str, set[str]], dict[str, set[str]]]:
    """Count per-symbol file occurrences, `__all__` exports, and external symbol imports."""
    file_hits: dict[str, int] = {}
    exports_by_file: dict[str, set[str]] = {}
    imported_elsewhere: dict[str, set[str]] = {}
    all_imports_global: set[str] = set()

    resolved_root = repo_root.resolve()
    parsed_files: list[tuple[str, ast.Module]] = []
    for py_path in py_files:
        try:
            rel = str(py_path.resolve().relative_to(resolved_root))
        except (OSError, ValueError):
            continue
        tree = _parse_py(py_path)
        if tree is None:
            continue
        parsed_files.append((rel, tree))

        exports = _extract_dunder_all(tree)
        if exports:
            exports_by_file[rel] = exports

        syms_in_file: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                syms_in_file.add(node.id)
            elif isinstance(node, ast.Attribute):
                syms_in_file.add(node.attr)
            elif isinstance(node, ast.ImportFrom):
                for al in node.names:
                    all_imports_global.add(al.name)
            elif isinstance(node, ast.Import):
                for al in node.names:
                    all_imports_global.add(al.name.split(".", 1)[0])
        for sym in syms_in_file:
            file_hits[sym] = file_hits.get(sym, 0) + 1

    for rel, _tree in parsed_files:
        imported_elsewhere[rel] = all_imports_global
    return file_hits, exports_by_file, imported_elsewhere


def _find_unused_imports(
    tree: ast.Module, rel_file: str, exports: set[str]
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    import_nodes: list[tuple[int, str, str]] = []
    used_names: set[str] = set(exports)
    type_checking_lines: set[int] = set()

    for top_stmt in tree.body:
        if isinstance(top_stmt, ast.If) and _is_type_checking_guard(top_stmt.test):
            for sub in ast.walk(top_stmt):
                if hasattr(sub, "lineno"):
                    type_checking_lines.add(int(sub.lineno))

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if getattr(node, "lineno", 0) in type_checking_lines:
                continue
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name.split(".", 1)[0]
                label = (
                    f"from {node.module or ''} import {alias.name}"
                    if isinstance(node, ast.ImportFrom)
                    else f"import {alias.name}"
                )
                import_nodes.append((node.lineno, bound, label))
        elif isinstance(node, ast.Name):
            used_names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.AnnAssign)):
            _collect_annotation_idents(node, used_names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Preserve symbols referenced dynamically via dotted paths or type comment strings.
            if "." in node.value and " " not in node.value:
                used_names.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", node.value))

    seen_reported: set[tuple[int, str]] = set()
    for line_no, bound, label in import_nodes:
        if bound not in used_names and not bound.startswith("_"):
            key = (line_no, bound)
            if key not in seen_reported:
                seen_reported.add(key)
                findings.append(
                    _finding(
                        "MEDIUM",
                        "DEAD_CODE",
                        rel_file,
                        line_no,
                        bound,
                        f"Unused import `{bound}` (`{label}`).",
                    )
                )
    return findings


def _find_function_level_dead_code(tree: ast.Module, rel_file: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        sym = node.name
        _scan_stmt_list_unreachable(node.body, rel_file, sym, findings)
        _scan_unused_locals_in_fn(node, rel_file, sym, findings)
    return findings


def _scan_stmt_list_unreachable(
    stmts: list[ast.stmt],
    rel_file: str,
    sym: str,
    findings: list[dict[str, Any]],
) -> None:
    terminators = (ast.Return, ast.Raise, ast.Break, ast.Continue)
    terminated = False
    for stmt in stmts:
        if terminated:
            findings.append(
                _finding(
                    "MEDIUM",
                    "DEAD_CODE",
                    rel_file,
                    getattr(stmt, "lineno", 1),
                    sym,
                    f"Unreachable code inside `{sym}` after terminating statement.",
                )
            )
            break
        if isinstance(stmt, terminators):
            terminated = True
            continue
        if isinstance(stmt, ast.If):
            if (
                isinstance(stmt.test, ast.Constant)
                and stmt.test.value in (False, 0, None)
            ):
                findings.append(
                    _finding(
                        "INFO",
                        "DEAD_CODE",
                        rel_file,
                        stmt.lineno,
                        sym,
                        f"Dead conditional branch (`if {stmt.test.value!r}:`) in `{sym}`.",
                    )
                )
            _scan_stmt_list_unreachable(stmt.body, rel_file, sym, findings)
            _scan_stmt_list_unreachable(stmt.orelse, rel_file, sym, findings)
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
            if isinstance(stmt, ast.While) and (
                isinstance(stmt.test, ast.Constant) and stmt.test.value in (False, 0, None)
            ):
                findings.append(
                    _finding(
                        "INFO",
                        "DEAD_CODE",
                        rel_file,
                        stmt.lineno,
                        sym,
                        f"Dead `while {stmt.test.value!r}:` loop in `{sym}`.",
                    )
                )
            _scan_stmt_list_unreachable(stmt.body, rel_file, sym, findings)
            if hasattr(stmt, "orelse"):
                _scan_stmt_list_unreachable(stmt.orelse, rel_file, sym, findings)
        elif isinstance(stmt, ast.Try):
            _scan_stmt_list_unreachable(stmt.body, rel_file, sym, findings)
            for h in stmt.handlers:
                _scan_stmt_list_unreachable(h.body, rel_file, sym, findings)
            _scan_stmt_list_unreachable(stmt.orelse, rel_file, sym, findings)
            _scan_stmt_list_unreachable(stmt.finalbody, rel_file, sym, findings)


def _scan_unused_locals_in_fn(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    rel_file: str,
    sym: str,
    findings: list[dict[str, Any]],
) -> None:
    assigned: list[tuple[str, int]] = []
    loaded: set[str] = set()
    nonlocal_or_global: set[str] = set()

    for sub in ast.walk(fn):
        if sub is fn:
            continue
        if isinstance(sub, (ast.Global, ast.Nonlocal)):
            nonlocal_or_global.update(sub.names)
        elif isinstance(sub, ast.Name):
            if isinstance(sub.ctx, (ast.Load, ast.Del)):
                loaded.add(sub.id)
        elif isinstance(sub, ast.Assign):
            for tgt in sub.targets:
                if isinstance(tgt, ast.Name) and tgt.id not in nonlocal_or_global:
                    assigned.append((tgt.id, tgt.lineno))
        elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
            if sub.value is not None:
                assigned.append((sub.target.id, sub.target.lineno))

    # Avoid false positives when locals() / eval() dynamically reads local bindings.
    if "locals" in loaded or "eval" in loaded or "exec" in loaded:
        return
    seen: set[str] = set()
    for var_name, line_no in assigned:
        if (
            var_name.startswith("_")
            or var_name in nonlocal_or_global
            or var_name in loaded
            or var_name in seen
        ):
            continue
        seen.add(var_name)
        findings.append(
            _finding(
                "INFO",
                "DEAD_CODE",
                rel_file,
                line_no,
                sym,
                f"Local variable `{var_name}` is assigned in `{sym}` but never read.",
            )
        )


def _extract_dunder_all(tree: ast.Module) -> set[str]:
    exports: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets
        ):
            if isinstance(stmt.value, (ast.List, ast.Tuple, ast.Set)):
                for elt in stmt.value.elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        exports.add(elt.value)
    return exports


def _is_type_checking_guard(test: ast.AST) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute):
        return test.attr == "TYPE_CHECKING"
    return False


def _collect_annotation_idents(node: ast.AST, out: set[str]) -> None:
    targets: list[ast.AST] = []
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        if node.returns:
            targets.append(node.returns)
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            if arg.annotation:
                targets.append(arg.annotation)
    elif isinstance(node, ast.AnnAssign) and node.annotation:
        targets.append(node.annotation)
    for ann in targets:
        for sub in ast.walk(ann):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                out.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sub.value))


def _has_entrypoint_decorator(source_text: str) -> bool:
    for line in source_text.splitlines()[:8]:
        stripped = line.strip()
        if not stripped.startswith("@"):
            if stripped.startswith(("def ", "async def ", "class ")):
                break
            continue
        low = stripped.lower()
        if any(kw in low for kw in _ENTRY_DECORATOR_KEYWORDS):
            return True
    return False


def _iter_python_files(root: Path) -> list[Path]:
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fname in filenames:
            if fname.endswith(".py"):
                out.append(Path(dirpath) / fname)
    return out


def _collect_js_identifier_counts(root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fname in filenames:
            if not fname.endswith((".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx")):
                continue
            fpath = Path(dirpath) / fname
            try:
                rel = fpath.relative_to(root).as_posix()
                if is_minified_or_built_asset(fpath, rel):
                    continue
                text = fpath.read_text(encoding="utf-8", errors="ignore")
            except (OSError, ValueError):
                continue
            for tok in set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", text)):
                counts[tok] = counts.get(tok, 0) + 1
    return counts


def _parse_py(py_path: Path) -> ast.Module | None:
    try:
        src = py_path.read_text(encoding="utf-8", errors="ignore")
        return ast.parse(src, filename=str(py_path))
    except (OSError, SyntaxError, ValueError):
        return None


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
