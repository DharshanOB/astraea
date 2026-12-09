"""AST + CPG static dead-code analyzer (imports, unreachable blocks, locals, dead functions)."""

from __future__ import annotations

import ast
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass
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
_API_DECORATOR_KEYWORDS: tuple[str, ...] = (
    "whitelist",
    "route",
    "get",
    "post",
    "put",
    "delete",
    "patch",
    "api_view",
)
_JS_FRAMEWORK_CALLBACKS: frozenset[str] = frozenset(
    {
        "onload",
        "refresh",
        "validate",
        "setup",
        "formatter",
        "after_datatable_render",
        "get_query",
        "onload_post_render",
        "render_dialog",
        "before_submit",
        "on_submit",
        "after_save",
        "before_save",
        "main",
        "init",
    }
)
_DOTTED_PATH_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*){2,}\b")
_JS_COMMENT_RE = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")
_JS_FN_DECL_RE = re.compile(
    r"(?m)^[ \t]*(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\("
)
_JS_ARROW_DECL_RE = re.compile(
    r"(?m)^[ \t]*(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*"
    r"(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>"
)


@dataclass(frozen=True)
class UnusedFunctionFinding:
    """Structured report item for a dead, unreferenced, or test-only function."""

    symbol: str
    file_path: str
    line: int
    end_line: int
    line_span: int
    language: str
    category: str
    container: str = ""
    reason: str = ""
    commented_hook: bool = False
    test_refs_only: bool = False
    severity: str = "INFO"

    def to_dict(self) -> dict[str, Any]:
        """Serialize into JSON-safe dict for Studio UI and MCP payloads."""
        return asdict(self)


def _default_is_test_path(rel_file: str) -> bool:
    norm = f"/{rel_file.replace(os.sep, '/').lstrip('./').lower()}/"
    if any(seg in norm for seg in ("/tests/", "/test/", "/cypress/", "/fixtures/")):
        return True
    name = Path(rel_file).name.lower()
    return name.startswith("test_") or name.endswith(("_test.py", ".test.js", ".spec.js"))


def scan_unused_functions(
    repo_root: str | Path,
    *,
    dep_index: Any = None,
    extra_hooked_dotted: set[str] | None = None,
    extra_hooked_symbols: set[str] | None = None,
    is_test_path_fn: Any = None,
) -> list[UnusedFunctionFinding]:
    """Scan Python & JS/TS source for dead helpers, orphaned hooks, and unreferenced APIs."""
    root = Path(repo_root).resolve()
    if not root.exists():
        return []
    test_fn = is_test_path_fn or _default_is_test_path

    hooks_ctx = _collect_hook_and_patch_context(
        root,
        dep_index=dep_index,
        extra_dotted=extra_hooked_dotted or set(),
        extra_symbols=extra_hooked_symbols or set(),
    )
    js_findings, js_corpus, html_tokens = _scan_js_and_templates(root, is_test_fn=test_fn)
    py_analysis = _analyze_python_repo(root, is_test_fn=test_fn)

    findings: list[UnusedFunctionFinding] = []
    seen_keys: set[tuple[str, int, str]] = set()
    defined_classes = py_analysis["defined_classes"]

    for item in py_analysis["defs"]:
        sym: str = item["sym"]
        rel_file: str = item["rel_file"]
        line: int = item["line"]
        end_line: int = item["end_line"]
        line_span: int = item["line_span"]
        cls_name: str = item["cls"]
        cls_bases: list[str] = item["cls_bases"]
        is_wl: bool = item["is_wl"]
        is_api: bool = item["is_api"]
        is_other_entry: bool = item["is_other_entry"]

        if _should_skip_py_symbol(
            sym=sym,
            rel_file=rel_file,
            line_span=line_span,
            min_span=2,
            cls_name=cls_name,
            cls_bases=cls_bases,
            defined_classes=defined_classes,
            is_wl=is_wl,
            is_other_entry=is_other_entry,
            hooks_ctx=hooks_ctx,
            exports_by_file=py_analysis["exports_by_file"],
            html_tokens=html_tokens,
        ):
            continue

        if is_wl or is_api:
            # Controller mixins extended onto standard DocTypes expose RPC methods dynamically.
            if cls_name and cls_name in hooks_ctx["mixin_classes"]:
                continue
            js_hit = bool(js_corpus and re.search(rf"\b{re.escape(sym)}\b", js_corpus))
            if js_hit or _has_prod_py_ref(sym, rel_file, py_analysis, hooks_ctx):
                continue
            test_hit = _has_test_py_ref(sym, rel_file, py_analysis)
            commented = sym in hooks_ctx["commented_hooks"]
            reason = (
                "Hook override commented out in hooks.py; 0 Python or JS callers found."
                if commented
                else "0 in-repo Python or JS frappe.call/URL callers (external/retired endpoint)."
            )
            key = (rel_file, line, sym)
            seen_keys.add(key)
            findings.append(
                UnusedFunctionFinding(
                    symbol=sym,
                    file_path=rel_file,
                    line=line,
                    end_line=end_line,
                    line_span=line_span,
                    language="Python",
                    category="unreferenced_api",
                    container=cls_name,
                    reason=reason,
                    commented_hook=commented,
                    test_refs_only=test_hit,
                    severity="INFO",
                )
            )
            continue

        if _has_prod_py_ref(sym, rel_file, py_analysis, hooks_ctx):
            continue

        # Check ambiguous same-name imports across sibling modules without explicit qualification.
        if (
            not sym.startswith("_")
            and sym in py_analysis["unqualified_prod_imports"]
            and rel_file not in py_analysis["targeted_modules"].get(sym, set())
        ):
            continue

        test_hit = _has_test_py_ref(sym, rel_file, py_analysis)
        commented = sym in hooks_ctx["commented_hooks"]
        if test_hit:
            cat = "test_only"
            sev = "INFO"
            reason = (
                "Hook disabled/commented in hooks.py; only referenced by tests."
                if commented
                else "0 runtime callers or hooks; referenced only in test files."
            )
        elif sym.startswith("_"):
            cat = "dead_private"
            sev = "INFO"
            reason = f"Private helper `{sym}` has 0 callers or references outside its body."
        else:
            cat = "dead_function"
            sev = "MEDIUM" if commented or line_span >= 12 else "INFO"
            reason = (
                "Referenced only in commented-out hooks.py line; 0 active callers."
                if commented
                else "0 production callers, 0 hooks.py bindings, 0 string paths, and 0 test refs."
            )

        key = (rel_file, line, sym)
        if key not in seen_keys:
            seen_keys.add(key)
            findings.append(
                UnusedFunctionFinding(
                    symbol=sym,
                    file_path=rel_file,
                    line=line,
                    end_line=end_line,
                    line_span=line_span,
                    language="Python",
                    category=cat,
                    container=cls_name,
                    reason=reason,
                    commented_hook=commented,
                    test_refs_only=test_hit,
                    severity=sev,
                )
            )

    for jf in js_findings:
        key = (jf.file_path, jf.line, jf.symbol)
        if key not in seen_keys:
            seen_keys.add(key)
            findings.append(jf)

    cat_rank = {
        "dead_function": 0,
        "dead_private": 1,
        "dead_js": 2,
        "unreferenced_api": 3,
        "test_only": 4,
    }
    findings.sort(
        key=lambda f: (
            0 if f.commented_hook else 1,
            cat_rank.get(f.category, 9),
            -f.line_span,
            f.file_path.lower(),
            f.line,
        )
    )
    return findings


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
    hooks_ctx = _collect_hook_and_patch_context(
        repo_root,
        dep_index=None,
        extra_dotted=set(hooked_dotted),
        extra_symbols=set(hooked_symbols) | set(frappe_lifecycle_methods),
    )
    py_analysis = _analyze_python_repo(repo_root, is_test_fn=is_test_path_fn)
    exports_by_file: dict[str, set[str]] = py_analysis["exports_by_file"]
    js_findings, js_corpus, html_tokens = _scan_js_and_templates(
        repo_root, is_test_fn=is_test_path_fn
    )
    js_dead_keys = {(jf.file_path, jf.symbol) for jf in js_findings}

    # 1. File-level & intra-function AST checks on non-test Python files.
    for py_path in py_files:
        rel_file = rel_path_fn(py_path, repo_root)
        if is_test_path_fn(rel_file):
            continue
        tree = _parse_py(py_path)
        if tree is None:
            continue
        exports = exports_by_file.get(rel_file, set())
        if py_path.name != "__init__.py":
            findings.extend(_find_unused_imports(tree, rel_file, exports))
        findings.extend(_find_function_level_dead_code(tree, rel_file))

    # 2. CPG + precision AST reference check across functions/methods.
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
            or sym in hooks_ctx["active_symbols"]
            or any(h.endswith(f".{sym}") for h in hooks_ctx["active_dotted"])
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
            if sym in exports_by_file.get(rel_file, set()):
                continue
            if _has_entrypoint_decorator(chunk.source_text):
                continue
            if sym in html_tokens:
                continue
            # Only non-private or subclass methods can override parent/protocol hooks.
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
            if _has_prod_py_ref(sym, rel_file, py_analysis, hooks_ctx):
                continue
            if js_corpus and re.search(rf"\b{re.escape(sym)}\b", js_corpus):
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
            else:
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
            if (rel_file, sym) in js_dead_keys:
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


def _collect_hook_and_patch_context(
    root: Path,
    *,
    dep_index: Any,
    extra_dotted: set[str],
    extra_symbols: set[str],
) -> dict[str, Any]:
    active_dotted: set[str] = set(extra_dotted)
    active_symbols: set[str] = set(extra_symbols)
    commented_hooks: set[str] = set()
    mixin_classes: set[str] = set()

    if dep_index is not None:
        hooks_map = getattr(dep_index, "hooks_by_app", None) or {}
        for hb in hooks_map.values():
            for attr in ("after_install", "after_migrate"):
                for item in getattr(hb, attr, ()) or ():
                    _record_dotted(str(item), active_dotted, active_symbols)
            for attr in (
                "override_whitelisted_methods",
                "permission_query_conditions",
                "has_permission",
                "override_doctype_class",
                "extend_doctype_class",
            ):
                mapping = getattr(hb, attr, None) or {}
                for val in mapping.values():
                    vals = val if isinstance(val, (list, tuple, set)) else [val]
                    for target in vals:
                        t_str = str(target)
                        _record_dotted(t_str, active_dotted, active_symbols)
                        if (
                            attr in ("override_doctype_class", "extend_doctype_class")
                            and "." in t_str
                        ):
                            mixin_classes.add(t_str.rsplit(".", 1)[-1])
            for dt_ev in (getattr(hb, "doc_events", None) or {}).values():
                if isinstance(dt_ev, dict):
                    for handlers in dt_ev.values():
                        h_list = (
                            handlers if isinstance(handlers, (list, tuple, set)) else [handlers]
                        )
                        for h in h_list:
                            _record_dotted(str(h), active_dotted, active_symbols)
            for sched in (getattr(hb, "scheduler_events", None) or {}).values():
                s_list = sched if isinstance(sched, (list, tuple, set)) else [sched]
                for h in s_list:
                    _record_dotted(str(h), active_dotted, active_symbols)

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if fname == "hooks.py":
                _scan_hooks_file(
                    fpath, active_dotted, active_symbols, commented_hooks, mixin_classes
                )
            elif fname == "patches.txt":
                try:
                    lines = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
                except OSError:
                    lines = []
                for line in lines:
                    code = line.split("#", 1)[0].strip()
                    if code:
                        _record_dotted(code, active_dotted, active_symbols)
            elif fname.endswith(".json"):
                try:
                    raw = fpath.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                for m in _DOTTED_PATH_RE.findall(raw):
                    _record_dotted(m, active_dotted, active_symbols)

    return {
        "active_dotted": active_dotted,
        "active_symbols": active_symbols,
        "commented_hooks": commented_hooks,
        "mixin_classes": mixin_classes,
    }


def _scan_hooks_file(
    fpath: Path,
    active_dotted: set[str],
    active_symbols: set[str],
    commented_hooks: set[str],
    mixin_classes: set[str],
) -> None:
    try:
        src = fpath.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return
    for line in src.splitlines():
        if "#" in line:
            comment_part = line.split("#", 1)[1]
            for m in _DOTTED_PATH_RE.findall(comment_part):
                commented_hooks.add(m.rsplit(".", 1)[-1])

    tree = _parse_py(fpath)
    if tree is None:
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "." in node.value:
            for seg in _DOTTED_PATH_RE.findall(node.value):
                _record_dotted(seg, active_dotted, active_symbols)
                # Catch class mixin names even if hooks.py is evaluated directly without dep_index.
                last = seg.rsplit(".", 1)[-1]
                if last and last[0].isupper():
                    mixin_classes.add(last)


def _record_dotted(value: str, dotted_out: set[str], syms_out: set[str]) -> None:
    clean = value.strip().strip("\"'")
    if not clean:
        return
    dotted_out.add(clean)
    if "." in clean:
        syms_out.add(clean.rsplit(".", 1)[-1])
    elif clean.isidentifier():
        syms_out.add(clean)


def _iter_python_files(root: Path) -> list[Path]:
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fname in filenames:
            if fname.endswith(".py"):
                out.append(Path(dirpath) / fname)
    return out


def _analyze_python_repo(root: Path, *, is_test_fn: Any) -> dict[str, Any]:
    resolved_root = root.resolve()
    py_files = _iter_python_files(resolved_root)
    mod_to_rel: dict[str, str] = {}
    parsed_files: list[tuple[str, ast.Module, bool]] = []

    for py_path in py_files:
        try:
            rel = py_path.resolve().relative_to(resolved_root).as_posix()
        except (OSError, ValueError):
            continue
        tree = _parse_py(py_path)
        if tree is None:
            continue
        is_test = bool(is_test_fn(rel))
        parsed_files.append((rel, tree, is_test))
        mod = rel[:-3].replace("/", ".")
        if mod.endswith(".__init__"):
            mod = mod[: -len(".__init__")]
        mod_to_rel[mod] = rel
        parts = mod.split(".")
        for idx in range(1, len(parts)):
            suffix = ".".join(parts[idx:])
            mod_to_rel.setdefault(suffix, rel)

    exports_by_file: dict[str, set[str]] = {}
    defined_classes: set[str] = set()
    defs: list[dict[str, Any]] = []

    for rel, tree, is_test in parsed_files:
        exports = _extract_dunder_all(tree)
        if exports:
            exports_by_file[rel] = exports
        if is_test:
            continue
        _collect_py_defs(rel, tree, defs, defined_classes)

    prod_name_refs: Counter[str] = Counter()
    prod_attr_refs: Counter[str] = Counter()
    prod_qualified_refs: Counter[tuple[str, str]] = Counter()
    prod_dotted_syms: set[str] = set()
    unqualified_prod_imports: set[str] = set()
    targeted_modules: dict[str, set[str]] = {}

    test_name_refs: Counter[str] = Counter()
    test_attr_refs: Counter[str] = Counter()
    test_qualified_refs: Counter[tuple[str, str]] = Counter()
    test_dotted_syms: set[str] = set()
    test_targeted_modules: dict[str, set[str]] = {}

    for rel, tree, is_test in parsed_files:
        _collect_file_refs(
            rel=rel,
            tree=tree,
            mod_to_rel=mod_to_rel,
            name_refs=test_name_refs if is_test else prod_name_refs,
            attr_refs=test_attr_refs if is_test else prod_attr_refs,
            qualified_refs=test_qualified_refs if is_test else prod_qualified_refs,
            dotted_syms=test_dotted_syms if is_test else prod_dotted_syms,
            unqualified_imports=set() if is_test else unqualified_prod_imports,
            targeted_modules=test_targeted_modules if is_test else targeted_modules,
            collect_targets=True,
        )

    return {
        "defs": defs,
        "exports_by_file": exports_by_file,
        "defined_classes": defined_classes,
        "prod_name_refs": prod_name_refs,
        "prod_attr_refs": prod_attr_refs,
        "prod_qualified_refs": prod_qualified_refs,
        "prod_dotted_syms": prod_dotted_syms,
        "unqualified_prod_imports": unqualified_prod_imports,
        "targeted_modules": targeted_modules,
        "test_name_refs": test_name_refs,
        "test_attr_refs": test_attr_refs,
        "test_qualified_refs": test_qualified_refs,
        "test_dotted_syms": test_dotted_syms,
        "test_targeted_modules": test_targeted_modules,
    }


def _collect_py_defs(
    rel: str,
    tree: ast.Module,
    defs_out: list[dict[str, Any]],
    defined_classes: set[str],
) -> None:
    cls_stack: list[tuple[str, list[str]]] = []

    def _visit(node: ast.AST) -> None:
        if isinstance(node, ast.ClassDef):
            defined_classes.add(node.name)
            bases = [ast.unparse(b) for b in node.bases] if hasattr(ast, "unparse") else []
            cls_stack.append((node.name, bases))
            for child in ast.iter_child_nodes(node):
                _visit(child)
            cls_stack.pop()
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            decs = [ast.unparse(d).lower() for d in node.decorator_list]
            is_wl = any("whitelist" in d for d in decs)
            is_api = any(any(kw in d for kw in _API_DECORATOR_KEYWORDS) for d in decs)
            is_other_entry = any(
                any(
                    kw in d
                    for kw in _ENTRY_DECORATOR_KEYWORDS
                    if kw not in _API_DECORATOR_KEYWORDS
                )
                for d in decs
            )
            end_ln = int(getattr(node, "end_lineno", node.lineno) or node.lineno)
            cls_name, cls_bases = cls_stack[-1] if cls_stack else ("", [])
            defs_out.append(
                {
                    "rel_file": rel,
                    "line": int(node.lineno),
                    "end_line": end_ln,
                    "line_span": max(1, end_ln - int(node.lineno) + 1),
                    "sym": node.name,
                    "cls": cls_name,
                    "cls_bases": cls_bases,
                    "is_wl": is_wl,
                    "is_api": is_api,
                    "is_other_entry": is_other_entry,
                }
            )
        for child in ast.iter_child_nodes(node):
            _visit(child)

    for stmt in tree.body:
        _visit(stmt)


def _collect_file_refs(
    *,
    rel: str,
    tree: ast.Module,
    mod_to_rel: dict[str, str],
    name_refs: Counter[str],
    attr_refs: Counter[str],
    qualified_refs: Counter[tuple[str, str]],
    dotted_syms: set[str],
    unqualified_imports: set[str],
    targeted_modules: dict[str, set[str]],
    collect_targets: bool,
) -> None:
    # Map imported local bindings -> (resolved target rel_file or None, original symbol)
    bindings: dict[str, tuple[str | None, str]] = {}
    mod_aliases: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            target_rel = _resolve_import_target(node.module, rel, mod_to_rel, node.level)
            for al in node.names:
                if al.name == "*":
                    continue
                bound = al.asname or al.name
                bindings[bound] = (target_rel, al.name)
                if collect_targets and target_rel is not None:
                    targeted_modules.setdefault(al.name, set()).add(target_rel)
                elif collect_targets:
                    unqualified_imports.add(al.name)
        elif isinstance(node, ast.Import):
            for al in node.names:
                bound = al.asname or al.name.split(".", 1)[0]
                t_rel = mod_to_rel.get(al.name)
                if t_rel:
                    mod_aliases[bound] = t_rel

    fn_stack: list[str] = []

    class RefVisitor(ast.NodeVisitor):
        def visit_FunctionDef(self, n: ast.FunctionDef) -> None:
            for dec in n.decorator_list:
                self.visit(dec)
            for dflt in (
                *n.args.defaults,
                *[x for x in n.args.kw_defaults if x is not None],
            ):
                self.visit(dflt)
            fn_stack.append(n.name)
            for stmt in n.body:
                self.visit(stmt)
            fn_stack.pop()

        def visit_AsyncFunctionDef(self, n: ast.AsyncFunctionDef) -> None:
            for dec in n.decorator_list:
                self.visit(dec)
            for dflt in (
                *n.args.defaults,
                *[x for x in n.args.kw_defaults if x is not None],
            ):
                self.visit(dflt)
            fn_stack.append(n.name)
            for stmt in n.body:
                self.visit(stmt)
            fn_stack.pop()

        def visit_Name(self, n: ast.Name) -> None:
            if isinstance(n.ctx, ast.Load):
                if not fn_stack or fn_stack[-1] != n.id:
                    name_refs[n.id] += 1
                    if n.id in bindings:
                        t_rel, orig = bindings[n.id]
                        if t_rel is not None:
                            qualified_refs[(t_rel, orig)] += 1
                        else:
                            name_refs[orig] += 1
                    else:
                        qualified_refs[(rel, n.id)] += 1

        def visit_Attribute(self, n: ast.Attribute) -> None:
            if isinstance(n.ctx, ast.Load) and (not fn_stack or fn_stack[-1] != n.attr):
                attr_refs[n.attr] += 1
                if isinstance(n.value, ast.Name) and n.value.id in mod_aliases:
                    qualified_refs[(mod_aliases[n.value.id], n.attr)] += 1
            self.generic_visit(n)

        def visit_Constant(self, n: ast.Constant) -> None:
            if isinstance(n.value, str) and "." in n.value:
                for dotted in _DOTTED_PATH_RE.findall(n.value):
                    dotted_syms.add(dotted.rsplit(".", 1)[-1])

    RefVisitor().visit(tree)


def _resolve_import_target(
    module: str, cur_rel: str, mod_to_rel: dict[str, str], level: int
) -> str | None:
    if module in mod_to_rel:
        return mod_to_rel[module]
    if level > 0:
        parts = cur_rel[:-3].split("/")
        prefix = parts[: max(0, len(parts) - level)]
        cand = ".".join([*prefix, *([module] if module else [])])
        return mod_to_rel.get(cand)
    return None


def _has_prod_py_ref(
    sym: str, rel_file: str, analysis: dict[str, Any], hooks_ctx: dict[str, Any]
) -> bool:
    if sym in hooks_ctx["active_symbols"]:
        return True
    if any(h.endswith(f".{sym}") for h in hooks_ctx["active_dotted"]):
        return True
    if sym in analysis["prod_dotted_syms"]:
        return True
    if analysis["prod_qualified_refs"].get((rel_file, sym), 0) > 0:
        return True
    if analysis["prod_attr_refs"].get(sym, 0) > 0:
        return True
    # Fall back to global Name ref only if another module wasn't explicitly bound for sym.
    explicit_targets = analysis["targeted_modules"].get(sym, set())
    if not explicit_targets and analysis["prod_name_refs"].get(sym, 0) > 0:
        return True
    return False


def _has_test_py_ref(sym: str, rel_file: str, analysis: dict[str, Any]) -> bool:
    if sym in analysis["test_dotted_syms"]:
        return True
    if analysis["test_qualified_refs"].get((rel_file, sym), 0) > 0:
        return True
    if analysis["test_attr_refs"].get(sym, 0) > 0:
        return True
    test_targets = analysis.get("test_targeted_modules", {})
    if sym not in test_targets and analysis["test_name_refs"].get(sym, 0) > 0:
        return True
    return False


def _should_skip_py_symbol(
    *,
    sym: str,
    rel_file: str,
    line_span: int,
    min_span: int,
    cls_name: str,
    cls_bases: list[str],
    defined_classes: set[str],
    is_wl: bool,
    is_other_entry: bool,
    hooks_ctx: dict[str, Any],
    exports_by_file: dict[str, set[str]],
    html_tokens: set[str],
) -> bool:
    if not sym or line_span < min_span:
        return True
    if sym.startswith("__") and sym.endswith("__"):
        return True
    if sym in ("main", "cli", "get_context"):
        return True
    if sym == "execute" and any(p in rel_file for p in ("patches/", "/report/")):
        return True
    if is_other_entry or sym in exports_by_file.get(rel_file, set()):
        return True
    if sym in hooks_ctx["active_symbols"] or sym in html_tokens:
        return True
    if any(h.endswith(f".{sym}") for h in hooks_ctx["active_dotted"]):
        return True
    if cls_name and not is_wl:
        # Subclasses of external base classes (e.g. Document/Dashboard) override parent hooks.
        has_external_base = any(
            b.split("[", 1)[0].rsplit(".", 1)[-1] not in defined_classes for b in cls_bases
        )
        if not sym.startswith("_") or has_external_base:
            return True
    return False


def _scan_js_and_templates(
    root: Path, *, is_test_fn: Any
) -> tuple[list[UnusedFunctionFinding], str, set[str]]:
    js_files: list[tuple[str, str]] = []
    tok_counts: Counter[str] = Counter()
    html_tokens: set[str] = set()
    corpus_parts: list[str] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fname in filenames:
            fpath = Path(dirpath) / fname
            try:
                rel = fpath.relative_to(root).as_posix()
            except ValueError:
                continue
            if fname.endswith((".html", ".jinja", ".jinja2", ".vue", ".svelte")):
                try:
                    htext = fpath.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                toks = re.findall(r"\b[A-Za-z_$][A-Za-z0-9_$]*\b", htext)
                html_tokens.update(toks)
                tok_counts.update(toks)
                corpus_parts.append(htext)
                continue
            if not fname.endswith((".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx")):
                continue
            if is_minified_or_built_asset(fpath, rel) or is_test_fn(rel):
                continue
            try:
                raw = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            stripped = _JS_COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), raw)
            js_files.append((rel, stripped))
            corpus_parts.append(stripped)
            tok_counts.update(re.findall(r"\b[A-Za-z_$][A-Za-z0-9_$]*\b", stripped))

    findings: list[UnusedFunctionFinding] = []
    for rel, stripped in js_files:
        for pat in (_JS_FN_DECL_RE, _JS_ARROW_DECL_RE):
            for match in pat.finditer(stripped):
                sym = match.group(1)
                if len(sym) < 3 or sym in _JS_FRAMEWORK_CALLBACKS:
                    continue
                mod_exp_idx = stripped.find("module.exports")
                is_cjs_exp = mod_exp_idx != -1 and bool(
                    re.search(rf"\b{re.escape(sym)}\b", stripped[mod_exp_idx:])
                )
                if (
                    f"export function {sym}" in stripped
                    or f"export async function {sym}" in stripped
                    or f"export const {sym}" in stripped
                    or f"window.{sym}" in stripped
                    or f"globalThis.{sym}" in stripped
                    or is_cjs_exp
                ):
                    continue
                if tok_counts.get(sym, 0) <= 1 and sym not in html_tokens:
                    line_no = stripped[: match.start()].count("\n") + 1
                    lang = "TypeScript" if rel.endswith((".ts", ".tsx")) else "JavaScript"
                    findings.append(
                        UnusedFunctionFinding(
                            symbol=sym,
                            file_path=rel,
                            line=line_no,
                            end_line=line_no,
                            line_span=1,
                            language=lang,
                            category="dead_js",
                            reason="Declared JS/TS function has 0 calls or identifier references.",
                            severity="INFO",
                        )
                    )
    return findings, "\n".join(corpus_parts), html_tokens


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
