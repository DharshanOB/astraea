"""Generic AST and metadata analyzer for dormant DocTypes, status lifecycles, and cascades."""

from __future__ import annotations

import ast
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from indexer.frappe_static_eval import FrappeStaticEvaluator, is_runtime_flow_source
from indexer.permission_auditor import _is_test_path

if TYPE_CHECKING:
    from indexer.business_flow import BusinessFlowReport
    from indexer.frappe_deps import DependencyAppIndex, DocTypeMeta

_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "dist",
        "build",
        "venv",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
    }
)
_SETUP_FILE_HINTS: tuple[str, ...] = (
    "/setup/",
    "/utils/",
    "/patches/",
    "custom_field",
    "property_setter",
)
_COMMENTED_DOC_EVENT_RE = re.compile(r'^\s*#\s*["\']([A-Z][^"\']+)["\']\s*:', re.MULTILINE)
_RETIRED_PREFIX_HINTS: tuple[str, ...] = ("retired", "removed", "deprecated", "obsolete", "legacy")
_SYSTEM_SKIP_DOCTYPES: frozenset[str] = frozenset(
    {
        "User",
        "Role",
        "ToDo",
        "Comment",
        "Communication",
        "Version",
        "Activity Log",
        "Error Log",
        "File",
        "Custom Field",
        "Property Setter",
        "DocType",
        "DocPerm",
        "Custom DocPerm",
        "Workflow",
        "Workflow State",
        "Workflow Action Master",
        "Has Role",
        "User Permission",
        "Notification Log",
    }
)
_STATUS_SKIP_WORDS: frozenset[str] = frozenset(
    {"", "status", "state", "none", "null", "true", "false", "0", "1", "asc", "desc", "info"}
)
_UNINSTALLED_APP_PREFIXES: frozenset[str] = frozenset({"crm", "lms", "education", "healthcare"})


@dataclass(slots=True)
class DormantDocTypeInfo:
    """Custom or extended DocType detected statically as retired or unused."""

    doctype: str
    reason: str
    evidence_file: str = ""
    is_custom_doctype: bool = False


@dataclass(slots=True)
class CustomStatusLifecycle:
    """Non-Workflow Python status machine extracted from AST status constants and transitions."""

    doctype: str
    title: str
    states: list[str] = field(default_factory=list)
    transitions: list[tuple[str, str, str, str]] = field(default_factory=list)
    source_files: list[str] = field(default_factory=list)


@dataclass(slots=True)
class CascadeFlowDiagram:
    """Multi-DocType transactional cascade workflow extracted from AST branch statements."""

    title: str
    trigger_doctype: str
    symbol: str
    file_path: str
    steps: list[tuple[str, str, str]] = field(default_factory=list)
    edges: list[tuple[str, str, str]] = field(default_factory=list)


class FrappeStateAndDormancyAnalyzer:
    """Extract dormant DocTypes, custom status state machines, and cross-DocType cascades."""

    def __init__(
        self,
        repo_root: Path,
        report: BusinessFlowReport,
        dep_index: DependencyAppIndex | None,
    ) -> None:
        self.repo_root = repo_root
        self.report = report
        self.dep_index = dep_index
        self._py_files: list[tuple[Path, str, ast.Module, str]] = []
        self._custom_roots: dict[str, Path] = {}
        self._index_custom_python()

    def detect_dormant_doctypes(self) -> list[DormantDocTypeInfo]:
        """Identify dormant/retired custom DocTypes and uninstalled-app custom extensions."""
        if self.dep_index is None:
            return []

        custom_apps = set(self.report.app_names)
        installed_apps = {a.name for a in self.dep_index.apps}
        installed_doctypes = {
            name
            for name, meta in self.dep_index.doctypes.items()
            if meta.json_path and meta.app in installed_apps and meta.app not in custom_apps
        }
        retired_fields, cleanup_evidence = self._collect_retired_signals()
        commented_dts, commented_mods = self._collect_commented_doc_events()
        runtime_text = self._build_active_runtime_corpus(commented_mods)
        active_dts = self._compute_active_runtime_doctypes(runtime_text)

        out: list[DormantDocTypeInfo] = []
        dormant_names: set[str] = set()

        # 1) Uninstalled foreign extensions (absent from installed apps + commented/gated)
        for dt_name, meta in sorted(self.dep_index.doctypes.items()):
            if dt_name in installed_doctypes or meta.json_path:
                continue
            prefix = dt_name.split(" ", 1)[0].lower()
            is_commented = dt_name in commented_dts and dt_name not in self.report.doctype_flows
            has_uninstalled_prefix = (
                prefix in _UNINSTALLED_APP_PREFIXES and prefix not in installed_apps
            )
            if not (is_commented or has_uninstalled_prefix):
                continue
            # Require either commented hook OR zero active runtime hooks/workflows/JS/custom refs
            active_hooked = dt_name in {
                k for k, p in self.report.doctype_flows.items() if p.hook_events or p.workflow
            }
            if not active_hooked and (meta.fields or dt_name in commented_dts):
                dormant_names.add(dt_name)
                out.append(
                    DormantDocTypeInfo(
                        doctype=dt_name,
                        reason=f"Targets uninstalled `{prefix}` app / commented hooks.py events",
                        evidence_file=self._first_field_source(meta),
                        is_custom_doctype=False,
                    )
                )

        # 2) Non-table custom DocTypes explicitly retired via migrate cleanup or zero runtime refs
        custom_metas = [
            m
            for m in self.dep_index.doctypes.values()
            if m.app in custom_apps and bool(m.json_path)
        ]
        active_links = self._active_link_targets(retired_fields, dormant_names)
        for meta in sorted(custom_metas, key=lambda m: (m.istable, m.name.lower())):
            if meta.istable or meta.issingle:
                continue
            retired_hit = self._matches_retired_target(meta.name, retired_fields)
            if retired_hit:
                dormant_names.add(meta.name)
                out.append(
                    DormantDocTypeInfo(
                        doctype=meta.name,
                        reason=f"Retired link/field ({retired_hit}) removed on migrate",
                        evidence_file=cleanup_evidence.get(retired_hit, meta.json_path),
                        is_custom_doctype=True,
                    )
                )
            elif (
                len(custom_metas) >= 5
                and meta.name not in active_dts
                and meta.name not in active_links
                and meta.name not in runtime_text
            ):
                dormant_names.add(meta.name)
                out.append(
                    DormantDocTypeInfo(
                        doctype=meta.name,
                        reason="Custom DocType has zero active runtime links, hooks, or APIs",
                        evidence_file=meta.json_path,
                        is_custom_doctype=True,
                    )
                )

        # 3) Custom child tables whose parent is dormant or non-existent in active schema
        parent_map = self._child_table_parents()
        for meta in sorted(custom_metas, key=lambda m: m.name.lower()):
            if not meta.istable:
                continue
            parents = parent_map.get(meta.name, set())
            if not (parents - dormant_names) and f'"{meta.name}"' not in runtime_text:
                dormant_names.add(meta.name)
                reason = (
                    f"Child table of dormant parent {', '.join(sorted(parents))}"
                    if parents
                    else "Orphaned child table with no active Table field reference"
                )
                out.append(
                    DormantDocTypeInfo(
                        doctype=meta.name,
                        reason=reason,
                        evidence_file=meta.json_path,
                        is_custom_doctype=True,
                    )
                )
        return out

    def extract_custom_status_lifecycles(self) -> list[CustomStatusLifecycle]:
        """Discover non-Workflow Python status machines across custom handlers & API wrappers."""
        if not self._py_files:
            return []

        status_modules = self._find_status_constant_modules()
        results: list[CustomStatusLifecycle] = []
        for mod_key, mod_info in sorted(status_modules.items()):
            constants = mod_info["constants"]
            target_dt = mod_info["doctype"]
            if len(constants) < 3 or not target_dt:
                continue
            transitions, src_files = self._trace_status_transitions(mod_key, target_dt, constants)
            if len(transitions) < 2:
                continue
            ordered_states = self._order_states(constants, transitions)
            results.append(
                CustomStatusLifecycle(
                    doctype=target_dt,
                    title=f"{target_dt} Status & Closure Lifecycle",
                    states=ordered_states,
                    transitions=transitions,
                    source_files=sorted(src_files),
                )
            )
        return results[:5]

    def extract_cascade_flows(self) -> list[CascadeFlowDiagram]:
        """Discover multi-DocType transactional cascade handlers & classes."""
        candidates: list[tuple[int, CascadeFlowDiagram]] = []
        for _py_path, rel, tree, text in self._py_files:
            if not is_runtime_flow_source(rel) or any(h in rel.lower() for h in _SETUP_FILE_HINTS):
                continue
            top_funcs = {
                n.name: n
                for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            scopes: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, dict[str, Any]]] = []
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not node.name.startswith("_") and self._is_cascade_candidate(node, text):
                        scopes.append((node.name, node, top_funcs))
                elif isinstance(node, ast.ClassDef):
                    cls_methods = {
                        m.name: m
                        for m in node.body
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                    }
                    for entry in ("run", "execute", "process"):
                        if entry in cls_methods:
                            scopes.append(
                                (
                                    f"{node.name}.{entry}",
                                    cls_methods[entry],
                                    {**top_funcs, **cls_methods},
                                )
                            )

            for sym_name, entry_fn, scope_map in scopes:
                diagram = self._build_cascade_diagram(sym_name, entry_fn, scope_map, rel)
                if diagram is not None:
                    score = len(diagram.steps) * 2 + (4 if "Log" in diagram.steps[-1][2] else 0)
                    candidates.append((score, diagram))

        candidates.sort(key=lambda item: (-item[0], item[1].symbol))
        seen: set[str] = set()
        out: list[CascadeFlowDiagram] = []
        for _score, diag in candidates:
            if diag.symbol not in seen:
                seen.add(diag.symbol)
                out.append(diag)
                if len(out) >= 3:
                    break
        return out

    # --- Low-level AST & Graph Discovery Helpers ---

    def _index_custom_python(self) -> None:
        if self.dep_index is not None:
            for app in self.dep_index.apps:
                if app.is_custom or app.name in self.report.app_names:
                    self._custom_roots[app.name] = Path(app.root)
        if not self._custom_roots:
            self._custom_roots = {self.repo_root.name: self.repo_root}

        for app_root in self._custom_roots.values():
            if not app_root.exists():
                continue
            for dirpath, dirnames, filenames in os.walk(app_root, topdown=True, followlinks=False):
                dirnames[:] = sorted(
                    d for d in dirnames if not d.startswith(".") and d not in _IGNORED_DIRS
                )
                base = Path(dirpath)
                for fname in sorted(filenames):
                    if not fname.endswith(".py"):
                        continue
                    fpath = base / fname
                    try:
                        rel = fpath.relative_to(self.repo_root).as_posix()
                    except ValueError:
                        rel = fpath.name
                    if _is_test_path(rel) or fpath.stat().st_size > 512 * 1024:
                        continue
                    try:
                        text = fpath.read_text(encoding="utf-8", errors="ignore")
                        tree = ast.parse(text, filename=str(fpath))
                    except (OSError, SyntaxError, ValueError):
                        continue
                    self._py_files.append((fpath, rel, tree, text))

    def _collect_retired_signals(self) -> tuple[set[tuple[str, str]], dict[str, str]]:
        retired_fields: set[tuple[str, str]] = set()
        evidence: dict[str, str] = {}
        for _p, rel, tree, text in self._py_files:
            low = text.lower()
            if not any(k in low for k in _RETIRED_PREFIX_HINTS) and "delete_" not in low:
                continue
            ev = FrappeStaticEvaluator(app_root=self.repo_root)
            env = ev.evaluate_module(tree)
            for name, val in env.items():
                if any(k in name.lower() for k in _RETIRED_PREFIX_HINTS) and isinstance(val, dict):
                    for dt_k, flds in val.items():
                        if isinstance(dt_k, str) and isinstance(flds, (list, tuple)):
                            for f in flds:
                                retired_fields.add((dt_k, str(f)))
                                evidence[f"{dt_k}.{f}"] = rel
            for fn in tree.body:
                if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if not any(k in fn.name.lower() for k in ("cleanup", "remove_", "retire", "drop_")):
                    continue
                for sub in ast.walk(fn):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        s = sub.value.strip()
                        if s.startswith("custom_"):
                            retired_fields.add(("*", s))
                            evidence[s] = rel
        return retired_fields, evidence

    def _collect_commented_doc_events(self) -> tuple[set[str], set[str]]:
        commented_dts: set[str] = set()
        commented_mods: set[str] = set()
        mod_re = re.compile(r'^\s*#\s*["\']([a-zA-Z0-9_]+\.[a-zA-Z0-9_.]+)["\']', re.MULTILINE)
        for _p, rel, _tree, text in self._py_files:
            if not rel.endswith("hooks.py"):
                continue
            for m in _COMMENTED_DOC_EVENT_RE.finditer(text):
                commented_dts.add(m.group(1).strip())
            for m in mod_re.finditer(text):
                commented_mods.add(m.group(1).rsplit(".", 1)[0])
        return commented_dts, commented_mods

    def _build_active_runtime_corpus(self, commented_mods: set[str]) -> str:
        chunks: list[str] = []
        for _p, rel, _tree, text in self._py_files:
            if not is_runtime_flow_source(rel) or any(h in rel.lower() for h in _SETUP_FILE_HINTS):
                continue
            mod_dotted = rel.removesuffix(".py").replace("/", ".")
            if any(mod_dotted.endswith(cm) or cm in mod_dotted for cm in commented_mods):
                continue
            chunks.append(text)
        return "\n".join(chunks)

    def _compute_active_runtime_doctypes(self, runtime_text: str) -> set[str]:
        active: set[str] = set()
        for dt_name, prof in self.report.doctype_flows.items():
            if prof.hook_events or prof.class_overrides or prof.workflow or prof.permission_hooks:
                active.add(dt_name)
            elif any(ct.events or ct.server_calls for ct in prof.client_triggers):
                active.add(dt_name)
            elif any(cm.rules for cm in prof.controller_methods):
                active.add(dt_name)
        for api in [*self.report.whitelisted_apis, *self.report.scheduler_jobs]:
            for r in api.rules:
                if r.target_doctype:
                    active.add(r.target_doctype)
        if self.dep_index:
            for dt_name in self.dep_index.doctypes:
                if f'"{dt_name}"' in runtime_text or f"'{dt_name}'" in runtime_text:
                    active.add(dt_name)
        return active

    def _active_link_targets(
        self, retired_fields: set[tuple[str, str]], dormant_names: set[str]
    ) -> set[str]:
        assert self.dep_index is not None
        return {
            f.options.strip()
            for dt_name, meta in self.dep_index.doctypes.items()
            if dt_name not in dormant_names
            for f in meta.fields
            if f.fieldtype in {"Link", "Table", "Table MultiSelect"}
            and f.options
            and (dt_name, f.fieldname) not in retired_fields
            and ("*", f.fieldname) not in retired_fields
        }

    def _child_table_parents(self) -> dict[str, set[str]]:
        parents: dict[str, set[str]] = defaultdict(set)
        assert self.dep_index is not None
        for dt_name, meta in self.dep_index.doctypes.items():
            for f in meta.fields:
                if f.fieldtype in {"Table", "Table MultiSelect"} and f.options:
                    parents[f.options.strip()].add(dt_name)
        return parents

    @staticmethod
    def _matches_retired_target(dt_name: str, retired_fields: set[tuple[str, str]]) -> str:
        slug = dt_name.lower().replace(" ", "_")
        for _dt, fn in retired_fields:
            if fn.removeprefix("custom_").lower() == slug:
                return fn
        return ""

    @staticmethod
    def _first_field_source(meta: DocTypeMeta) -> str:
        return next((f.source_file for f in meta.fields if f.source_file), meta.json_path)

    def _find_status_constant_modules(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for _p, rel, tree, text in self._py_files:
            if not is_runtime_flow_source(rel) or any(h in rel.lower() for h in _SETUP_FILE_HINTS):
                continue
            if "status" not in text.lower():
                continue
            constants: dict[str, str] = {}
            for stmt in tree.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id.isupper()
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                ):
                    cname = stmt.targets[0].id
                    if cname.endswith(("_REASON", "_REASONS", "_FIELD")) or cname in {
                        "AWAITING_OWNER",
                        "PENDING_STATES",
                    }:
                        continue
                    val = stmt.value.value.strip()
                    if (
                        val.lower() not in _STATUS_SKIP_WORDS
                        and 2 <= len(val) <= 32
                        and (" " in val or val.istitle())
                    ):
                        constants[cname] = val
            target_dt = self._infer_status_target_doctype(tree)
            if (
                target_dt
                and len(constants) >= 3
                and ("set_status" in text or ".db.set_value" in text or ".status =" in text)
            ):
                mod_name = rel.removesuffix(".py").replace("/", ".")
                out[mod_name] = {"constants": constants, "doctype": target_dt, "rel": rel}
        return out

    def _infer_status_target_doctype(self, tree: ast.Module) -> str:
        counts: dict[str, int] = defaultdict(int)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                s = node.value.strip()
                if s not in _SYSTEM_SKIP_DOCTYPES and (
                    (self.dep_index and s in self.dep_index.doctypes)
                    or s in self.report.doctype_flows
                ):
                    counts[s] += 1
        return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0] if counts else ""

    def _trace_status_transitions(
        self,
        mod_key: str,
        target_dt: str,
        constants: dict[str, str],
    ) -> tuple[list[tuple[str, str, str, str]], set[str]]:
        mod_short = mod_key.rsplit(".", 1)[-1]
        status_vals = set(constants.values())
        transitions: list[tuple[str, str, str, str]] = []
        seen: set[tuple[str, str, str]] = set()
        src_files: set[str] = set()

        for _p, rel, tree, text in self._py_files:
            if not is_runtime_flow_source(rel) or any(h in rel.lower() for h in _SETUP_FILE_HINTS):
                continue
            if mod_short not in text and target_dt not in text:
                continue
            local_env: dict[str, Any] = dict(constants)
            ev = FrappeStaticEvaluator(app_root=self.repo_root)
            local_env.update(
                {
                    k: v
                    for k, v in ev.evaluate_module(tree).items()
                    if isinstance(v, (str, tuple, list))
                }
            )
            wrappers = self._discover_status_wrappers(tree, local_env, status_vals)
            for fn in tree.body:
                if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if fn.name in wrappers and not any(
                    "whitelist" in ast.unparse(d).lower() for d in fn.decorator_list
                ):
                    continue
                self._extract_fn_status_edges(
                    fn, rel, local_env, status_vals, wrappers, transitions, seen, src_files
                )
        return transitions, src_files

    def _discover_status_wrappers(
        self, tree: ast.Module, env: dict[str, Any], valid: set[str]
    ) -> dict[str, tuple[str, int | None, list[str]]]:
        """Find local helper wrappers setting `.status = val` or calling `set_status(..., val)`."""
        funcs = {
            n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        wrappers: dict[str, tuple[str, int | None, list[str]]] = {}
        for name, fn in funcs.items():
            args = [a.arg for a in fn.args.args]
            param_idx: int | None = None
            fixed_dsts: list[str] = []
            for sub in ast.walk(fn):
                if (
                    isinstance(sub, ast.Assign)
                    and len(sub.targets) == 1
                    and isinstance(sub.targets[0], ast.Attribute)
                    and sub.targets[0].attr == "status"
                ):
                    if isinstance(sub.value, ast.Name) and sub.value.id in args:
                        param_idx = args.index(sub.value.id)
                    else:
                        fixed_dsts.extend(self._resolve_state_arg(sub.value, env, valid))
                elif isinstance(sub, ast.Call):
                    cname = (
                        sub.func.attr
                        if isinstance(sub.func, ast.Attribute)
                        else (sub.func.id if isinstance(sub.func, ast.Name) else "")
                    )
                    if cname == "set_status" and len(sub.args) >= 2:
                        if isinstance(sub.args[1], ast.Name) and sub.args[1].id in args:
                            param_idx = args.index(sub.args[1].id)
                        else:
                            fixed_dsts.extend(self._resolve_state_arg(sub.args[1], env, valid))
                    elif cname == "get_working_status":
                        for cand in ("Open", "In Progress"):
                            if cand in valid and cand not in fixed_dsts:
                                fixed_dsts.append(cand)
            if param_idx is not None or fixed_dsts:
                wrappers[name] = (
                    "param" if param_idx is not None else "fixed",
                    param_idx,
                    fixed_dsts,
                )

        # Resolve 1-hop delegation (e.g. finish -> hold(CLOSED), return_request -> resume())
        for name, fn in funcs.items():
            if name in wrappers:
                continue
            delegated_dsts: list[str] = []
            for sub in ast.walk(fn):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id in wrappers
                ):
                    w_kind, p_idx, f_dsts = wrappers[sub.func.id]
                    delegated_dsts.extend(f_dsts)
                    if w_kind == "param" and p_idx is not None and p_idx < len(sub.args):
                        delegated_dsts.extend(self._resolve_state_arg(sub.args[p_idx], env, valid))
            if delegated_dsts:
                wrappers[name] = ("fixed", None, list(dict.fromkeys(delegated_dsts)))
        return wrappers

    def _extract_fn_status_edges(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        rel: str,
        env: dict[str, Any],
        valid: set[str],
        wrappers: dict[str, tuple[str, int | None, list[str]]],
        transitions: list[tuple[str, str, str, str]],
        seen: set[tuple[str, str, str]],
        src_files: set[str],
    ) -> None:
        base_lbl = fn.name.replace("_", " ").strip()
        for sub in ast.walk(fn):
            dsts: list[str] = []
            branch_hint = ""
            if isinstance(sub, ast.Call):
                cname = (
                    sub.func.attr
                    if isinstance(sub.func, ast.Attribute)
                    else (sub.func.id if isinstance(sub.func, ast.Name) else "")
                )
                if cname in wrappers:
                    w_kind, p_idx, f_dsts = wrappers[cname]
                    dsts.extend(f_dsts)
                    if w_kind == "param" and p_idx is not None and p_idx < len(sub.args):
                        dsts.extend(self._resolve_state_arg(sub.args[p_idx], env, valid))
                    if cname == "return_request":
                        branch_hint = "return"
                    elif cname == "finish":
                        branch_hint = "approve"
                elif cname == "set_status" and len(sub.args) >= 2:
                    dsts.extend(self._resolve_state_arg(sub.args[1], env, valid))
                elif cname in {"set_value", "db_set"} and (
                    '"status"' in ast.unparse(sub) or "'status'" in ast.unparse(sub)
                ):
                    for arg in sub.args[1:]:
                        dsts.extend(self._resolve_state_arg(arg, env, valid))
            elif (
                isinstance(sub, ast.Assign)
                and len(sub.targets) == 1
                and isinstance(sub.targets[0], ast.Attribute)
                and sub.targets[0].attr == "status"
            ):
                dsts.extend(self._resolve_state_arg(sub.value, env, valid))
            if not dsts:
                continue
            src_files.add(rel)
            action_lbl = f"{base_lbl} ({branch_hint})" if branch_hint else base_lbl
            srcs = self._infer_src_states_in_fn(fn, env, valid, dsts)
            for s_from in srcs:
                for s_to in dsts:
                    if s_from == s_to:
                        continue
                    k = (s_from, action_lbl, s_to)
                    if k not in seen:
                        seen.add(k)
                        lineno = getattr(sub, "lineno", fn.lineno)
                        transitions.append((s_from, action_lbl, s_to, f"{rel}:{lineno}"))

    @staticmethod
    def _resolve_state_arg(node: ast.expr, env: dict[str, Any], valid: set[str]) -> list[str]:
        if isinstance(node, ast.Name) and node.id in env and isinstance(env[node.id], str):
            return [env[node.id]] if env[node.id] in valid else []
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [node.value] if node.value in valid else []
        if isinstance(node, ast.IfExp):
            return [
                *FrappeStateAndDormancyAnalyzer._resolve_state_arg(node.body, env, valid),
                *FrappeStateAndDormancyAnalyzer._resolve_state_arg(node.orelse, env, valid),
            ]
        return []

    @staticmethod
    def _infer_src_states_in_fn(
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        env: dict[str, Any],
        valid: set[str],
        dsts: list[str],
    ) -> list[str]:
        hits: list[str] = []
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and sub.id in env:
                val = env[sub.id]
                items = (
                    [val]
                    if isinstance(val, str)
                    else (list(val) if isinstance(val, (list, tuple)) else [])
                )
                for item in items:
                    if (
                        isinstance(item, str)
                        and item in valid
                        and item not in dsts
                        and item not in hits
                    ):
                        hits.append(item)
        if not hits:
            hits.append(next((s for s in sorted(valid) if "open" in s.lower()), sorted(valid)[0]))
        return hits[:3]

    @staticmethod
    def _order_states(
        constants: dict[str, str], transitions: list[tuple[str, str, str, str]]
    ) -> list[str]:
        ordered = list(dict.fromkeys(constants.values()))
        for s, _a, d, _n in transitions:
            for item in (s, d):
                if item not in ordered:
                    ordered.append(item)
        return ordered

    @staticmethod
    def _is_cascade_candidate(fn: ast.FunctionDef | ast.AsyncFunctionDef, mod_text: str) -> bool:
        for dec in fn.decorator_list:
            if "whitelist" in ast.unparse(dec).lower():
                return True
        if fn.name in {"on_cancel", "before_cancel", "on_submit", "cascade"}:
            return True
        return "Log" in mod_text and "cancel" in fn.name.lower()

    def _build_cascade_diagram(
        self,
        sym_name: str,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        scope_map: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        rel: str,
    ) -> CascadeFlowDiagram | None:
        known_dts = (
            set(self.dep_index.doctypes.keys())
            if self.dep_index
            else set(self.report.doctype_flows.keys())
        ) - _SYSTEM_SKIP_DOCTYPES
        mutation_verbs = (
            "cancel",
            "save",
            "insert",
            "submit",
            "set_value",
            "db_set",
            "update_status",
            "add_comment",
        )

        # BFS up to depth 2 across helper methods to preserve chronological execution order
        ordered_scopes: list[ast.FunctionDef | ast.AsyncFunctionDef] = [fn]
        visited_fn = {fn.name}
        frontier = [fn]
        for _depth in range(2):
            next_frontier: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
            for cur_fn in frontier:
                for sub in ast.walk(cur_fn):
                    if not isinstance(sub, ast.Call):
                        continue
                    cname = (
                        sub.func.attr
                        if isinstance(sub.func, ast.Attribute)
                        else (sub.func.id if isinstance(sub.func, ast.Name) else "")
                    )
                    if cname in scope_map and cname not in visited_fn:
                        visited_fn.add(cname)
                        target_fn = scope_map[cname]
                        ordered_scopes.append(target_fn)
                        next_frontier.append(target_fn)
            frontier = next_frontier

        mutated_actions: dict[str, list[str]] = {}
        ordered_mutated: list[str] = []
        mutating_api = {"set_value", "new_doc", "get_doc", "db_set"}
        for scope in ordered_scopes:
            scope_src = ast.unparse(scope)
            # Only inspect scopes that actually call state/doc mutation methods
            scope_verbs = [v.replace("_", " ") for v in mutation_verbs if f".{v}(" in scope_src]
            if "set_value(" in scope_src and "set value" not in scope_verbs:
                scope_verbs.append("set value")
            if not scope_verbs:
                continue
            for sub in ast.walk(scope):
                if not isinstance(sub, ast.Call):
                    continue
                cname = (
                    sub.func.attr
                    if isinstance(sub.func, ast.Attribute)
                    else (sub.func.id if isinstance(sub.func, ast.Name) else "")
                )
                if cname not in mutating_api and "impact" not in cname.lower():
                    continue
                for arg_node in sub.args[:2]:
                    cand_dts: list[str] = []
                    if isinstance(arg_node, ast.Constant) and isinstance(arg_node.value, str):
                        cand_dts.append(arg_node.value.strip())
                    elif isinstance(arg_node, ast.Dict):
                        for k, v in zip(arg_node.keys, arg_node.values, strict=False):
                            if (
                                isinstance(k, ast.Constant)
                                and k.value == "doctype"
                                and isinstance(v, ast.Constant)
                                and isinstance(v.value, str)
                            ):
                                cand_dts.append(v.value.strip())
                    for s in cand_dts:
                        if s in known_dts and not s.endswith(" Settings"):
                            if s not in mutated_actions:
                                mutated_actions[s] = []
                                ordered_mutated.append(s)
                            for sv in scope_verbs:
                                if sv not in mutated_actions[s]:
                                    mutated_actions[s].append(sv)

        if len(ordered_mutated) < 3:
            return None

        primary = ordered_mutated[0]
        log_dts = [d for d in ordered_mutated if d.endswith(("Log", "History", "Impact"))]
        target_dts = [d for d in ordered_mutated[1:] if d not in log_dts]
        if not target_dts or (not log_dts and len(target_dts) < 2):
            return None

        steps: list[tuple[str, str, str]] = [
            ("START", "action", f"Trigger {sym_name} on {primary}"),
            ("CHK", "action", "Validate permissions, docstatus & downstream locks"),
        ]
        edges: list[tuple[str, str, str]] = [("START", "", "CHK")]
        prev = "CHK"
        for idx, dt in enumerate(target_dts[:4], start=1):
            dec_id, act_id = f"DEC_{idx}", f"ACT_{idx}"
            verbs = "/".join(mutated_actions.get(dt, [])[:3]) or "update"
            steps.append((dec_id, "decision", f"Linked {dt}?"))
            steps.append((act_id, "action", f"{verbs} on {dt}"))
            edges.append((prev, "", dec_id))
            edges.append((dec_id, "Yes", act_id))
            edges.append((dec_id, "No", f"DEC_{idx + 1}" if idx < len(target_dts[:4]) else "DONE"))
            prev = act_id

        done_lbl = f"Finalize {primary}" + (
            f" & Insert {', '.join(log_dts[:2])}" if log_dts else ""
        )
        steps.append(("DONE", "audit" if log_dts else "action", done_lbl))
        edges.append((prev, "", "DONE"))

        return CascadeFlowDiagram(
            title=f"{primary} {sym_name}",
            trigger_doctype=primary,
            symbol=sym_name,
            file_path=rel,
            steps=steps,
            edges=edges,
        )
