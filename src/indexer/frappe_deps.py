"""Hybrid dependency resolver and lazy AST index for Frappe apps."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, PrivateAttr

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

_APP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

STANDARD_APP_REPOS: dict[str, str] = {
    "frappe": "https://github.com/frappe/frappe.git",
    "erpnext": "https://github.com/frappe/erpnext.git",
    "hrms": "https://github.com/frappe/hrms.git",
    "payments": "https://github.com/frappe/payments.git",
    "webshop": "https://github.com/frappe/webshop.git",
    "lending": "https://github.com/frappe/lending.git",
    "education": "https://github.com/frappe/education.git",
    "healthcare": "https://github.com/frappe/healthcare.git",
    "crm": "https://github.com/frappe/crm.git",
    "helpdesk": "https://github.com/frappe/helpdesk.git",
    "wiki": "https://github.com/frappe/wiki.git",
    "insights": "https://github.com/frappe/insights.git",
    "builder": "https://github.com/frappe/builder.git",
    "drive": "https://github.com/frappe/drive.git",
    "india_compliance": "https://github.com/resilient-tech/india-compliance.git",
}

_HOOK_DICT_LIST_VARS: frozenset[str] = frozenset(
    {"extend_doctype_class", "scheduler_events", "jenv", "doctype_js", "doctype_list_js"}
)
_HOOK_DICT_STR_VARS: frozenset[str] = frozenset(
    {
        "override_doctype_class",
        "override_whitelisted_methods",
        "override_doctype_dashboards",
        "permission_query_conditions",
        "has_permission",
    }
)


class ResolvedApp(BaseModel):
    """Metadata describing a resolved primary or dependent Frappe app on disk."""

    name: str
    root: str
    commit_sha: str = ""
    source: str = "sibling"
    required_apps: list[str] = Field(default_factory=list)
    is_custom: bool = False


class DocTypeFieldMeta(BaseModel):
    """Normalized field metadata extracted from a DocType JSON or Custom Field."""

    fieldname: str
    fieldtype: str
    options: str = ""
    label: str = ""
    reqd: bool = False
    read_only: bool = False
    hidden: bool = False
    allow_on_submit: bool = False
    unique: bool = False
    default: str = ""
    fetch_from: str = ""
    fetch_if_empty: bool = False
    depends_on: str = ""
    mandatory_depends_on: str = ""
    read_only_depends_on: str = ""
    permlevel: int = 0
    is_custom_field: bool = False
    source_file: str = ""


class PropertySetterMeta(BaseModel):
    """Frappe Property Setter override extracted from JSON fixtures or Python setup."""

    doctype: str
    fieldname: str = ""
    property_name: str
    value: str = ""
    property_type: str = ""
    source_file: str = ""
    line: int = 1


class DocTypePermMeta(BaseModel):
    """Role permission entry on a DocType."""

    role: str = ""
    read: int = 0
    write: int = 0
    create: int = 0
    delete: int = 0
    submit: int = 0
    cancel: int = 0
    amend: int = 0
    if_owner: int = 0
    permlevel: int = 0


class DocTypeMeta(BaseModel):
    """Structured DocType schema metadata for permission and process analysis."""

    name: str
    app: str
    module: str = ""
    istable: bool = False
    issingle: bool = False
    is_submittable: bool = False
    json_path: str = ""
    controller_rel_path: str = ""
    controller_file: str = ""
    controller_dotted: str = ""
    autoname: str = ""
    fields: list[DocTypeFieldMeta] = Field(default_factory=list)
    child_tables: dict[str, str] = Field(default_factory=dict)
    link_fields: dict[str, str] = Field(default_factory=dict)
    permissions: list[DocTypePermMeta] = Field(default_factory=list)


class HookBindings(BaseModel):
    """AST-parsed bindings from a single app's `hooks.py`."""

    app: str
    hooks_file: str = ""
    required_apps: list[str] = Field(default_factory=list)
    doc_events: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    override_doctype_class: dict[str, str] = Field(default_factory=dict)
    extend_doctype_class: dict[str, list[str]] = Field(default_factory=dict)
    override_whitelisted_methods: dict[str, str] = Field(default_factory=dict)
    override_doctype_dashboards: dict[str, str] = Field(default_factory=dict)
    permission_query_conditions: dict[str, str] = Field(default_factory=dict)
    has_permission: dict[str, str] = Field(default_factory=dict)
    doctype_js: dict[str, str] = Field(default_factory=dict)
    doctype_js_files: dict[str, list[str]] = Field(default_factory=dict)
    doctype_list_js: dict[str, str] = Field(default_factory=dict)
    doctype_list_js_files: dict[str, list[str]] = Field(default_factory=dict)
    scheduler_events: dict[str, list[str]] = Field(default_factory=dict)
    after_install: list[str] = Field(default_factory=list)
    after_migrate: list[str] = Field(default_factory=list)
    fixtures: list[str] = Field(default_factory=list)
    hook_locations: dict[str, int] = Field(default_factory=dict)

    def all_doctype_js(self) -> dict[str, list[str]]:
        """Return mapping from DocType -> all client JS script paths (preserving list entries)."""
        out: dict[str, list[str]] = {dt: list(paths) for dt, paths in self.doctype_js_files.items()}
        for dt, rel in self.doctype_js.items():
            if rel and rel not in out.setdefault(dt, []):
                out[dt].insert(0, rel)
        return out

    def all_doctype_list_js(self) -> dict[str, list[str]]:
        """Return mapping from DocType -> all list JS script paths."""
        out: dict[str, list[str]] = {
            dt: list(paths) for dt, paths in self.doctype_list_js_files.items()
        }
        for dt, rel in self.doctype_list_js.items():
            if rel and rel not in out.setdefault(dt, []):
                out[dt].insert(0, rel)
        return out


class SymbolLocation(BaseModel):
    """Resolved Python function or method location in a primary or dependent app."""

    dotted_path: str
    app: str
    file_path: str
    rel_path: str
    symbol_name: str
    class_name: str = ""
    line_start: int = 1
    line_end: int = 1
    signature_params: list[str] = Field(default_factory=list)
    has_varargs: bool = False
    has_varkw: bool = False
    calls_super: bool = False


class _AppScanSnapshot(BaseModel):
    """Serializable scan cache unit for `<app>@<commit_sha>`."""

    app_name: str
    commit_sha: str
    doctypes: dict[str, DocTypeMeta] = Field(default_factory=dict)
    hooks: HookBindings
    dashboards: dict[str, dict[str, Any]] = Field(default_factory=dict)
    custom_fields: list[tuple[str, DocTypeFieldMeta]] = Field(default_factory=list)
    property_setters: list[PropertySetterMeta] = Field(default_factory=list)


class DependencyAppIndex(BaseModel):
    """Hybrid metadata + lazy-AST index across custom and dependent Frappe apps."""

    root_app: str = ""
    cache_dir: str = ""
    apps: list[ResolvedApp] = Field(default_factory=list)
    doctypes: dict[str, DocTypeMeta] = Field(default_factory=dict)
    hooks_by_app: dict[str, HookBindings] = Field(default_factory=dict)
    dashboards: dict[str, dict[str, Any]] = Field(default_factory=dict)
    property_setters: list[PropertySetterMeta] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    _module_roots: dict[str, str] = PrivateAttr(default_factory=dict)
    _ast_cache: dict[str, ast.Module | None] = PrivateAttr(default_factory=dict)
    _symbol_cache: dict[str, SymbolLocation | None] = PrivateAttr(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        self._rebuild_module_roots()

    def _rebuild_module_roots(self) -> None:
        self._module_roots = {}
        for app in self.apps:
            root = Path(app.root)
            if not root.is_dir():
                continue
            self._module_roots[app.name] = str(root)
            pkg_dir = root / app.name
            if pkg_dir.is_dir():
                self._module_roots[app.name] = str(root)
            for child in root.iterdir():
                if (
                    child.is_dir()
                    and child.name not in _SKIP_DIRS
                    and ((child / "__init__.py").is_file() or (child / "hooks.py").is_file())
                ):
                    self._module_roots.setdefault(child.name, str(root))

    def app_names(self) -> list[str]:
        """Return ordered list of resolved app names (primary + dependencies)."""
        return [a.name for a in self.apps]

    def dependency_names(self) -> list[str]:
        """Return resolved non-custom dependency app names."""
        return [a.name for a in self.apps if not a.is_custom]

    def get_app(self, name: str) -> ResolvedApp | None:
        """Return resolved app metadata by name."""
        for app in self.apps:
            if app.name == name:
                return app
        return None

    def get_doctype(self, name: str) -> DocTypeMeta | None:
        """Return DocType schema metadata by exact DocType name."""
        return self.doctypes.get(name)

    def merge_custom_fields(
        self,
        target_doctype: str,
        extra_fields: list[DocTypeFieldMeta],
    ) -> None:
        """Merge Custom Fields into an existing or placeholder DocTypeMeta."""
        meta = self.doctypes.get(target_doctype)
        if meta is None:
            meta = DocTypeMeta(name=target_doctype, app=self.root_app or "custom")
            self.doctypes[target_doctype] = meta
        existing = {f.fieldname for f in meta.fields}
        for field in extra_fields:
            if field.fieldname and field.fieldname not in existing:
                meta.fields.append(field)
                existing.add(field.fieldname)
            if field.fieldtype == "Link" and field.options:
                meta.link_fields[field.fieldname] = field.options
            elif field.fieldtype in ("Table", "Table MultiSelect") and field.options:
                meta.child_tables[field.fieldname] = field.options

    def resolve_dotted_target(self, dotted: str) -> SymbolLocation | None:
        """Lazily resolve a Frappe dotted path (`pkg.mod.fn` or `pkg.mod.Cls.method`)."""
        clean = dotted.strip()
        if not clean or "." not in clean:
            return None
        if clean in self._symbol_cache:
            return self._symbol_cache[clean]
        loc = self._resolve_dotted_uncached(clean)
        self._symbol_cache[clean] = loc
        return loc

    def class_exists(self, dotted_class: str) -> bool:
        """Return True if a dotted Python class exists in its target module AST."""
        parts = dotted_class.strip().split(".")
        if len(parts) < 2:
            return False
        resolved = self._locate_module_file(parts[:-1])
        if resolved is None:
            return False
        tree = self._parse_ast_lazy(resolved[2])
        if tree is None:
            return False
        target_cls = parts[-1]
        return any(isinstance(node, ast.ClassDef) and node.name == target_cls for node in tree.body)

    def resolve_class_methods(
        self,
        dotted_class: str,
        *,
        include_bases: bool = False,
        _depth: int = 0,
        _seen: set[str] | None = None,
    ) -> dict[str, SymbolLocation]:
        """Lazily extract methods of a dotted Python class (and optional base classes)."""
        parts = dotted_class.strip().split(".")
        if len(parts) < 2:
            return {}
        seen = _seen if _seen is not None else set()
        if dotted_class in seen:
            return {}
        seen.add(dotted_class)

        class_name = parts[-1]
        mod_parts = parts[:-1]
        resolved = self._locate_module_file(mod_parts)
        if resolved is None:
            return {}
        app_name, app_root, file_path = resolved
        tree = self._parse_ast_lazy(file_path)
        if tree is None:
            return {}
        rel = _safe_rel_path(file_path, app_root)
        methods: dict[str, SymbolLocation] = {}
        cls_node = next(
            (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name),
            None,
        )
        if cls_node is None:
            return {}

        if include_bases and _depth < 4:
            mod_dotted = ".".join(mod_parts)
            imports = _extract_class_import_map(tree, mod_dotted)
            for base_expr in cls_node.bases:
                base_dotted = _resolve_base_expr_dotted(base_expr, imports)
                if not base_dotted or base_dotted.endswith((".Document", ".object")):
                    continue
                methods.update(
                    self.resolve_class_methods(
                        base_dotted,
                        include_bases=True,
                        _depth=_depth + 1,
                        _seen=seen,
                    )
                )

        for item in cls_node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                loc = _build_symbol_location(
                    dotted=f"{dotted_class}.{item.name}",
                    app=app_name,
                    file_path=file_path,
                    rel_path=rel,
                    fn_node=item,
                    class_name=class_name,
                )
                methods[item.name] = loc
        return methods

    def load_controller_methods(
        self,
        doctype_name: str,
        *,
        include_overrides: bool = True,
    ) -> dict[str, SymbolLocation]:
        """Load base controller methods (+ inherited base controllers & overrides)."""
        methods: dict[str, SymbolLocation] = {}
        meta = self.doctypes.get(doctype_name)
        if meta is not None and meta.controller_dotted:
            methods.update(self.resolve_class_methods(meta.controller_dotted, include_bases=True))
        elif meta is not None and meta.controller_file:
            methods.update(self._extract_file_class_methods(meta))

        if include_overrides:
            for hook in self.hooks_by_app.values():
                overridden = hook.override_doctype_class.get(doctype_name)
                if overridden:
                    methods.update(self.resolve_class_methods(overridden))
                for ext in hook.extend_doctype_class.get(doctype_name, []):
                    methods.update(self.resolve_class_methods(ext))
        return methods

    def to_metadata_summary(self) -> list[dict[str, Any]]:
        """Return compact JSON-serializable summary of resolved apps."""
        return [
            {
                "name": app.name,
                "source": app.source,
                "commit_sha": app.commit_sha[:12] if app.commit_sha else "",
                "is_custom": app.is_custom,
                "required_apps": list(app.required_apps),
            }
            for app in self.apps
        ]

    def _resolve_dotted_uncached(self, dotted: str) -> SymbolLocation | None:
        parts = dotted.split(".")
        # Try pkg.mod.func first, then pkg.mod.Class.method.
        candidates: list[tuple[list[str], str, str]] = []
        if len(parts) >= 2:
            candidates.append((parts[:-1], "", parts[-1]))
        if len(parts) >= 3:
            candidates.append((parts[:-2], parts[-2], parts[-1]))

        for mod_parts, cls_name, sym_name in candidates:
            resolved = self._locate_module_file(mod_parts)
            if resolved is None:
                continue
            app_name, app_root, file_path = resolved
            tree = self._parse_ast_lazy(file_path)
            if tree is None:
                continue
            fn_node = _find_symbol_node(tree, cls_name, sym_name)
            if fn_node is None:
                continue
            return _build_symbol_location(
                dotted=dotted,
                app=app_name,
                file_path=file_path,
                rel_path=_safe_rel_path(file_path, app_root),
                fn_node=fn_node,
                class_name=cls_name,
            )
        return None

    def _locate_module_file(self, mod_parts: list[str]) -> tuple[str, Path, Path] | None:
        if not mod_parts:
            return None
        top_pkg = mod_parts[0]
        candidate_roots: list[tuple[str, Path]] = []
        if top_pkg in self._module_roots:
            candidate_roots.append((top_pkg, Path(self._module_roots[top_pkg])))
        for app in self.apps:
            root = Path(app.root)
            if all(r != root for _, r in candidate_roots):
                candidate_roots.append((app.name, root))

        for app_name, root in candidate_roots:
            rel_py = Path(*mod_parts).with_suffix(".py")
            direct = root / rel_py
            if direct.is_file():
                return app_name, root, direct
            init_py = root / Path(*mod_parts) / "__init__.py"
            if init_py.is_file():
                return app_name, root, init_py
        return None

    def _extract_file_class_methods(self, meta: DocTypeMeta) -> dict[str, SymbolLocation]:
        file_path = Path(meta.controller_file)
        tree = self._parse_ast_lazy(file_path)
        if tree is None:
            return {}
        app = self.get_app(meta.app)
        app_root = Path(app.root) if app else file_path.parent
        rel = _safe_rel_path(file_path, app_root)
        target_cls = _doctype_to_class_name(meta.name)
        methods: dict[str, SymbolLocation] = {}
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and (node.name == target_cls or not methods):
                cls_methods: dict[str, SymbolLocation] = {}
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        cls_methods[item.name] = _build_symbol_location(
                            dotted=f"{meta.controller_dotted or node.name}.{item.name}",
                            app=meta.app,
                            file_path=file_path,
                            rel_path=rel,
                            fn_node=item,
                            class_name=node.name,
                        )
                if node.name == target_cls:
                    return cls_methods
                methods = cls_methods
        return methods

    def _parse_ast_lazy(self, file_path: Path) -> ast.Module | None:
        key = str(file_path)
        if key in self._ast_cache:
            return self._ast_cache[key]
        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(text, filename=key)
        except (OSError, SyntaxError):
            self._ast_cache[key] = None
            return None
        self._ast_cache[key] = tree
        return tree


def resolve_frappe_dependencies(
    app_root: Path,
    *,
    bench_path: Path | None = None,
    dep_apps: list[Path] | None = None,
    deps_map: dict[str, Path] | None = None,
    fetch_deps: bool = False,
    cache_dir: Path | None = None,
) -> DependencyAppIndex:
    """Resolve `required_apps` for a Frappe repository using a hybrid local/cached index."""
    root = app_root.resolve()
    resolved_cache_dir = (cache_dir or _default_cache_dir()).expanduser()
    primary_name = _detect_app_name(root)
    primary_hooks = _find_hooks_file(root, primary_name)
    explicit_deps = _normalize_explicit_deps(dep_apps, deps_map)

    if primary_hooks is None and not explicit_deps and bench_path is None:
        return DependencyAppIndex(root_app=primary_name or root.name)

    primary_hook_bindings = (
        parse_hooks_file(primary_hooks, app_name=primary_name or root.name, app_root=root)
        if primary_hooks
        else HookBindings(app=primary_name or root.name)
    )
    req_list = _collect_declared_required_apps(root, primary_hook_bindings)
    if not req_list and not explicit_deps:
        # Implicit `frappe` fallback if sibling bench already has it locally.
        req_list = ["frappe"]

    primary_sha = _git_head_sha(root)
    primary_app = ResolvedApp(
        name=primary_hook_bindings.app,
        root=str(root),
        commit_sha=primary_sha,
        source="custom",
        required_apps=list(req_list),
        is_custom=True,
    )

    warnings: list[str] = []
    dep_resolved = _resolve_app_graph(
        primary_app=primary_app,
        initial_reqs=req_list,
        explicit_deps=explicit_deps,
        bench_path=bench_path.resolve() if bench_path else None,
        fetch_deps=fetch_deps,
        cache_dir=resolved_cache_dir,
        warnings=warnings,
    )

    # Scan dependencies first (cached by <app>@<sha>), then primary app live.
    ordered_apps = [*dep_resolved, primary_app]
    index = DependencyAppIndex(
        root_app=primary_app.name,
        cache_dir=str(resolved_cache_dir),
        apps=ordered_apps,
        warnings=warnings,
    )

    all_custom_fields: list[tuple[str, DocTypeFieldMeta]] = []
    for app in ordered_apps:
        snap = _load_or_scan_app(
            app,
            cache_dir=resolved_cache_dir,
            use_cache=not app.is_custom,
        )
        index.hooks_by_app[app.name] = snap.hooks
        for dt_name, dt_meta in snap.doctypes.items():
            # Materialize controller_file relative to current app root in case cache migrated.
            _materialize_controller_path(dt_meta, Path(app.root))
            index.doctypes[dt_name] = dt_meta
        for dt_name, dash_data in snap.dashboards.items():
            index.dashboards[dt_name] = dash_data
        all_custom_fields.extend(snap.custom_fields)
        index.property_setters.extend(snap.property_setters)

    for target_dt, field_meta in all_custom_fields:
        index.merge_custom_fields(target_dt, [field_meta])

    return index


def parse_hooks_file(
    hooks_path: Path,
    *,
    app_name: str,
    app_root: Path | None = None,
) -> HookBindings:
    """Safely AST-parse a Frappe `hooks.py` without importing or executing code."""
    bindings = HookBindings(
        app=app_name,
        hooks_file=_safe_rel_path(hooks_path, app_root) if app_root else str(hooks_path),
    )
    try:
        source = hooks_path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source, filename=str(hooks_path))
    except (OSError, SyntaxError):
        return bindings

    from indexer.frappe_static_eval import FrappeStaticEvaluator

    evaluator = FrappeStaticEvaluator(app_root=app_root, app_name=app_name)
    env = evaluator.evaluate_module(tree)
    _populate_bindings_from_env(tree, env, bindings)
    return bindings


def parse_dashboard_file(py_path: Path) -> dict[str, Any] | None:
    """Extract static `get_data()` dashboard link dict from a `*_dashboard.py` file."""
    try:
        text = py_path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(text, filename=str(py_path))
    except (OSError, SyntaxError):
        return None

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "get_data":
            env: dict[str, Any] = {}
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                    if isinstance(stmt.targets[0], ast.Name):
                        val = _eval_ast_literal(stmt.value, env)
                        if val is not None:
                            env[stmt.targets[0].id] = val
                elif isinstance(stmt, ast.Return) and stmt.value is not None:
                    ret = _eval_ast_literal(stmt.value, env)
                    if isinstance(ret, dict):
                        return _normalize_dashboard_dict(ret)
    return None


def _default_cache_dir() -> Path:
    env_dir = os.environ.get("ASTRAEA_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "astraea"


def _normalize_explicit_deps(
    dep_apps: list[Path] | None,
    deps_map: dict[str, Path] | None,
) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    if deps_map:
        for name, path in deps_map.items():
            mapping[name.strip()] = path.expanduser().resolve()
    if dep_apps:
        for path in dep_apps:
            resolved = path.expanduser().resolve()
            if resolved.is_dir():
                name = _detect_app_name(resolved) or resolved.name
                mapping[name] = resolved
    return mapping


def _resolve_app_graph(
    *,
    primary_app: ResolvedApp,
    initial_reqs: list[str],
    explicit_deps: dict[str, Path],
    bench_path: Path | None,
    fetch_deps: bool,
    cache_dir: Path,
    warnings: list[str],
) -> list[ResolvedApp]:
    """BFS-resolve all transitive `required_apps`, avoiding cycles."""
    queue: list[str] = [r for r in initial_reqs if r != primary_app.name]
    for exp_name in explicit_deps:
        if exp_name != primary_app.name and exp_name not in queue:
            queue.append(exp_name)

    visited: set[str] = {primary_app.name}
    resolved_deps: list[ResolvedApp] = []

    while queue:
        req = queue.pop(0)
        if not req or req in visited or not _APP_NAME_RE.match(req):
            continue
        visited.add(req)

        app = _locate_single_dep_app(
            req,
            primary_root=Path(primary_app.root),
            explicit_deps=explicit_deps,
            bench_path=bench_path,
            fetch_deps=fetch_deps,
            cache_dir=cache_dir,
            warnings=warnings,
        )
        if app is None:
            continue
        resolved_deps.append(app)
        for sub_req in app.required_apps:
            if sub_req not in visited:
                queue.append(sub_req)

    # Order base-first (frappe -> erpnext -> hrms) so overrides layer deterministically.
    resolved_deps.sort(key=lambda a: (0 if a.name == "frappe" else 1, len(a.required_apps), a.name))
    return resolved_deps


def _locate_single_dep_app(
    app_name: str,
    *,
    primary_root: Path,
    explicit_deps: dict[str, Path],
    bench_path: Path | None,
    fetch_deps: bool,
    cache_dir: Path,
    warnings: list[str],
) -> ResolvedApp | None:
    if app_name in explicit_deps:
        path = explicit_deps[app_name]
        if _is_valid_app_dir(path, app_name):
            return _build_resolved_app(app_name, path, source="cli")
        warnings.append(f"Explicit dependency path for `{app_name}` not valid: {path}")
        return None

    candidates: list[tuple[str, Path]] = []
    if bench_path is not None:
        candidates.append(("bench", bench_path / "apps" / app_name))
        candidates.append(("bench", bench_path / app_name))
    # Auto-discover standard sibling Frappe bench layout without network access.
    candidates.append(("sibling", primary_root.parent / app_name))
    candidates.append(("sibling", primary_root.parent / "apps" / app_name))
    candidates.append(("sibling", primary_root.parent.parent / "apps" / app_name))
    candidates.append(("cache", cache_dir / "deps" / app_name))

    for source, candidate in candidates:
        if _is_valid_app_dir(candidate, app_name):
            return _build_resolved_app(app_name, candidate.resolve(), source=source)

    if fetch_deps:
        cloned = _shallow_clone_standard_app(
            app_name,
            cache_dir=cache_dir,
            primary_root=primary_root,
            warnings=warnings,
        )
        if cloned is not None:
            return _build_resolved_app(app_name, cloned, source="cloned")

    warnings.append(f"Required Frappe app `{app_name}` not found locally.")
    return None


def _build_resolved_app(app_name: str, root: Path, *, source: str) -> ResolvedApp:
    hooks_file = _find_hooks_file(root, app_name)
    reqs: list[str] = []
    if hooks_file is not None:
        hb = parse_hooks_file(hooks_file, app_name=app_name, app_root=root)
        reqs = _collect_declared_required_apps(root, hb)
    return ResolvedApp(
        name=app_name,
        root=str(root),
        commit_sha=_git_head_sha(root),
        source=source,
        required_apps=reqs,
        is_custom=False,
    )


def _shallow_clone_standard_app(
    app_name: str,
    *,
    cache_dir: Path,
    primary_root: Path,
    warnings: list[str],
) -> Path | None:
    repo_url = STANDARD_APP_REPOS.get(app_name)
    if not repo_url or not _APP_NAME_RE.match(app_name):
        warnings.append(f"No trusted GitHub repository mapping for `--fetch-deps` of `{app_name}`.")
        return None
    dest = cache_dir / "deps" / app_name
    if _is_valid_app_dir(dest, app_name):
        return dest.resolve()

    dest.parent.mkdir(parents=True, exist_ok=True)
    branch = _hinted_branch(primary_root, app_name)
    cmd = ["git", "clone", "--depth", "1"]
    if branch:
        cmd.extend(["--branch", branch])
    cmd.extend([repo_url, str(dest)])
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=180,
            shell=False,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        warnings.append(f"Failed cloning `{app_name}`: {exc}")
        return None
    if proc.returncode == 0 and _is_valid_app_dir(dest, app_name):
        return dest.resolve()
    # Retry default branch once if hinted branch does not exist on remote.
    if branch:
        retry = subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(dest)],
            capture_output=True,
            text=True,
            timeout=180,
            shell=False,
            check=False,
        )
        if retry.returncode == 0 and _is_valid_app_dir(dest, app_name):
            return dest.resolve()
    warnings.append(f"Could not fetch `{app_name}` via git clone.")
    return None


def _hinted_branch(primary_root: Path, app_name: str) -> str:
    """Safely extract optional branch hint from `sites/apps.json` or `pyproject.toml`."""
    candidates = [
        primary_root.parent.parent / "sites" / "apps.json",
        primary_root / "apps.json",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and isinstance(data.get(app_name), dict):
            raw = str(data[app_name].get("branch", "") or "").strip()
            if re.match(r"^[A-Za-z0-9._/-]+$", raw):
                return raw
    return ""


def _load_or_scan_app(
    app: ResolvedApp,
    *,
    cache_dir: Path,
    use_cache: bool,
) -> _AppScanSnapshot:
    cache_file = cache_dir / "dep_index" / f"{app.name}-{(app.commit_sha or 'local')[:12]}-v3.json"
    if use_cache and app.commit_sha and cache_file.is_file():
        try:
            text = cache_file.read_text(encoding="utf-8", errors="replace")
            return _AppScanSnapshot.model_validate_json(text)
        except Exception:
            pass

    snap = _scan_app_metadata(app)
    if use_cache and app.commit_sha:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(snap.model_dump_json(), encoding="utf-8")
        except OSError:
            pass
    return snap


def _scan_app_metadata(app: ResolvedApp) -> _AppScanSnapshot:
    root = Path(app.root)
    hooks_file = _find_hooks_file(root, app.name)
    hooks = (
        parse_hooks_file(hooks_file, app_name=app.name, app_root=root)
        if hooks_file
        else HookBindings(app=app.name)
    )

    doctypes: dict[str, DocTypeMeta] = {}
    dashboards: dict[str, dict[str, Any]] = {}
    custom_fields: list[tuple[str, DocTypeFieldMeta]] = []
    property_setters: list[PropertySetterMeta] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d
            for d in dirnames
            if d not in _SKIP_DIRS and (app.is_custom or d not in ("test", "tests"))
        ]
        cur_dir = Path(dirpath)
        for fname in filenames:
            fpath = cur_dir / fname
            if fname.endswith("_dashboard.py"):
                dash = parse_dashboard_file(fpath)
                if dash:
                    dt_guess = _snake_to_title(fname.removesuffix("_dashboard.py"))
                    dashboards[dt_guess] = dash
            elif fname.endswith(".json"):
                _scan_json_metadata(
                    fpath, root, app.name, doctypes, custom_fields, property_setters
                )
            elif app.is_custom and fname.endswith(".py"):
                _scan_python_custom_fields(fpath, root, app.name, custom_fields, property_setters)

    return _AppScanSnapshot(
        app_name=app.name,
        commit_sha=app.commit_sha,
        doctypes=doctypes,
        hooks=hooks,
        dashboards=dashboards,
        custom_fields=custom_fields,
        property_setters=property_setters,
    )


def _field_meta_from_dict(
    fld: dict[str, Any],
    *,
    is_custom_field: bool,
    source_file: str,
) -> DocTypeFieldMeta | None:
    fieldname = str(fld.get("fieldname", "") or "").strip()
    fieldtype = str(fld.get("fieldtype", "") or "").strip()
    if not (fieldname and fieldtype):
        return None
    raw_default = fld.get("default")
    default_s = "" if raw_default is None else str(raw_default).strip()
    try:
        permlevel = int(fld.get("permlevel", 0) or 0)
    except (TypeError, ValueError):
        permlevel = 0
    return DocTypeFieldMeta(
        fieldname=fieldname,
        fieldtype=fieldtype,
        options=str(fld.get("options", "") or "").strip(),
        label=str(fld.get("label", "") or "").strip(),
        reqd=bool(fld.get("reqd", 0)),
        read_only=bool(fld.get("read_only", 0)),
        hidden=bool(fld.get("hidden", 0)),
        allow_on_submit=bool(fld.get("allow_on_submit", 0)),
        unique=bool(fld.get("unique", 0)),
        default=default_s,
        fetch_from=str(fld.get("fetch_from", "") or "").strip(),
        fetch_if_empty=bool(fld.get("fetch_if_empty", 0)),
        depends_on=str(fld.get("depends_on", "") or "").strip(),
        mandatory_depends_on=str(fld.get("mandatory_depends_on", "") or "").strip(),
        read_only_depends_on=str(fld.get("read_only_depends_on", "") or "").strip(),
        permlevel=permlevel,
        is_custom_field=is_custom_field,
        source_file=source_file,
    )


def _scan_json_metadata(
    fpath: Path,
    app_root: Path,
    app_name: str,
    doctypes: dict[str, DocTypeMeta],
    custom_fields: list[tuple[str, DocTypeFieldMeta]],
    property_setters: list[PropertySetterMeta],
) -> None:
    try:
        raw = json.loads(fpath.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return

    if isinstance(raw, dict) and raw.get("doctype") == "DocType" and raw.get("name"):
        meta = _parse_doctype_dict(raw, fpath, app_root, app_name)
        doctypes[meta.name] = meta
        return

    records = raw if isinstance(raw, list) else ([raw] if isinstance(raw, dict) else [])
    rel = _safe_rel_path(fpath, app_root)
    for rec in records:
        if not isinstance(rec, dict):
            continue
        rec_dt = rec.get("doctype")
        if rec_dt == "Custom Field":
            target_dt = str(rec.get("dt", "") or "").strip()
            fmeta = _field_meta_from_dict(rec, is_custom_field=True, source_file=rel)
            if target_dt and fmeta is not None:
                custom_fields.append((target_dt, fmeta))
        elif rec_dt == "Property Setter":
            doc_type = str(rec.get("doc_type", "") or "").strip()
            prop_name = str(rec.get("property", "") or "").strip()
            if not (doc_type and prop_name):
                continue
            raw_val = rec.get("value")
            property_setters.append(
                PropertySetterMeta(
                    doctype=doc_type,
                    fieldname=str(rec.get("field_name", "") or "").strip(),
                    property_name=prop_name,
                    value="" if raw_val is None else str(raw_val).strip(),
                    property_type=str(rec.get("property_type", "") or "").strip(),
                    source_file=rel,
                    line=1,
                )
            )


def _scan_python_custom_fields(
    py_path: Path,
    app_root: Path,
    app_name: str,
    custom_fields: list[tuple[str, DocTypeFieldMeta]],
    property_setters: list[PropertySetterMeta],
) -> None:
    try:
        text = py_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    low = text.lower()
    has_cf = "custom_field" in low or "create_custom_fields" in low
    has_ps = "property_setter" in low
    if not (has_cf or has_ps):
        return
    try:
        tree = ast.parse(text, filename=str(py_path))
    except (SyntaxError, ValueError):
        return
    from indexer.frappe_static_eval import FrappeStaticEvaluator
    from indexer.permission_auditor import _is_test_path

    rel = _safe_rel_path(py_path, app_root)
    if _is_test_path(rel):
        return
    evaluator = FrappeStaticEvaluator(app_root=app_root, app_name=app_name)
    env = evaluator.evaluate_module(tree)

    if has_cf:
        _collect_python_custom_fields(tree, env, rel, custom_fields)

    if has_ps:
        _extract_python_property_setters(tree, env, evaluator, rel, property_setters)


def _collect_python_custom_fields(
    tree: ast.Module,
    env: dict[str, Any],
    rel: str,
    custom_fields: list[tuple[str, DocTypeFieldMeta]],
) -> None:
    # Skip symbols only imported from another module so fields keep their defining file path.
    assigned_locally: set[str] = {
        stmt.targets[0].id
        for stmt in tree.body
        if isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    } | {
        stmt.target.id
        for stmt in tree.body
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
    }
    imported_only: set[str] = {
        alias.asname or alias.name
        for stmt in tree.body
        if isinstance(stmt, ast.ImportFrom)
        for alias in stmt.names
    } - assigned_locally

    candidate_dicts: list[dict[Any, Any]] = []
    seen_ids: set[int] = set()

    for var_name, val in env.items():
        if var_name in imported_only or not isinstance(val, dict) or "retired" in var_name.lower():
            continue
        if var_name.lower() in ("custom_fields", "custom_field_definitions", "custom_fields_map"):
            if id(val) not in seen_ids:
                seen_ids.add(id(val))
                candidate_dicts.append(val)

    # Also harvest dicts passed directly to `create_custom_fields(...)` calls
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = (
            node.func.attr
            if isinstance(node.func, ast.Attribute)
            else (node.func.id if isinstance(node.func, ast.Name) else "")
        )
        if fn != "create_custom_fields" or not node.args:
            continue
        arg0 = node.args[0]
        if isinstance(arg0, ast.Name) and arg0.id not in imported_only:
            val = env.get(arg0.id)
            if isinstance(val, dict) and id(val) not in seen_ids:
                seen_ids.add(id(val))
                candidate_dicts.append(val)

    # Fallback: include sibling module dicts whose values are lists of valid field dicts
    for var_name, val in env.items():
        if (
            var_name in imported_only
            or id(val) in seen_ids
            or not isinstance(val, dict)
            or "retired" in var_name.lower()
        ):
            continue
        if any(
            isinstance(v, list)
            and any(
                isinstance(fld, dict) and "fieldname" in fld and "fieldtype" in fld for fld in v
            )
            for v in val.values()
        ):
            seen_ids.add(id(val))
            candidate_dicts.append(val)

    seen_dt_fields: set[tuple[str, str]] = set()
    for cf_dict in candidate_dicts:
        for dt_key, field_list in cf_dict.items():
            if isinstance(dt_key, str):
                targets = [dt_key]
            elif isinstance(dt_key, tuple):
                targets = [str(x) for x in dt_key if isinstance(x, str)]
            else:
                targets = []
            if not isinstance(field_list, list):
                continue
            for fld in field_list:
                if not isinstance(fld, dict):
                    continue
                fmeta = _field_meta_from_dict(fld, is_custom_field=True, source_file=rel)
                if fmeta is None:
                    continue
                for t in targets:
                    dt_clean = t.strip()
                    if dt_clean and (dt_clean, fmeta.fieldname) not in seen_dt_fields:
                        seen_dt_fields.add((dt_clean, fmeta.fieldname))
                        custom_fields.append((dt_clean, fmeta))


def _extract_python_property_setters(
    tree: ast.Module,
    env: dict[str, Any],
    evaluator: Any,
    rel: str,
    out: list[PropertySetterMeta],
) -> None:
    for var_name, ps_var in env.items():
        if not isinstance(ps_var, list):
            continue
        if var_name.lower() not in (
            "property_setters",
            "property_setter_definitions",
            "property_setters_list",
        ):
            continue
        for rec in ps_var:
            if not isinstance(rec, dict):
                continue
            dt = str(rec.get("doc_type") or rec.get("doctype") or "").strip()
            prop = str(rec.get("property") or rec.get("property_name") or "").strip()
            if dt and prop:
                val = rec.get("value")
                out.append(
                    PropertySetterMeta(
                        doctype=dt,
                        fieldname=str(rec.get("field_name") or rec.get("fieldname") or "").strip(),
                        property_name=prop,
                        value="" if val is None else str(val).strip(),
                        property_type=str(rec.get("property_type", "") or "").strip(),
                        source_file=rel,
                        line=1,
                    )
                )

    _scan_make_property_setter_stmts(tree.body, env, evaluator, rel, out)


def _scan_make_property_setter_stmts(
    stmts: list[ast.stmt],
    env: dict[str, Any],
    evaluator: Any,
    rel: str,
    out: list[PropertySetterMeta],
) -> None:
    """Walk statements preserving simple enclosing `for` loops around `make_property_setter`."""
    for stmt in stmts:
        if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
            seq = evaluator.eval_expr(stmt.iter, env)
            if isinstance(seq, (list, tuple, set)):
                for item in list(seq)[:100]:
                    loop_env = dict(env)
                    loop_env[stmt.target.id] = item
                    _scan_make_property_setter_stmts(stmt.body, loop_env, evaluator, rel, out)
                continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _scan_make_property_setter_stmts(stmt.body, env, evaluator, rel, out)
            continue
        if isinstance(stmt, ast.If):
            _scan_make_property_setter_stmts(stmt.body, env, evaluator, rel, out)
            _scan_make_property_setter_stmts(stmt.orelse, env, evaluator, rel, out)
            continue
        if isinstance(stmt, (ast.With, ast.AsyncWith, ast.While)):
            _scan_make_property_setter_stmts(stmt.body, env, evaluator, rel, out)
            continue
        if isinstance(stmt, ast.Try):
            _scan_make_property_setter_stmts(stmt.body, env, evaluator, rel, out)
            for h in stmt.handlers:
                _scan_make_property_setter_stmts(h.body, env, evaluator, rel, out)
            _scan_make_property_setter_stmts(stmt.orelse, env, evaluator, rel, out)
            _scan_make_property_setter_stmts(stmt.finalbody, env, evaluator, rel, out)
            continue
        for node in ast.walk(stmt):
            if not isinstance(node, ast.Call):
                continue
            func_name = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else (node.func.id if isinstance(node.func, ast.Name) else "")
            )
            if func_name != "make_property_setter":
                continue
            _record_make_property_setter_call(node, env, evaluator, rel, out)


def _record_make_property_setter_call(
    node: ast.Call,
    env: dict[str, Any],
    evaluator: Any,
    rel: str,
    out: list[PropertySetterMeta],
) -> None:
    if node.args and isinstance(node.args[0], ast.Dict):
        dval = evaluator.eval_expr(node.args[0], env)
        if isinstance(dval, dict):
            dt = str(dval.get("doctype") or dval.get("doc_type") or "").strip()
            prop = str(dval.get("property") or "").strip()
            if dt and prop:
                raw_v = dval.get("value")
                out.append(
                    PropertySetterMeta(
                        doctype=dt,
                        fieldname=str(
                            dval.get("fieldname") or dval.get("field_name") or ""
                        ).strip(),
                        property_name=prop,
                        value="" if raw_v is None else str(raw_v).strip(),
                        property_type=str(dval.get("property_type", "") or "").strip(),
                        source_file=rel,
                        line=getattr(node, "lineno", 1),
                    )
                )
        return

    pos = [evaluator.eval_expr(a, env) for a in node.args]
    kw = {k.arg: evaluator.eval_expr(k.value, env) for k in node.keywords if k.arg}
    dt = str(kw.get("doctype") or (pos[0] if len(pos) > 0 else "") or "").strip()
    fn = str(kw.get("fieldname") or (pos[1] if len(pos) > 1 else "") or "").strip()
    prop = str(kw.get("property") or (pos[2] if len(pos) > 2 else "") or "").strip()
    raw_v = kw.get("value") if "value" in kw else (pos[3] if len(pos) > 3 else "")
    ptype = str(kw.get("property_type") or (pos[4] if len(pos) > 4 else "") or "").strip()
    if dt and prop:
        out.append(
            PropertySetterMeta(
                doctype=dt,
                fieldname=fn,
                property_name=prop,
                value="" if raw_v is None else str(raw_v).strip(),
                property_type=ptype,
                source_file=rel,
                line=getattr(node, "lineno", 1),
            )
        )


def _parse_doctype_dict(
    raw: dict[str, Any],
    fpath: Path,
    app_root: Path,
    app_name: str,
) -> DocTypeMeta:
    name = str(raw.get("name", "")).strip()
    rel_json = _safe_rel_path(fpath, app_root)
    fields: list[DocTypeFieldMeta] = []
    child_tables: dict[str, str] = {}
    link_fields: dict[str, str] = {}

    for fld in raw.get("fields", []) or []:
        if not isinstance(fld, dict):
            continue
        fmeta = _field_meta_from_dict(fld, is_custom_field=False, source_file=rel_json)
        if fmeta is None:
            continue
        fields.append(fmeta)
        if fmeta.fieldtype == "Link" and fmeta.options:
            link_fields[fmeta.fieldname] = fmeta.options
        elif fmeta.fieldtype in ("Table", "Table MultiSelect") and fmeta.options:
            child_tables[fmeta.fieldname] = fmeta.options

    perms: list[DocTypePermMeta] = []
    for perm in raw.get("permissions", []) or []:
        if not isinstance(perm, dict):
            continue
        perms.append(
            DocTypePermMeta(
                role=str(perm.get("role", "") or "").strip(),
                read=int(perm.get("read", 0) or 0),
                write=int(perm.get("write", 0) or 0),
                create=int(perm.get("create", 0) or 0),
                delete=int(perm.get("delete", 0) or 0),
                submit=int(perm.get("submit", 0) or 0),
                cancel=int(perm.get("cancel", 0) or 0),
                amend=int(perm.get("amend", 0) or 0),
                if_owner=int(perm.get("if_owner", 0) or 0),
                permlevel=int(perm.get("permlevel", 0) or 0),
            )
        )

    ctrl_py = fpath.with_suffix(".py")
    ctrl_rel = _safe_rel_path(ctrl_py, app_root) if ctrl_py.is_file() else ""
    ctrl_dotted = ""
    if ctrl_rel:
        mod = ctrl_rel.removesuffix(".py").replace("/", ".")
        ctrl_dotted = f"{mod}.{_doctype_to_class_name(name)}"

    return DocTypeMeta(
        name=name,
        app=app_name,
        module=str(raw.get("module", "") or "").strip(),
        istable=bool(raw.get("istable", 0)),
        issingle=bool(raw.get("issingle", 0)),
        is_submittable=bool(raw.get("is_submittable", 0)),
        json_path=rel_json,
        controller_rel_path=ctrl_rel,
        controller_file=str(ctrl_py) if ctrl_rel else "",
        controller_dotted=ctrl_dotted,
        autoname=str(raw.get("autoname", "") or "").strip(),
        fields=fields,
        child_tables=child_tables,
        link_fields=link_fields,
        permissions=perms,
    )


def _materialize_controller_path(meta: DocTypeMeta, app_root: Path) -> None:
    if meta.controller_rel_path:
        candidate = app_root / meta.controller_rel_path
        if candidate.is_file():
            meta.controller_file = str(candidate)


def _detect_app_name(root: Path) -> str:
    """Detect Frappe app package name from `hooks.py` location or `pyproject.toml`."""
    pyproj = root / "pyproject.toml"
    if pyproj.is_file():
        try:
            text = pyproj.read_text(encoding="utf-8", errors="replace")
            m = re.search(r'^\s*name\s*=\s*["\']([A-Za-z0-9_-]+)["\']', text, re.MULTILINE)
            if m:
                candidate = m.group(1).replace("-", "_")
                if (root / candidate / "hooks.py").is_file():
                    return candidate
        except OSError:
            pass
    for child in sorted(root.iterdir()):
        if child.is_dir() and child.name not in _SKIP_DIRS and (child / "hooks.py").is_file():
            return child.name
    return ""


def _find_hooks_file(root: Path, app_name: str) -> Path | None:
    if app_name and (root / app_name / "hooks.py").is_file():
        return root / app_name / "hooks.py"
    if (root / "hooks.py").is_file():
        return root / "hooks.py"
    for child in sorted(root.iterdir()):
        if child.is_dir() and child.name not in _SKIP_DIRS and (child / "hooks.py").is_file():
            return child / "hooks.py"
    return None


def _is_valid_app_dir(path: Path, app_name: str) -> bool:
    if not path.is_dir():
        return False
    return (
        (path / app_name / "hooks.py").is_file()
        or (path / "hooks.py").is_file()
        or (path / app_name / "__init__.py").is_file()
    )


def _collect_declared_required_apps(root: Path, hooks: HookBindings) -> list[str]:
    import tomllib

    reqs: list[str] = []
    seen: set[str] = set()

    def _add_req(name: str) -> None:
        norm = name.strip().lower().replace("-", "_")
        if norm and norm not in seen:
            seen.add(norm)
            reqs.append(norm)

    for app_name in hooks.required_apps:
        _add_req(app_name)

    pyproj = root / "pyproject.toml"
    if pyproj.is_file():
        try:
            text = pyproj.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        if text:
            try:
                data = tomllib.loads(text)
            except tomllib.TOMLDecodeError:
                data = {}
            if isinstance(data, dict):
                bench_deps = data.get("tool", {}).get("bench", {}).get("frappe-dependencies", {})
                if isinstance(bench_deps, dict):
                    for dep_name in bench_deps:
                        if isinstance(dep_name, str):
                            _add_req(dep_name)
                elif isinstance(bench_deps, list):
                    for item in bench_deps:
                        if isinstance(item, str):
                            pkg = re.split(r"[<>=!~;\[\s]", item, maxsplit=1)[0]
                            _add_req(pkg)

                project_deps = data.get("project", {}).get("dependencies", [])
                if isinstance(project_deps, list):
                    for item in project_deps:
                        if not isinstance(item, str):
                            continue
                        pkg = re.split(r"[<>=!~;\[\s]", item, maxsplit=1)[0]
                        norm = pkg.strip().lower().replace("-", "_")
                        if norm in STANDARD_APP_REPOS:
                            _add_req(norm)

            if not isinstance(data, dict) or not data:
                for std in STANDARD_APP_REPOS:
                    escaped = re.escape(std).replace("_", "[-_]")
                    if re.search(rf'["\']{escaped}(?:[<>=!~;\[\s].*)?["\']', text, re.I):
                        _add_req(std)
    return reqs


def _git_head_sha(root: Path) -> str:
    if not (root / ".git").exists():
        return ""
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            shell=False,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def _populate_bindings_from_env(
    tree: ast.Module,
    env: dict[str, Any],
    bindings: HookBindings,
) -> None:
    """Populate HookBindings from post-loop evaluated module dict while retaining AST line hints."""
    ast_nodes: dict[str, tuple[int, ast.AST]] = {}
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            ast_nodes[stmt.targets[0].id] = (stmt.lineno, stmt.value)

    req = env.get("required_apps")
    if isinstance(req, (list, tuple)):
        bindings.required_apps = [str(x).strip() for x in req if isinstance(x, str) and x.strip()]

    de = env.get("doc_events")
    if isinstance(de, dict):
        ln, node = ast_nodes.get("doc_events", (1, tree))
        _extract_doc_events(node, de, bindings, default_line=ln)

    for var in _HOOK_DICT_STR_VARS:
        val = env.get(var)
        if isinstance(val, dict):
            ln, node = ast_nodes.get(var, (1, tree))
            _extract_str_dict(
                node, val, var, getattr(bindings, var), bindings.hook_locations, default_line=ln
            )

    for var in _HOOK_DICT_LIST_VARS:
        val = env.get(var)
        if not isinstance(val, dict):
            continue
        ln, node = ast_nodes.get(var, (1, tree))
        if var == "doctype_js":
            _extract_list_dict(
                node, val, var, bindings.doctype_js_files, bindings.hook_locations, default_line=ln
            )
            for dt, paths in bindings.doctype_js_files.items():
                if paths:
                    bindings.doctype_js[dt] = paths[0]
        elif var == "doctype_list_js":
            _extract_list_dict(
                node,
                val,
                var,
                bindings.doctype_list_js_files,
                bindings.hook_locations,
                default_line=ln,
            )
            for dt, paths in bindings.doctype_list_js_files.items():
                if paths:
                    bindings.doctype_list_js[dt] = paths[0]
        else:
            _extract_list_dict(
                node,
                val,
                var,
                getattr(bindings, var) if hasattr(bindings, var) else {},
                bindings.hook_locations,
                flatten_nested_dicts=(var == "scheduler_events"),
                default_line=ln,
            )

    for var in ("after_install", "after_migrate"):
        val = env.get(var)
        if val is None:
            continue
        items = (
            [val]
            if isinstance(val, str)
            else ([x for x in val if isinstance(x, str)] if isinstance(val, (list, tuple)) else [])
        )
        setattr(bindings, var, items)
        ln = ast_nodes.get(var, (1, tree))[0]
        for item in items:
            bindings.hook_locations[f"{var}:{item}"] = ln

    fx_val = env.get("fixtures")
    if isinstance(fx_val, (list, tuple)):
        fx: list[str] = []
        for item in fx_val:
            if isinstance(item, str) and item.strip():
                fx.append(item.strip())
            elif isinstance(item, dict):
                dt = str(item.get("dt") or item.get("doctype") or "").strip()
                if dt:
                    fx.append(dt)
        bindings.fixtures = fx


def _extract_doc_events(
    node: ast.AST,
    val: dict[Any, Any],
    bindings: HookBindings,
    *,
    default_line: int = 1,
) -> None:
    line_map = _dict_key_lines(node)
    for dt, events in val.items():
        if not isinstance(dt, str) or not isinstance(events, dict):
            continue
        dt_bucket = bindings.doc_events.setdefault(dt, {})
        dt_line = line_map.get(dt, default_line)
        for ev_name, handlers in events.items():
            if not isinstance(ev_name, str):
                continue
            handler_list = (
                [handlers]
                if isinstance(handlers, str)
                else [h for h in handlers if isinstance(h, str)]
                if isinstance(handlers, (list, tuple))
                else []
            )
            dt_bucket.setdefault(ev_name, []).extend(handler_list)
            for h in handler_list:
                bindings.hook_locations[f"doc_events:{dt}:{ev_name}:{h}"] = dt_line


def _extract_str_dict(
    node: ast.AST,
    val: dict[Any, Any],
    kind: str,
    dest: dict[str, str],
    locations: dict[str, int],
    *,
    default_line: int = 1,
) -> None:
    line_map = _dict_key_lines(node)
    for k, v in val.items():
        if isinstance(k, str) and isinstance(v, str):
            dest[k] = v
            locations[f"{kind}:{k}:{v}"] = line_map.get(k, default_line)


def _extract_list_dict(
    node: ast.AST,
    val: dict[Any, Any],
    kind: str,
    dest: dict[str, list[str]],
    locations: dict[str, int],
    *,
    flatten_nested_dicts: bool = False,
    default_line: int = 1,
) -> None:
    line_map = _dict_key_lines(node)
    for k, v in val.items():
        if not isinstance(k, str):
            continue
        if flatten_nested_dicts and isinstance(v, dict):
            ln = line_map.get(k, default_line)
            for sub_k, sub_v in v.items():
                sub_items = (
                    [sub_v]
                    if isinstance(sub_v, str)
                    else [x for x in sub_v if isinstance(x, str)]
                    if isinstance(sub_v, (list, tuple))
                    else []
                )
                if sub_items:
                    bucket_key = f"{k}:{sub_k}"
                    dest[bucket_key] = sub_items
                    for item in sub_items:
                        locations[f"{kind}:{bucket_key}:{item}"] = ln
            continue
        items = (
            [v]
            if isinstance(v, str)
            else [x for x in v if isinstance(x, str)]
            if isinstance(v, (list, tuple))
            else []
        )
        if items:
            dest[k] = items
            ln = line_map.get(k, default_line)
            for item in items:
                locations[f"{kind}:{k}:{item}"] = ln


def _dict_key_lines(node: ast.AST) -> dict[str, int]:
    lines: dict[str, int] = {}
    if isinstance(node, ast.Dict):
        for k in node.keys:
            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                lines[k.value] = k.lineno
    return lines


def _eval_ast_literal(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.List):
        return [_eval_ast_literal(elt, env) for elt in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_ast_literal(elt, env) for elt in node.elts)
    if isinstance(node, ast.Set):
        return [_eval_ast_literal(elt, env) for elt in node.elts]
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k, v in zip(node.keys, node.values, strict=True):
            if k is None:
                spread = _eval_ast_literal(v, env)
                if isinstance(spread, dict):
                    out.update(spread)
                continue
            kv = _eval_ast_literal(k, env)
            if kv is not None:
                try:
                    out[kv] = _eval_ast_literal(v, env)
                except TypeError:
                    pass
        return out
    return None


def _normalize_dashboard_dict(raw: dict[Any, Any]) -> dict[str, Any]:
    internal = [str(x) for x in raw.get("internal_links", []) or [] if isinstance(x, str)]
    non_std: dict[str, list[str]] = {}
    raw_non_std = raw.get("non_standard_fieldnames") or {}
    if isinstance(raw_non_std, dict):
        for k, v in raw_non_std.items():
            if isinstance(k, str) and isinstance(v, str):
                non_std[k] = [v]
            elif isinstance(k, str) and isinstance(v, (list, tuple)):
                non_std[k] = [str(x) for x in v if isinstance(x, str)]
    txns: list[dict[str, Any]] = []
    for entry in raw.get("transactions", []) or []:
        if isinstance(entry, dict):
            txns.append(
                {
                    "label": str(entry.get("label", "") or ""),
                    "items": [str(x) for x in entry.get("items", []) or [] if isinstance(x, str)],
                }
            )
    return {
        "fieldname": str(raw.get("fieldname", "") or ""),
        "internal_links": internal,
        "non_standard_fieldnames": non_std,
        "transactions": txns,
    }


def _find_symbol_node(
    tree: ast.Module,
    class_name: str,
    symbol_name: str,
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    for node in tree.body:
        if class_name:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for item in node.body:
                    if (
                        isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and item.name == symbol_name
                    ):
                        return item
        else:
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == symbol_name
            ):
                return node
    return None


def _build_symbol_location(
    *,
    dotted: str,
    app: str,
    file_path: Path,
    rel_path: str,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    class_name: str,
) -> SymbolLocation:
    args = fn_node.args
    params = [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    calls_super = False
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            recv = sub.func.value
            if (
                isinstance(recv, ast.Call)
                and isinstance(recv.func, ast.Name)
                and recv.func.id == "super"
                and sub.func.attr == fn_node.name
            ):
                calls_super = True
                break
    return SymbolLocation(
        dotted_path=dotted,
        app=app,
        file_path=str(file_path),
        rel_path=rel_path,
        symbol_name=fn_node.name,
        class_name=class_name,
        line_start=fn_node.lineno,
        line_end=getattr(fn_node, "end_lineno", fn_node.lineno) or fn_node.lineno,
        signature_params=params,
        has_varargs=args.vararg is not None,
        has_varkw=args.kwarg is not None,
        calls_super=calls_super,
    )


def _extract_class_import_map(tree: ast.Module, mod_dotted: str) -> dict[str, str]:
    """Map imported/local class or module aliases inside a Python file to dotted paths."""
    mapping: dict[str, str] = {}
    mod_parts = mod_dotted.split(".")
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            mapping[node.name] = f"{mod_dotted}.{node.name}"
        elif isinstance(node, ast.ImportFrom):
            base_mod = node.module or ""
            if node.level > 0:
                prefix_parts = mod_parts[: max(0, len(mod_parts) - node.level)]
                base_mod = ".".join([*prefix_parts, *(base_mod.split(".") if base_mod else [])])
            for alias in node.names:
                key = alias.asname or alias.name
                mapping[key] = f"{base_mod}.{alias.name}" if base_mod else alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                key = alias.asname or alias.name.split(".", 1)[0]
                mapping[key] = alias.name if alias.asname else alias.name.split(".", 1)[0]
    return mapping


def _resolve_base_expr_dotted(expr: ast.AST, imports: dict[str, str]) -> str:
    if isinstance(expr, ast.Name):
        return imports.get(expr.id, "")
    if isinstance(expr, ast.Attribute):
        parts: list[str] = [expr.attr]
        cur: ast.AST = expr.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            parts.reverse()
            head = parts[0]
            if head in imports:
                return ".".join([imports[head], *parts[1:]])
    return ""


def _doctype_to_class_name(name: str) -> str:
    return "".join(part for part in re.split(r"[^A-Za-z0-9]+", name) if part)


def _snake_to_title(text: str) -> str:
    return " ".join(part.capitalize() for part in text.split("_") if part)


def _safe_rel_path(path: Path, root: Path | None) -> str:
    if root is None:
        return str(path)
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)
