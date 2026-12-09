"""4-channel Frappe field-level lineage, field spec, property override, and hooks.py analyzer."""

from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from indexer.asset_filter import is_minified_or_built_asset
from indexer.frappe_deps import DependencyAppIndex, DocTypeFieldMeta, DocTypeMeta, HookBindings
from indexer.frappe_js_lineage import FrappeJsLineageExtractor
from indexer.frappe_static_eval import FrappeStaticEvaluator
from indexer.permission_auditor import _is_test_path

_LAYOUT_FIELDTYPES: frozenset[str] = frozenset(
    {"Section Break", "Column Break", "Tab Break", "HTML", "Fold", "Heading"}
)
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
_MAX_FILE_BYTES = 512 * 1024


@dataclass(slots=True)
class FieldMovement:
    """Single cross-document field carry across Python, JS, JSON fetch_from, or Scheduler."""

    source_doctype: str
    source_field: str
    target_doctype: str
    target_field: str
    mechanism: str
    hook_or_trigger: str
    source_fieldtype: str = ""
    target_fieldtype: str = ""
    file_path: str = ""
    line: int = 1
    transform_hint: str = ""
    origin_app: str = ""
    is_custom_app: bool = True


def build_child_owner_map(
    dep_index: DependencyAppIndex,
    *,
    dormant_names: set[str] | frozenset[str] = frozenset(),
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Infer parent<->child ownership across all Table/Table MultiSelect fields."""
    parents_by_child: dict[str, list[str]] = {}
    parent_to_children: dict[str, list[str]] = {}

    for p_name, p_meta in sorted(dep_index.doctypes.items()):
        if p_meta.istable or p_name in dormant_names or not p_meta.child_tables:
            continue
        seen_c: list[str] = []
        for c_name in p_meta.child_tables.values():
            if c_name and c_name != p_name and c_name not in seen_c:
                seen_c.append(c_name)
                parents_by_child.setdefault(c_name, [])
                if p_name not in parents_by_child[c_name]:
                    parents_by_child[c_name].append(p_name)
        if seen_c:
            parent_to_children[p_name] = seen_c

    child_to_parent: dict[str, str] = {}
    for c_name, owners in parents_by_child.items():
        if len(owners) == 1:
            child_to_parent[c_name] = owners[0]
            continue
        # Disambiguate standard named sub-tables like `Quotation Item` -> `Quotation`
        c_low = c_name.lower()
        prefix_hits = [
            p for p in owners if c_low.startswith(f"{p.lower()} ") or c_low.startswith(p.lower())
        ]
        if len(prefix_hits) == 1:
            child_to_parent[c_name] = prefix_hits[0]
        elif prefix_hits:
            child_to_parent[c_name] = max(prefix_hits, key=len)
    return child_to_parent, parent_to_children


@dataclass(slots=True)
class FieldPropertyOverride:
    """Property Setter, JS set_df_property/set_query, or dynamic depends_on override."""

    doctype: str
    fieldname: str
    property_name: str
    base_value: str
    override_value: str
    source_kind: str
    hook_or_trigger: str
    file_path: str = ""
    line: int = 1
    condition: str = ""


@dataclass(slots=True)
class DocTypeFieldSpec:
    """Full Frappe field specification attached to a DocType."""

    doctype: str
    fieldname: str
    fieldtype: str
    options: str = ""
    reqd: bool = False
    read_only: bool = False
    hidden: bool = False
    allow_on_submit: bool = False
    unique: bool = False
    is_custom: bool = False
    fetch_from: str = ""
    fetch_if_empty: bool = False
    depends_on: str = ""
    mandatory_depends_on: str = ""
    read_only_depends_on: str = ""
    default: str = ""
    permlevel: int = 0
    source_file: str = ""


@dataclass(slots=True)
class FieldLineageBundle:
    """Aggregated output of 4-channel field lineage extraction."""

    field_movements: list[FieldMovement]
    field_overrides: list[FieldPropertyOverride]
    doctype_field_specs: dict[str, list[DocTypeFieldSpec]]
    hooks_overview: dict[str, Any]


class FieldLineageExtractor:
    """Extracts field-level movements, field specs, overrides, and hooks.py wiring."""

    def __init__(
        self,
        repo_root: Path,
        dep_index: DependencyAppIndex,
        custom_app_names: list[str],
        touched_doctypes: set[str],
        standard_transitions: list[dict[str, Any]] | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.dep_index = dep_index
        self.custom_app_names = custom_app_names
        self.touched_doctypes = set(touched_doctypes)
        self.standard_transitions = list(standard_transitions or ())
        self.app_roots: dict[str, Path] = {a.name: Path(a.root) for a in dep_index.apps}
        self._current_origin_app = custom_app_names[0] if custom_app_names else ""
        self._current_is_custom = True
        self._field_lookup: dict[tuple[str, str], DocTypeFieldMeta] = {}
        for dt_name, meta in dep_index.doctypes.items():
            for fld in meta.fields:
                self._field_lookup[(dt_name, fld.fieldname)] = fld

    def extract(self) -> FieldLineageBundle:
        """Run all 4 extraction channels plus targeted dependency mappers."""
        hooks_overview = build_hooks_overview(self.dep_index, self.custom_app_names)
        movements: list[FieldMovement] = []
        overrides: list[FieldPropertyOverride] = []

        self._extract_json_fetch_movements(movements)
        self._extract_python_field_movements(movements)
        self._extract_dependency_python_movements(movements)
        self._extract_js_movements_and_overrides(movements, overrides)
        self._collect_property_setters_and_dynamic_overrides(overrides)

        # Include any DocTypes (and parent owners of child DocTypes) discovered in movements
        child_to_parent, parent_to_children = build_child_owner_map(self.dep_index)
        for mv in movements:
            for dt in (mv.source_doctype, mv.target_doctype):
                if dt:
                    self.touched_doctypes.add(dt)
                    if dt in child_to_parent:
                        self.touched_doctypes.add(child_to_parent[dt])
        for dt_name in list(self.touched_doctypes):
            for child_dt in parent_to_children.get(dt_name, []):
                self.touched_doctypes.add(child_dt)

        specs = self._collect_field_specs()
        return FieldLineageBundle(
            field_movements=_dedupe_movements(movements),
            field_overrides=_dedupe_overrides(overrides),
            doctype_field_specs=specs,
            hooks_overview=hooks_overview,
        )

    def _field_type_label(self, doctype: str, fieldname: str) -> str:
        meta = self._field_lookup.get((doctype, fieldname))
        if meta is None:
            return "Data" if fieldname == "name" else ""
        if meta.fieldtype in ("Link", "Table", "Table MultiSelect") and meta.options:
            return f"{meta.fieldtype} -> {meta.options}"
        return meta.fieldtype

    def _extract_json_fetch_movements(self, out: list[FieldMovement]) -> None:
        child_to_parent, _ = build_child_owner_map(self.dep_index)
        for dt_name, meta in sorted(self.dep_index.doctypes.items()):
            is_custom_dt = meta.app in self.custom_app_names
            in_scope = (
                is_custom_dt
                or dt_name in self.touched_doctypes
                or child_to_parent.get(dt_name, "") in self.touched_doctypes
            )
            for fld in meta.fields:
                if not fld.fetch_from or "." not in fld.fetch_from:
                    continue
                if not in_scope and not fld.is_custom_field:
                    continue
                link_field, remote_field = [p.strip() for p in fld.fetch_from.split(".", 1)]
                if not (link_field and remote_field):
                    continue
                remote_dt = _resolve_link_target(meta, link_field)
                if not remote_dt or remote_dt == dt_name:
                    continue
                trigger = (
                    (
                        "Custom Field (Python)"
                        if fld.source_file.endswith(".py")
                        else "Custom Field JSON"
                    )
                    if fld.is_custom_field
                    else f"{meta.app or 'Standard'} DocType JSON"
                )
                out.append(
                    FieldMovement(
                        source_doctype=remote_dt,
                        source_field=remote_field,
                        target_doctype=dt_name,
                        target_field=fld.fieldname,
                        mechanism="fetch_from",
                        hook_or_trigger=trigger,
                        source_fieldtype=self._field_type_label(remote_dt, remote_field),
                        target_fieldtype=self._field_type_label(dt_name, fld.fieldname),
                        file_path=fld.source_file or meta.json_path,
                        line=1,
                        transform_hint="fetch_if_empty" if fld.fetch_if_empty else "",
                        origin_app=(
                            self.custom_app_names[0]
                            if (fld.is_custom_field and self.custom_app_names)
                            else meta.app
                        ),
                        is_custom_app=is_custom_dt or fld.is_custom_field,
                    )
                )

    def _build_python_trigger_map(
        self,
    ) -> tuple[
        dict[tuple[str, str], list[tuple[str, str]]],
        dict[str, tuple[str, str]],
        dict[str, str],
    ]:
        """Map `(rel_path, symbol)` -> list of `(owner_doctype, trigger_label)` from hooks.py."""
        sym_map: dict[tuple[str, str], list[tuple[str, str]]] = {}
        file_cls_map: dict[str, tuple[str, str]] = {}
        helper_cls_to_dt: dict[str, str] = {}

        for dt_name, meta in self.dep_index.doctypes.items():
            if meta.app in self.custom_app_names and meta.controller_file:
                ctrl_path = Path(meta.controller_file)
                rel = self._rel(ctrl_path)
                file_cls_map[rel] = (dt_name, f"Controller['{dt_name}']")
                ctrl_tree = _parse_py(ctrl_path)
                if ctrl_tree is not None:
                    for sub in ast.walk(ctrl_tree):
                        if (
                            isinstance(sub, ast.Call)
                            and sub.args
                            and isinstance(sub.args[0], ast.Name)
                            and sub.args[0].id == "self"
                        ):
                            short_c = _dotted(sub.func).rsplit(".", 1)[-1]
                            if short_c and short_c[0].isupper():
                                helper_cls_to_dt.setdefault(short_c, dt_name)

        for app_name in self.custom_app_names:
            hb = self.dep_index.hooks_by_app.get(app_name)
            if hb is None:
                continue
            for dt_name, ev_map in hb.doc_events.items():
                if dt_name == "*":
                    continue
                for ev_name, handlers in ev_map.items():
                    for dotted in handlers:
                        loc = self._resolve_dotted_file(dotted)
                        if loc:
                            entry = (dt_name, f"doc_events['{dt_name}'].{ev_name}")
                            bucket = sym_map.setdefault(loc, [])
                            if entry not in bucket:
                                bucket.append(entry)
            for dt_name, dotted in hb.override_doctype_class.items():
                loc = self._resolve_dotted_file(dotted)
                if loc:
                    file_cls_map[loc[0]] = (dt_name, f"override_doctype_class['{dt_name}']")
            for dt_name, dotted_list in hb.extend_doctype_class.items():
                for dotted in dotted_list:
                    loc = self._resolve_dotted_file(dotted)
                    if loc:
                        file_cls_map[loc[0]] = (dt_name, f"extend_doctype_class['{dt_name}']")
            for orig, dotted in hb.override_whitelisted_methods.items():
                loc = self._resolve_dotted_file(dotted)
                if loc:
                    short_orig = orig.rsplit(".", 1)[-1]
                    bucket = sym_map.setdefault(loc, [])
                    entry = ("", f"override_whitelisted_methods['{short_orig}']")
                    if entry not in bucket:
                        bucket.append(entry)
            for freq, handlers in hb.scheduler_events.items():
                for dotted in handlers:
                    loc = self._resolve_dotted_file(dotted)
                    if loc:
                        bucket = sym_map.setdefault(loc, [])
                        entry = ("Settings & Scheduler", f"scheduler_events['{freq}']")
                        if entry not in bucket:
                            bucket.append(entry)
        return sym_map, file_cls_map, helper_cls_to_dt

    def _extract_python_field_movements(self, out: list[FieldMovement]) -> None:
        sym_map, file_cls_map, helper_cls_to_dt = self._build_python_trigger_map()
        for app_name in self.custom_app_names:
            self._current_origin_app = app_name
            self._current_is_custom = True
            app_root = self.app_roots.get(app_name)
            if app_root is None:
                continue
            evaluator = FrappeStaticEvaluator(app_root=app_root, app_name=app_name)
            for py_path in _iter_app_files(app_root, ".py"):
                tree = _parse_py(py_path)
                if tree is None:
                    continue
                rel = self._rel(py_path)
                mod_consts = evaluator.evaluate_module(tree)
                mod_funcs = {
                    n.name: n
                    for n in tree.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                }
                self._extract_config_loop_carries(
                    mod_consts=mod_consts,
                    mod_funcs=mod_funcs,
                    sym_map=sym_map,
                    rel=rel,
                    out=out,
                )

                # Propagate caller `owner_dt` to 1-hop intra-module helpers (e.g. lead.py helpers).
                helper_owner_hints: dict[str, tuple[str, str]] = {}
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        bindings = sym_map.get((rel, node.name), [])
                        for owner_dt, trigger in bindings:
                            if owner_dt:
                                for call in ast.walk(node):
                                    if (
                                        isinstance(call, ast.Call)
                                        and isinstance(call.func, ast.Name)
                                        and call.func.id in mod_funcs
                                    ):
                                        helper_owner_hints.setdefault(
                                            call.func.id, (owner_dt, trigger)
                                        )

                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        bindings = sym_map.get((rel, node.name), [])
                        if not bindings:
                            if _is_whitelisted(node):
                                bindings = [("", f"@frappe.whitelist {node.name}")]
                            elif node.name in helper_owner_hints:
                                bindings = [helper_owner_hints[node.name]]
                            else:
                                bindings = [file_cls_map.get(rel, ("", f"python:{node.name}"))]
                        for owner_dt, trigger in bindings:
                            self._trace_python_function(
                                node,
                                rel=rel,
                                owner_dt=owner_dt,
                                trigger=trigger,
                                mod_funcs=mod_funcs,
                                mod_consts=mod_consts,
                                out=out,
                            )
                    elif isinstance(node, ast.ClassDef):
                        cls_owner, cls_trigger = file_cls_map.get(rel, ("", ""))
                        if not cls_owner and node.name in helper_cls_to_dt:
                            cls_owner = helper_cls_to_dt[node.name]
                            cls_trigger = f"Controller['{cls_owner}']"
                        if not cls_owner:
                            cls_owner = _guess_doctype_from_class(node.name, self.dep_index)
                            cls_trigger = f"Controller['{cls_owner}']" if cls_owner else node.name
                        for item in node.body:
                            if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                continue
                            tr = (
                                f"@frappe.whitelist {item.name}"
                                if _is_whitelisted(item)
                                else cls_trigger
                            )
                            self._trace_python_function(
                                item,
                                rel=rel,
                                owner_dt=cls_owner,
                                trigger=tr,
                                mod_funcs=mod_funcs,
                                mod_consts=mod_consts,
                                out=out,
                            )

    def _trace_python_function(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        rel: str,
        owner_dt: str,
        trigger: str,
        mod_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        mod_consts: dict[str, Any] | None = None,
        out: list[FieldMovement],
        extra_var_types: dict[str, str] | None = None,
    ) -> None:
        var_types: dict[str, str] = dict(extra_var_types or {})
        if owner_dt and owner_dt != "*":
            var_types.setdefault("self", owner_dt)
            var_types.setdefault("doc", owner_dt)
            if fn.args.args:
                first_arg = fn.args.args[0].arg
                if first_arg in ("self", "doc", "source", "source_doc"):
                    var_types[first_arg] = owner_dt

        local_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = dict(mod_funcs)
        for stmt in ast.walk(fn):
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt is not fn:
                local_funcs[stmt.name] = stmt

        local_dicts = _collect_fn_dicts(fn, mod_consts or {})
        local_seqs: dict[str, Any] = dict(mod_consts or {})
        var_field_origins: dict[str, tuple[str, str]] = {}
        loop_str_vars: dict[str, str] = {}

        self._inspect_python_block(
            fn.body,
            rel=rel,
            trigger=trigger,
            var_types=var_types,
            var_field_origins=var_field_origins,
            loop_str_vars=loop_str_vars,
            local_dicts=local_dicts,
            local_seqs=local_seqs,
            local_funcs=local_funcs,
            mod_consts=mod_consts or {},
            out=out,
        )

    def _inspect_python_block(
        self,
        stmts: list[ast.stmt],
        *,
        rel: str,
        trigger: str,
        var_types: dict[str, str],
        var_field_origins: dict[str, tuple[str, str]],
        loop_str_vars: dict[str, str],
        local_dicts: dict[str, Any],
        local_seqs: dict[str, Any],
        local_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        mod_consts: dict[str, Any],
        out: list[FieldMovement],
    ) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.For):
                if isinstance(stmt.target, ast.Name) and isinstance(stmt.iter, ast.Name):
                    seq = local_seqs.get(stmt.iter.id)
                    if isinstance(seq, (list, tuple)) and all(isinstance(x, str) for x in seq):
                        for item in seq[:25]:
                            loop_str_vars[stmt.target.id] = item
                            self._inspect_python_block(
                                stmt.body,
                                rel=rel,
                                trigger=trigger,
                                var_types=var_types,
                                var_field_origins=var_field_origins,
                                loop_str_vars=loop_str_vars,
                                local_dicts=local_dicts,
                                local_seqs=local_seqs,
                                local_funcs=local_funcs,
                                mod_consts=mod_consts,
                                out=out,
                            )
                        loop_str_vars.pop(stmt.target.id, None)
                        continue
                self._inspect_python_block(
                    stmt.body,
                    rel=rel,
                    trigger=trigger,
                    var_types=var_types,
                    var_field_origins=var_field_origins,
                    loop_str_vars=loop_str_vars,
                    local_dicts=local_dicts,
                    local_seqs=local_seqs,
                    local_funcs=local_funcs,
                    mod_consts=mod_consts,
                    out=out,
                )
                self._inspect_python_block(
                    stmt.orelse,
                    rel=rel,
                    trigger=trigger,
                    var_types=var_types,
                    var_field_origins=var_field_origins,
                    loop_str_vars=loop_str_vars,
                    local_dicts=local_dicts,
                    local_seqs=local_seqs,
                    local_funcs=local_funcs,
                    mod_consts=mod_consts,
                    out=out,
                )
                continue
            if isinstance(stmt, ast.If):
                self._inspect_python_block(
                    stmt.body,
                    rel=rel,
                    trigger=trigger,
                    var_types=var_types,
                    var_field_origins=var_field_origins,
                    loop_str_vars=loop_str_vars,
                    local_dicts=local_dicts,
                    local_seqs=local_seqs,
                    local_funcs=local_funcs,
                    mod_consts=mod_consts,
                    out=out,
                )
                self._inspect_python_block(
                    stmt.orelse,
                    rel=rel,
                    trigger=trigger,
                    var_types=var_types,
                    var_field_origins=var_field_origins,
                    loop_str_vars=loop_str_vars,
                    local_dicts=local_dicts,
                    local_seqs=local_seqs,
                    local_funcs=local_funcs,
                    mod_consts=mod_consts,
                    out=out,
                )
                continue
            if isinstance(stmt, ast.With):
                self._inspect_python_block(
                    stmt.body,
                    rel=rel,
                    trigger=trigger,
                    var_types=var_types,
                    var_field_origins=var_field_origins,
                    loop_str_vars=loop_str_vars,
                    local_dicts=local_dicts,
                    local_seqs=local_seqs,
                    local_funcs=local_funcs,
                    mod_consts=mod_consts,
                    out=out,
                )
                continue
            if isinstance(stmt, ast.Try):
                self._inspect_python_block(
                    stmt.body,
                    rel=rel,
                    trigger=trigger,
                    var_types=var_types,
                    var_field_origins=var_field_origins,
                    loop_str_vars=loop_str_vars,
                    local_dicts=local_dicts,
                    local_seqs=local_seqs,
                    local_funcs=local_funcs,
                    mod_consts=mod_consts,
                    out=out,
                )
                for h in stmt.handlers:
                    self._inspect_python_block(
                        h.body,
                        rel=rel,
                        trigger=trigger,
                        var_types=var_types,
                        var_field_origins=var_field_origins,
                        loop_str_vars=loop_str_vars,
                        local_dicts=local_dicts,
                        local_seqs=local_seqs,
                        local_funcs=local_funcs,
                        mod_consts=mod_consts,
                        out=out,
                    )
                self._inspect_python_block(
                    stmt.orelse,
                    rel=rel,
                    trigger=trigger,
                    var_types=var_types,
                    var_field_origins=var_field_origins,
                    loop_str_vars=loop_str_vars,
                    local_dicts=local_dicts,
                    local_seqs=local_seqs,
                    local_funcs=local_funcs,
                    mod_consts=mod_consts,
                    out=out,
                )
                self._inspect_python_block(
                    stmt.finalbody,
                    rel=rel,
                    trigger=trigger,
                    var_types=var_types,
                    var_field_origins=var_field_origins,
                    loop_str_vars=loop_str_vars,
                    local_dicts=local_dicts,
                    local_seqs=local_seqs,
                    local_funcs=local_funcs,
                    mod_consts=mod_consts,
                    out=out,
                )
                continue
            self._inspect_python_stmt(
                stmt,
                rel,
                trigger,
                var_types,
                var_field_origins,
                loop_str_vars,
                local_dicts,
                local_seqs,
                local_funcs,
                mod_consts,
                out,
            )

    def _inspect_python_stmt(
        self,
        stmt: ast.stmt,
        rel: str,
        trigger: str,
        var_types: dict[str, str],
        var_field_origins: dict[str, tuple[str, str]],
        loop_str_vars: dict[str, str],
        local_dicts: dict[str, Any],
        local_seqs: dict[str, Any],
        local_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        mod_consts: dict[str, Any],
        out: list[FieldMovement],
    ) -> None:
        if isinstance(stmt, ast.Assign):
            rhs = stmt.value
            inferred_dt = self._infer_doc_expr_type(rhs, var_types)
            inferred_field = _infer_single_source_ref(rhs, var_types, var_field_origins)
            if isinstance(rhs, ast.Call):
                self._inspect_python_call(
                    rhs,
                    rel,
                    trigger,
                    var_types,
                    var_field_origins,
                    loop_str_vars,
                    local_dicts,
                    local_funcs,
                    mod_consts,
                    out,
                )
            elif isinstance(rhs, (ast.Tuple, ast.List)) and all(
                isinstance(e, ast.Constant) and isinstance(e.value, str) for e in rhs.elts
            ):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        local_seqs[tgt.id] = [
                            e.value for e in rhs.elts if isinstance(e, ast.Constant)
                        ]

            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    if inferred_dt:
                        var_types[tgt.id] = inferred_dt
                    elif inferred_field is not None:
                        var_field_origins[tgt.id] = inferred_field
                elif isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name):
                    target_dt = var_types.get(tgt.value.id, "")
                    if target_dt:
                        self._emit_from_expr(
                            rhs,
                            target_dt=target_dt,
                            target_field=tgt.attr,
                            mechanism="doc_attr_assign",
                            trigger=trigger,
                            rel=rel,
                            line=getattr(stmt, "lineno", 1),
                            var_types=var_types,
                            var_field_origins=var_field_origins,
                            loop_str_vars=loop_str_vars,
                            out=out,
                        )
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            self._inspect_python_call(
                stmt.value,
                rel,
                trigger,
                var_types,
                var_field_origins,
                loop_str_vars,
                local_dicts,
                local_funcs,
                mod_consts,
                out,
            )
        elif isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Call):
            self._inspect_python_call(
                stmt.value,
                rel,
                trigger,
                var_types,
                var_field_origins,
                loop_str_vars,
                local_dicts,
                local_funcs,
                mod_consts,
                out,
            )

    def _inspect_python_call(
        self,
        call: ast.Call,
        rel: str,
        trigger: str,
        var_types: dict[str, str],
        var_field_origins: dict[str, tuple[str, str]],
        loop_str_vars: dict[str, str],
        local_dicts: dict[str, Any],
        local_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        mod_consts: dict[str, Any],
        out: list[FieldMovement],
    ) -> None:
        dotted = _dotted(call.func)
        short = dotted.rsplit(".", 1)[-1]
        line = getattr(call, "lineno", 1)

        # Pattern A: frappe.get_doc({"doctype": "TargetDT", ...})
        if short in ("get_doc", "new_doc") and call.args and isinstance(call.args[0], ast.Dict):
            target_dt = _dict_str_key(call.args[0], "doctype")
            if target_dt:
                self._emit_from_dict(
                    call.args[0],
                    target_dt=target_dt,
                    mechanism=f"frappe.{short}",
                    trigger=trigger,
                    rel=rel,
                    line=line,
                    var_types=var_types,
                    var_field_origins=var_field_origins,
                    loop_str_vars=loop_str_vars,
                    out=out,
                )
            return

        # Pattern B: get_mapped_doc(from_dt, name, table_maps, target_doc, postprocess)
        if short == "get_mapped_doc" and len(call.args) >= 3:
            self._inspect_get_mapped_doc(
                call=call,
                rel=rel,
                trigger=trigger,
                line=line,
                local_dicts=local_dicts,
                local_funcs=local_funcs,
                mod_consts=mod_consts,
                out=out,
            )
            return

        # Pattern C: frappe.db.set_value("TargetDT", name, "field" | {...}, val)
        if dotted.endswith("db.set_value") and len(call.args) >= 3:
            target_dt = _str_const(call.args[0])
            if not target_dt:
                return
            if isinstance(call.args[2], ast.Dict):
                self._emit_from_dict(
                    call.args[2],
                    target_dt=target_dt,
                    mechanism="frappe.db.set_value",
                    trigger=trigger,
                    rel=rel,
                    line=line,
                    var_types=var_types,
                    var_field_origins=var_field_origins,
                    loop_str_vars=loop_str_vars,
                    out=out,
                )
            elif len(call.args) >= 4:
                tf = _str_or_loop_var(call.args[2], loop_str_vars)
                if tf:
                    self._emit_from_expr(
                        call.args[3],
                        target_dt=target_dt,
                        target_field=tf,
                        mechanism="frappe.db.set_value",
                        trigger=trigger,
                        rel=rel,
                        line=line,
                        var_types=var_types,
                        var_field_origins=var_field_origins,
                        loop_str_vars=loop_str_vars,
                        out=out,
                    )
            return

        # Pattern D: target_var.db_set(...) / target_var.set(...) / target_var.append(...)
        if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
            recv_dt = var_types.get(call.func.value.id, "")
            if not recv_dt:
                return
            if short in ("db_set", "set") and call.args:
                if isinstance(call.args[0], ast.Dict):
                    self._emit_from_dict(
                        call.args[0],
                        target_dt=recv_dt,
                        mechanism=f"doc.{short}",
                        trigger=trigger,
                        rel=rel,
                        line=line,
                        var_types=var_types,
                        var_field_origins=var_field_origins,
                        loop_str_vars=loop_str_vars,
                        out=out,
                    )
                elif len(call.args) >= 2:
                    tf = _str_or_loop_var(call.args[0], loop_str_vars)
                    if tf:
                        self._emit_from_expr(
                            call.args[1],
                            target_dt=recv_dt,
                            target_field=tf,
                            mechanism=f"doc.{short}",
                            trigger=trigger,
                            rel=rel,
                            line=line,
                            var_types=var_types,
                            var_field_origins=var_field_origins,
                            loop_str_vars=loop_str_vars,
                            out=out,
                        )
            elif short == "append" and len(call.args) >= 2 and isinstance(call.args[1], ast.Dict):
                table_field = _str_const(call.args[0])
                recv_meta = self.dep_index.get_doctype(recv_dt)
                child_dt = recv_meta.child_tables.get(table_field, "") if recv_meta else ""
                if child_dt:
                    self._emit_from_dict(
                        call.args[1],
                        target_dt=child_dt,
                        mechanism="doc.append",
                        trigger=trigger,
                        rel=rel,
                        line=line,
                        var_types=var_types,
                        var_field_origins=var_field_origins,
                        loop_str_vars=loop_str_vars,
                        out=out,
                    )

    def _inspect_get_mapped_doc(
        self,
        *,
        call: ast.Call,
        rel: str,
        trigger: str,
        line: int,
        local_dicts: dict[str, Any],
        local_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        mod_consts: dict[str, Any],
        out: list[FieldMovement],
    ) -> None:
        src_dt = _str_const(call.args[0])
        if not src_dt:
            return
        table_maps_node = call.args[2]
        dst_primary = ""
        dst_primary_is_child = True
        table_pairs: list[tuple[str, str, str | None]] = []

        def _pick_dst_primary(cand_src: str, cand_dst: str) -> None:
            nonlocal dst_primary, dst_primary_is_child
            m_dst = self.dep_index.get_doctype(cand_dst)
            cand_is_child = bool(m_dst and m_dst.istable) or (
                cand_src != src_dt and cand_dst.endswith(" Item")
            )
            if not dst_primary or (dst_primary_is_child and not cand_is_child):
                dst_primary = cand_dst
                dst_primary_is_child = cand_is_child

        if isinstance(table_maps_node, ast.Dict):
            for k_node, v_node in zip(table_maps_node.keys, table_maps_node.values, strict=True):
                src_tbl = _str_const(k_node) or src_dt
                if not isinstance(v_node, ast.Dict):
                    continue
                dst_tbl = _dict_str_key(v_node, "doctype")
                if not dst_tbl:
                    continue
                _pick_dst_primary(src_tbl, dst_tbl)
                fmap_node = _dict_val_node(v_node, "field_map")
                fmap_val: Any = (
                    local_dicts.get(fmap_node.id) if isinstance(fmap_node, ast.Name) else None
                )
                self._emit_field_map(
                    fmap_node=fmap_node,
                    fmap_val=fmap_val,
                    src_tbl=src_tbl,
                    dst_tbl=dst_tbl,
                    trigger=trigger,
                    rel=rel,
                    line=getattr(k_node, "lineno", line),
                    out=out,
                )
                pp_node = _dict_val_node(v_node, "postprocess")
                pp_name = pp_node.id if isinstance(pp_node, ast.Name) else None
                table_pairs.append((src_tbl, dst_tbl, pp_name))
        elif isinstance(table_maps_node, ast.Name) and isinstance(
            local_dicts.get(table_maps_node.id), dict
        ):
            resolved_maps = local_dicts[table_maps_node.id]
            for src_tbl, spec in resolved_maps.items():
                if not isinstance(src_tbl, str) or not isinstance(spec, dict):
                    continue
                dst_tbl = str(spec.get("doctype") or "").strip()
                if not dst_tbl:
                    continue
                _pick_dst_primary(src_tbl, dst_tbl)
                self._emit_field_map(
                    fmap_node=None,
                    fmap_val=spec.get("field_map"),
                    src_tbl=src_tbl,
                    dst_tbl=dst_tbl,
                    trigger=trigger,
                    rel=rel,
                    line=line,
                    out=out,
                )
                pp_name = (
                    spec.get("postprocess") if isinstance(spec.get("postprocess"), str) else None
                )
                table_pairs.append((src_tbl, dst_tbl, pp_name))

        # Per-table `postprocess` callbacks (e.g. `"postprocess": update_item`).
        for src_tbl, dst_tbl, pp_name in table_pairs:
            if pp_name and pp_name in local_funcs:
                pp_fn = local_funcs[pp_name]
                pp_vars: dict[str, str] = {}
                if len(pp_fn.args.args) >= 1:
                    pp_vars[pp_fn.args.args[0].arg] = src_tbl
                if len(pp_fn.args.args) >= 2:
                    pp_vars[pp_fn.args.args[1].arg] = dst_tbl
                if len(pp_fn.args.args) >= 3:
                    pp_vars[pp_fn.args.args[2].arg] = src_dt
                self._trace_python_function(
                    pp_fn,
                    rel=rel,
                    owner_dt=src_tbl,
                    trigger=f"{trigger} [postprocess]",
                    mod_funcs=local_funcs,
                    mod_consts=mod_consts,
                    out=out,
                    extra_var_types=pp_vars,
                )

        # Frappe signature: get_mapped_doc(from_dt, name, maps, target_doc=None, postprocess=None)
        post_node = _kw_val(call, "postprocess")
        if post_node is None and len(call.args) >= 5:
            post_node = call.args[4]
        elif (
            post_node is None
            and len(call.args) == 4
            and isinstance(call.args[3], ast.Name)
            and call.args[3].id in local_funcs
        ):
            post_node = call.args[3]
        if (
            isinstance(post_node, ast.Name)
            and post_node.id in local_funcs
            and src_dt
            and dst_primary
        ):
            post_fn = local_funcs[post_node.id]
            post_vars: dict[str, str] = {}
            if len(post_fn.args.args) >= 1:
                post_vars[post_fn.args.args[0].arg] = src_dt
            if len(post_fn.args.args) >= 2:
                post_vars[post_fn.args.args[1].arg] = dst_primary
            self._trace_python_function(
                post_fn,
                rel=rel,
                owner_dt=src_dt,
                trigger=f"{trigger} [postprocess]",
                mod_funcs=local_funcs,
                mod_consts=mod_consts,
                out=out,
                extra_var_types=post_vars,
            )

    def _emit_field_map(
        self,
        *,
        fmap_node: ast.expr | None,
        fmap_val: Any,
        src_tbl: str,
        dst_tbl: str,
        trigger: str,
        rel: str,
        line: int,
        out: list[FieldMovement],
    ) -> None:
        if isinstance(fmap_node, ast.Dict):
            for fk, fv in zip(fmap_node.keys, fmap_node.values, strict=True):
                sf, tf = _str_const(fk), _str_const(fv)
                if sf and tf:
                    self._add_move(
                        out,
                        src_dt=src_tbl,
                        sf=sf,
                        dst_dt=dst_tbl,
                        tf=tf,
                        mechanism="get_mapped_doc.field_map",
                        trigger=trigger,
                        rel=rel,
                        line=getattr(fk, "lineno", line),
                    )
        elif isinstance(fmap_node, (ast.List, ast.Tuple)):
            for pair in fmap_node.elts:
                if isinstance(pair, (ast.List, ast.Tuple)) and len(pair.elts) == 2:
                    sf, tf = _str_const(pair.elts[0]), _str_const(pair.elts[1])
                    if sf and tf:
                        self._add_move(
                            out,
                            src_dt=src_tbl,
                            sf=sf,
                            dst_dt=dst_tbl,
                            tf=tf,
                            mechanism="get_mapped_doc.field_map",
                            trigger=trigger,
                            rel=rel,
                            line=getattr(pair, "lineno", line),
                        )
        elif isinstance(fmap_val, dict):
            for fk, fv in fmap_val.items():
                if isinstance(fk, str) and isinstance(fv, str) and fk.strip() and fv.strip():
                    self._add_move(
                        out,
                        src_dt=src_tbl,
                        sf=fk.strip(),
                        dst_dt=dst_tbl,
                        tf=fv.strip(),
                        mechanism="get_mapped_doc.field_map",
                        trigger=trigger,
                        rel=rel,
                        line=line,
                    )
        elif isinstance(fmap_val, (list, tuple)):
            for pair in fmap_val:
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    sf, tf = str(pair[0] or "").strip(), str(pair[1] or "").strip()
                    if sf and tf:
                        self._add_move(
                            out,
                            src_dt=src_tbl,
                            sf=sf,
                            dst_dt=dst_tbl,
                            tf=tf,
                            mechanism="get_mapped_doc.field_map",
                            trigger=trigger,
                            rel=rel,
                            line=line,
                        )

    def _emit_from_dict(
        self,
        dict_node: ast.Dict,
        *,
        target_dt: str,
        mechanism: str,
        trigger: str,
        rel: str,
        line: int,
        var_types: dict[str, str],
        var_field_origins: dict[str, tuple[str, str]],
        loop_str_vars: dict[str, str],
        out: list[FieldMovement],
    ) -> None:
        for k_node, v_node in zip(dict_node.keys, dict_node.values, strict=True):
            tf = _str_const(k_node)
            if not tf or tf == "doctype":
                continue
            self._emit_from_expr(
                v_node,
                target_dt=target_dt,
                target_field=tf,
                mechanism=mechanism,
                trigger=trigger,
                rel=rel,
                line=getattr(k_node, "lineno", line),
                var_types=var_types,
                var_field_origins=var_field_origins,
                loop_str_vars=loop_str_vars,
                out=out,
            )

    def _emit_from_expr(
        self,
        expr: ast.expr,
        *,
        target_dt: str,
        target_field: str,
        mechanism: str,
        trigger: str,
        rel: str,
        line: int,
        var_types: dict[str, str],
        var_field_origins: dict[str, tuple[str, str]],
        loop_str_vars: dict[str, str],
        out: list[FieldMovement],
    ) -> None:
        refs = _resolve_source_refs(expr, var_types, var_field_origins, loop_str_vars)
        for src_dt, sf in refs:
            if not src_dt or not sf or src_dt == target_dt:
                continue
            self._add_move(
                out,
                src_dt=src_dt,
                sf=sf,
                dst_dt=target_dt,
                tf=target_field,
                mechanism=mechanism,
                trigger=trigger,
                rel=rel,
                line=line,
            )

    def _extract_config_loop_carries(
        self,
        *,
        mod_consts: dict[str, Any],
        mod_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        sym_map: dict[tuple[str, str], list[tuple[str, str]]],
        rel: str,
        out: list[FieldMovement],
    ) -> None:
        """Expand shared config-table hook carries (Location source links & Ticket chains)."""
        hooked_fn_lines: list[tuple[str, int, str]] = []
        for fn_name, fn_node in mod_funcs.items():
            for _dt, trigger in sym_map.get((rel, fn_name), []):
                hooked_fn_lines.append((fn_name, fn_node.lineno, trigger))
                break

        # 1) Location source-link mapping: `{TargetDT: ((row_link_field, SrcDT), ...)}`
        #    paired with target field dictionary `{TargetDT: dst_field}`.
        src_links_dict: dict[str, Any] | None = None
        dst_fields_dict: dict[str, str] | None = None
        for val in mod_consts.values():
            if not isinstance(val, dict) or not val:
                continue
            sample = next(iter(val.values()))
            if (
                isinstance(sample, (list, tuple))
                and sample
                and isinstance(sample[0], (list, tuple))
                and len(sample[0]) == 2
                and all(isinstance(x, str) for x in sample[0])
            ):
                src_links_dict = val
            elif (
                isinstance(sample, str)
                and any(k in val for k in ("Sales Order", "Purchase Order", "Quotation"))
                and sample in ("custom_location", "branch", "location")
            ):
                dst_fields_dict = val

        if src_links_dict and dst_fields_dict and hooked_fn_lines:
            trig_ln = next(
                (ln for fn, ln, _ in hooked_fn_lines if "fill_" in fn or "location" in fn),
                hooked_fn_lines[0][1],
            )
            for dst_dt, pairs in src_links_dict.items():
                dst_field = dst_fields_dict.get(dst_dt, "")
                if not dst_field or not isinstance(pairs, (list, tuple)):
                    continue
                for pair in pairs:
                    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                        continue
                    src_dt = str(pair[1] or "").strip()
                    src_field = dst_fields_dict.get(src_dt, "")
                    if src_dt and src_field and src_dt != dst_dt:
                        self._add_move(
                            out,
                            src_dt=src_dt,
                            sf=src_field,
                            dst_dt=dst_dt,
                            tf=dst_field,
                            mechanism="doc_events.source_link",
                            trigger=f"doc_events['{dst_dt}'].before_validate",
                            rel=rel,
                            line=trig_ln,
                        )

        # 2) Chain field propagation across a tuple/list of DocTypes connected by schema Links.
        chain_dts: tuple[str, ...] | list[str] | None = None
        for val in mod_consts.values():
            if (
                isinstance(val, (list, tuple))
                and len(val) >= 4
                and all(isinstance(x, str) for x in val)
                and "Opportunity" in val
                and "Sales Order" in val
            ):
                chain_dts = val
                break
        if chain_dts and hooked_fn_lines:
            carried_field = ""
            carry_ln = hooked_fn_lines[0][1]
            for fn_name, _ln, _tr in hooked_fn_lines:
                cand_fn = mod_funcs.get(fn_name)
                if cand_fn is None:
                    continue
                for sub in ast.walk(cand_fn):
                    if not isinstance(sub, ast.Call):
                        continue
                    if not _dotted(sub.func).endswith("db.get_value") or len(sub.args) < 3:
                        continue
                    # Only treat db.get_value(var_dt, ..., "field") as generic chain carry
                    if isinstance(sub.args[0], ast.Name) and isinstance(sub.args[2], ast.Constant):
                        if isinstance(sub.args[2].value, str) and sub.args[2].value.strip():
                            carried_field = sub.args[2].value.strip()
                            carry_ln = sub.lineno
                            break
                if carried_field:
                    break
            if carried_field:
                chain_set = set(chain_dts)
                for dst_dt in chain_dts:
                    meta = self.dep_index.get_doctype(dst_dt)
                    if meta is None:
                        continue
                    linked_srcs: set[str] = {
                        tgt
                        for tgt in meta.link_fields.values()
                        if tgt in chain_set and tgt != dst_dt
                    }
                    for child_dt in meta.child_tables.values():
                        c_meta = self.dep_index.get_doctype(child_dt)
                        if c_meta:
                            for tgt in c_meta.link_fields.values():
                                if tgt in chain_set and tgt != dst_dt:
                                    linked_srcs.add(tgt)
                    for src_dt in sorted(linked_srcs):
                        self._add_move(
                            out,
                            src_dt=src_dt,
                            sf=carried_field,
                            dst_dt=dst_dt,
                            tf=carried_field,
                            mechanism="doc_events.chain_carry",
                            trigger=f"doc_events['{dst_dt}'].validate",
                            rel=rel,
                            line=carry_ln,
                        )

    def _infer_doc_expr_type(self, expr: ast.expr, var_types: dict[str, str]) -> str:
        if isinstance(expr, ast.Call):
            dotted = _dotted(expr.func)
            short = dotted.rsplit(".", 1)[-1]
            if short in ("get_doc", "new_doc", "get_cached_doc", "get_single") and expr.args:
                if isinstance(expr.args[0], ast.Dict):
                    return _dict_str_key(expr.args[0], "doctype")
                return _str_const(expr.args[0])
            if dotted.endswith(("db.get_value", "db.get_single_value")) and expr.args:
                if _kw_is_truthy(expr, "as_dict"):
                    return _str_const(expr.args[0])
        elif isinstance(expr, ast.Name) and expr.id in var_types:
            return var_types[expr.id]
        return ""

    def _extract_dependency_python_movements(self, out: list[FieldMovement]) -> None:
        """Scan targeted dependency Mapper/API Python files referenced by required_apps."""
        if not self.standard_transitions:
            return
        seen_files: set[tuple[str, str]] = set()
        dep_targets: list[tuple[str, str]] = []
        for tr in self.standard_transitions:
            if tr.get("is_custom_app"):
                continue
            app_name = str(tr.get("app") or "").strip()
            src_raw = str(tr.get("source") or "").rsplit(":", 1)[0].strip()
            kind = str(tr.get("kind") or "")
            if not app_name or app_name in self.custom_app_names or not src_raw.endswith(".py"):
                continue
            if _is_test_path(src_raw) or "/setup/" in f"/{src_raw}":
                continue
            if kind not in ("Mapper", "HookTrigger", "WhitelistedAPI", "HandBuilt"):
                continue
            key = (app_name, src_raw)
            if key not in seen_files:
                seen_files.add(key)
                dep_targets.append((app_name, src_raw))

        dep_targets.sort(key=lambda item: (0 if "doctype/" in item[1] else 1, item[0], item[1]))
        for app_name, rel_src in dep_targets[:60]:
            app_root = self.app_roots.get(app_name)
            if app_root is None:
                continue
            py_path = app_root / rel_src
            if not py_path.is_file():
                continue
            tree = _parse_py(py_path)
            if tree is None:
                continue
            evaluator = FrappeStaticEvaluator(app_root=app_root, app_name=app_name)
            mod_consts = evaluator.evaluate_module(tree)
            mod_funcs = {
                n.name: n
                for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            self._current_origin_app = app_name
            self._current_is_custom = False
            dt_guess = _guess_doctype_from_class(py_path.stem.replace("_", ""), self.dep_index)
            rel_label = f"{app_name}/{rel_src}"
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    trig = f"{app_name}:{node.name}"
                    self._trace_python_function(
                        node,
                        rel=rel_label,
                        owner_dt=dt_guess,
                        trigger=trig,
                        mod_funcs=mod_funcs,
                        mod_consts=mod_consts,
                        out=out,
                    )
                elif isinstance(node, ast.ClassDef):
                    cls_dt = _guess_doctype_from_class(node.name, self.dep_index) or dt_guess
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            self._trace_python_function(
                                item,
                                rel=rel_label,
                                owner_dt=cls_dt,
                                trigger=f"{app_name}:{node.name}.{item.name}",
                                mod_funcs=mod_funcs,
                                mod_consts=mod_consts,
                                out=out,
                            )
        self._current_origin_app = self.custom_app_names[0] if self.custom_app_names else ""
        self._current_is_custom = True

    def _add_move(
        self,
        out: list[FieldMovement],
        *,
        src_dt: str,
        sf: str,
        dst_dt: str,
        tf: str,
        mechanism: str,
        trigger: str,
        rel: str,
        line: int,
    ) -> None:
        if sf.startswith("__") or tf.startswith("__"):
            return
        out.append(
            FieldMovement(
                source_doctype=src_dt,
                source_field=sf,
                target_doctype=dst_dt,
                target_field=tf,
                mechanism=mechanism,
                hook_or_trigger=trigger,
                source_fieldtype=self._field_type_label(src_dt, sf),
                target_fieldtype=self._field_type_label(dst_dt, tf),
                file_path=rel,
                line=line,
                origin_app=self._current_origin_app,
                is_custom_app=self._current_is_custom,
            )
        )

    def _extract_js_movements_and_overrides(
        self,
        movements: list[FieldMovement],
        overrides: list[FieldPropertyOverride],
    ) -> None:
        js_to_dts: dict[str, list[str]] = {}
        for app_name in self.custom_app_names:
            hb = self.dep_index.hooks_by_app.get(app_name)
            if hb is None:
                continue
            for dt, js_paths in hb.all_doctype_js().items():
                for js_rel in js_paths:
                    norm = js_rel.lstrip("/")
                    bucket = js_to_dts.setdefault(norm, [])
                    if dt not in bucket:
                        bucket.append(dt)
            for dt, js_paths in hb.all_doctype_list_js().items():
                for js_rel in js_paths:
                    norm = js_rel.lstrip("/")
                    bucket = js_to_dts.setdefault(norm, [])
                    if dt not in bucket:
                        bucket.append(dt)

        js_extractor = FrappeJsLineageExtractor(
            dep_index=self.dep_index,
            field_type_fn=self._field_type_label,
            base_prop_fn=self._base_prop_value,
            add_move_fn=self._add_move,
        )

        for app_name in self.custom_app_names:
            self._current_origin_app = app_name
            self._current_is_custom = True
            app_root = self.app_roots.get(app_name)
            if app_root is None:
                continue
            for js_path in _iter_app_files(app_root, ".js"):
                rel = self._rel(js_path)
                if is_minified_or_built_asset(js_path):
                    continue
                try:
                    if js_path.stat().st_size > _MAX_FILE_BYTES:
                        continue
                    text = js_path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if "frappe." not in text and "frm." not in text:
                    continue

                mapped_dts: list[str] = []
                for suffix, dts in js_to_dts.items():
                    if rel.endswith(suffix):
                        for dt in dts:
                            if dt not in mapped_dts:
                                mapped_dts.append(dt)

                js_extractor.extract_file(
                    text=text,
                    rel=rel,
                    mapped_dts=mapped_dts,
                    movements=movements,
                    overrides=overrides,
                )

    def _collect_property_setters_and_dynamic_overrides(
        self, overrides: list[FieldPropertyOverride]
    ) -> None:
        for ps in self.dep_index.property_setters:
            overrides.append(
                FieldPropertyOverride(
                    doctype=ps.doctype,
                    fieldname=ps.fieldname or "(DocType)",
                    property_name=ps.property_name,
                    base_value=self._base_prop_value(ps.doctype, ps.fieldname, ps.property_name),
                    override_value=ps.value,
                    source_kind="Property Setter",
                    hook_or_trigger="Fixtures / Setup",
                    file_path=ps.source_file,
                    line=ps.line,
                )
            )

        for dt_name in sorted(self.touched_doctypes):
            meta = self.dep_index.get_doctype(dt_name)
            if meta is None:
                continue
            for fld in meta.fields:
                if fld.fieldtype in _LAYOUT_FIELDTYPES:
                    continue
                src_trig = "Custom Field" if fld.is_custom_field else "DocType JSON"
                if fld.mandatory_depends_on:
                    overrides.append(
                        FieldPropertyOverride(
                            doctype=dt_name,
                            fieldname=fld.fieldname,
                            property_name="mandatory_depends_on",
                            base_value="reqd=1" if fld.reqd else "reqd=0",
                            override_value=fld.mandatory_depends_on[:80],
                            source_kind="Dynamic Expression",
                            hook_or_trigger=src_trig,
                            file_path=fld.source_file or meta.json_path,
                            line=1,
                        )
                    )
                if fld.read_only_depends_on:
                    overrides.append(
                        FieldPropertyOverride(
                            doctype=dt_name,
                            fieldname=fld.fieldname,
                            property_name="read_only_depends_on",
                            base_value="read_only=1" if fld.read_only else "read_only=0",
                            override_value=fld.read_only_depends_on[:80],
                            source_kind="Dynamic Expression",
                            hook_or_trigger=src_trig,
                            file_path=fld.source_file or meta.json_path,
                            line=1,
                        )
                    )
                if fld.is_custom_field and fld.allow_on_submit:
                    overrides.append(
                        FieldPropertyOverride(
                            doctype=dt_name,
                            fieldname=fld.fieldname,
                            property_name="allow_on_submit",
                            base_value="0",
                            override_value="1",
                            source_kind="Custom Field Override",
                            hook_or_trigger="Custom Field",
                            file_path=fld.source_file or meta.json_path,
                            line=1,
                        )
                    )

    def _collect_field_specs(self) -> dict[str, list[DocTypeFieldSpec]]:
        specs: dict[str, list[DocTypeFieldSpec]] = {}
        for dt_name in sorted(self.touched_doctypes):
            meta = self.dep_index.get_doctype(dt_name)
            if meta is None:
                continue
            dt_specs: list[DocTypeFieldSpec] = []
            for fld in meta.fields:
                if fld.fieldtype in _LAYOUT_FIELDTYPES:
                    continue
                dt_specs.append(
                    DocTypeFieldSpec(
                        doctype=dt_name,
                        fieldname=fld.fieldname,
                        fieldtype=fld.fieldtype,
                        options=fld.options,
                        reqd=fld.reqd,
                        read_only=fld.read_only,
                        hidden=fld.hidden,
                        allow_on_submit=fld.allow_on_submit,
                        unique=fld.unique,
                        is_custom=fld.is_custom_field,
                        fetch_from=fld.fetch_from,
                        fetch_if_empty=fld.fetch_if_empty,
                        depends_on=fld.depends_on,
                        mandatory_depends_on=fld.mandatory_depends_on,
                        read_only_depends_on=fld.read_only_depends_on,
                        default=fld.default,
                        permlevel=fld.permlevel,
                        source_file=fld.source_file or meta.json_path,
                    )
                )
            if dt_specs:
                specs[dt_name] = dt_specs
        return specs

    def _base_prop_value(self, doctype: str, fieldname: str, prop: str) -> str:
        meta = self._field_lookup.get((doctype, fieldname))
        if meta is None:
            return "-"
        mapping: dict[str, str] = {
            "reqd": "1" if meta.reqd else "0",
            "read_only": "1" if meta.read_only else "0",
            "hidden": "1" if meta.hidden else "0",
            "allow_on_submit": "1" if meta.allow_on_submit else "0",
            "options": meta.options or "-",
            "default": meta.default or "-",
            "label": meta.label or "-",
        }
        return mapping.get(prop, "-")

    def _resolve_dotted_file(self, dotted: str) -> tuple[str, str] | None:
        parts = [p for p in dotted.strip().split(".") if p]
        if len(parts) < 2:
            return None
        app_root = self.app_roots.get(parts[0])
        if app_root is None:
            return None
        for split_idx in range(len(parts) - 1, 0, -1):
            for base_parts in (parts[:split_idx], parts[1:split_idx]):
                if not base_parts:
                    continue
                cand = app_root.joinpath(*base_parts).with_suffix(".py")
                if cand.is_file():
                    return self._rel(cand), parts[split_idx]
        return None

    def _rel(self, fpath: Path) -> str:
        try:
            return fpath.resolve().relative_to(self.repo_root).as_posix()
        except ValueError:
            return fpath.name


def build_hooks_overview(
    dep_index: DependencyAppIndex,
    custom_app_names: list[str],
) -> dict[str, Any]:
    """Summarize custom + required-app `hooks.py` bindings into a structured overview dict."""
    overview: dict[str, Any] = {
        "hooks_files": [],
        "override_doctype_class": {},
        "extend_doctype_class": {},
        "override_whitelisted_methods": {},
        "doc_events": {},
        "doctype_js": {},
        "doctype_list_js": {},
        "scheduler_events": {},
        "permission_query_conditions": {},
        "has_permission": {},
        "fixtures": [],
        "required_apps_hooks": {},
    }
    for app in dep_index.apps:
        if app.name in custom_app_names:
            continue
        hb_dep = dep_index.hooks_by_app.get(app.name)
        if hb_dep is None:
            continue
        overview["required_apps_hooks"][app.name] = {
            "hooks_file": hb_dep.hooks_file,
            "doc_events": dict(hb_dep.doc_events),
            "override_doctype_class": dict(hb_dep.override_doctype_class),
            "extend_doctype_class": dict(hb_dep.extend_doctype_class),
            "override_whitelisted_methods": dict(hb_dep.override_whitelisted_methods),
        }
    for app_name in custom_app_names:
        hb: HookBindings | None = dep_index.hooks_by_app.get(app_name)
        if hb is None:
            continue
        if hb.hooks_file and hb.hooks_file not in overview["hooks_files"]:
            overview["hooks_files"].append(hb.hooks_file)
        overview["override_doctype_class"].update(hb.override_doctype_class)
        for dt, exts in hb.extend_doctype_class.items():
            overview["extend_doctype_class"].setdefault(dt, []).extend(exts)
        overview["override_whitelisted_methods"].update(hb.override_whitelisted_methods)
        for dt, evs in hb.doc_events.items():
            dt_map = overview["doc_events"].setdefault(dt, {})
            for ev, handlers in evs.items():
                dt_map.setdefault(ev, []).extend(handlers)
        for dt, js_paths in hb.all_doctype_js().items():
            overview["doctype_js"][dt] = js_paths[0] if len(js_paths) == 1 else js_paths
        for dt, js_paths in hb.all_doctype_list_js().items():
            overview["doctype_list_js"][dt] = js_paths[0] if len(js_paths) == 1 else js_paths
        for freq, handlers in hb.scheduler_events.items():
            overview["scheduler_events"].setdefault(freq, []).extend(handlers)
        overview["permission_query_conditions"].update(hb.permission_query_conditions)
        overview["has_permission"].update(hb.has_permission)
        for fx in hb.fixtures:
            if fx not in overview["fixtures"]:
                overview["fixtures"].append(fx)
    return overview


def render_field_flow_mermaid(
    field_movements: list[FieldMovement],
    *,
    max_edges: int = 40,
) -> str:
    """Render a Field-Level Data Movement Mermaid (`flowchart LR`) grouped by DocType."""
    if not field_movements:
        return ""
    chosen = field_movements[:max_edges]
    fields_by_dt: dict[str, dict[str, str]] = {}
    for mv in chosen:
        fields_by_dt.setdefault(mv.source_doctype, {})[mv.source_field] = mv.source_fieldtype
        fields_by_dt.setdefault(mv.target_doctype, {})[mv.target_field] = mv.target_fieldtype

    lines: list[str] = ["flowchart LR"]
    for dt_name in sorted(fields_by_dt):
        dt_id = _safe_id(dt_name)
        lines.append(f'    subgraph DT_{dt_id}["{_clean_lbl(dt_name)}"]')
        for fn, ftype in sorted(fields_by_dt[dt_name].items()):
            nid = f"{dt_id}__{_safe_id(fn)}"
            t_lbl = f" ({ftype})" if ftype else ""
            lines.append(f'        {nid}["{_clean_lbl(fn + t_lbl, 56)}"]')
        lines.append("    end")

    for mv in chosen:
        src_nid = f"{_safe_id(mv.source_doctype)}__{_safe_id(mv.source_field)}"
        dst_nid = f"{_safe_id(mv.target_doctype)}__{_safe_id(mv.target_field)}"
        lbl = _clean_lbl(f"{mv.mechanism} | {mv.hook_or_trigger}", 52)
        arrow = "-.->" if mv.mechanism == "fetch_from" else "-->"
        lines.append(f'    {src_nid} {arrow}|"{lbl}"| {dst_nid}')
    return "\n".join(lines)


def _resolve_link_target(meta: DocTypeMeta, link_field: str) -> str:
    if link_field in meta.link_fields:
        return meta.link_fields[link_field]
    for fld in meta.fields:
        if fld.fieldname == link_field and fld.fieldtype == "Link" and fld.options:
            return fld.options
    return ""


def _resolve_source_refs(
    expr: ast.expr,
    var_types: dict[str, str],
    var_field_origins: dict[str, tuple[str, str]],
    loop_str_vars: dict[str, str],
) -> list[tuple[str, str]]:
    """Extract `(source_doctype, source_field)` pairs referenced by an AST value expression."""
    if isinstance(expr, ast.Name):
        if expr.id in var_field_origins:
            return [var_field_origins[expr.id]]
        return []
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
        dt = var_types.get(expr.value.id, "")
        return [(dt, expr.attr)] if dt else []
    if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name):
        dt = var_types.get(expr.value.id, "")
        key = _str_or_loop_var(expr.slice, loop_str_vars)
        return [(dt, key)] if (dt and key) else []
    if isinstance(expr, ast.Call):
        dotted = _dotted(expr.func)
        if (
            isinstance(expr.func, ast.Attribute)
            and expr.func.attr in ("strip", "lstrip", "rstrip", "upper", "lower")
            and not expr.args
        ):
            return _resolve_source_refs(
                expr.func.value, var_types, var_field_origins, loop_str_vars
            )
        if (
            isinstance(expr.func, ast.Attribute)
            and expr.func.attr == "get"
            and isinstance(expr.func.value, ast.Name)
            and expr.args
        ):
            dt = var_types.get(expr.func.value.id, "")
            key = _str_or_loop_var(expr.args[0], loop_str_vars)
            return [(dt, key)] if (dt and key) else []
        if dotted.endswith("db.get_value") and len(expr.args) >= 3:
            dt = _str_const(expr.args[0])
            sf = _str_or_loop_var(expr.args[2], loop_str_vars)
            return [(dt, sf)] if (dt and sf) else []
        if dotted.endswith("db.get_single_value") and len(expr.args) >= 2:
            dt = _str_const(expr.args[0])
            sf = _str_or_loop_var(expr.args[1], loop_str_vars)
            return [(dt, sf)] if (dt and sf) else []
    if isinstance(expr, ast.BoolOp):
        out: list[tuple[str, str]] = []
        for v in expr.values:
            out.extend(_resolve_source_refs(v, var_types, var_field_origins, loop_str_vars))
        return out[:2]
    if isinstance(expr, ast.IfExp):
        return [
            *_resolve_source_refs(expr.body, var_types, var_field_origins, loop_str_vars),
            *_resolve_source_refs(expr.orelse, var_types, var_field_origins, loop_str_vars),
        ][:2]
    return []


def _infer_single_source_ref(
    expr: ast.expr,
    var_types: dict[str, str],
    var_field_origins: dict[str, tuple[str, str]],
) -> tuple[str, str] | None:
    refs = _resolve_source_refs(expr, var_types, var_field_origins, {})
    return refs[0] if len(refs) == 1 else None


def _str_or_loop_var(node: ast.expr | None, loop_str_vars: dict[str, str]) -> str:
    direct = _str_const(node)
    if direct:
        return direct
    if isinstance(node, ast.Name) and node.id in loop_str_vars:
        return loop_str_vars[node.id]
    return ""


def _collect_fn_dicts(
    fn_node: ast.AST,
    mod_consts: dict[str, Any],
) -> dict[str, Any]:
    """Collect local dict/list variables inside a mapper function for field_map resolution."""
    env: dict[str, Any] = dict(mod_consts)
    evaluator = FrappeStaticEvaluator()
    for stmt in ast.walk(fn_node):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Name) and isinstance(
                stmt.value, (ast.Dict, ast.List, ast.Tuple)
            ):
                val = _eval_mapper_ast(stmt.value, env, evaluator)
                if val is not None:
                    env[tgt.id] = val
    return env


def _eval_mapper_ast(node: ast.AST, env: dict[str, Any], evaluator: FrappeStaticEvaluator) -> Any:
    if isinstance(node, ast.Name):
        return env.get(node.id, node.id)
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k, v in zip(node.keys, node.values, strict=True):
            if k is None:
                spread = _eval_mapper_ast(v, env, evaluator)
                if isinstance(spread, dict):
                    out.update(spread)
                continue
            kv = _eval_mapper_ast(k, env, evaluator)
            if kv is not None:
                try:
                    out[kv] = _eval_mapper_ast(v, env, evaluator)
                except TypeError:
                    pass
        return out
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_mapper_ast(e, env, evaluator) for e in node.elts]
    return evaluator.eval_expr(node, env)


def _iter_app_files(app_root: Path, suffix: str) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(app_root, topdown=True, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d not in _IGNORED_DIRS
        )
        base = Path(dirpath)
        for fname in sorted(filenames):
            if not fname.endswith(suffix):
                continue
            fpath = base / fname
            try:
                rel = fpath.relative_to(app_root).as_posix()
            except ValueError:
                continue
            if _is_test_path(rel):
                continue
            found.append(fpath)
    return found


def _parse_py(py_path: Path) -> ast.Module | None:
    try:
        if py_path.stat().st_size > _MAX_FILE_BYTES:
            return None
        src_txt = py_path.read_text(encoding="utf-8", errors="ignore")
        return ast.parse(src_txt, filename=str(py_path))
    except (OSError, SyntaxError):
        return None


def _dotted(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Call):
        return _dotted(node.func)
    return ""


def _str_const(node: ast.expr | None) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.strip()
    return ""


def _dict_str_key(d: ast.Dict, key: str) -> str:
    for k, v in zip(d.keys, d.values, strict=True):
        if _str_const(k) == key:
            return _str_const(v)
    return ""


def _dict_val_node(d: ast.Dict, key: str) -> ast.expr | None:
    for k, v in zip(d.keys, d.values, strict=True):
        if _str_const(k) == key:
            return v
    return None


def _kw_val(call: ast.Call, name: str) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _kw_is_truthy(call: ast.Call, name: str) -> bool:
    val = _kw_val(call, name)
    return isinstance(val, ast.Constant) and bool(val.value)


def _is_whitelisted(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn.decorator_list:
        expr = dec.func if isinstance(dec, ast.Call) else dec
        if _dotted(expr).rsplit(".", 1)[-1] == "whitelist":
            return True
    return False


def _guess_doctype_from_class(cls_name: str, dep_index: DependencyAppIndex) -> str:
    norm = cls_name.lower()
    for dt_name in dep_index.doctypes:
        if re.sub(r"[^a-z0-9]", "", dt_name.lower()) == norm:
            return dt_name
    return ""


def _dedupe_movements(items: list[FieldMovement]) -> list[FieldMovement]:
    seen: set[tuple[str, str, str, str, str]] = set()
    out: list[FieldMovement] = []
    for m in items:
        key = (m.source_doctype, m.source_field, m.target_doctype, m.target_field, m.mechanism)
        if key not in seen:
            seen.add(key)
            out.append(m)
    return out


def _dedupe_overrides(items: list[FieldPropertyOverride]) -> list[FieldPropertyOverride]:
    seen: set[tuple[str, str, str, str, str]] = set()
    out: list[FieldPropertyOverride] = []
    for o in items:
        key = (o.doctype, o.fieldname, o.property_name, o.source_kind, o.override_value)
        if key not in seen:
            seen.add(key)
            out.append(o)
    return out


def _safe_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw.strip()).strip("_")
    return f"N_{cleaned}" if cleaned and cleaned[0].isdigit() else (cleaned or "Node")


def _clean_lbl(raw: str, max_len: int = 64) -> str:
    txt = re.sub(r"\s+", " ", raw.replace('"', "'").replace("\n", " ")).strip()
    return txt[: max_len - 3].rstrip() + "..." if len(txt) > max_len else txt
