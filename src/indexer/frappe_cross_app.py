"""Cross-app Frappe override, hook validation, and CPG process-edge integration."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from indexer.frappe_deps import DependencyAppIndex, HookBindings, SymbolLocation, parse_hooks_file
from indexer.models import CPGEdgeKind, UnifiedCodeUnit
from indexer.process_mining import NEW_SENTINEL, ProcessGraph
from indexer.semantic_cpg import SemanticCPGBuilder

_IGNORED_OVERRIDE_CALLEES: frozenset[str] = frozenset(
    {
        "super",
        "throw",
        "msgprint",
        "get",
        "set",
        "append",
        "extend",
        "update",
        "format",
        "join",
        "split",
        "strip",
        "lower",
        "upper",
        "len",
        "int",
        "float",
        "str",
        "bool",
        "dict",
        "list",
        "tuple",
        "sorted",
        "any",
        "all",
        "enumerate",
        "zip",
        "isinstance",
        "hasattr",
        "getattr",
        "setattr",
        "flt",
        "cint",
        "cstr",
        "getdate",
        "nowdate",
        "today",
        "_",
        "get_value",
        "get_all",
        "get_cached_value",
        "get_doc",
        "new_doc",
        "exists",
        "items",
        "values",
        "keys",
    }
)

_CRITICAL_LIFECYCLE_METHODS: frozenset[str] = frozenset(
    {
        "validate",
        "before_save",
        "before_submit",
        "on_submit",
        "on_update",
        "before_cancel",
        "on_cancel",
        "on_trash",
    }
)


def audit_frappe_hooks_and_overrides(
    dep_index: DependencyAppIndex,
) -> list[dict[str, Any]]:
    """Run hook-path, signature, and missing-super audit without requiring a CPG."""
    return _audit_and_inject_cross_app_hooks(
        dep_index=dep_index,
        unit_index={},
        cpg=None,
    )


def apply_cross_app_and_process_audit(
    *,
    repo_root: Path,
    units: list[UnifiedCodeUnit],
    cpg: SemanticCPGBuilder,
    doctype_perms: dict[str, list[dict[str, Any]]],
    dep_index: DependencyAppIndex | None,
    process_graph: ProcessGraph | None,
) -> list[dict[str, Any]]:
    """Enrich permissions & CPG with cross-app overrides, hooks, and process edges."""
    findings: list[dict[str, Any]] = []
    unit_index = _index_units_by_rel_and_symbol(units, repo_root)

    if dep_index is not None:
        _merge_dependency_permissions(dep_index, doctype_perms)
        findings.extend(
            _audit_and_inject_cross_app_hooks(
                dep_index=dep_index,
                unit_index=unit_index,
                cpg=cpg,
            )
        )
    else:
        local_hooks = _load_local_hooks_only(repo_root)
        if local_hooks is not None:
            _inject_extra_local_hook_edges(local_hooks, unit_index, cpg)

    if process_graph is not None:
        findings.extend(_inject_process_graph_edges(process_graph, cpg))

    return findings


def inspect_cross_app_overrides_data(
    dep_index: DependencyAppIndex,
) -> list[dict[str, Any]]:
    """Return structured summary of `override_doctype_class` and `extend_doctype_class`."""
    records: list[dict[str, Any]] = []
    for app in dep_index.apps:
        if not app.is_custom:
            continue
        hooks = dep_index.hooks_by_app.get(app.name)
        if hooks is None:
            continue

        for dt_name, cls_dotted in hooks.override_doctype_class.items():
            records.append(
                _build_override_record(
                    dep_index=dep_index,
                    hook_kind="override_doctype_class",
                    doctype_name=dt_name,
                    cls_dotted=cls_dotted,
                    hooks=hooks,
                )
            )
        for dt_name, cls_list in hooks.extend_doctype_class.items():
            for cls_dotted in cls_list:
                records.append(
                    _build_override_record(
                        dep_index=dep_index,
                        hook_kind="extend_doctype_class",
                        doctype_name=dt_name,
                        cls_dotted=cls_dotted,
                        hooks=hooks,
                    )
                )
        for orig_dotted, custom_dotted in hooks.override_whitelisted_methods.items():
            orig_loc = dep_index.resolve_dotted_target(orig_dotted)
            custom_loc = dep_index.resolve_dotted_target(custom_dotted)
            records.append(
                {
                    "hook_kind": "override_whitelisted_methods",
                    "doctype": "",
                    "target": orig_dotted,
                    "override": custom_dotted,
                    "override_resolved": custom_loc is not None,
                    "target_resolved": orig_loc is not None,
                    "target_app": orig_loc.app if orig_loc else orig_dotted.split(".")[0],
                    "file_path": custom_loc.rel_path if custom_loc else hooks.hooks_file,
                    "line_start": custom_loc.line_start
                    if custom_loc
                    else hooks.hook_locations.get(
                        f"override_whitelisted_methods:{orig_dotted}:{custom_dotted}", 1
                    ),
                    "methods": [],
                }
            )
    return records


def _build_override_record(
    *,
    dep_index: DependencyAppIndex,
    hook_kind: str,
    doctype_name: str,
    cls_dotted: str,
    hooks: HookBindings,
) -> dict[str, Any]:
    ov_methods = dep_index.resolve_class_methods(cls_dotted)
    base_methods = dep_index.load_controller_methods(doctype_name, include_overrides=False)
    dt_meta = dep_index.get_doctype(doctype_name)
    method_entries: list[dict[str, Any]] = []
    for m_name, ov_loc in sorted(ov_methods.items()):
        base_loc = base_methods.get(m_name)
        method_entries.append(
            {
                "method": m_name,
                "line_start": ov_loc.line_start,
                "calls_super": ov_loc.calls_super,
                "overrides_base": base_loc is not None,
                "base_file": base_loc.rel_path if base_loc else "",
                "base_line": base_loc.line_start if base_loc else 0,
                "base_app": base_loc.app if base_loc else (dt_meta.app if dt_meta else ""),
            }
        )

    first_loc = next(iter(ov_methods.values()), None)
    return {
        "hook_kind": hook_kind,
        "doctype": doctype_name,
        "target": dt_meta.controller_dotted if dt_meta else doctype_name,
        "override": cls_dotted,
        "override_resolved": bool(ov_methods) or dep_index.class_exists(cls_dotted),
        "target_resolved": dt_meta is not None,
        "target_app": dt_meta.app if dt_meta else "",
        "file_path": first_loc.rel_path if first_loc else hooks.hooks_file,
        "line_start": hooks.hook_locations.get(f"{hook_kind}:{doctype_name}:{cls_dotted}", 1),
        "methods": method_entries,
    }


def _merge_dependency_permissions(
    dep_index: DependencyAppIndex,
    doctype_perms: dict[str, list[dict[str, Any]]],
) -> None:
    for dt_name, meta in dep_index.doctypes.items():
        if not meta.permissions:
            continue
        converted = [
            {
                "role": p.role,
                "read": p.read,
                "write": p.write,
                "create": p.create,
                "delete": p.delete,
                "submit": p.submit,
                "cancel": p.cancel,
                "amend": p.amend,
                "if_owner": p.if_owner,
                "permlevel": p.permlevel,
                "app": meta.app,
                "istable": meta.istable,
            }
            for p in meta.permissions
        ]
        if dt_name not in doctype_perms:
            doctype_perms[dt_name] = converted


def _audit_and_inject_cross_app_hooks(
    *,
    dep_index: DependencyAppIndex,
    unit_index: dict[tuple[str, str], list[str]],
    cpg: SemanticCPGBuilder | None,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    resolved_pkgs = set(dep_index.app_names()) | set(dep_index._module_roots.keys())

    for app in dep_index.apps:
        if not app.is_custom:
            continue
        hooks = dep_index.hooks_by_app.get(app.name)
        if hooks is None:
            continue

        # 1. override_doctype_class + extend_doctype_class
        for dt_name, cls_dotted in hooks.override_doctype_class.items():
            findings.extend(
                _process_class_override(
                    dep_index=dep_index,
                    hooks=hooks,
                    hook_kind="override_doctype_class",
                    doctype_name=dt_name,
                    cls_dotted=cls_dotted,
                    unit_index=unit_index,
                    cpg=cpg,
                    resolved_pkgs=resolved_pkgs,
                )
            )
        for dt_name, cls_list in hooks.extend_doctype_class.items():
            for cls_dotted in cls_list:
                findings.extend(
                    _process_class_override(
                        dep_index=dep_index,
                        hooks=hooks,
                        hook_kind="extend_doctype_class",
                        doctype_name=dt_name,
                        cls_dotted=cls_dotted,
                        unit_index=unit_index,
                        cpg=cpg,
                        resolved_pkgs=resolved_pkgs,
                    )
                )

        # 2. doc_events signature & path validation
        for dt_name, ev_map in hooks.doc_events.items():
            for ev_name, handlers in ev_map.items():
                for dotted in handlers:
                    findings.extend(
                        _validate_callable_hook(
                            dep_index=dep_index,
                            hooks=hooks,
                            hook_loc_key=f"doc_events:{dt_name}:{ev_name}:{dotted}",
                            dotted=dotted,
                            min_params=2,
                            kind_label=f"doc_events `{dt_name}.{ev_name}`",
                            framework_event=f"hook:doc_events:{dt_name}.{ev_name}",
                            unit_index=unit_index,
                            cpg=cpg,
                            resolved_pkgs=resolved_pkgs,
                        )
                    )

        # 3. override_whitelisted_methods
        for orig_dotted, custom_dotted in hooks.override_whitelisted_methods.items():
            orig_pkg = orig_dotted.split(".", 1)[0]
            if orig_pkg in resolved_pkgs and dep_index.resolve_dotted_target(orig_dotted) is None:
                ln = hooks.hook_locations.get(
                    f"override_whitelisted_methods:{orig_dotted}:{custom_dotted}", 1
                )
                findings.append(
                    {
                        "severity": "HIGH",
                        "category": "BROKEN_HOOK_PATH",
                        "file_path": hooks.hooks_file,
                        "line": ln,
                        "symbol_name": orig_dotted,
                        "message": (
                            f"`override_whitelisted_methods` target `{orig_dotted}` does not exist "
                            f"in resolved app `{orig_pkg}`."
                        ),
                    }
                )
            findings.extend(
                _validate_callable_hook(
                    dep_index=dep_index,
                    hooks=hooks,
                    hook_loc_key=(
                        f"override_whitelisted_methods:{orig_dotted}:{custom_dotted}"
                    ),
                    dotted=custom_dotted,
                    min_params=0,
                    kind_label="override_whitelisted_methods",
                    framework_event=f"override:{orig_dotted}",
                    unit_index=unit_index,
                    cpg=cpg,
                    resolved_pkgs=resolved_pkgs,
                )
            )

        # 4. permission_query_conditions / has_permission / scheduler / install hooks
        for dt_name, dotted in hooks.permission_query_conditions.items():
            findings.extend(
                _validate_callable_hook(
                    dep_index=dep_index,
                    hooks=hooks,
                    hook_loc_key=f"permission_query_conditions:{dt_name}:{dotted}",
                    dotted=dotted,
                    min_params=1,
                    kind_label=f"permission_query_conditions `{dt_name}`",
                    framework_event=f"hook:permission_query_conditions:{dt_name}",
                    unit_index=unit_index,
                    cpg=cpg,
                    resolved_pkgs=resolved_pkgs,
                )
            )
        for dt_name, dotted in hooks.has_permission.items():
            findings.extend(
                _validate_callable_hook(
                    dep_index=dep_index,
                    hooks=hooks,
                    hook_loc_key=f"has_permission:{dt_name}:{dotted}",
                    dotted=dotted,
                    min_params=1,
                    kind_label=f"has_permission `{dt_name}`",
                    framework_event=f"hook:has_permission:{dt_name}",
                    unit_index=unit_index,
                    cpg=cpg,
                    resolved_pkgs=resolved_pkgs,
                )
            )
        for sched_kind, dotted_list in hooks.scheduler_events.items():
            for dotted in dotted_list:
                findings.extend(
                    _validate_callable_hook(
                        dep_index=dep_index,
                        hooks=hooks,
                        hook_loc_key=f"scheduler_events:{sched_kind}:{dotted}",
                        dotted=dotted,
                        min_params=0,
                        kind_label=f"scheduler_events `{sched_kind}`",
                        framework_event=f"hook:scheduler:{sched_kind}",
                        unit_index=unit_index,
                        cpg=cpg,
                        resolved_pkgs=resolved_pkgs,
                    )
                )
        for lc_name, dotted_list in (
            ("after_install", hooks.after_install),
            ("after_migrate", hooks.after_migrate),
        ):
            for dotted in dotted_list:
                findings.extend(
                    _validate_callable_hook(
                        dep_index=dep_index,
                        hooks=hooks,
                        hook_loc_key=f"{lc_name}:{dotted}",
                        dotted=dotted,
                        min_params=0,
                        kind_label=lc_name,
                        framework_event=f"hook:{lc_name}",
                        unit_index=unit_index,
                        cpg=cpg,
                        resolved_pkgs=resolved_pkgs,
                    )
                )
    return findings


def _process_class_override(
    *,
    dep_index: DependencyAppIndex,
    hooks: HookBindings,
    hook_kind: str,
    doctype_name: str,
    cls_dotted: str,
    unit_index: dict[tuple[str, str], list[str]],
    cpg: SemanticCPGBuilder | None,
    resolved_pkgs: set[str],
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    top_pkg = cls_dotted.split(".", 1)[0]
    hook_line = hooks.hook_locations.get(f"{hook_kind}:{doctype_name}:{cls_dotted}", 1)
    if top_pkg in resolved_pkgs and not dep_index.class_exists(cls_dotted):
        findings.append(
            {
                "severity": "HIGH",
                "category": "BROKEN_HOOK_PATH",
                "file_path": hooks.hooks_file,
                "line": hook_line,
                "symbol_name": cls_dotted,
                "message": (
                    f"`{hook_kind}` target `{cls_dotted}` for DocType `{doctype_name}` "
                    f"could not be resolved."
                ),
            }
        )
        return findings

    ov_methods = dep_index.resolve_class_methods(cls_dotted)
    base_methods = dep_index.load_controller_methods(doctype_name, include_overrides=False)
    for m_name, ov_loc in ov_methods.items():
        base_loc = base_methods.get(m_name)
        if cpg is not None:
            ov_uri = _ensure_unit_or_virtual_uri(ov_loc, unit_index, cpg)
            trig_uri = f"frappe://doctype/{doctype_name}::{m_name}"
            cpg.register_virtual_node(
                trig_uri,
                display_name=f"{doctype_name}.{m_name}",
                kind="DocTypeLifecycle",
                file_path=ov_loc.rel_path,
                line_start=ov_loc.line_start,
            )
            cpg.add_semantic_edge(
                trig_uri,
                ov_uri,
                CPGEdgeKind.FRAMEWORK_CALLS,
                line=ov_loc.line_start,
                metadata={"framework_event": f"{doctype_name}.{m_name}", "hook_kind": hook_kind},
                evidence=hooks.hooks_file,
            )
            if base_loc is not None:
                base_uri = f"frappe://dep/{base_loc.app}/{base_loc.dotted_path}"
                cpg.register_virtual_node(
                    base_uri,
                    display_name=f"{base_loc.class_name}.{m_name}"
                    if base_loc.class_name
                    else m_name,
                    kind="DependencyMethod",
                    file_path=base_loc.rel_path,
                    line_start=base_loc.line_start,
                )
                cpg.add_semantic_edge(
                    ov_uri,
                    base_uri,
                    CPGEdgeKind.OVERRIDES,
                    line=ov_loc.line_start,
                    metadata={"doctype": doctype_name, "base_app": base_loc.app},
                    evidence=f"{ov_loc.rel_path}:{ov_loc.line_start}",
                )
                if ov_loc.calls_super:
                    cpg.add_semantic_edge(
                        ov_uri,
                        base_uri,
                        CPGEdgeKind.CALLS,
                        line=ov_loc.line_start,
                        metadata={"via": "super()"},
                        evidence=f"{ov_loc.rel_path}:{ov_loc.line_start}",
                    )
        if (
            base_loc is not None
            and not ov_loc.calls_super
            and m_name in _CRITICAL_LIFECYCLE_METHODS
            and not _is_selective_override_replacement(ov_loc, base_loc)
        ):
            findings.append(
                {
                    "severity": "MEDIUM",
                    "category": "OVERRIDE_MISSING_SUPER",
                    "file_path": ov_loc.rel_path,
                    "line": ov_loc.line_start,
                    "symbol_name": f"{ov_loc.class_name}.{m_name}",
                    "message": (
                        f"`{hook_kind}` for `{doctype_name}.{m_name}` overrides base method "
                        f"`{base_loc.dotted_path}` ({base_loc.app}: `{base_loc.rel_path}:"
                        f"{base_loc.line_start}`) without calling `super().{m_name}()`."
                    ),
                }
            )
    return findings


def _validate_callable_hook(
    *,
    dep_index: DependencyAppIndex,
    hooks: HookBindings,
    hook_loc_key: str,
    dotted: str,
    min_params: int,
    kind_label: str,
    framework_event: str,
    unit_index: dict[tuple[str, str], list[str]],
    cpg: SemanticCPGBuilder | None,
    resolved_pkgs: set[str],
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    top_pkg = dotted.split(".", 1)[0] if "." in dotted else ""
    hook_line = hooks.hook_locations.get(hook_loc_key, 1)
    loc = dep_index.resolve_dotted_target(dotted)
    if loc is None:
        if top_pkg in resolved_pkgs:
            findings.append(
                {
                    "severity": "HIGH",
                    "category": "BROKEN_HOOK_PATH",
                    "file_path": hooks.hooks_file,
                    "line": hook_line,
                    "symbol_name": dotted,
                    "message": (
                        f"Hook `{kind_label}` points to `{dotted}` which was not found in "
                        f"resolved package `{top_pkg}`."
                    ),
                }
            )
        return findings

    if cpg is not None:
        target_uri = _ensure_unit_or_virtual_uri(loc, unit_index, cpg)
        trig_uri = f"frappe://{framework_event}"
        cpg.register_virtual_node(
            trig_uri,
            display_name=framework_event,
            kind="FrappeHook",
            file_path=hooks.hooks_file,
            line_start=hook_line,
        )
        cpg.add_semantic_edge(
            trig_uri,
            target_uri,
            CPGEdgeKind.FRAMEWORK_CALLS,
            line=hook_line,
            metadata={"framework_event": framework_event},
            evidence=hooks.hooks_file,
        )

    if min_params > 0 and not loc.has_varargs:
        non_self = [p for p in loc.signature_params if p not in ("self", "cls")]
        if len(non_self) < min_params:
            findings.append(
                {
                    "severity": "MEDIUM",
                    "category": "HOOK_SIGNATURE_MISMATCH",
                    "file_path": loc.rel_path,
                    "line": loc.line_start,
                    "symbol_name": loc.symbol_name,
                    "message": (
                        f"Handler `{loc.symbol_name}` for {kind_label} accepts "
                        f"{len(non_self)} argument(s) ({', '.join(non_self) or 'none'}), "
                        f"but Frappe expects at least {min_params} positional parameter(s)."
                    ),
                }
            )
    return findings


def _inject_process_graph_edges(
    graph: ProcessGraph,
    cpg: SemanticCPGBuilder,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for trans in graph.transitions:
        if trans.from_node not in (NEW_SENTINEL, "?") and trans.to_node not in (NEW_SENTINEL, "?"):
            src_uri = f"frappe://doctype/{trans.from_node}"
            dst_uri = f"frappe://doctype/{trans.to_node}"
            cpg.register_virtual_node(src_uri, display_name=trans.from_node, kind="DocType")
            cpg.register_virtual_node(dst_uri, display_name=trans.to_node, kind="DocType")
            cpg.add_semantic_edge(
                src_uri,
                dst_uri,
                CPGEdgeKind.PROCESS_TRANSITION,
                line=trans.source_line,
                metadata={
                    "kind": trans.kind,
                    "method": trans.method,
                    "link_field": trans.link_field or "",
                    "is_custom_app": str(trans.is_custom_app).lower(),
                },
                evidence=f"{trans.source_file}:{trans.source_line}",
            )
        if trans.is_custom_app and trans.is_dynamic:
            findings.append(
                {
                    "severity": "INFO",
                    "category": "DYNAMIC_MAPPER_TRANSITION",
                    "file_path": trans.source_file,
                    "line": trans.source_line,
                    "symbol_name": trans.method.rsplit(".", 1)[-1],
                    "message": (
                        f"Dynamic `get_mapped_doc` transition (`{trans.from_node}` -> "
                        f"`{trans.to_node}`) in `{trans.method}`; source/target cannot be "
                        "resolved statically."
                    ),
                }
            )
    return findings


def _load_local_hooks_only(root: Path) -> HookBindings | None:
    for child in sorted(root.iterdir()):
        hp = child / "hooks.py"
        if hp.is_file():
            return parse_hooks_file(hp, app_name=child.name, app_root=root)
    if (root / "hooks.py").is_file():
        return parse_hooks_file(root / "hooks.py", app_name=root.name, app_root=root)
    return None


def _inject_extra_local_hook_edges(
    hooks: HookBindings,
    unit_index: dict[tuple[str, str], list[str]],
    cpg: SemanticCPGBuilder,
) -> None:
    candidates: list[tuple[str, str]] = []
    for sched_kind, items in hooks.scheduler_events.items():
        for d in items:
            candidates.append((f"hook:scheduler:{sched_kind}", d))
    for lc, items in (
        ("after_install", hooks.after_install),
        ("after_migrate", hooks.after_migrate),
    ):
        for d in items:
            candidates.append((f"hook:{lc}", d))
    for _dt, cls_list in hooks.extend_doctype_class.items():
        for d in cls_list:
            candidates.append((f"extend:{_dt}", d))

    for ev, dotted in candidates:
        sym = dotted.rsplit(".", 1)[-1]
        for (rel, u_sym), uris in unit_index.items():
            if u_sym != sym:
                continue
            trig = f"frappe://{ev}"
            cpg.register_virtual_node(trig, display_name=ev, kind="FrappeHook", file_path=rel)
            for uri in uris:
                cpg.add_semantic_edge(
                    trig, uri, CPGEdgeKind.FRAMEWORK_CALLS, metadata={"framework_event": ev}
                )


def _index_units_by_rel_and_symbol(
    units: list[UnifiedCodeUnit], root: Path
) -> dict[tuple[str, str], list[str]]:
    mapping: dict[tuple[str, str], list[str]] = {}
    for unit in units:
        if unit.scip_symbol is None:
            continue
        try:
            rel = str(Path(unit.ast_chunk.file_path).resolve().relative_to(root.resolve()))
        except ValueError:
            rel = unit.ast_chunk.file_path
        sym = unit.ast_chunk.symbol_name
        if sym:
            mapping.setdefault((rel, sym), []).append(unit.scip_symbol.symbol_uri)
    return mapping


def _ensure_unit_or_virtual_uri(
    loc: SymbolLocation,
    unit_index: dict[tuple[str, str], list[str]],
    cpg: SemanticCPGBuilder,
) -> str:
    uris = unit_index.get((loc.rel_path, loc.symbol_name))
    if uris:
        return uris[0]
    v_uri = f"frappe://sym/{loc.app}/{loc.dotted_path}"
    cpg.register_virtual_node(
        v_uri,
        display_name=loc.symbol_name,
        kind="Function",
        file_path=loc.rel_path,
        line_start=loc.line_start,
    )
    return v_uri


def _is_selective_override_replacement(
    ov_loc: SymbolLocation,
    base_loc: SymbolLocation,
) -> bool:
    """Return True when override replaces selective steps of a standalone base method."""
    if base_loc.calls_super:
        return False
    base_methods = _load_class_method_asts(
        base_loc.file_path, base_loc.class_name, base_loc.line_start
    )
    ov_methods = _load_class_method_asts(
        ov_loc.file_path, ov_loc.class_name, ov_loc.line_start
    )
    base_fn = base_methods.get(base_loc.symbol_name)
    ov_fn = ov_methods.get(ov_loc.symbol_name)
    if base_fn is None or ov_fn is None:
        return False
    base_calls = _collect_helper_callees(base_fn, class_methods=None, depth=0)
    if len(base_calls) < 3:
        return False
    ov_calls = _collect_helper_callees(ov_fn, class_methods=ov_methods, depth=1)
    shared = base_calls & ov_calls
    return len(shared) >= max(2, (len(base_calls) + 1) // 2)


def _load_class_method_asts(
    file_path: str,
    class_name: str,
    hint_line: int,
) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    if not file_path:
        return {}
    try:
        tree = ast.parse(Path(file_path).read_text(encoding="utf-8", errors="ignore"))
    except (OSError, SyntaxError):
        return {}
    target_cls: ast.ClassDef | None = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        if class_name and node.name == class_name:
            target_cls = node
            break
        end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
        if node.lineno <= hint_line <= end_ln:
            target_cls = node
    if target_cls is None:
        return {}
    return {
        stmt.name: stmt
        for stmt in target_cls.body
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _collect_helper_callees(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    class_methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] | None,
    depth: int,
    seen: set[str] | None = None,
) -> set[str]:
    callees: set[str] = set()
    visited = seen if seen is not None else {fn_node.name}
    for sub in ast.walk(fn_node):
        if not isinstance(sub, ast.Call):
            continue
        name = ""
        if isinstance(sub.func, ast.Attribute):
            name = sub.func.attr
        elif isinstance(sub.func, ast.Name):
            name = sub.func.id
        if not name or name in _IGNORED_OVERRIDE_CALLEES:
            continue
        callees.add(name)
        if (
            depth > 0
            and class_methods is not None
            and isinstance(sub.func, ast.Attribute)
            and isinstance(sub.func.value, ast.Name)
            and sub.func.value.id == "self"
            and name in class_methods
            and name not in visited
        ):
            visited.add(name)
            callees.update(
                _collect_helper_callees(
                    class_methods[name],
                    class_methods=class_methods,
                    depth=depth - 1,
                    seen=visited,
                )
            )
    return callees
