"""Deterministic, repo-agnostic functional breakage auditor over Astraea flow graphs."""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from indexer.erp_processes import ERP_PROCESS_SPECS
from indexer.frappe_cross_app import audit_frappe_hooks_and_overrides
from indexer.rbac_model import RBACModel, effective_role_perm_flags

if TYPE_CHECKING:
    from indexer.business_flow import (
        BusinessFlowReport,
        DocTypeFlowProfile,
        FunctionLogicProfile,
    )
    from indexer.frappe_deps import DependencyAppIndex, SymbolLocation
    from indexer.process_mining import ProcessGraph, WorkflowSpec

BREAKAGE_SEVERITY_ORDER: tuple[str, ...] = ("HIGH", "MEDIUM", "LOW")
BREAKAGE_CATEGORY_ORDER: tuple[str, ...] = (
    "Hook & Override",
    "Client -> API",
    "Field Lineage",
    "Workflow & RBAC",
    "Dormant Ref",
    "Process Gap",
)

_SEVERITY_RANK: dict[str, int] = {s: idx for idx, s in enumerate(BREAKAGE_SEVERITY_ORDER)}
_IGNORED_ROLES: frozenset[str] = frozenset({"Administrator", "All", "System Manager"})
_STD_META_FIELDS: frozenset[str] = frozenset(
    {
        "name",
        "owner",
        "creation",
        "modified",
        "modified_by",
        "docstatus",
        "idx",
        "naming_series",
        "workflow_state",
        "_user_tags",
        "_comments",
        "_assign",
        "_liked_by",
    }
)
_LAYOUT_FIELDTYPES: frozenset[str] = frozenset(
    {
        "Section Break",
        "Column Break",
        "Tab Break",
        "HTML",
        "Fold",
        "Heading",
        "Table",
        "Table MultiSelect",
        "Button",
    }
)
_TERMINAL_STATE_TOKENS: tuple[str, ...] = (
    "approved",
    "completed",
    "closed",
    "rejected",
    "cancelled",
    "canceled",
    "converted",
    "done",
    "settled",
    "issued",
    "published",
    "expired",
    "void",
)
_LIFECYCLE_CREATE_EVENTS: frozenset[str] = frozenset(
    {"before_submit", "on_submit", "after_insert", "on_update", "on_cancel", "before_cancel"}
)


@dataclass(slots=True)
class FunctionalBreakage:
    """Single static runtime crash risk, mismatch, or process deadlock finding."""

    rule_id: str
    category: str
    code: str
    severity: str
    title: str
    summary: str
    doctype: str = ""
    process_code: str = ""
    file_path: str = ""
    line: int = 1
    symbol: str = ""
    evidence: str = ""
    remediation: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize for HTML Studio payload and MCP JSON responses."""
        return asdict(self)


def audit_functional_breakages(
    report: BusinessFlowReport,
    *,
    dep_index: DependencyAppIndex | None = None,
    process_graph: ProcessGraph | None = None,
) -> list[FunctionalBreakage]:
    """Run all deterministic functional-breakage passes over an extracted flow report."""
    if not report.is_frappe:
        return []
    return _BreakageAuditor(
        report=report,
        dep_index=dep_index,
        process_graph=process_graph,
    ).audit()


class _BreakageAuditor:
    """Correlates hooks, JS calls, field lineage, workflows, RBAC, and dormancy."""

    def __init__(
        self,
        *,
        report: BusinessFlowReport,
        dep_index: DependencyAppIndex | None,
        process_graph: ProcessGraph | None,
    ) -> None:
        self.report = report
        self.dep_index = dep_index
        self.process_graph = process_graph
        self.repo_root = Path(report.repo_root).resolve() if report.repo_root else None
        self.custom_apps = set(report.app_names)
        self.dormant_dts = {d.doctype: d for d in report.dormant_doctypes}
        self.dt_to_process = _build_doctype_process_map(report)
        self.unused_by_symbol = {u.symbol: u for u in report.unused_functions}
        self._ast_wl_cache: dict[Path, set[tuple[str, int]]] = {}
        self._dep_custom_field_corpus: str | None = None
        self._custom_prefixes = tuple(f"{a}/" for a in sorted(self.custom_apps) if a)
        self.findings: list[FunctionalBreakage] = []
        self._seen: set[tuple[str, str, str, int, str]] = set()

    def audit(self) -> list[FunctionalBreakage]:
        self._check_hooks_and_overrides()
        self._check_client_js_api_contracts()
        self._check_field_lineage_and_mutations()
        self._check_workflows_and_rbac()
        self._check_dormant_references()
        self._check_blocked_process_gaps()
        return sorted(
            self.findings,
            key=lambda f: (
                _SEVERITY_RANK.get(f.severity, 9),
                f.category,
                f.doctype.lower(),
                f.file_path,
                f.line,
                f.code,
            ),
        )

    def _add(
        self,
        rule_id: str,
        category: str,
        code: str,
        severity: str,
        title: str,
        summary: str,
        *,
        doctype: str = "",
        file_path: str = "",
        line: int = 1,
        symbol: str = "",
        evidence: str = "",
        remediation: str = "",
    ) -> None:
        key = (code, doctype, file_path, line, symbol or title)
        if key in self._seen:
            return
        self._seen.add(key)
        self.findings.append(
            FunctionalBreakage(
                rule_id=rule_id,
                category=category,
                code=code,
                severity=severity,
                title=title,
                summary=summary,
                doctype=doctype,
                process_code=self.dt_to_process.get(doctype, "") if doctype else "",
                file_path=file_path,
                line=line,
                symbol=symbol,
                evidence=evidence,
                remediation=remediation,
            )
        )

    def _check_hooks_and_overrides(self) -> None:
        if self.dep_index is None:
            return
        for item in audit_frappe_hooks_and_overrides(self.dep_index):
            cat_code = str(item.get("category") or "")
            file_p = str(item.get("file_path") or "")
            line_no = int(item.get("line") or 1)
            msg = str(item.get("message") or "")
            dt_hint = ""
            for cand in _extract_backtick_tokens(msg):
                base_dt = cand.split(".", 1)[0]
                if base_dt in self.report.doctype_flows:
                    dt_hint = base_dt
                    break
            rule_id, remediation = _hook_rule_meta(cat_code)
            self._add(
                rule_id,
                "Hook & Override",
                cat_code,
                str(item.get("severity") or "MEDIUM"),
                cat_code.replace("_", " ").title(),
                msg,
                doctype=dt_hint,
                file_path=file_p,
                line=line_no,
                symbol=str(item.get("symbol_name") or ""),
                evidence=f"{file_p}:{line_no}",
                remediation=remediation,
            )

        for app in self.dep_index.apps:
            if not app.is_custom:
                continue
            hooks = self.dep_index.hooks_by_app.get(app.name)
            if hooks is None:
                continue
            app_root = Path(app.root)
            for dt_map in (hooks.all_doctype_js(), hooks.all_doctype_list_js()):
                for dt_name, rel_list in dt_map.items():
                    for rel_js in rel_list:
                        norm = rel_js.replace("\\", "/").lstrip("./")
                        if not norm or "/assets/" in norm or norm.startswith("assets/"):
                            continue
                        if any((app_root / p / norm).is_file() for p in ("", app.name)):
                            continue
                        ln = hooks.hook_locations.get(f"doctype_js:{dt_name}:{rel_js}", 1)
                        self._add(
                            "FB-HOOK-004",
                            "Hook & Override",
                            "BROKEN_DOCTYPE_JS",
                            "HIGH",
                            "Missing Client Script Wired in hooks.py",
                            f"`hooks.py` maps `{dt_name}` to missing script `{norm}`.",
                            doctype=dt_name,
                            file_path=hooks.hooks_file,
                            line=ln,
                            symbol=norm,
                            evidence=f"{hooks.hooks_file}:{ln}",
                            remediation=(
                                f"Restore `{norm}` or remove dangling `{dt_name}` hook entry."
                            ),
                        )

    def _check_client_js_api_contracts(self) -> None:
        if self.dep_index is None:
            return
        resolved_pkgs = set(self.dep_index.app_names()) | set(
            self.dep_index._module_roots.keys()
        )
        overrides: dict[str, str] = {}
        for app in self.dep_index.apps:
            hooks = self.dep_index.hooks_by_app.get(app.name)
            if hooks:
                overrides.update(hooks.override_whitelisted_methods)
        wl_syms = {p.symbol for p in self.report.whitelisted_apis}
        for ct in self.report.client_flows:
            if ct.doctype in self.dormant_dts:
                continue
            for target in ct.server_calls:
                ln = ct.server_call_lines.get(target, 1)
                if "." in target:
                    self._check_dotted_js_call(
                        ct.doctype,
                        ct.file_path,
                        ln,
                        target,
                        resolved_pkgs,
                        overrides,
                        wl_syms,
                    )
                else:
                    self._check_controller_js_call(
                        ct.doctype,
                        ct.file_path,
                        ln,
                        target,
                        wl_syms,
                    )

    def _check_dotted_js_call(
        self,
        ct_doctype: str,
        file_path: str,
        line: int,
        call_target: str,
        resolved_pkgs: set[str],
        overrides: dict[str, str],
        wl_syms: set[str],
    ) -> None:
        assert self.dep_index is not None
        top_pkg = call_target.split(".", 1)[0]
        if top_pkg not in resolved_pkgs:
            return
        effective = overrides.get(call_target, call_target)
        loc = self.dep_index.resolve_dotted_target(effective)
        if loc is None:
            short_sym = effective.rsplit(".", 1)[-1]
            unused = self.unused_by_symbol.get(short_sym)
            extra = (
                f" (`{short_sym}` exists in `{unused.file_path}:{unused.line}` as commented hook)"
                if unused and unused.commented_hook
                else ""
            )
            self._add(
                "FB-API-001",
                "Client -> API",
                "BROKEN_JS_API_CALL",
                "HIGH",
                "Client Script Calls Missing Server Endpoint",
                f"Client script `{file_path}` calls missing `{call_target}` in `{top_pkg}`{extra}.",
                doctype=ct_doctype,
                file_path=file_path,
                line=line,
                symbol=call_target,
                evidence=f"{file_path}:{line}",
                remediation=f"Restore `{call_target}` path and matching `@frappe.whitelist()`.",
            )
            return
        if loc.app in self.custom_apps and not self._is_whitelisted_loc(loc, wl_syms):
            self._add(
                "FB-API-002",
                "Client -> API",
                "UNWHITELISTED_JS_API_CALL",
                "HIGH",
                "Client Script Calls Un-Whitelisted Server Method",
                (
                    f"Call `{call_target}` resolves to `{loc.rel_path}:{loc.line_start}` without "
                    "`@frappe.whitelist()`, causing PermissionError at runtime."
                ),
                doctype=ct_doctype,
                file_path=file_path,
                line=line,
                symbol=call_target,
                evidence=f"{file_path}:{line} -> {loc.rel_path}:{loc.line_start}",
                remediation=f"Add `@frappe.whitelist()` to `{loc.symbol_name}`.",
            )

    def _check_controller_js_call(
        self,
        ct_doctype: str,
        file_path: str,
        line: int,
        method_name: str,
        wl_syms: set[str],
    ) -> None:
        if self.dep_index is None or not ct_doctype:
            return
        meta = self.dep_index.get_doctype(ct_doctype)
        if meta is None or meta.app not in self.custom_apps:
            return
        methods = self.dep_index.load_controller_methods(ct_doctype)
        if not methods:
            return
        loc = methods.get(method_name)
        if loc is None:
            self._add(
                "FB-API-001",
                "Client -> API",
                "BROKEN_JS_API_CALL",
                "MEDIUM",
                "frm.call Targets Missing Controller Method",
                (
                    f"`{file_path}` calls `frm.call('{method_name}')`, missing on `{ct_doctype}` "
                    "controller and mixins."
                ),
                doctype=ct_doctype,
                file_path=file_path,
                line=line,
                symbol=method_name,
                evidence=f"{file_path}:{line}",
                remediation=(
                    f"Define `@frappe.whitelist()` method `{method_name}` on `{ct_doctype}`."
                ),
            )
        elif loc.app in self.custom_apps and not self._is_whitelisted_loc(loc, wl_syms):
            self._add(
                "FB-API-002",
                "Client -> API",
                "UNWHITELISTED_JS_API_CALL",
                "HIGH",
                "frm.call Targets Non-Whitelisted Method",
                f"`frm.call('{method_name}')` resolves to `{loc.rel_path}:{loc.line_start}`.",
                doctype=ct_doctype,
                file_path=file_path,
                line=line,
                symbol=method_name,
                evidence=f"{file_path}:{line} -> {loc.rel_path}:{loc.line_start}",
                remediation=f"Decorate `{loc.symbol_name}` with `@frappe.whitelist()`.",
            )

    def _is_whitelisted_loc(self, loc: SymbolLocation, wl_syms: set[str]) -> bool:
        if loc.symbol_name in wl_syms or f"{loc.class_name}.{loc.symbol_name}" in wl_syms:
            return True
        if not loc.file_path:
            return True
        fpath = Path(loc.file_path)
        wl_set = self._ast_wl_cache.get(fpath)
        if wl_set is None:
            wl_set = _scan_ast_whitelisted_lines(fpath)
            self._ast_wl_cache[fpath] = wl_set
        return (loc.symbol_name, loc.line_start) in wl_set

    def _check_field_lineage_and_mutations(self) -> None:
        self._check_fetch_from_specs()
        self._check_python_field_mutations()
        self._check_auto_insert_required_fields()
        self._check_workflow_update_fields()

    def _field_schema_status(self, dt_name: str, fieldname: str) -> tuple[bool, bool]:
        names: set[str] = {sp.fieldname for sp in self.report.doctype_field_specs.get(dt_name, ())}
        if self.dep_index is not None:
            meta = self.dep_index.get_doctype(dt_name)
            if meta is not None:
                names.update(f.fieldname for f in meta.fields)
        return len(names) >= 3, (fieldname in _STD_META_FIELDS or fieldname in names)

    def _is_custom_source_file(self, rel_path: str) -> bool:
        if not rel_path:
            return False
        norm = rel_path.replace("\\", "/").lstrip("./")
        if self._custom_prefixes and norm.startswith(self._custom_prefixes):
            return True
        if self.repo_root is None:
            return False
        return (self.repo_root / norm).is_file() or any(
            (self.repo_root / app / norm).is_file() for app in self.custom_apps
        )

    def _check_fetch_from_specs(self) -> None:
        for dt_name, specs in self.report.doctype_field_specs.items():
            if dt_name in self.dormant_dts:
                continue
            by_fn = {sp.fieldname: sp for sp in specs}
            for sp in specs:
                if not (sp.is_custom and sp.fetch_from and "." in sp.fetch_from):
                    continue
                if not self._is_custom_source_file(sp.source_file):
                    continue
                parts = sp.fetch_from.strip().split(".")
                if len(parts) != 2 or not all(p.isidentifier() for p in parts):
                    continue
                link_fn, src_fn = parts
                link_sp = by_fn.get(link_fn)
                if link_sp is None:
                    self._add(
                        "FB-FLD-001",
                        "Field Lineage",
                        "BROKEN_FETCH_FROM",
                        "HIGH",
                        "Broken fetch_from Link Field",
                        (
                            f"`{dt_name}.{sp.fieldname}` uses `fetch_from='{sp.fetch_from}'`, "
                            f"but `{link_fn}` does not exist on `{dt_name}`."
                        ),
                        doctype=dt_name,
                        file_path=sp.source_file or "",
                        symbol=f"{dt_name}.{sp.fieldname}",
                        evidence=f"fetch_from={sp.fetch_from}",
                        remediation=f"Fix link field `{link_fn}` in `fetch_from` on `{dt_name}`.",
                    )
                    continue
                if link_sp.fieldtype == "Link" and link_sp.options:
                    loaded, exists = self._field_schema_status(link_sp.options, src_fn)
                    if loaded and not exists and not self._dep_app_declares_field(src_fn):
                        self._add(
                            "FB-FLD-001",
                            "Field Lineage",
                            "BROKEN_FETCH_FROM",
                            "MEDIUM",
                            "Broken fetch_from Source Field",
                            (
                                f"`{dt_name}.{sp.fieldname}` fetches `{sp.fetch_from}`, "
                                f"but `{src_fn}` was not found on `{link_sp.options}`."
                            ),
                            doctype=dt_name,
                            file_path=sp.source_file or "",
                            symbol=f"{dt_name}.{sp.fieldname}",
                            evidence=f"{link_sp.options}.{src_fn}",
                            remediation=(
                                f"Verify `{src_fn}` exists on `{link_sp.options}` or update "
                                "`fetch_from`."
                            ),
                        )

    def _check_python_field_mutations(self) -> None:
        all_specs = {
            dt: {sp.fieldname: sp for sp in specs}
            for dt, specs in self.report.doctype_field_specs.items()
        }
        for dt_name, prof in self.report.doctype_flows.items():
            if dt_name in self.dormant_dts:
                continue
            dt_meta = self.dep_index.get_doctype(dt_name) if self.dep_index else None
            for rule in prof.all_rules():
                if rule.kind != "field_mutation" or not rule.field_name:
                    continue
                target_dt = rule.target_doctype or dt_name
                if target_dt not in all_specs:
                    continue
                if " via `db_set`" in rule.summary or " via `set_value`" in rule.summary:
                    loaded, exists = self._field_schema_status(target_dt, rule.field_name)
                    if loaded and not exists:
                        self._add(
                            "FB-FLD-002",
                            "Field Lineage",
                            "MISSING_MUTATED_FIELD",
                            "MEDIUM",
                            "db_set / set_value Targets Unknown Field",
                            (
                                f"`{rule.file_path}:{rule.line}` writes `{rule.field_name}` on "
                                f"`{target_dt}`, absent from indexed schema."
                            ),
                            doctype=target_dt,
                            file_path=rule.file_path,
                            line=rule.line,
                            symbol=rule.field_name,
                            evidence=f"{rule.file_path}:{rule.line}",
                            remediation=(
                                f"Add `{rule.field_name}` Custom Field on `{target_dt}` or fix "
                                "the fieldname."
                            ),
                        )
                elif (
                    rule.event_name == "on_update_after_submit"
                    and "Sets `" in rule.summary
                    and not rule.ignore_mandatory
                ):
                    t_meta = (
                        self.dep_index.get_doctype(target_dt)
                        if self.dep_index and rule.target_doctype
                        else dt_meta
                    )
                    is_sub = bool(
                        (t_meta and t_meta.is_submittable)
                        or (not rule.target_doctype and prof.is_submittable)
                    )
                    sp = all_specs.get(target_dt, {}).get(rule.field_name)
                    if is_sub and sp is not None and not sp.allow_on_submit:
                        self._add(
                            "FB-FLD-004",
                            "Field Lineage",
                            "POST_SUBMIT_LOCKED_MUTATION",
                            "HIGH",
                            "Post-Submit Assignment Without allow_on_submit",
                            (
                                f"`on_update_after_submit` assigns `{target_dt}.{rule.field_name}`,"
                                " which has `allow_on_submit=0`."
                            ),
                            doctype=target_dt,
                            file_path=rule.file_path,
                            line=rule.line,
                            symbol=f"{target_dt}.{rule.field_name}",
                            evidence=f"{rule.file_path}:{rule.line}",
                            remediation=(
                                f"Enable `allow_on_submit` on `{target_dt}.{rule.field_name}` "
                                "or use `db_set(...)`."
                            ),
                        )

    def _check_auto_insert_required_fields(self) -> None:
        self_pop: dict[str, set[str]] = defaultdict(set)
        for dt_name, prof in self.report.doctype_flows.items():
            for ev_k in ("validate", "before_validate", "before_insert"):
                for fn_prof in prof.hook_events.get(ev_k, ()):
                    for r in fn_prof.rules:
                        if r.kind == "field_mutation" and r.field_name:
                            self_pop[dt_name].add(r.field_name)
            for cm in prof.controller_methods:
                if cm.event_or_kind in ("validate", "before_validate", "before_insert"):
                    for r in cm.rules:
                        if r.kind == "field_mutation" and r.field_name:
                            self_pop[dt_name].add(r.field_name)

        mapped: dict[tuple[str, str], set[str]] = defaultdict(set)
        for mv in self.report.field_movements:
            if mv.source_doctype and mv.target_doctype and mv.target_field:
                mapped[(mv.source_doctype, mv.target_doctype)].add(mv.target_field)

        for dt_name, prof in self.report.doctype_flows.items():
            if dt_name in self.dormant_dts:
                continue
            for fn_prof in _iter_fn_profiles(prof):
                ev = fn_prof.event_or_kind
                if ev not in _LIFECYCLE_CREATE_EVENTS and not ev.startswith(
                    ("cron", "daily", "hourly", "@")
                ):
                    continue
                for rule in fn_prof.rules:
                    if (
                        rule.kind != "doc_action"
                        or not rule.target_doctype
                        or rule.ignore_mandatory
                    ):
                        continue
                    if ".insert()" not in rule.summary and ".submit()" not in rule.summary:
                        continue
                    tgt_dt = rule.target_doctype
                    tgt_specs = self.report.doctype_field_specs.get(tgt_dt, ())
                    tgt_meta = self.dep_index.get_doctype(tgt_dt) if self.dep_index else None
                    is_custom_tgt_dt = bool(tgt_meta and tgt_meta.app in self.custom_apps)
                    reqd_custom = [
                        sp.fieldname
                        for sp in tgt_specs
                        if sp.reqd
                        and not sp.default
                        and not sp.fetch_from
                        and not sp.mandatory_depends_on
                        and sp.fieldtype not in _LAYOUT_FIELDTYPES
                        and sp.fieldname not in _STD_META_FIELDS
                        and (
                            is_custom_tgt_dt
                            or (sp.is_custom and self._is_custom_source_file(sp.source_file))
                        )
                    ]
                    if not reqd_custom:
                        continue
                    covered = (
                        set(rule.assigned_fields)
                        | mapped.get((dt_name, tgt_dt), set())
                        | self_pop.get(tgt_dt, set())
                    )
                    missing = [fn for fn in reqd_custom if fn not in covered]
                    if missing:
                        self._add(
                            "FB-FLD-003",
                            "Field Lineage",
                            "UNMAPPED_REQUIRED_TARGET_FIELD",
                            "HIGH",
                            "Auto-Persisted Cascade Misses Mandatory Custom Field",
                            (
                                f"`{dt_name}` ({ev}) inserts/submits `{tgt_dt}` without mapping "
                                f"mandatory custom field(s): `{', '.join(missing[:4])}`."
                            ),
                            doctype=tgt_dt,
                            file_path=rule.file_path,
                            line=rule.line,
                            symbol=f"{dt_name} -> {tgt_dt}",
                            evidence=f"{rule.file_path}:{rule.line}",
                            remediation=(
                                f"Populate `{', '.join(missing[:4])}` before `.insert()` on "
                                f"`{tgt_dt}` or add a default."
                            ),
                        )

    def _check_workflow_update_fields(self) -> None:
        for wf in self.report.workflows:
            if not wf.state_update_fields:
                continue
            prof = self.report.doctype_flows.get(wf.doctype)
            if not (prof and prof.is_submittable):
                continue
            specs_by_fn = {
                sp.fieldname: sp for sp in self.report.doctype_field_specs.get(wf.doctype, ())
            }
            for st_name, fld in wf.state_update_fields.items():
                if wf.state_docstatus.get(st_name) != 1:
                    continue
                sp = specs_by_fn.get(fld)
                if sp is not None and not sp.allow_on_submit:
                    self._add(
                        "FB-FLD-004",
                        "Field Lineage",
                        "POST_SUBMIT_LOCKED_MUTATION",
                        "HIGH",
                        "Workflow Updates Non-Allow-On-Submit Field",
                        (
                            f"Workflow `{wf.name}` state `{st_name}` (doc_status=1) updates "
                            f"`{wf.doctype}.{fld}`, which has `allow_on_submit=0`."
                        ),
                        doctype=wf.doctype,
                        file_path=sp.source_file or "",
                        symbol=f"{wf.doctype}.{fld}",
                        evidence=f"Workflow:{wf.name} [{st_name}]",
                        remediation=f"Set `allow_on_submit=1` on `{wf.doctype}.{fld}`.",
                    )

    def _check_workflows_and_rbac(self) -> None:
        rbac = self.report.rbac_model
        for wf in self.report.workflows:
            self._check_single_workflow(wf, rbac)
        if rbac is not None:
            self._check_cascade_permissions(rbac)

    def _check_single_workflow(self, wf: WorkflowSpec, rbac: RBACModel | None) -> None:
        outgoing: dict[str, list[Any]] = defaultdict(list)
        incoming: dict[str, list[Any]] = defaultdict(list)
        for tr in wf.transitions:
            if tr.state and tr.next_state:
                outgoing[tr.state].append(tr)
                incoming[tr.next_state].append(tr)

        for idx, st in enumerate(wf.states):
            if not st:
                continue
            if not outgoing.get(st):
                ds = wf.state_docstatus.get(st)
                is_term = ds in (1, 2) or (
                    ds is None and any(tok in st.lower() for tok in _TERMINAL_STATE_TOKENS)
                )
                if not is_term and len(wf.states) >= 2:
                    self._add(
                        "FB-WF-001",
                        "Workflow & RBAC",
                        "WORKFLOW_DEAD_END_STATE",
                        "HIGH",
                        "Workflow Intermediate State Has No Outgoing Transition",
                        (
                            f"Workflow `{wf.name}` state `{st}` on `{wf.doctype}` has 0 "
                            "outgoing transitions and is not a terminal submitted/cancelled state."
                        ),
                        doctype=wf.doctype,
                        symbol=f"{wf.name}:{st}",
                        evidence=f"Workflow:{wf.name}",
                        remediation=f"Add outgoing transition from `{st}` or mark it terminal.",
                    )
            if idx > 0 and wf.transitions and not incoming.get(st):
                ds = wf.state_docstatus.get(st)
                st_low = st.lower()
                # Cancelled (doc_status=2) & system-set terminal states (Converted) need no button
                if ds == 2 or any(tok in st_low for tok in ("cancelled", "canceled", "converted")):
                    continue
                self._add(
                    "FB-WF-002",
                    "Workflow & RBAC",
                    "WORKFLOW_UNREACHABLE_STATE",
                    "MEDIUM",
                    "Unreachable Workflow State",
                    f"Workflow `{wf.name}` state `{st}` on `{wf.doctype}` has 0 incoming edges.",
                    doctype=wf.doctype,
                    symbol=f"{wf.name}:{st}",
                    evidence=f"Workflow:{wf.name}",
                    remediation=f"Connect a transition into `{st}` or remove unused state.",
                )

        if wf.requesters and wf.approvers:
            overlap = sorted(
                (set(wf.requesters) & set(wf.approvers))
                - set(wf.direct_approvers)
                - _IGNORED_ROLES
            )
            distinct_mgrs = sorted((set(wf.approvers) - set(wf.requesters)) - _IGNORED_ROLES)
            if overlap and not distinct_mgrs:
                self._add(
                    "FB-WF-004",
                    "Workflow & RBAC",
                    "WORKFLOW_SOD_OVERLAP",
                    "LOW",
                    "Self-Approval Risk (Requester == Sole Approver)",
                    (
                        f"Workflow `{wf.name}` on `{wf.doctype}` shares requester/approver "
                        f"role(s) `{', '.join(overlap)}` with no independent manager role."
                    ),
                    doctype=wf.doctype,
                    symbol=wf.name,
                    evidence=f"Workflow:{wf.name}",
                    remediation="Assign a separate approver role for segregation of duties.",
                )

        if rbac is not None and self._has_complete_doctype_perms(wf.doctype):
            seen_role: set[tuple[str, str]] = set()
            for tr in wf.transitions:
                roles = tr.allowed_roles or ([tr.allowed_role] if tr.allowed_role else [])
                for role in roles:
                    if not role or role in _IGNORED_ROLES or (wf.doctype, role) in seen_role:
                        continue
                    if not _role_allows_transition(rbac, role, wf, tr):
                        seen_role.add((wf.doctype, role))
                        self._add(
                            "FB-WF-003",
                            "Workflow & RBAC",
                            "WORKFLOW_ROLE_LACKS_DOCPERM",
                            "HIGH",
                            "Workflow Role Lacks DocType Write/Submit Permission",
                            (
                                f"Workflow `{wf.name}` lets `{role}` run `{tr.action}` "
                                f"(`{tr.state} -> {tr.next_state}`), but `{role}` lacks "
                                f"Write/Submit permissions on `{wf.doctype}`."
                            ),
                            doctype=wf.doctype,
                            symbol=f"{wf.name}:{role}",
                            evidence=f"{tr.state} -> {tr.next_state} [{role}]",
                            remediation=(
                                f"Grant Write/Submit on `{wf.doctype}` to `{role}` or restrict "
                                "this transition."
                            ),
                        )

    def _has_complete_doctype_perms(self, dt_name: str) -> bool:
        if self.dep_index is None:
            return False
        meta = self.dep_index.get_doctype(dt_name)
        return bool(meta is not None and meta.json_path and meta.permissions)

    def _dep_app_declares_field(self, fieldname: str) -> bool:
        """Check non-base dependency apps for dynamically constructed Custom Field constants."""
        if self.dep_index is None or not fieldname:
            return False
        if self._dep_custom_field_corpus is None:
            parts: list[str] = []
            for app in self.dep_index.apps:
                if app.is_custom or app.name in ("frappe", "erpnext"):
                    continue
                app_root = Path(app.root)
                for cf_path in app_root.rglob("custom_field*.py"):
                    if any(part in {"node_modules", ".git", "tests"} for part in cf_path.parts):
                        continue
                    try:
                        if cf_path.stat().st_size <= 512 * 1024:
                            parts.append(cf_path.read_text(encoding="utf-8", errors="ignore"))
                    except OSError:
                        continue
            self._dep_custom_field_corpus = "\n".join(parts)
        return (
            f'"{fieldname}"' in self._dep_custom_field_corpus
            or f"'{fieldname}'" in self._dep_custom_field_corpus
        )

    def _check_cascade_permissions(self, rbac: RBACModel) -> None:
        for dt_name, prof in self.report.doctype_flows.items():
            if dt_name in self.dormant_dts or not self._has_complete_doctype_perms(dt_name):
                continue
            cand_roles = _candidate_trigger_roles(rbac, prof, dt_name)
            if not cand_roles:
                continue
            for fn_prof in _iter_fn_profiles(prof):
                if fn_prof.event_or_kind not in ("before_submit", "on_submit", "after_insert"):
                    continue
                for rule in fn_prof.rules:
                    if (
                        rule.kind != "doc_action"
                        or not rule.target_doctype
                        or rule.ignore_permissions
                    ):
                        continue
                    tgt_dt = rule.target_doctype
                    if not self._has_complete_doctype_perms(tgt_dt):
                        continue
                    needs_submit = ".submit()" in rule.summary
                    blocked: list[str] = []
                    for r in cand_roles:
                        if r in _IGNORED_ROLES:
                            continue
                        t_flags = _effective_role_flags(rbac, r, tgt_dt)
                        if not t_flags.get("create") or (
                            needs_submit and not t_flags.get("submit")
                        ):
                            blocked.append(r)
                    if blocked:
                        self._add(
                            "FB-RBAC-001",
                            "Workflow & RBAC",
                            "CASCADE_PERMISSION_MISMATCH",
                            "HIGH",
                            "Cascade Creates/Submits Target Without Permission Bypass",
                            (
                                f"`{dt_name}` ({fn_prof.event_or_kind}) creates/submits "
                                f"`{tgt_dt}` without `ignore_permissions=True`; role(s) "
                                f"`{', '.join(blocked[:4])}` lack target permissions."
                            ),
                            doctype=tgt_dt,
                            file_path=rule.file_path,
                            line=rule.line,
                            symbol=f"{dt_name} -> {tgt_dt}",
                            evidence=f"{rule.file_path}:{rule.line}",
                            remediation=(
                                "Grant target permissions to triggering roles or pass "
                                "`ignore_permissions=True`."
                            ),
                        )

    def _check_dormant_references(self) -> None:
        if not self.dormant_dts:
            return
        for dt_name, specs in self.report.doctype_field_specs.items():
            if dt_name in self.dormant_dts:
                continue
            for sp in specs:
                if (
                    sp.is_custom
                    and sp.fieldtype == "Link"
                    and sp.options in self.dormant_dts
                    and self._is_custom_source_file(sp.source_file)
                ):
                    self._add(
                        "FB-DORM-001",
                        "Dormant Ref",
                        "ACTIVE_REF_TO_DORMANT_DOCTYPE",
                        "HIGH",
                        "Active Custom Link Points to Dormant DocType",
                        (
                            f"Active field `{dt_name}.{sp.fieldname}` links to dormant/"
                            f"uninstalled DocType `{sp.options}`."
                        ),
                        doctype=dt_name,
                        file_path=sp.source_file or "",
                        symbol=f"{dt_name}.{sp.fieldname}",
                        evidence=f"Link -> {sp.options}",
                        remediation=f"Remove or migrate `{sp.fieldname}` off `{sp.options}`.",
                    )
        for dt_name, prof in self.report.doctype_flows.items():
            if dt_name in self.dormant_dts:
                continue
            for rule in prof.all_rules():
                if rule.target_doctype in self.dormant_dts:
                    self._add(
                        "FB-DORM-001",
                        "Dormant Ref",
                        "ACTIVE_REF_TO_DORMANT_DOCTYPE",
                        "HIGH",
                        "Active Handler References Dormant DocType",
                        (
                            f"Active `{dt_name}` code touches `{rule.target_doctype}`, which "
                            "is dormant or targets an uninstalled app."
                        ),
                        doctype=dt_name,
                        file_path=rule.file_path,
                        line=rule.line,
                        symbol=rule.target_doctype,
                        evidence=f"{rule.file_path}:{rule.line}",
                        remediation=f"Guard `{rule.target_doctype}` or remove dead reference.",
                    )

    def _check_blocked_process_gaps(self) -> None:
        active_out: dict[str, set[str]] = defaultdict(set)
        for tr in [*self.report.custom_transitions, *self.report.original_transitions]:
            if tr.get("overridden_by"):
                continue
            src = str(tr.get("from") or "").strip()
            dst = str(tr.get("to") or "").strip()
            if src and dst:
                active_out[src].add(dst)
        for tr in self.report.original_transitions:
            ov = str(tr.get("overridden_by") or "").strip()
            if not ov or "block" not in ov.lower():
                continue
            src = str(tr.get("from") or "").strip()
            dst = str(tr.get("to") or "").strip()
            if not src or dst in active_out.get(src, ()):
                continue
            if not active_out.get(src):
                self._add(
                    "FB-GAP-001",
                    "Process Gap",
                    "BLOCKED_PROCESS_GAP",
                    "MEDIUM",
                    "Blocked Standard Transition Leaves Dead-End",
                    (
                        f"`{ov}` blocks `{src} -> {dst}`, leaving `{src}` with 0 active "
                        "outgoing transitions."
                    ),
                    doctype=src,
                    symbol=ov,
                    evidence=f"{src} -X-> {dst}",
                    remediation=f"Confirm `{src}` intentionally ends or add replacement link.",
                )


def _iter_fn_profiles(prof: DocTypeFlowProfile) -> list[FunctionLogicProfile]:
    return [*prof.controller_methods, *[h for hs in prof.hook_events.values() for h in hs]]


def _candidate_trigger_roles(
    rbac: RBACModel, prof: DocTypeFlowProfile, dt_name: str
) -> list[str]:
    if prof.workflow and prof.workflow.requesters:
        return list(prof.workflow.requesters)
    return sorted(
        {
            p.role
            for p in rbac.permissions
            if p.doctype == dt_name
            and p.permlevel == 0
            and (p.create or p.submit)
            and p.role not in _IGNORED_ROLES
        }
    )


def _role_allows_transition(
    rbac: RBACModel, role: str, wf: WorkflowSpec, tr: Any
) -> bool:
    flags = _effective_role_flags(rbac, role, wf.doctype)
    is_cancel = "cancel" in tr.action.lower() or wf.state_docstatus.get(tr.next_state) == 2
    is_submit = wf.state_docstatus.get(tr.next_state) == 1
    if is_cancel:
        return bool(flags.get("cancel") or flags.get("write"))
    if is_submit:
        return bool(flags.get("submit") or flags.get("write"))
    return bool(flags.get("write") or flags.get("submit") or flags.get("create"))


def _effective_role_flags(model: RBACModel, role: str, dt_name: str) -> dict[str, int]:
    roles = {role}
    prof = model.roles.get(role)
    if prof is not None:
        roles.update(prof.absorbed_roles)
    return effective_role_perm_flags(model, roles, dt_name)


def _build_doctype_process_map(report: BusinessFlowReport) -> dict[str, str]:
    mapping: dict[str, str] = {}
    customized_codes = {cov.code for cov in report.erp_processes if cov.status == "customized"}
    # Pass 1 & 2: Prefer distinctive/backbone domain affinity over keyword spillover
    for spec in ERP_PROCESS_SPECS:
        if spec.code in customized_codes:
            for dt in spec.distinctive_doctypes:
                mapping.setdefault(dt, spec.code)
    for spec in ERP_PROCESS_SPECS:
        if spec.code in customized_codes:
            for dt in spec.backbone:
                mapping.setdefault(dt, spec.code)
    for cov in report.erp_processes:
        if cov.status == "customized":
            for dt in cov.custom_doctypes:
                mapping.setdefault(dt, cov.code)
    for cov in report.erp_processes:
        if cov.status == "customized":
            for dt in cov.active_doctypes:
                mapping.setdefault(dt, cov.code)
    return mapping


def _extract_backtick_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    while True:
        start = text.find("`", pos)
        if start == -1:
            break
        end = text.find("`", start + 1)
        if end == -1:
            break
        tokens.append(text[start + 1 : end])
        pos = end + 1
    return tokens


def _hook_rule_meta(cat_code: str) -> tuple[str, str]:
    if cat_code == "BROKEN_HOOK_PATH":
        return "FB-HOOK-001", "Fix dotted symbol path in `hooks.py` or restore target module."
    if cat_code == "HOOK_SIGNATURE_MISMATCH":
        return "FB-HOOK-002", "Update handler signature to accept `(doc, method=None)`."
    if cat_code == "OVERRIDE_MISSING_SUPER":
        return "FB-HOOK-003", "Call `super().<method>()` or document intentional replacement."
    return "FB-HOOK-000", "Inspect `hooks.py` wiring."


def _scan_ast_whitelisted_lines(fpath: Path) -> set[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    try:
        tree = ast.parse(fpath.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, SyntaxError):
        return out
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                expr = dec.func if isinstance(dec, ast.Call) else dec
                txt = ast.unparse(expr) if hasattr(ast, "unparse") else ""
                if txt.rsplit(".", 1)[-1] == "whitelist":
                    out.add((node.name, node.lineno))
                    break
    return out
