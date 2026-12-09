"""Generic multi-source Frappe RBAC, Workflow role, Field permlevel & Branch-Scope extractor."""

from __future__ import annotations

import ast
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from indexer.asset_filter import is_minified_or_built_asset
from indexer.frappe_deps import _SKIP_DIRS, DependencyAppIndex, ResolvedApp
from indexer.frappe_static_eval import FrappeStaticEvaluator

if TYPE_CHECKING:
    from indexer.field_lineage import DocTypeFieldSpec
    from indexer.process_mining import ProcessGraph

_PERM_FLAGS: tuple[str, ...] = (
    "read",
    "write",
    "create",
    "delete",
    "submit",
    "cancel",
    "amend",
    "report",
    "export",
    "import_",
    "share",
    "print",
    "email",
    "select",
)

_IGNORED_ROLES: frozenset[str] = frozenset({"Administrator", "Guest", "All"})
_PERM_INPUT_KEYS: frozenset[str] = frozenset(_PERM_FLAGS) | {"import"}

_JS_ROLE_RE = re.compile(
    r"""frappe\.user\.has_role\(\s*(?:['"]([^'"]+)['"]|\[([^\]]+)\])\s*\)"""
)


@dataclass(slots=True)
class RoleDocPerm:
    """Single Role permission rule row for one DocType and permlevel."""

    role: str
    doctype: str
    permlevel: int = 0
    if_owner: int = 0
    read: int = 0
    write: int = 0
    create: int = 0
    delete: int = 0
    submit: int = 0
    cancel: int = 0
    amend: int = 0
    report: int = 0
    export: int = 0
    import_: int = 0
    share: int = 0
    print: int = 0
    email: int = 0
    select: int = 0
    source: str = "doctype_json"
    source_file: str = ""


@dataclass(slots=True)
class WorkflowRoleAccess:
    """Structured requester / direct approver / approver breakdown per workflow."""

    doctype: str
    workflow_name: str
    requesters: list[str] = field(default_factory=list)
    direct_approvers: list[str] = field(default_factory=list)
    approvers: list[str] = field(default_factory=list)
    transition_roles: dict[str, list[str]] = field(default_factory=dict)


@dataclass(slots=True)
class FieldPermGroup:
    """Fields grouped under an elevated `permlevel > 0` on a DocType."""

    doctype: str
    permlevel: int
    fields: list[tuple[str, str]] = field(default_factory=list)
    read_roles: list[str] = field(default_factory=list)
    write_roles: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RuntimeRoleGuard:
    """Runtime Python / JS / User Permission role or branch restriction rule."""

    kind: str
    plain_summary: str
    restricted_roles: list[str] = field(default_factory=list)
    allowed_roles: list[str] = field(default_factory=list)
    doctypes: list[str] = field(default_factory=list)
    scope: str = "global"
    file_path: str = ""
    line: int = 1


@dataclass(slots=True)
class RoleProfileSummary:
    """Concise summary metadata for one Frappe Role."""

    role: str
    plain_title: str
    category: str
    is_custom_role: bool = False
    absorbed_roles: list[str] = field(default_factory=list)
    branch_scope: str = "global"
    report_modules: list[str] = field(default_factory=list)
    can_write_count: int = 0
    can_approve_count: int = 0
    guard_count: int = 0
    companion_roles: list[str] = field(default_factory=list)


@dataclass
class RBACModel:
    """Complete repository RBAC model across schema, workflows, permlevels, and code guards."""

    roles: dict[str, RoleProfileSummary] = field(default_factory=dict)
    permissions: list[RoleDocPerm] = field(default_factory=list)
    workflows: dict[str, WorkflowRoleAccess] = field(default_factory=dict)
    field_permlevels: dict[str, list[FieldPermGroup]] = field(default_factory=dict)
    guards: list[RuntimeRoleGuard] = field(default_factory=list)
    branch_restricted_roles: list[str] = field(default_factory=list)
    all_branch_roles: list[str] = field(default_factory=list)
    branch_guarded_doctypes: list[str] = field(default_factory=list)
    custom_matrix_files: list[str] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        """Return compact JSON summary for markdown reports & MCP responses."""
        ordered_roles = self._sorted_role_summaries()
        return {
            "role_count": len(ordered_roles),
            "custom_role_count": sum(1 for r in ordered_roles if r.is_custom_role),
            "roles": [asdict(r) for r in ordered_roles[:25]],
            "branch_restricted_roles": list(self.branch_restricted_roles),
            "all_branch_roles": list(self.all_branch_roles),
            "branch_guarded_doctype_count": len(self.branch_guarded_doctypes),
            "workflow_role_count": len(self.workflows),
            "permlevel_group_count": sum(len(v) for v in self.field_permlevels.values()),
            "guard_count": len(self.guards),
            "custom_matrix_files": list(self.custom_matrix_files),
        }

    def to_studio_dict(self, *, focus_doctypes: set[str] | None = None) -> dict[str, Any]:
        """Serialize compact Role -> DocType permissions, workflows, permlevels, and guards."""
        ordered_roles = self._sorted_role_summaries()
        active_role_names = {r.role for r in ordered_roles}

        # Filter permissions cleanly so Studio HTML size stays lean while covering all active DTs
        dt_scope = set(focus_doctypes) if focus_doctypes else set()
        dt_scope.update(self.workflows.keys())
        dt_scope.update(self.branch_guarded_doctypes)
        dt_scope.update(self.field_permlevels.keys())
        for row in self.permissions:
            if row.source in ("rbac_matrix", "custom_docperm", "python_setup", "python_prop_patch"):
                dt_scope.add(row.doctype)

        matrix: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        seen_dts: set[str] = set()
        for row in _precedence_filtered_rows(self.permissions, active_role_names):
            if dt_scope and row.doctype not in dt_scope:
                continue
            seen_dts.add(row.doctype)
            slot = matrix[row.role].setdefault(
                row.doctype,
                {"p0": {}, "permlevels": {}},
            )
            flags_dict = _compact_flags(row)
            if row.permlevel == 0:
                _merge_flag_dict(slot["p0"], flags_dict)
            else:
                pl_slot = slot["permlevels"].setdefault(str(row.permlevel), {})
                _merge_flag_dict(pl_slot, flags_dict)

        seen_dts.update(self.workflows.keys())
        seen_dts.update(self.branch_guarded_doctypes)
        return {
            "roles": [asdict(r) for r in ordered_roles],
            "doctypes": sorted(seen_dts),
            "matrix": dict(matrix),
            "workflows": {dt: asdict(wf) for dt, wf in sorted(self.workflows.items())},
            "fieldPermlevels": {
                dt: [
                    {
                        "permlevel": grp.permlevel,
                        "fields": [{"name": fn, "label": lbl} for fn, lbl in grp.fields],
                        "readRoles": grp.read_roles,
                        "writeRoles": grp.write_roles,
                    }
                    for grp in groups
                ]
                for dt, groups in sorted(self.field_permlevels.items())
            },
            "guards": [asdict(g) for g in self.guards[:60]],
            "branchRestrictedRoles": list(self.branch_restricted_roles),
            "allBranchRoles": list(self.all_branch_roles),
            "branchGuardedDoctypes": list(self.branch_guarded_doctypes),
            "customMatrixFiles": list(self.custom_matrix_files),
        }

    def _sorted_role_summaries(self) -> list[RoleProfileSummary]:
        return sorted(
            self.roles.values(),
            key=lambda r: (
                0 if r.is_custom_role else 1,
                -(r.can_approve_count * 3 + r.can_write_count),
                r.role.lower(),
            ),
        )


def extract_rbac_model(
    repo_root: Path,
    *,
    dep_index: DependencyAppIndex | None = None,
    process_graph: ProcessGraph | None = None,
    field_specs: dict[str, list[DocTypeFieldSpec]] | None = None,
) -> RBACModel:
    """Extract a complete repo-agnostic RBAC model from schemas, matrices, workflows & AST."""
    extractor = RBACExtractor(
        repo_root=repo_root,
        dep_index=dep_index,
        process_graph=process_graph,
        field_specs=field_specs,
    )
    return extractor.extract()


def evaluate_effective_permissions(
    model: RBACModel,
    selected_roles: list[str],
    *,
    branch_scope: str = "own",
    doctypes: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute effective additive permissions & branch locks for selected roles + branch mode."""
    chosen = {r.strip() for r in selected_roles if r and r.strip()}
    if not chosen:
        return {}

    has_all_branch = bool(chosen & set(model.all_branch_roles))
    has_branch_role = bool(chosen & set(model.branch_restricted_roles))
    is_branch_restricted = has_branch_role and not has_all_branch
    guarded_dts = set(model.branch_guarded_doctypes)

    # Aggregate raw permissions across chosen roles per DocType + permlevel
    by_dt_p0: dict[str, dict[str, int]] = defaultdict(dict)
    by_dt_pls: dict[str, dict[int, dict[str, int]]] = defaultdict(lambda: defaultdict(dict))
    for row in _precedence_filtered_rows(model.permissions, chosen):
        compact = _compact_flags(row)
        if row.permlevel == 0:
            _merge_flag_dict(by_dt_p0[row.doctype], compact)
        else:
            _merge_flag_dict(by_dt_pls[row.doctype][row.permlevel], compact)

    target_dts = (
        list(doctypes)
        if doctypes is not None
        else sorted(set(by_dt_p0) | set(model.workflows) | guarded_dts)
    )

    out: dict[str, dict[str, Any]] = {}
    for dt in target_dts:
        flags = dict(by_dt_p0.get(dt, {}))
        wf = model.workflows.get(dt)
        is_direct = bool(wf and chosen & set(wf.direct_approvers))
        is_approver = bool(wf and chosen & set(wf.approvers))
        is_requester = bool(wf and chosen & set(wf.requesters))
        wf_role = (
            "direct_approver"
            if is_direct
            else ("approver" if is_approver else ("requester" if is_requester else "none"))
        )

        other_branch_locked = is_branch_restricted and branch_scope == "other" and dt in guarded_dts
        can_act_raw = any(
            flags.get(k, 0) for k in ("write", "create", "submit", "cancel", "delete", "amend")
        )
        can_read = bool(flags.get("read") or flags.get("select") or can_act_raw or is_approver)

        if other_branch_locked and (can_act_raw or is_approver or is_requester):
            verdict = "blocked_branch"
            reason = "Read allowed across branches; writes/approvals locked to Own Branch"
        elif is_direct or is_approver:
            verdict = "approve"
            reason = (
                "Can create & self-approve"
                if is_direct
                else "Can review & Approve / Reject"
            )
        elif flags.get("submit") or flags.get("write") or flags.get("create") or is_requester:
            verdict = "write"
            if is_branch_restricted and dt in guarded_dts:
                reason = "Own Branch create/edit (approval required if workflow active)"
            else:
                reason = "Can create / edit / submit"
        elif can_read or flags.get("report"):
            verdict = "read"
            reason = "Read / Report access only"
        else:
            verdict = "none"
            reason = "No DocType permission assigned"

        out[dt] = {
            "verdict": verdict,
            "reason": reason,
            "flags": flags,
            "workflowRole": wf_role,
            "branchLockedOnOther": is_branch_restricted and dt in guarded_dts,
            "otherBranchBlocked": other_branch_locked,
            "permlevels": {
                str(lvl): dict(pl_f) for lvl, pl_f in sorted(by_dt_pls.get(dt, {}).items())
            },
        }
    return out


def effective_role_perm_flags(
    model: RBACModel,
    roles: set[str] | list[str] | tuple[str, ...],
    doctype: str,
    *,
    permlevel: int = 0,
) -> dict[str, int]:
    """Merge effective permission flags for `roles` with override precedence."""
    role_set = {r for r in roles if r}
    merged: dict[str, int] = {}
    if not role_set or not doctype:
        return merged
    candidates = [
        r
        for r in model.permissions
        if r.doctype == doctype and r.permlevel == permlevel and r.role in role_set
    ]
    for row in _precedence_filtered_rows(candidates, role_set):
        _merge_flag_dict(merged, _compact_flags(row))
    return merged


def _precedence_filtered_rows(
    rows: list[RoleDocPerm],
    roles: set[str],
) -> list[RoleDocPerm]:
    """Apply Frappe override precedence per `(role, doctype, permlevel)`."""
    grouped: dict[tuple[str, str, int], list[RoleDocPerm]] = defaultdict(list)
    for row in rows:
        if row.role in roles:
            grouped[(row.role, row.doctype, row.permlevel)].append(row)
    selected: list[RoleDocPerm] = []
    override_sources = ("custom_docperm", "rbac_matrix", "python_setup")
    for group in grouped.values():
        overrides = [r for r in group if r.source in override_sources]
        patches = [r for r in group if r.source == "python_prop_patch"]
        if overrides:
            selected.extend(overrides)
        else:
            selected.extend(r for r in group if r.source == "doctype_json")
        selected.extend(patches)
    return selected


class RBACExtractor:
    """Stateless multi-pass RBAC extractor over a Frappe app and its bench dependencies."""

    def __init__(
        self,
        *,
        repo_root: Path,
        dep_index: DependencyAppIndex | None,
        process_graph: ProcessGraph | None,
        field_specs: dict[str, list[DocTypeFieldSpec]] | None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.dep_index = dep_index
        self.process_graph = process_graph
        self.field_specs = field_specs or {}
        self.model = RBACModel()
        self._role_absorbs: dict[str, list[str]] = {}
        self._role_reports: dict[str, list[str]] = {}
        self._custom_roles: set[str] = set()
        self._companion_roles: dict[str, set[str]] = defaultdict(set)
        self._all_branch_roles: set[str] = set()
        self._branch_restricted_roles: set[str] = set()
        self._branch_guarded_dts: set[str] = set()

    def extract(self) -> RBACModel:
        """Run all 5 extraction passes and summarize discovered roles."""
        self._pass1_schema_and_fixture_perms()
        self._pass2_declarative_matrices()
        self._pass3_workflows()
        self._pass4_ast_runtime_guards()
        self._pass5_field_permlevels()
        self._build_role_summaries()
        return self.model

    def _pass1_schema_and_fixture_perms(self) -> None:
        if self.dep_index is None:
            return
        for dt_name, meta in self.dep_index.doctypes.items():
            if meta.istable:
                continue
            for perm in meta.permissions:
                role = str(perm.role or "").strip()
                if not role or role in _IGNORED_ROLES:
                    continue
                self.model.permissions.append(
                    RoleDocPerm(
                        role=role,
                        doctype=dt_name,
                        permlevel=int(perm.permlevel or 0),
                        if_owner=int(perm.if_owner or 0),
                        read=int(perm.read or 0),
                        write=int(perm.write or 0),
                        create=int(perm.create or 0),
                        delete=int(perm.delete or 0),
                        submit=int(perm.submit or 0),
                        cancel=int(perm.cancel or 0),
                        amend=int(perm.amend or 0),
                        source="doctype_json",
                        source_file=meta.json_path,
                    )
                )

        # Scan Custom DocPerm JSON fixtures across custom apps
        for app in self._custom_apps():
            for fpath in _iter_app_files(Path(app.root), suffixes=(".json",)):
                data = _read_json(fpath)
                if not isinstance(data, list):
                    continue
                rel = _safe_rel(fpath, self.repo_root)
                for rec in data:
                    if not isinstance(rec, dict):
                        continue
                    dt = rec.get("doctype")
                    if dt == "Role" and rec.get("role_name"):
                        rname = str(rec["role_name"]).strip()
                        if rname and rname not in _IGNORED_ROLES:
                            self._custom_roles.add(rname)
                    elif dt == "Custom DocPerm" and rec.get("parent") and rec.get("role"):
                        rname = str(rec["role"]).strip()
                        if not rname or rname in _IGNORED_ROLES:
                            continue
                        self._custom_roles.add(rname)
                        self.model.permissions.append(
                            _row_from_dict(
                                role=rname,
                                doctype=str(rec["parent"]).strip(),
                                raw=rec,
                                source="custom_docperm",
                                source_file=rel,
                            )
                        )

    def _pass2_declarative_matrices(self) -> None:
        roots = [Path(a.root) for a in self._custom_apps()] or [self.repo_root]
        for root in roots:
            for fpath in _iter_app_files(root, suffixes=(".json",)):
                data = _read_json(fpath)
                if not isinstance(data, dict):
                    continue
                roles_map = data.get("roles")
                if not isinstance(roles_map, dict):
                    continue
                if not any(
                    isinstance(spec, dict) and isinstance(spec.get("doctypes"), dict)
                    for spec in roles_map.values()
                ):
                    continue
                rel = _safe_rel(fpath, self.repo_root)
                self.model.custom_matrix_files.append(rel)
                rep_mods = data.get("report_modules")
                for rname, spec in roles_map.items():
                    if not isinstance(spec, dict):
                        continue
                    role = str(rname).strip()
                    if not role or role in _IGNORED_ROLES:
                        continue
                    self._custom_roles.add(role)
                    absorbs = [str(x).strip() for x in (spec.get("absorbs") or []) if x]
                    if absorbs:
                        self._role_absorbs[role] = absorbs
                    if isinstance(rep_mods, dict) and isinstance(rep_mods.get(role), list):
                        self._role_reports[role] = [str(m) for m in rep_mods[role] if m]
                    dt_map = spec.get("doctypes")
                    if not isinstance(dt_map, dict):
                        continue
                    for dt_name, rows in dt_map.items():
                        if not isinstance(rows, list):
                            continue
                        for raw_row in rows:
                            if isinstance(raw_row, dict):
                                self.model.permissions.append(
                                    _row_from_dict(
                                        role=role,
                                        doctype=str(dt_name).strip(),
                                        raw=raw_row,
                                        source="rbac_matrix",
                                        source_file=rel,
                                    )
                                )

    def _pass3_workflows(self) -> None:
        if self.process_graph is None:
            return
        for dt_name, wf in self.process_graph.workflows.items():
            reqs = list(wf.requesters)
            direct = list(wf.direct_approvers)
            apprs = list(wf.approvers)
            tr_roles: dict[str, list[str]] = {}
            for tr in wf.transitions:
                roles = list(tr.allowed_roles)
                if not roles and tr.allowed_role:
                    roles = [
                        r.strip()
                        for r in tr.allowed_role.split(",")
                        if r.strip() and r.strip() != "(+)"
                    ]
                if roles:
                    key = f"{tr.state} -> {tr.action} -> {tr.next_state}"
                    tr_roles[key] = roles
                    if tr.action.lower() in ("approve", "reject", "confirm", "close") or (
                        "approved" in tr.next_state.lower()
                    ):
                        for r in roles:
                            if r not in apprs and r not in direct:
                                apprs.append(r)
                    elif tr.state.lower() in ("draft", "open", "pending"):
                        for r in roles:
                            if r not in reqs and r not in apprs and r not in direct:
                                reqs.append(r)

            if not (reqs or direct or apprs or tr_roles):
                continue
            self.model.workflows[dt_name] = WorkflowRoleAccess(
                doctype=dt_name,
                workflow_name=wf.name,
                requesters=reqs,
                direct_approvers=direct,
                approvers=list(dict.fromkeys([*direct, *apprs])),
                transition_roles=tr_roles,
            )

    def _pass4_ast_runtime_guards(self) -> None:
        apps = self._custom_apps()
        for app in apps:
            app_root = Path(app.root)
            evaluator = FrappeStaticEvaluator(app_root=app_root, app_name=app.name)
            hooks_dt_by_sym = self._hook_symbol_map(app.name)

            for py_path in _iter_app_files(app_root, suffixes=(".py",)):
                rel = _safe_rel(py_path, self.repo_root)
                text = py_path.read_text(encoding="utf-8", errors="replace")
                tree = _safe_parse(text, py_path)
                if tree is None:
                    continue
                env = evaluator.evaluate_module(tree)
                self._scan_python_docperms(tree, env, evaluator, rel)
                self._harvest_role_constants(env)
                self._scan_module_guards(tree, env, rel, hooks_dt_by_sym)

            for js_path in _iter_app_files(app_root, suffixes=(".js",)):
                if is_minified_or_built_asset(js_path):
                    continue
                self._scan_js_role_checks(js_path, app.name)

        self.model.all_branch_roles = sorted(self._all_branch_roles)
        self.model.branch_restricted_roles = sorted(self._branch_restricted_roles)
        self.model.branch_guarded_doctypes = sorted(self._branch_guarded_dts)

    def _scan_python_docperms(
        self,
        tree: ast.Module,
        env: dict[str, Any],
        evaluator: FrappeStaticEvaluator,
        rel: str,
    ) -> None:
        """Extract Python-defined Role/Custom DocPerm configs and permission API calls."""
        known_dts = (
            (set(self.dep_index.doctypes) if self.dep_index else set())
            | set(self.field_specs)
            | set(self.model.workflows)
        )
        seen_keys: set[tuple[str, str, int, str]] = set()

        def _append_perm(
            role_name: str,
            dt_name: str,
            raw: dict[str, Any],
            *,
            source: str,
        ) -> None:
            rname = role_name.strip()
            dname = dt_name.strip()
            if not rname or not dname or rname in _IGNORED_ROLES:
                return
            row = _row_from_dict(
                role=rname,
                doctype=dname,
                raw=raw,
                source=source,
                source_file=rel,
            )
            key = (row.role, row.doctype, row.permlevel, row.source)
            if source == "python_setup" and key in seen_keys:
                return
            seen_keys.add(key)
            self.model.permissions.append(row)

        for var_name, val in env.items():
            if isinstance(val, dict):
                has_perm_hint = "perm" in var_name.lower() or "rbac" in var_name.lower()
                for dt_key, rows in val.items():
                    if not isinstance(dt_key, str) or not isinstance(rows, list):
                        continue
                    dt_clean = dt_key.strip()
                    if not dt_clean or not dt_clean[:1].isupper():
                        continue
                    if dt_clean not in known_dts and not (
                        has_perm_hint
                        and rows
                        and all(
                            isinstance(r, dict)
                            and isinstance(r.get("role"), str)
                            and bool(set(r) & _PERM_INPUT_KEYS)
                            for r in rows
                        )
                    ):
                        continue
                    for entry in rows:
                        if not isinstance(entry, dict):
                            continue
                        rname = entry.get("role")
                        if isinstance(rname, str) and (set(entry) & _PERM_INPUT_KEYS):
                            _append_perm(rname, dt_clean, entry, source="python_setup")
            elif isinstance(val, (list, tuple)):
                for entry in val:
                    if not isinstance(entry, dict):
                        continue
                    rname = entry.get("role")
                    dt_val = entry.get("parent") or entry.get("doctype")
                    if (
                        isinstance(rname, str)
                        and isinstance(dt_val, str)
                        and dt_val not in ("Custom DocPerm", "DocPerm")
                        and (set(entry) & _PERM_INPUT_KEYS)
                    ):
                        _append_perm(rname, dt_val, entry, source="python_setup")

        for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
            tail = _call_tail(call.func)
            if tail == "add_permission":
                dt_v = _eval_call_arg(call, 0, "doctype", evaluator, env)
                r_v = _eval_call_arg(call, 1, "role", evaluator, env)
                lvl_v = _eval_call_arg(call, 2, "permlevel", evaluator, env)
                pt_v = _eval_call_arg(call, 3, "ptype", evaluator, env) or "read"
                if isinstance(dt_v, str) and isinstance(r_v, str) and isinstance(pt_v, str):
                    if pt_v in _PERM_INPUT_KEYS:
                        lvl = int(lvl_v) if isinstance(lvl_v, (int, bool)) else 0
                        _append_perm(
                            r_v, dt_v, {"permlevel": lvl, pt_v: 1}, source="python_prop_patch"
                        )
            elif tail == "update_permission_property":
                dt_v = _eval_call_arg(call, 0, "doctype", evaluator, env)
                r_v = _eval_call_arg(call, 1, "role", evaluator, env)
                lvl_v = _eval_call_arg(call, 2, "permlevel", evaluator, env)
                pt_v = _eval_call_arg(call, 3, "ptype", evaluator, env)
                val_v = _eval_call_arg(call, 4, "value", evaluator, env)
                if (
                    isinstance(dt_v, str)
                    and isinstance(r_v, str)
                    and isinstance(pt_v, str)
                    and pt_v in _PERM_INPUT_KEYS
                    and bool(val_v)
                ):
                    lvl = int(lvl_v) if isinstance(lvl_v, (int, bool)) else 0
                    _append_perm(r_v, dt_v, {"permlevel": lvl, pt_v: 1}, source="python_prop_patch")
            elif tail == "get_doc" and call.args and isinstance(call.args[0], ast.Dict):
                doc_dict = evaluator.eval_expr(call.args[0], env)
                if not isinstance(doc_dict, dict):
                    continue
                if (
                    doc_dict.get("doctype") == "Custom DocPerm"
                    and isinstance(doc_dict.get("parent"), str)
                    and isinstance(doc_dict.get("role"), str)
                    and (set(doc_dict) & _PERM_INPUT_KEYS)
                ):
                    _append_perm(
                        doc_dict["role"],
                        doc_dict["parent"],
                        doc_dict,
                        source="python_setup",
                    )

    def _harvest_role_constants(self, env: dict[str, Any]) -> None:
        for name, val in env.items():
            upper = name.upper()
            if "ROLE" not in upper:
                continue
            if isinstance(val, dict):
                # Companion switches e.g. {BRANCH_MANAGER: "Helpdesk User"}
                for k, v in val.items():
                    if isinstance(k, str) and isinstance(v, str):
                        self._companion_roles[k].add(v)
                continue
            role_set = _extract_str_set(val)
            if not role_set:
                continue
            if "ALL_BRANCH" in upper or "DIRECTOR" in upper:
                self._all_branch_roles.update(role_set)
            elif "BRANCH_ROLE" in upper:
                self._branch_restricted_roles.update(role_set)

        for key, val in env.items():
            if "LOCATION" in key.upper() and "DOCTYPE" in key.upper():
                if isinstance(val, (dict, list, tuple, set, frozenset)):
                    for item in val:
                        if isinstance(item, str) and item[:1].isupper():
                            self._branch_guarded_dts.add(item)

    def _scan_module_guards(
        self,
        tree: ast.Module,
        env: dict[str, Any],
        rel: str,
        hooks_dt_by_sym: dict[str, list[str]],
    ) -> None:
        for fn in _iter_functions(tree):
            calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
            has_perm_throw = _has_permission_throw(fn)
            has_branch_check = any(
                k in fn.name.lower() for k in ("branch", "location")
            ) or _mentions_branch_field(fn)

            # 1) User Permission automation
            for call in calls:
                cname = _call_tail(call.func)
                if cname in ("get_doc", "set_value") and _call_targets_doctype(
                    call, "User Permission"
                ):
                    self.model.guards.append(
                        RuntimeRoleGuard(
                            kind="user_permission",
                            plain_summary=(
                                f"Syncs default User Permission ({fn.name}) "
                                "for automatic branch/entity defaulting"
                            ),
                            scope="global",
                            file_path=rel,
                            line=fn.lineno,
                        )
                    )

            # 2) Explicit role checks (has_any_role / only_for / has_role)
            checked_roles: list[str] = []
            for call in calls:
                cname = _call_tail(call.func)
                if cname in ("has_any_role", "only_for", "has_role"):
                    arg = call.args[0] if call.args else None
                    checked_roles.extend(_resolve_roles_from_expr(arg, env))

            checked_roles = list(dict.fromkeys(r for r in checked_roles if r not in _IGNORED_ROLES))
            if not checked_roles and not (has_branch_check and has_perm_throw):
                continue

            linked_dts = list(hooks_dt_by_sym.get(fn.name, []))
            if has_branch_check and not self._branch_guarded_dts and linked_dts:
                self._branch_guarded_dts.update(linked_dts)

            if "branch" in fn.name.lower() and has_branch_check and (
                "restrict" in fn.name.lower() or "validate_branch" in fn.name.lower()
            ):
                kind = "branch_isolation"
                scope = "own_branch_write"
                summary = (
                    "Enforces Own-Branch create/edit/cancel lock for branch roles; "
                    "read stays cross-branch"
                )
            elif has_perm_throw and checked_roles:
                kind = "role_gate"
                scope = "restricted"
                doc_part = f" on {', '.join(linked_dts[:2])}" if linked_dts else ""
                summary = f"Only [{', '.join(checked_roles[:3])}] permitted{doc_part} ({fn.name})"
            elif has_perm_throw:
                kind = "branch_guard" if has_branch_check else "role_gate"
                scope = "own_branch_write" if has_branch_check else "restricted"
                doc_part = f" on {', '.join(linked_dts[:2])}" if linked_dts else ""
                summary = (
                    f"Enforces branch & ownership permission check{doc_part} ({fn.name})"
                    if has_branch_check
                    else f"Permission check enforced{doc_part} ({fn.name})"
                )
            else:
                kind = "role_check"
                scope = "conditional"
                summary = f"Role check [{', '.join(checked_roles[:3])}] in {fn.name}"

            self.model.guards.append(
                RuntimeRoleGuard(
                    kind=kind,
                    plain_summary=summary,
                    restricted_roles=list(self._branch_restricted_roles)
                    if kind == "branch_isolation"
                    else [],
                    allowed_roles=list(self._all_branch_roles)
                    if kind == "branch_isolation"
                    else checked_roles,
                    doctypes=linked_dts,
                    scope=scope,
                    file_path=rel,
                    line=fn.lineno,
                )
            )

    def _scan_js_role_checks(self, js_path: Path, app_name: str) -> None:
        text = js_path.read_text(encoding="utf-8", errors="replace")
        roles_found: list[str] = []
        for m in _JS_ROLE_RE.finditer(text):
            if m.group(1):
                roles_found.append(m.group(1).strip())
            elif m.group(2):
                roles_found.extend(
                    part.strip().strip("'\"")
                    for part in m.group(2).split(",")
                    if part.strip().strip("'\"")
                )
        roles_found = list(dict.fromkeys(r for r in roles_found if r not in _IGNORED_ROLES))
        if not roles_found:
            return
        rel = _safe_rel(js_path, self.repo_root)
        dts = self._js_doctypes_for_rel(app_name, js_path)
        self.model.guards.append(
            RuntimeRoleGuard(
                kind="client_role_ui",
                plain_summary=(
                    f"Form UI button/field rule checks [{', '.join(roles_found[:3])}]"
                ),
                allowed_roles=roles_found,
                doctypes=dts,
                scope="conditional",
                file_path=rel,
                line=1,
            )
        )

    def _pass5_field_permlevels(self) -> None:
        # Index roles per (doctype, permlevel)
        perms_by_lvl: dict[tuple[str, int], tuple[list[str], list[str]]] = {}
        perm_roles = {r.role for r in self.model.permissions if r.role not in _IGNORED_ROLES}
        for row in _precedence_filtered_rows(self.model.permissions, perm_roles):
            if row.permlevel <= 0:
                continue
            r_list, w_list = perms_by_lvl.setdefault((row.doctype, row.permlevel), ([], []))
            if row.read and row.role not in r_list:
                r_list.append(row.role)
            if row.write and row.role not in w_list:
                w_list.append(row.role)

        # Gather fields with permlevel > 0 from both DepIndex metadata and FieldLineage specs
        grouped: dict[tuple[str, int], list[tuple[str, str]]] = defaultdict(list)
        seen_keys: set[tuple[str, int, str]] = set()
        if self.dep_index is not None:
            for dt_name, meta in self.dep_index.doctypes.items():
                if meta.istable:
                    continue
                for fld in meta.fields:
                    lvl = int(fld.permlevel or 0)
                    if lvl <= 0:
                        continue
                    key = (dt_name, lvl, fld.fieldname)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        grouped[(dt_name, lvl)].append(
                            (fld.fieldname, fld.label or fld.fieldname.replace("_", " ").title())
                        )
        for dt_name, specs in self.field_specs.items():
            for sp in specs:
                if sp.permlevel <= 0:
                    continue
                key = (dt_name, sp.permlevel, sp.fieldname)
                if key not in seen_keys:
                    seen_keys.add(key)
                    grouped[(dt_name, sp.permlevel)].append(
                        (sp.fieldname, sp.fieldname.replace("_", " ").title())
                    )

        for (dt_name, lvl), flds in sorted(grouped.items()):
            r_roles, w_roles = perms_by_lvl.get((dt_name, lvl), ([], []))
            self.model.field_permlevels.setdefault(dt_name, []).append(
                FieldPermGroup(
                    doctype=dt_name,
                    permlevel=lvl,
                    fields=flds[:12],
                    read_roles=sorted(r_roles),
                    write_roles=sorted(w_roles),
                )
            )

    def _build_role_summaries(self) -> None:
        write_dts: dict[str, set[str]] = defaultdict(set)
        all_seen_roles: set[str] = set(self._custom_roles)
        perm_roles = {r.role for r in self.model.permissions if r.role not in _IGNORED_ROLES}
        for row in _precedence_filtered_rows(self.model.permissions, perm_roles):
            if row.role in self._custom_roles or row.source != "doctype_json":
                all_seen_roles.add(row.role)
            if row.permlevel == 0 and (row.write or row.create or row.submit):
                write_dts[row.role].add(row.doctype)

        approve_dts: dict[str, set[str]] = defaultdict(set)
        for dt_name, wf in self.model.workflows.items():
            for r in (*wf.direct_approvers, *wf.approvers):
                if r not in _IGNORED_ROLES:
                    all_seen_roles.add(r)
                    approve_dts[r].add(dt_name)
            for r in wf.requesters:
                if r not in _IGNORED_ROLES:
                    all_seen_roles.add(r)

        guard_counts: dict[str, int] = defaultdict(int)
        for g in self.model.guards:
            for r in (*g.allowed_roles, *g.restricted_roles):
                if r not in _IGNORED_ROLES:
                    all_seen_roles.add(r)
                    guard_counts[r] += 1

        # Include core branch/helpdesk roles declared in constants even without matrix rows
        for r in (*self._all_branch_roles, *self._branch_restricted_roles):
            if r not in _IGNORED_ROLES:
                all_seen_roles.add(r)

        for role in sorted(all_seen_roles):
            bscope = (
                "all_branches"
                if role in self._all_branch_roles
                else ("own_branch_write" if role in self._branch_restricted_roles else "global")
            )
            self.model.roles[role] = RoleProfileSummary(
                role=role,
                plain_title=_plain_role_title(role),
                category=_classify_role_category(role),
                is_custom_role=role in self._custom_roles
                or role in self._role_absorbs
                or role in self._all_branch_roles
                or role in self._branch_restricted_roles,
                absorbed_roles=self._role_absorbs.get(role, []),
                branch_scope=bscope,
                report_modules=self._role_reports.get(role, []),
                can_write_count=len(write_dts.get(role, ())),
                can_approve_count=len(approve_dts.get(role, ())),
                guard_count=guard_counts.get(role, 0),
                companion_roles=sorted(self._companion_roles.get(role, ())),
            )

    def _custom_apps(self) -> list[ResolvedApp]:
        if self.dep_index is None:
            return []
        custom = [a for a in self.dep_index.apps if a.is_custom]
        return custom or list(self.dep_index.apps)

    def _hook_symbol_map(self, app_name: str) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        if self.dep_index is None:
            return out
        hb = self.dep_index.hooks_by_app.get(app_name)
        if hb is None:
            return out
        for dt_name, ev_map in hb.doc_events.items():
            for dotted_list in ev_map.values():
                for dotted in dotted_list:
                    sym = dotted.rsplit(".", 1)[-1]
                    if dt_name not in out[sym]:
                        out[sym].append(dt_name)
                    if "branch" in sym.lower() and dt_name != "*":
                        self._branch_guarded_dts.add(dt_name)
        for dotted in hb.override_whitelisted_methods.values():
            sym = dotted.rsplit(".", 1)[-1]
            out[sym]
        return out

    def _js_doctypes_for_rel(self, app_name: str, js_path: Path) -> list[str]:
        if self.dep_index is None:
            return []
        hb = self.dep_index.hooks_by_app.get(app_name)
        if hb is None:
            return []
        norm = js_path.as_posix()
        dts: list[str] = []
        for dt_name, paths in hb.all_doctype_js().items():
            if any(norm.endswith(p.lstrip("/")) for p in paths):
                dts.append(dt_name)
        return dts


def _row_from_dict(
    *,
    role: str,
    doctype: str,
    raw: dict[str, Any],
    source: str,
    source_file: str,
) -> RoleDocPerm:
    return RoleDocPerm(
        role=role,
        doctype=doctype,
        permlevel=int(raw.get("permlevel", 0) or 0),
        if_owner=int(raw.get("if_owner", 0) or 0),
        read=int(raw.get("read", 0) or 0),
        write=int(raw.get("write", 0) or 0),
        create=int(raw.get("create", 0) or 0),
        delete=int(raw.get("delete", 0) or 0),
        submit=int(raw.get("submit", 0) or 0),
        cancel=int(raw.get("cancel", 0) or 0),
        amend=int(raw.get("amend", 0) or 0),
        report=int(raw.get("report", 0) or 0),
        export=int(raw.get("export", 0) or 0),
        import_=int(raw.get("import", raw.get("import_", 0)) or 0),
        share=int(raw.get("share", 0) or 0),
        print=int(raw.get("print", 0) or 0),
        email=int(raw.get("email", 0) or 0),
        select=int(raw.get("select", 0) or 0),
        source=source,
        source_file=source_file,
    )


def _compact_flags(row: RoleDocPerm) -> dict[str, int]:
    out: dict[str, int] = {}
    for flag in _PERM_FLAGS:
        val = int(getattr(row, flag, 0) or 0)
        if val:
            out[flag] = 1
    if row.if_owner:
        out["if_owner"] = 1
    return out


def _merge_flag_dict(dest: dict[str, int], src: dict[str, int]) -> None:
    for k, v in src.items():
        if v:
            dest[k] = 1


def _classify_role_category(role: str) -> str:
    low = role.lower()
    if any(k in low for k in ("director", "system manager", "admin")):
        return "Executive / Admin"
    if "operation" in low:
        return "Operations"
    if "branch" in low:
        return "Branch Lead"
    if any(k in low for k in ("sales", "quotation", "crm")):
        return "Sales"
    if any(k in low for k in ("purchase", "buying", "procure")):
        return "Buying"
    if any(k in low for k in ("finance", "account", "treasury")):
        return "Finance"
    if any(k in low for k in ("helpdesk", "agent", "support")):
        return "Support"
    return "Standard / Other"


def _plain_role_title(role: str) -> str:
    if role == "System Manager":
        return "Site Admin"
    if "Quotation" in role:
        return "Quote & Item Specialist"
    if role.endswith("Sales User"):
        return "Sales Representative"
    if role.endswith("Purchase User"):
        return "Purchase Buyer"
    return role


def _extract_str_set(val: Any) -> set[str]:
    if isinstance(val, (list, tuple, set, frozenset)):
        return {
            str(x).strip()
            for x in val
            if isinstance(x, str) and x.strip() and x.strip() not in _IGNORED_ROLES
        }
    return set()


def _resolve_roles_from_expr(expr: ast.AST | None, env: dict[str, Any]) -> list[str]:
    if expr is None:
        return []
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return [expr.value.strip()]
    if isinstance(expr, ast.Name) and expr.id in env:
        return sorted(_extract_str_set(env[expr.id]))
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        out: list[str] = []
        for elt in expr.elts:
            if isinstance(elt, ast.Starred):
                out.extend(_resolve_roles_from_expr(elt.value, env))
            else:
                out.extend(_resolve_roles_from_expr(elt, env))
        return list(dict.fromkeys(out))
    return []


def _iter_functions(tree: ast.Module) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    out: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(node)
    return out


def _has_permission_throw(fn: ast.AST) -> bool:
    for call in (n for n in ast.walk(fn) if isinstance(n, ast.Call)):
        if _call_tail(call.func) == "throw":
            txt = ast.unparse(call).lower() if hasattr(ast, "unparse") else ""
            if "permission" in txt or "not allowed" in txt or "only " in txt:
                return True
    return False


def _mentions_branch_field(fn: ast.AST) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in ("custom_location", "branch"):
                return True
    return False


def _call_targets_doctype(call: ast.Call, target_dt: str) -> bool:
    if call.args and isinstance(call.args[0], ast.Constant) and call.args[0].value == target_dt:
        return True
    if call.args and isinstance(call.args[0], ast.Dict):
        for k, v in zip(call.args[0].keys, call.args[0].values, strict=False):
            if (
                isinstance(k, ast.Constant)
                and k.value == "doctype"
                and isinstance(v, ast.Constant)
                and v.value == target_dt
            ):
                return True
    return False


def _eval_call_arg(
    call: ast.Call,
    idx: int,
    kw_name: str,
    evaluator: FrappeStaticEvaluator,
    env: dict[str, Any],
) -> Any:
    for kw in call.keywords:
        if kw.arg == kw_name:
            return evaluator.eval_expr(kw.value, env)
    if 0 <= idx < len(call.args):
        return evaluator.eval_expr(call.args[idx], env)
    return None


def _call_tail(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _iter_app_files(root: Path, *, suffixes: tuple[str, ...]) -> list[Path]:
    if not root.is_dir():
        return []
    out: list[Path] = []
    for fpath in root.rglob("*"):
        if not fpath.is_file() or fpath.suffix.lower() not in suffixes:
            continue
        parts = set(fpath.parts)
        if parts & _SKIP_DIRS or any(p in ("test", "tests", "__pycache__") for p in fpath.parts):
            continue
        out.append(fpath)
    return sorted(out)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None


def _safe_parse(text: str, path: Path) -> ast.Module | None:
    try:
        return ast.parse(text, filename=str(path))
    except (SyntaxError, ValueError):
        return None


def _safe_rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
