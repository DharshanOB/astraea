"""Full business flow, Frappe execution lifecycle, workflow state-machine, and logic extractor."""

from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from indexer.asset_filter import is_minified_or_built_asset
from indexer.breakage_auditor import FunctionalBreakage, audit_functional_breakages
from indexer.dead_code_analyzer import UnusedFunctionFinding, scan_unused_functions
from indexer.erp_process_routes import ERPProcessRouteGraph, build_erp_process_routes
from indexer.erp_processes import ERPProcessCoverage, classify_erp_processes
from indexer.field_lineage import (
    DocTypeFieldSpec,
    FieldLineageExtractor,
    FieldMovement,
    FieldPropertyOverride,
    build_child_owner_map,
    render_field_flow_mermaid,
)
from indexer.frappe_deps import (
    DependencyAppIndex,
    DocTypeMeta,
    HookBindings,
    resolve_frappe_dependencies,
)
from indexer.frappe_process import extract_frappe_process_graph
from indexer.frappe_state_audit import (
    CascadeFlowDiagram,
    CustomStatusLifecycle,
    DormantDocTypeInfo,
    FrappeStateAndDormancyAnalyzer,
)
from indexer.frappe_static_eval import is_runtime_flow_source
from indexer.permission_auditor import _is_test_path
from indexer.process_mining import (
    FLOW_METADATA_NOISE,
    NEW_SENTINEL,
    ProcessGraph,
    WorkflowSpec,
)
from indexer.rbac_model import RBACModel, extract_rbac_model
from indexer.schema_erd import SchemaGraph, extract_schema_graph

_MAX_FLOW_FILE_BYTES = 512 * 1024

_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "dist",
        "build",
        "target",
        "venv",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "vendor",
        ".tox",
    }
)

_LIFECYCLE_ORDER: tuple[str, ...] = (
    "autoname",
    "before_naming",
    "before_validate",
    "validate",
    "before_save",
    "before_insert",
    "after_insert",
    "on_update",
    "before_submit",
    "on_submit",
    "on_update_after_submit",
    "before_cancel",
    "on_cancel",
    "on_trash",
    "after_delete",
)
_LIFECYCLE_SET: frozenset[str] = frozenset(_LIFECYCLE_ORDER)
_LIFECYCLE_RANK: dict[str, int] = {name: i for i, name in enumerate(_LIFECYCLE_ORDER)}
_RULE_KIND_PRIORITY: dict[str, int] = {
    "validation_guard": 0,
    "settings_gate": 1,
    "doc_creation": 2,
    "doc_action": 3,
    "async_job": 4,
    "notification": 5,
    "field_mutation": 6,
    "route_handler": 7,
}

_GUARD_EXCEPTION_NAMES: frozenset[str] = frozenset(
    {
        "ValidationError",
        "PermissionError",
        "ValueError",
        "RuntimeError",
        "HTTPException",
        "DoesNotExistError",
        "LinkValidationError",
    }
)

_ROUTE_DECORATOR_NAMES: frozenset[str] = frozenset(
    {"route", "get", "post", "put", "patch", "delete", "command"}
)

_FORM_ON_RE = re.compile(
    r"""frappe\.ui\.form\.on\(\s*['"]([^'"]+)['"]\s*,\s*\{""",
    re.MULTILINE,
)
_JS_BUTTON_RE = re.compile(
    r"""add_custom_button\(\s*(?:__\(\s*)?['"]([^'"]+)['"]""",
)
_JS_FRM_CALL_RE = re.compile(
    r"""frm\.call\(\s*(?:\{\s*method\s*:\s*)?['"]([A-Za-z0-9_.]+)['"]""",
)
_JS_FRM_CALL_OBJ_RE = re.compile(
    r"""frm\.call\(\s*\{[^}]*?\bmethod\s*:\s*['"]([A-Za-z0-9_.]+)['"]""",
    re.DOTALL,
)
_JS_FRAPPE_CALL_RE = re.compile(
    r"""frappe\.call\(\s*\{[^}]*?\bmethod\s*:\s*['"]([A-Za-z0-9_.]+)['"]""",
    re.DOTALL,
)
_JS_ROUTE_RE = re.compile(
    r"""frappe\.set_route\(\s*(['"][^'"]+['"](?:\s*,\s*['"][^'"]+['"])*)""",
)
_JS_HANDLER_KEY_RE = re.compile(
    r"""(?:^|\n)\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\([^)]*\)|:\s*(?:async\s+)?function)\s*\{""",
)
_JS_HANDLER_IGNORE: frozenset[str] = frozenset(
    {"if", "for", "while", "switch", "catch", "function", "callback"}
)


def _mermaid_node_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw.strip()).strip("_")
    if not cleaned:
        return "N_Node"
    if cleaned[0].isdigit():
        return f"N_{cleaned}"
    return cleaned


def _mermaid_label(raw: str, max_len: int = 72) -> str:
    txt = raw.replace('"', "'").replace("\n", " ").replace("\r", " ").strip()
    txt = re.sub(r"\s+", " ", txt)
    if len(txt) > max_len:
        return txt[: max_len - 3].rstrip() + "..."
    return txt


def _state_alias(raw: str) -> str:
    return _mermaid_node_id(raw)


def _domain_lane(doctype: str, module: str = "") -> str:
    low = f"{doctype} {module}".lower()
    if any(k in low for k in ("spec", "bom", "drawing", "engineering", "design")):
        return "Engineering"
    if any(
        k in low for k in ("licence", "license", "compliance", "inspection", "quality", "audit")
    ):
        return "Compliance & QC"
    if any(k in low for k in ("work order", "job card", "manufacturing", "production", "routing")):
        return "Manufacturing"
    if any(k in low for k in ("wage", "salary", "payroll", "employee", "hr", "attendance")):
        return "HR & Payroll"
    if any(k in low for k in ("stock", "warehouse", "delivery", "purchase receipt", "inventory")):
        return "Inventory & Logistics"
    if any(k in low for k in ("sales", "quotation", "customer", "invoice", "payment", "journal")):
        return "Sales & Accounts"
    if any(k in low for k in ("purchase", "supplier", "material request", "rfq")):
        return "Procurement"
    if any(k in low for k in ("tanker", "fuel", "fleet", "register")):
        return "Tanker Operations"
    return module or "Application Logic"


def _dotted_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Call):
        return _dotted_name(node.func)
    return ""


def _unwrap_str_expr(node: ast.expr | None) -> str:
    """Extract readable message text from literals, `_('...')`, `.format(...)`, or JoinedStr."""
    if node is None:
        return ""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Call):
        short = _dotted_name(node.func).rsplit(".", 1)[-1]
        if short == "_" and node.args:
            return _unwrap_str_expr(node.args[0])
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "format"
            and isinstance(node.func.value, ast.expr)
        ):
            inner = _unwrap_str_expr(node.func.value)
            if inner:
                return inner
    try:
        rendered = ast.unparse(node)
    except Exception:
        return ""
    return rendered[:140]


def _extract_dict_doctype(node: ast.Dict) -> str:
    for k, v in zip(node.keys, node.values, strict=True):
        if (
            isinstance(k, ast.Constant)
            and k.value == "doctype"
            and isinstance(v, ast.Constant)
            and isinstance(v.value, str)
        ):
            return v.value.strip()
    return ""


def _extract_mapper_target(node: ast.expr | None) -> str:
    if not isinstance(node, ast.Dict):
        return ""
    targets: list[str] = []
    for _k, v in zip(node.keys, node.values, strict=True):
        if isinstance(v, ast.Dict):
            dt = _extract_dict_doctype(v)
            if dt:
                targets.append(dt)
    return targets[0] if targets else ""


def _has_frappe_whitelist(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[bool, bool]:
    """Return `(is_whitelisted, allow_guest)` for a Python function AST node."""
    for dec in fn_node.decorator_list:
        func_expr = dec.func if isinstance(dec, ast.Call) else dec
        short = _dotted_name(func_expr).rsplit(".", 1)[-1]
        if short != "whitelist":
            continue
        allow_guest = False
        if isinstance(dec, ast.Call):
            for kw in dec.keywords:
                if kw.arg == "allow_guest":
                    if isinstance(kw.value, ast.Constant):
                        allow_guest = bool(kw.value.value)
        return True, allow_guest
    return False, False


def _first_docstring(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    doc = ast.get_docstring(fn_node) or ""
    if not doc:
        return ""
    return doc.strip().splitlines()[0].strip()[:180]


def _route_decorator_label(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    for dec in fn_node.decorator_list:
        if isinstance(dec, ast.Call):
            short = _dotted_name(dec.func).rsplit(".", 1)[-1]
            if short in _ROUTE_DECORATOR_NAMES:
                path_arg = ""
                if dec.args and isinstance(dec.args[0], ast.Constant):
                    if isinstance(dec.args[0].value, str):
                        path_arg = dec.args[0].value
                return f"{short.upper()} {path_arg}".strip()
    return ""


@dataclass(slots=True)
class LogicRule:
    """Single extracted business rule, validation guard, state mutation, or side effect."""

    kind: str
    summary: str
    file_path: str
    line: int
    target_doctype: str = ""
    condition: str = ""
    field_name: str = ""
    ignore_permissions: bool = False
    ignore_mandatory: bool = False
    assigned_fields: tuple[str, ...] = ()
    event_name: str = ""


@dataclass(slots=True)
class FunctionLogicProfile:
    """Analyzed Python handler (controller method, doc_event hook, whitelist API, or job)."""

    symbol: str
    event_or_kind: str
    doctype: str
    file_path: str
    line_start: int
    docstring: str = ""
    helper_calls: list[str] = field(default_factory=list)
    rules: list[LogicRule] = field(default_factory=list)
    allow_guest: bool = False


@dataclass(slots=True)
class ClientTriggerFlow:
    """Extracted Frappe client-side JS form handlers, buttons, server calls, and routes."""

    doctype: str
    file_path: str
    events: list[str] = field(default_factory=list)
    custom_buttons: list[str] = field(default_factory=list)
    server_calls: list[str] = field(default_factory=list)
    routes: list[str] = field(default_factory=list)
    server_call_lines: dict[str, int] = field(default_factory=dict)


@dataclass(slots=True)
class DocTypeFlowProfile:
    """Unified server + hook + workflow + client flow profile for a single DocType."""

    doctype: str
    app: str
    module: str
    is_custom_doctype: bool
    is_submittable: bool = False
    is_single: bool = False
    workflow: WorkflowSpec | None = None
    class_overrides: list[str] = field(default_factory=list)
    controller_methods: list[FunctionLogicProfile] = field(default_factory=list)
    hook_events: dict[str, list[FunctionLogicProfile]] = field(default_factory=dict)
    client_triggers: list[ClientTriggerFlow] = field(default_factory=list)
    permission_hooks: list[str] = field(default_factory=list)
    dependency_hooks: list[str] = field(default_factory=list)

    def all_rules(self) -> list[LogicRule]:
        """Collect deduplicated rules across controller methods and doc_event hooks."""
        seen: set[tuple[str, str, str, int]] = set()
        out: list[LogicRule] = []
        profiles: list[FunctionLogicProfile] = list(self.controller_methods)
        for ev_handlers in self.hook_events.values():
            profiles.extend(ev_handlers)
        for prof in profiles:
            for rule in prof.rules:
                key = (rule.kind, rule.summary, rule.file_path, rule.line)
                if key not in seen:
                    seen.add(key)
                    out.append(rule)
        return out


@dataclass
class BusinessFlowReport:
    """Complete extracted business-flow, Frappe lifecycle, workflow, and logic model."""

    is_frappe: bool = False
    app_names: list[str] = field(default_factory=list)
    dependency_apps: list[str] = field(default_factory=list)
    doctype_flows: dict[str, DocTypeFlowProfile] = field(default_factory=dict)
    workflows: list[WorkflowSpec] = field(default_factory=list)
    whitelisted_apis: list[FunctionLogicProfile] = field(default_factory=list)
    scheduler_jobs: list[FunctionLogicProfile] = field(default_factory=list)
    install_migrate_hooks: list[FunctionLogicProfile] = field(default_factory=list)
    client_flows: list[ClientTriggerFlow] = field(default_factory=list)
    service_entrypoints: list[FunctionLogicProfile] = field(default_factory=list)
    custom_transitions: list[dict[str, Any]] = field(default_factory=list)
    cycles: list[dict[str, Any]] = field(default_factory=list)
    field_movements: list[FieldMovement] = field(default_factory=list)
    field_overrides: list[FieldPropertyOverride] = field(default_factory=list)
    doctype_field_specs: dict[str, list[DocTypeFieldSpec]] = field(default_factory=dict)
    hooks_overview: dict[str, Any] = field(default_factory=dict)
    repo_root: str = ""
    schema_graph: SchemaGraph | None = None
    dormant_doctypes: list[DormantDocTypeInfo] = field(default_factory=list)
    custom_status_lifecycles: list[CustomStatusLifecycle] = field(default_factory=list)
    cascade_flows: list[CascadeFlowDiagram] = field(default_factory=list)
    original_transitions: list[dict[str, Any]] = field(default_factory=list)
    child_owner_map: dict[str, str] = field(default_factory=dict)
    parent_children_map: dict[str, list[str]] = field(default_factory=dict)
    rbac_model: RBACModel | None = None
    unused_functions: list[UnusedFunctionFinding] = field(default_factory=list)
    erp_processes: list[ERPProcessCoverage] = field(default_factory=list)
    erp_process_routes: list[ERPProcessRouteGraph] = field(default_factory=list)
    functional_breakages: list[FunctionalBreakage] = field(default_factory=list)

    def to_field_flow_mermaid(self, *, max_edges: int = 40) -> str:
        """Render the Field-Level Data Movement Mermaid (`flowchart LR`) diagram."""
        return render_field_flow_mermaid(self.field_movements, max_edges=max_edges)

    def to_interactive_html(self) -> str:
        """Render the standalone offline-safe interactive HTML workflow studio."""
        from indexer.business_flow_html import render_business_flow_html

        return render_business_flow_html(self)

    def to_swimlane_boards(self) -> list[Any]:
        """Synthesize clean, plain-English horizontal swimlane flowchart boards."""
        from indexer.swimlane_flow import build_swimlane_boards

        return build_swimlane_boards(self)

    def to_swimlane_svg(
        self,
        board_index: int = 0,
        *,
        theme: str = "light",
        technical_labels: bool = False,
        compact: bool = False,
    ) -> str:
        """Render a standalone vector SVG swimlane flowchart for ``board_index``."""
        from indexer.swimlane_svg import render_swimlane_svg

        boards = self.to_swimlane_boards()
        if not boards or board_index < 0 or board_index >= len(boards):
            return ""
        return render_swimlane_svg(
            boards[board_index],
            theme=theme,
            technical_labels=technical_labels,
            compact=compact,
        )

    def to_workflow_state_mermaids(self) -> dict[str, str]:
        """Render one Mermaid ``stateDiagram-v2`` per active workflow."""
        diagrams: dict[str, str] = {}
        for wf in self.workflows:
            if not wf.transitions:
                continue
            lines: list[str] = ["stateDiagram-v2"]
            declared_states: set[str] = set()

            all_states: list[str] = list(wf.states)
            for tr in wf.transitions:
                if tr.state and tr.state not in all_states:
                    all_states.append(tr.state)
                if tr.next_state and tr.next_state not in all_states:
                    all_states.append(tr.next_state)

            for st in all_states:
                alias = _state_alias(st)
                if st and alias not in declared_states:
                    declared_states.add(alias)
                    clean_lbl = _mermaid_label(st, max_len=48)
                    if clean_lbl != alias:
                        lines.append(f'    state "{clean_lbl}" as {alias}')

            if all_states:
                lines.append(f"    [*] --> {_state_alias(all_states[0])}")

            seen_edges: set[tuple[str, str, str]] = set()
            for tr in wf.transitions:
                if not tr.state or not tr.next_state:
                    continue
                src = _state_alias(tr.state)
                dst = _state_alias(tr.next_state)
                role_txt = f" [{tr.allowed_role}]" if tr.allowed_role else ""
                cond_txt = f" (if {tr.condition})" if tr.condition else ""
                lbl = _mermaid_label(f"{tr.action}{role_txt}{cond_txt}", max_len=64)
                lbl = lbl.replace(":", "-")
                key = (src, dst, lbl)
                if key in seen_edges:
                    continue
                seen_edges.add(key)
                lines.append(f"    {src} --> {dst} : {lbl}")
            diagrams[wf.name] = "\n".join(lines)
        return diagrams

    def to_business_flowchart_mermaid(self, *, max_edges: int = 75) -> str:
        """Render clean semantic-stage flowchart with workflow and guard annotations."""
        from indexer.frappe_blueprint import FrappeBlueprintRenderer

        return FrappeBlueprintRenderer(self).render_staged_flowchart(max_edges=max_edges)

    def to_frappe_lifecycle_mermaid(self, *, max_doctypes: int = 16) -> str:
        """Render a Frappe execution pipeline diagram (Client JS -> Hooks -> Gates -> Targets)."""
        if not self.is_frappe or not self.doctype_flows:
            return ""
        ranked = sorted(
            self.doctype_flows.values(),
            key=lambda d: (
                -(len(d.hook_events) + len(d.controller_methods) + len(d.class_overrides)),
                not d.is_custom_doctype,
                d.doctype.lower(),
            ),
        )[:max_doctypes]

        lines: list[str] = ["flowchart TD"]
        declared: set[str] = set()

        def _node(raw_id: str, label: str) -> str:
            nid = _mermaid_node_id(raw_id)
            if nid not in declared:
                declared.add(nid)
                lines.append(f'    {nid}["{_mermaid_label(label, 52)}"]')
            return nid

        for prof in ranked:
            if (
                not prof.hook_events
                and not prof.controller_methods
                and not prof.class_overrides
                and not prof.client_triggers
                and prof.workflow is None
            ):
                continue
            dt_nid = _node(f"dt_{prof.doctype}", prof.doctype)
            if prof.client_triggers:
                ev_names = sorted({e for ct in prof.client_triggers for e in ct.events})
                btn_names = sorted({b for ct in prof.client_triggers for b in ct.custom_buttons})
                js_summary = ", ".join(ev_names[:3] or ["form.js"])
                if btn_names:
                    js_summary += f" | btn: {btn_names[0]}"
                js_nid = _node(f"js_{prof.doctype}", f"JS: {js_summary}")
                lines.append(f'    {js_nid} -->|"client trigger"| {dt_nid}')

            if prof.workflow is not None:
                wf_nid = _node(f"wf_{prof.workflow.name}", f"Workflow: {prof.workflow.name}")
                lines.append(f'    {dt_nid} -->|"state machine"| {wf_nid}')

            for ev_name in sorted(
                prof.hook_events.keys(),
                key=lambda e: (_LIFECYCLE_RANK.get(e, 99), e),
            ):
                handlers = prof.hook_events[ev_name]
                h_labels = ", ".join(h.symbol.rsplit(".", 1)[-1] for h in handlers[:2])
                hook_nid = _node(f"hk_{prof.doctype}_{ev_name}", f"{ev_name}: {h_labels}")
                lines.append(f'    {dt_nid} -->|"doc_event"| {hook_nid}')
                for h in handlers:
                    targets = sorted(
                        {
                            r.target_doctype
                            for r in h.rules
                            if r.kind == "doc_creation" and r.target_doctype
                        }
                    )
                    for tgt in targets[:4]:
                        tgt_nid = _node(f"dt_{tgt}", tgt)
                        lines.append(f'    {hook_nid} -.->|"creates/updates"| {tgt_nid}')

            if prof.class_overrides:
                ov_nid = _node(
                    f"ov_{prof.doctype}",
                    f"Override/Mixin: {prof.class_overrides[0].rsplit('.', 1)[-1]}",
                )
                lines.append(f'    {dt_nid} -->|"extends"| {ov_nid}')

            for cm in prof.controller_methods:
                targets = sorted(
                    {
                        r.target_doctype
                        for r in cm.rules
                        if r.kind == "doc_creation" and r.target_doctype
                    }
                )
                for tgt in targets[:3]:
                    tgt_nid = _node(f"dt_{tgt}", tgt)
                    lines.append(f'    {dt_nid} -.->|"{cm.symbol}: creates"| {tgt_nid}')

        if self.scheduler_jobs:
            for job in self.scheduler_jobs[:5]:
                job_short = job.symbol.rsplit(".", 1)[-1]
                job_nid = _node(
                    f"job_{job.symbol}",
                    f"Scheduler [{job.event_or_kind}]: {job_short}",
                )
                targets = sorted({r.target_doctype for r in job.rules if r.target_doctype})
                for tgt in targets[:3]:
                    tgt_nid = _node(f"dt_{tgt}", tgt)
                    lines.append(f'    {job_nid} -.->|"updates/notifies"| {tgt_nid}')

        return "\n".join(lines) if len(lines) > 1 else ""

    def to_summary_dict(self) -> dict[str, Any]:
        """Return compact JSON-serializable flow metrics for reports & tests."""
        all_rules_count = sum(len(d.all_rules()) for d in self.doctype_flows.values())
        all_rules_count += sum(len(api.rules) for api in self.whitelisted_apis)
        all_rules_count += sum(len(job.rules) for job in self.scheduler_jobs)
        return {
            "is_frappe": self.is_frappe,
            "app_names": list(self.app_names),
            "dependency_apps": list(self.dependency_apps),
            "doctype_flow_count": len(self.doctype_flows),
            "workflow_count": len(self.workflows),
            "workflow_names": [w.name for w in self.workflows],
            "doc_event_doctype_count": sum(1 for d in self.doctype_flows.values() if d.hook_events),
            "doctype_js_count": len(self.client_flows),
            "override_count": sum(len(d.class_overrides) for d in self.doctype_flows.values()),
            "whitelisted_api_count": len(self.whitelisted_apis),
            "scheduler_job_count": len(self.scheduler_jobs),
            "extracted_logic_rule_count": all_rules_count,
            "service_entrypoint_count": len(self.service_entrypoints),
            "field_movement_count": len(self.field_movements),
            "field_override_count": len(self.field_overrides),
            "field_spec_count": sum(len(v) for v in self.doctype_field_specs.values()),
            "schema_entity_count": len(self.schema_graph.entities) if self.schema_graph else 0,
            "dormant_doctype_count": len(self.dormant_doctypes),
            "status_lifecycle_count": len(self.custom_status_lifecycles),
            "cascade_flow_count": len(self.cascade_flows),
            "rbac_role_count": len(self.rbac_model.roles) if self.rbac_model else 0,
            "rbac_guard_count": len(self.rbac_model.guards) if self.rbac_model else 0,
            "rbac_permlevel_group_count": (
                sum(len(v) for v in self.rbac_model.field_permlevels.values())
                if self.rbac_model
                else 0
            ),
            "unused_function_count": len(self.unused_functions),
            "dead_function_count": sum(
                1
                for u in self.unused_functions
                if u.category in ("dead_function", "dead_private", "dead_js")
            ),
            "unreferenced_api_count": sum(
                1 for u in self.unused_functions if u.category == "unreferenced_api"
            ),
            "test_only_function_count": sum(
                1 for u in self.unused_functions if u.category == "test_only"
            ),
            "erp_process_count": sum(
                1 for p in self.erp_processes if p.status == "customized"
            ),
            "erp_process_route_count": len(self.erp_process_routes),
            "active_erp_processes": [
                p.code for p in self.erp_processes if p.status == "customized"
            ],
            "functional_breakage_count": len(self.functional_breakages),
            "high_breakage_count": sum(
                1 for b in self.functional_breakages if b.severity == "HIGH"
            ),
            "medium_breakage_count": sum(
                1 for b in self.functional_breakages if b.severity == "MEDIUM"
            ),
        }

    def to_full_markdown(self) -> str:
        """Render complete Business Flow, ERD Architecture, Lifecycle & Domain Logic report."""
        from indexer.frappe_blueprint import FrappeBlueprintRenderer

        summary = self.to_summary_dict()
        renderer = FrappeBlueprintRenderer(self)
        lines: list[str] = [
            "# Full Business Flow, ERD Architecture, Execution Lifecycle & Domain Logic",
            "",
            f"- **Apps Analyzed:** {', '.join(f'`{a}`' for a in self.app_names) or 'standalone'}",
        ]
        if self.dependency_apps:
            lines.append(
                f"- **Dependency Apps:** {', '.join(f'`{a}`' for a in self.dependency_apps)}"
            )
        lines.extend(
            [
                f"- **DocTypes / Models with Lifecycle Flow:** {summary['doctype_flow_count']} | "
                f"**Workflows:** {summary['workflow_count']} | "
                f"**`doc_events` DocTypes:** {summary['doc_event_doctype_count']} | "
                f"**Schema Entities:** {summary['schema_entity_count']}",
                f"- **Client Scripts (`doctype_js`):** {summary['doctype_js_count']} | "
                f"**`@frappe.whitelist` APIs:** {summary['whitelisted_api_count']} | "
                f"**Scheduler Jobs:** {summary['scheduler_job_count']} | "
                f"**Extracted Business Logic Rules:** {summary['extracted_logic_rule_count']}",
                f"- **Field-Level Movements:** {summary['field_movement_count']} | "
                f"**Field Property Overrides:** {summary['field_override_count']} | "
                f"**Indexed Field Specs:** {summary['field_spec_count']} | "
                f"**Dormant / Retired DocTypes:** {summary['dormant_doctype_count']} | "
                f"**Dead / Unused Functions:** {summary['dead_function_count']} dead "
                f"({summary['unreferenced_api_count']} unref APIs, "
                f"{summary['test_only_function_count']} test-only)",
                "",
            ]
        )
        renderer.render_verification_callout(lines)

        bf_mermaid = self.to_business_flowchart_mermaid()
        swim_boards = self.to_swimlane_boards()
        if bf_mermaid or swim_boards or (self.schema_graph and self.schema_graph.entities):
            lines.extend(["## 1. End-to-End Business Process Flow & Document Flowchart", ""])
            if swim_boards:
                lines.extend(
                    [
                        "### Executive Swimlane Flowcharts (Plain-English Team Handoffs)",
                        "",
                    ]
                )
                for sb in swim_boards:
                    sb_mmd = sb.to_mermaid()
                    if sb_mmd:
                        lines.extend(
                            [
                                f"#### {sb.title}",
                                f"*{sb.subtitle}*",
                                "",
                                "```mermaid",
                                sb_mmd,
                                "```",
                                "",
                            ]
                        )
            if bf_mermaid:
                lines.extend(["```mermaid", bf_mermaid, "```", ""])
            renderer.render_erp_processes_section(lines)
            renderer.render_functional_breakages_section(lines)
            renderer.render_filtered_cycles(lines)
            renderer.render_erd_subsections(lines)

        lc_mermaid = self.to_frappe_lifecycle_mermaid()
        if lc_mermaid:
            lines.extend(
                [
                    "## 2. Frappe Execution & Hook Lifecycle Architecture",
                    "",
                    "```mermaid",
                    lc_mermaid,
                    "```",
                    "",
                ]
            )

        # Hook wiring matrix
        hook_rows: list[str] = []
        for dt_name, prof in sorted(self.doctype_flows.items()):
            overrides_s = (
                ", ".join(f"`{o.rsplit('.', 1)[-1]}`" for o in prof.class_overrides) or "-"
            )
            js_s = ", ".join(f"`{ct.file_path}`" for ct in prof.client_triggers) or "-"
            ev_parts = [
                f"`{ev}` -> `{', '.join(h.symbol.rsplit('.', 1)[-1] for h in hs)}`"
                for ev, hs in sorted(
                    prof.hook_events.items(),
                    key=lambda kv: (_LIFECYCLE_RANK.get(kv[0], 99), kv[0]),
                )
            ]
            if ev_parts or prof.class_overrides or prof.client_triggers or prof.permission_hooks:
                perm_s = ", ".join(f"`{p}`" for p in prof.permission_hooks) or "-"
                ev_str = "; ".join(ev_parts) or "-"
                hook_rows.append(f"| `{dt_name}` | {ev_str} | {overrides_s} | {js_s} | {perm_s} |")
        if hook_rows:
            lines.extend(
                [
                    "### Frappe Hook, Override & Client-Script Wiring Matrix",
                    "",
                    "| DocType | `doc_events` | Class Overrides / Mixins "
                    "| Client JS | Permission Hooks |",
                    "| :--- | :--- | :--- | :--- | :--- |",
                    *hook_rows,
                    "",
                ]
            )

        # Workflows, Status Lifecycles, and Multi-DocType Cascades
        wf_mermaids = self.to_workflow_state_mermaids()
        renderer.render_grouped_workflows_section(lines, wf_mermaids)

        # Per-DocType Business Logic Breakdown
        if self.doctype_flows:
            lines.extend(["## 4. DocType-by-DocType Frappe Flow & Business Logic", ""])
            for dt_name, prof in sorted(self.doctype_flows.items()):
                tags: list[str] = [prof.app or "app"]
                if prof.is_custom_doctype:
                    tags.append("Custom DocType")
                else:
                    tags.append("Extended Standard DocType")
                if prof.is_submittable:
                    tags.append("Submittable")
                if prof.is_single:
                    tags.append("Single")
                lines.append(f"### `{dt_name}` ({', '.join(tags)})")
                lines.append("")

                for ct in prof.client_triggers:
                    lines.append(
                        f"- **Client Script** (`{ct.file_path}`): "
                        f"events=`{', '.join(ct.events) or 'none'}`"
                        + (
                            f"; buttons=`{', '.join(ct.custom_buttons)}`"
                            if ct.custom_buttons
                            else ""
                        )
                        + (f"; calls=`{', '.join(ct.server_calls)}`" if ct.server_calls else "")
                        + (f"; routes=`{', '.join(ct.routes)}`" if ct.routes else "")
                    )

                for cm in prof.controller_methods:
                    rules_txt = f" — {len(cm.rules)} rule(s)" if cm.rules else ""
                    lines.append(
                        f"- **Controller `{cm.symbol}`** (`{cm.file_path}:{cm.line_start}`)"
                        + (f": {cm.docstring}" if cm.docstring else "")
                        + rules_txt
                    )
                    ordered_cm_rules = sorted(
                        cm.rules,
                        key=lambda r: (_RULE_KIND_PRIORITY.get(r.kind, 9), r.line),
                    )
                    for r in ordered_cm_rules[:30]:
                        cond_s = f" *(when `{r.condition}`)*" if r.condition else ""
                        lines.append(
                            f"  - `[{r.kind}]` {r.summary}{cond_s} (`{r.file_path}:{r.line}`)"
                        )

                for ev_name, handlers in sorted(
                    prof.hook_events.items(),
                    key=lambda kv: (_LIFECYCLE_RANK.get(kv[0], 99), kv[0]),
                ):
                    for h in handlers:
                        lines.append(
                            f"- **Hook `{ev_name}` -> `{h.symbol}`** "
                            f"(`{h.file_path}:{h.line_start}`)"
                            + (f": {h.docstring}" if h.docstring else "")
                        )
                        ordered_h_rules = sorted(
                            h.rules,
                            key=lambda r: (_RULE_KIND_PRIORITY.get(r.kind, 9), r.line),
                        )
                        for r in ordered_h_rules[:30]:
                            cond_s = f" *(when `{r.condition}`)*" if r.condition else ""
                            lines.append(
                                f"  - `[{r.kind}]` {r.summary}{cond_s} (`{r.file_path}:{r.line}`)"
                            )
                lines.append("")

        if self.whitelisted_apis:
            lines.extend(
                [
                    "## 5. Whitelisted API Endpoints (`@frappe.whitelist`)",
                    "",
                    "| Endpoint / Function | Location | Guest? | Summary & Side Effects |",
                    "| :--- | :--- | :---: | :--- |",
                ]
            )
            for api in self.whitelisted_apis[:60]:
                guest_s = "YES" if api.allow_guest else "No"
                rule_s = "; ".join(r.summary for r in api.rules[:3]) or api.docstring or "-"
                escaped_rule = rule_s.replace("|", "\\|")
                lines.append(
                    f"| `{api.symbol}` | `{api.file_path}:{api.line_start}` | "
                    f"{guest_s} | {escaped_rule} |"
                )
            lines.append("")

        if self.scheduler_jobs or self.install_migrate_hooks:
            lines.extend(["## 6. Scheduler Jobs & Install/Migrate Automation", ""])
            for item in [*self.scheduler_jobs, *self.install_migrate_hooks]:
                lines.append(
                    f"- **`{item.event_or_kind}` -> `{item.symbol}`** "
                    f"(`{item.file_path}:{item.line_start}`)"
                    + (f": {item.docstring}" if item.docstring else "")
                )
                for r in item.rules[:6]:
                    lines.append(f"  - `[{r.kind}]` {r.summary} (`{r.file_path}:{r.line}`)")
            lines.append("")

        if self.field_movements or self.field_overrides:
            lines.extend(["## 7. Field-Level Data Movements, Frappe Field Specs & Overrides", ""])
            ff_mermaid = self.to_field_flow_mermaid(max_edges=40)
            if ff_mermaid:
                lines.extend(["```mermaid", ff_mermaid, "```", ""])
            if self.field_movements:
                lines.extend(
                    [
                        "### Field-Level Carries Across Documents",
                        "",
                        "| Source (`DocType.field`) | Target (`DocType.field`) | Fieldtypes | "
                        "Mechanism | `hooks.py` / Trigger | Source |",
                        "| :--- | :--- | :--- | :--- | :--- | :--- |",
                    ]
                )
                for mv in self.field_movements[:120]:
                    ft_s = f"`{mv.source_fieldtype or '-'}` -> `{mv.target_fieldtype or '-'}`"
                    lines.append(
                        f"| `{mv.source_doctype}.{mv.source_field}` | "
                        f"`{mv.target_doctype}.{mv.target_field}` | {ft_s} | "
                        f"`{mv.mechanism}` | `{mv.hook_or_trigger}` | "
                        f"`{mv.file_path}:{mv.line}` |"
                    )
                lines.append("")
            if self.field_overrides:
                lines.extend(
                    [
                        "### Property Setters, Dynamic Expressions & JS Field Overrides",
                        "",
                        "| DocType | Field | Property | Base | Override | Source Kind | Location |",
                        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
                    ]
                )
                for ov in self.field_overrides[:100]:
                    base_clean = " / ".join(ov.base_value.splitlines()).replace("|", r"\|")
                    val_clean = " / ".join(ov.override_value.splitlines()).replace("|", r"\|")
                    lines.append(
                        f"| `{ov.doctype}` | `{ov.fieldname}` | `{ov.property_name}` | "
                        f"`{base_clean}` | `{val_clean}` | {ov.source_kind} | "
                        f"`{ov.file_path}:{ov.line}` |"
                    )
                lines.append("")

        if not self.is_frappe and self.service_entrypoints:
            lines.extend(
                [
                    "## 2. Application Entrypoints & Extracted Domain Logic",
                    "",
                ]
            )
            for ep in self.service_entrypoints[:40]:
                lines.append(
                    f"- **`{ep.event_or_kind or 'fn'} `{ep.symbol}`** "
                    f"(`{ep.file_path}:{ep.line_start}`)"
                    + (f": {ep.docstring}" if ep.docstring else "")
                )
                for r in ep.rules[:6]:
                    lines.append(f"  - `[{r.kind}]` {r.summary} (`{r.file_path}:{r.line}`)")
            lines.append("")

        renderer.render_rbac_section(lines)
        renderer.render_unused_functions_section(lines)
        renderer.render_source_verification_index(lines)
        return "\n".join(lines).strip() + "\n"

    def to_prompt_summary(
        self,
        *,
        focus_files: list[str] | None = None,
        max_chars: int = 12000,
    ) -> str:
        """Build a compact grounded flow+logic digest for Gemini review prompts."""
        if not self.doctype_flows and not self.workflows and not self.service_entrypoints:
            return ""
        summary = self.to_summary_dict()
        parts: list[str] = [
            f"- Apps: {', '.join(self.app_names) or 'repo'} | "
            f"DocTypes/Models: {summary['doctype_flow_count']} | "
            f"Workflows: {summary['workflow_count']} | "
            f"`doc_events`: {summary['doc_event_doctype_count']} DocTypes | "
            f"Client JS: {summary['doctype_js_count']} | "
            f"Whitelisted APIs: {summary['whitelisted_api_count']} | "
            f"Scheduler Jobs: {summary['scheduler_job_count']} | "
            f"Extracted Logic Rules: {summary['extracted_logic_rule_count']} | "
            f"Field Movements: {summary['field_movement_count']} | "
            f"Field Overrides: {summary['field_override_count']}"
        ]

        if self.workflows:
            parts.append("### Workflow State Machines")
            for wf in self.workflows[:6]:
                trans_str = "; ".join(
                    f"{t.state} --({t.action} [{t.allowed_role}])--> {t.next_state}"
                    for t in wf.transitions[:12]
                )
                parts.append(f"- **{wf.name}** (`{wf.doctype}`): {trans_str}")

        focus_norm = {f.replace("\\", "/").lstrip("./") for f in (focus_files or ())}
        ordered_flows = sorted(
            self.doctype_flows.values(),
            key=lambda d: (
                0 if focus_norm and any(r.file_path in focus_norm for r in d.all_rules()) else 1,
                -(len(d.hook_events) + len(d.all_rules())),
                d.doctype.lower(),
            ),
        )
        if ordered_flows:
            parts.append("### DocType Lifecycle & Business Logic")
            for prof in ordered_flows[:18]:
                ev_list = [
                    f"{ev}=>{','.join(h.symbol.rsplit('.', 1)[-1] for h in hs)}"
                    for ev, hs in sorted(
                        prof.hook_events.items(),
                        key=lambda kv: (_LIFECYCLE_RANK.get(kv[0], 99), kv[0]),
                    )
                ]
                ctrl_list = [c.symbol for c in prof.controller_methods[:6]]
                js_list = [
                    f"{','.join(ct.custom_buttons[:3] or ct.events[:3])}"
                    for ct in prof.client_triggers
                ]
                header = f"- **{prof.doctype}** ({prof.app})"
                if ev_list:
                    header += f" | hooks: {'; '.join(ev_list[:5])}"
                if ctrl_list:
                    header += f" | controller: {', '.join(ctrl_list)}"
                if js_list:
                    header += f" | JS: {', '.join(js_list)}"
                parts.append(header)
                ordered_all = sorted(
                    prof.all_rules(),
                    key=lambda r: (_RULE_KIND_PRIORITY.get(r.kind, 9), r.line),
                )
                for r in ordered_all[:10]:
                    cond_s = f" if `{r.condition}`" if r.condition else ""
                    parts.append(f"  - [{r.kind}] {r.summary}{cond_s} ({r.file_path}:{r.line})")

        if self.scheduler_jobs or self.install_migrate_hooks:
            parts.append("### Scheduler & Setup Hooks")
            for job in [*self.scheduler_jobs[:6], *self.install_migrate_hooks[:4]]:
                parts.append(
                    f"- `{job.event_or_kind}` -> `{job.symbol}` ({job.file_path}:{job.line_start})"
                )

        if self.field_movements:
            parts.append("### Field-Level Movements Across Documents")
            for mv in self.field_movements[:25]:
                parts.append(
                    f"- `{mv.source_doctype}.{mv.source_field}` -> "
                    f"`{mv.target_doctype}.{mv.target_field}` "
                    f"[{mv.mechanism} via {mv.hook_or_trigger}] ({mv.file_path}:{mv.line})"
                )

        if self.field_overrides:
            parts.append("### Frappe Field Overrides & Dynamic Properties")
            for ov in self.field_overrides[:20]:
                parts.append(
                    f"- `{ov.doctype}.{ov.fieldname}`.{ov.property_name} = `{ov.override_value}` "
                    f"[{ov.source_kind}] ({ov.file_path}:{ov.line})"
                )

        if self.whitelisted_apis:
            parts.append("### Whitelisted APIs")
            for api in self.whitelisted_apis[:12]:
                guest_tag = " [GUEST]" if api.allow_guest else ""
                parts.append(
                    f"- `{api.symbol}`{guest_tag} ({api.file_path}:{api.line_start}): "
                    + (api.docstring or "; ".join(r.summary for r in api.rules[:2]) or "API method")
                )

        if not self.is_frappe and self.service_entrypoints:
            parts.append("### Service Entrypoints & Logic")
            for ep in self.service_entrypoints[:15]:
                parts.append(
                    f"- `{ep.event_or_kind}` `{ep.symbol}` ({ep.file_path}:{ep.line_start}): "
                    + (ep.docstring or "; ".join(r.summary for r in ep.rules[:3]) or "handler")
                )

        if self.unused_functions:
            dead_only = [
                u
                for u in self.unused_functions
                if u.category in ("dead_function", "dead_private", "dead_js")
            ]
            unref_apis = [u for u in self.unused_functions if u.category == "unreferenced_api"]
            if dead_only or unref_apis:
                parts.append("### Unused or Dead Functions")
                for u in [*dead_only[:12], *unref_apis[:8]]:
                    hook_note = " [commented in hooks.py]" if u.commented_hook else ""
                    parts.append(
                        f"- `[{u.category}]` `{u.symbol}` ({u.file_path}:{u.line}, "
                        f"{u.line_span}L){hook_note}: {u.reason}"
                    )

        if self.erp_processes:
            active_erp = [p for p in self.erp_processes if p.status == "customized"]
            if active_erp:
                parts.append("### End-to-End ERP Processes")
                for p in active_erp:
                    dts = ", ".join(p.custom_doctypes[:3] or p.active_doctypes[:4])
                    parts.append(
                        f"- `{p.code}` ({p.name}): {p.custom_rule_count} rules, "
                        f"DocTypes [{dts}]"
                    )

        if self.functional_breakages:
            hi_med = [b for b in self.functional_breakages if b.severity in ("HIGH", "MEDIUM")]
            if hi_med:
                parts.append("### Detected Functional Breakages")
                for b in hi_med[:15]:
                    loc_s = f"{b.file_path}:{b.line}" if b.file_path else b.evidence
                    parts.append(
                        f"- `[{b.severity} {b.code}]` ({b.doctype or 'App'}): {b.summary} "
                        f"({loc_s})"
                    )

        text = "\n".join(parts)
        if len(text) <= max_chars:
            return text
        return text[: max(0, max_chars - 32)].rstrip() + "\n... [business flow truncated]"


class _ModuleASTCache:
    """Lazy AST & dotted-symbol index across custom Frappe app Python files."""

    def __init__(self, repo_root: Path, app_roots: dict[str, Path]) -> None:
        self.repo_root = repo_root
        self.app_roots = app_roots
        self._trees: dict[Path, ast.Module | None] = {}
        self._funcs: dict[Path, dict[str, ast.FunctionDef | ast.AsyncFunctionDef]] = {}
        self._classes: dict[Path, dict[str, ast.ClassDef]] = {}

    def parse(self, py_path: Path) -> ast.Module | None:
        if py_path in self._trees:
            return self._trees[py_path]
        try:
            if py_path.stat().st_size > _MAX_FLOW_FILE_BYTES:
                self._trees[py_path] = None
                return None
            tree = ast.parse(
                py_path.read_text(encoding="utf-8", errors="ignore"),
                filename=str(py_path),
            )
        except (OSError, SyntaxError):
            self._trees[py_path] = None
            return None
        self._trees[py_path] = tree
        fn_map: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        cls_map: dict[str, ast.ClassDef] = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_map[node.name] = node
            elif isinstance(node, ast.ClassDef):
                cls_map[node.name] = node
        self._funcs[py_path] = fn_map
        self._classes[py_path] = cls_map
        return tree

    def rel_path(self, fpath: Path) -> str:
        try:
            return fpath.resolve().relative_to(self.repo_root.resolve()).as_posix()
        except ValueError:
            return fpath.name

    def resolve_dotted_module_file(self, dotted: str) -> tuple[Path, str] | None:
        """Resolve `pkg.mod.fn` or `pkg.mod` into `(py_path, attr_name)` within known apps."""
        parts = [p for p in dotted.strip().split(".") if p]
        if not parts:
            return None
        app_root = self.app_roots.get(parts[0])
        if app_root is None:
            return None
        for split_idx in range(len(parts), 0, -1):
            for base_parts in (parts[:split_idx], parts[1:split_idx]):
                if not base_parts:
                    continue
                candidate = app_root.joinpath(*base_parts).with_suffix(".py")
                if candidate.is_file():
                    attr = parts[split_idx] if split_idx < len(parts) else ""
                    return candidate, attr
                pkg_init = app_root.joinpath(*base_parts, "__init__.py")
                if pkg_init.is_file():
                    attr = parts[split_idx] if split_idx < len(parts) else ""
                    return pkg_init, attr
        return None

    def extract_function_profile(
        self,
        py_path: Path,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        symbol: str,
        event_or_kind: str,
        doctype: str,
        class_methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] | None = None,
        allow_guest: bool = False,
    ) -> FunctionLogicProfile:
        self.parse(py_path)
        fn_map = self._funcs.get(py_path, {})
        rel = self.rel_path(py_path)
        rules: list[LogicRule] = []
        helper_calls: list[str] = []
        seen_funcs: set[str] = {fn_node.name}

        self._walk_fn_logic(
            py_path=py_path,
            rel_path=rel,
            fn_node=fn_node,
            fn_map=fn_map,
            class_methods=class_methods or {},
            rules=rules,
            helper_calls=helper_calls,
            seen_funcs=seen_funcs,
            depth=0,
            event_name=event_or_kind,
        )
        return FunctionLogicProfile(
            symbol=symbol,
            event_or_kind=event_or_kind,
            doctype=doctype,
            file_path=rel,
            line_start=fn_node.lineno,
            docstring=_first_docstring(fn_node),
            helper_calls=helper_calls,
            rules=rules,
            allow_guest=allow_guest,
        )

    def _walk_fn_logic(
        self,
        *,
        py_path: Path,
        rel_path: str,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        fn_map: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        class_methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        rules: list[LogicRule],
        helper_calls: list[str],
        seen_funcs: set[str],
        depth: int,
        event_name: str = "",
        initial_admin_user: bool = False,
    ) -> None:
        doc_vars: dict[str, str] = {}
        var_assigned: dict[str, set[str]] = {}
        var_ignore_perms: set[str] = set()
        var_ignore_mand: set[str] = set()
        self_ignore_after_submit = False
        admin_user_active = initial_admin_user
        cond_stack: list[str] = []

        def _current_cond() -> str:
            return " and ".join(c for c in cond_stack if c)[:160]

        def _visit_stmt(stmt: ast.stmt) -> None:
            nonlocal self_ignore_after_submit, admin_user_active
            if isinstance(stmt, ast.If):
                test_str = _safe_unparse(stmt.test, 100)
                if _is_settings_early_return(stmt):
                    rules.append(
                        LogicRule(
                            kind="settings_gate",
                            summary=f"Gated by setting check `{test_str}`",
                            file_path=rel_path,
                            line=stmt.lineno,
                            condition=test_str,
                        )
                    )
                saved_admin = admin_user_active
                cond_stack.append(test_str)
                for s in stmt.body:
                    _visit_stmt(s)
                cond_stack.pop()
                if stmt.orelse:
                    admin_user_active = saved_admin
                    cond_stack.append(f"not ({test_str})")
                    for s in stmt.orelse:
                        _visit_stmt(s)
                    cond_stack.pop()
                admin_user_active = saved_admin
                return

            if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
                for s in stmt.body:
                    _visit_stmt(s)
                return

            if isinstance(stmt, ast.Try):
                for s in [*stmt.body, *stmt.orelse, *stmt.finalbody]:
                    _visit_stmt(s)
                for h in stmt.handlers:
                    for s in h.body:
                        _visit_stmt(s)
                return

            if isinstance(stmt, ast.Raise) and stmt.exc is not None:
                exc_name = _dotted_name(stmt.exc).rsplit(".", 1)[-1]
                if exc_name in _GUARD_EXCEPTION_NAMES or exc_name.endswith("Error"):
                    msg = ""
                    if isinstance(stmt.exc, ast.Call) and stmt.exc.args:
                        msg = _unwrap_str_expr(stmt.exc.args[0])
                    rules.append(
                        LogicRule(
                            kind="validation_guard",
                            summary=f"Raises {exc_name}: {msg}" if msg else f"Raises {exc_name}",
                            file_path=rel_path,
                            line=stmt.lineno,
                            condition=_current_cond(),
                        )
                    )
                return

            if isinstance(stmt, ast.Assign):
                if isinstance(stmt.value, ast.Call):
                    created_dt = _doc_creation_from_call(stmt.value)
                    if created_dt:
                        init_keys = _extract_call_dict_keys(stmt.value)
                        for t in stmt.targets:
                            if isinstance(t, ast.Name):
                                doc_vars[t.id] = created_dt
                                var_assigned.setdefault(t.id, set()).update(init_keys)
                for t in stmt.targets:
                    if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name):
                        if t.value.id in doc_vars and not t.attr.startswith("_"):
                            var_assigned.setdefault(t.value.id, set()).add(t.attr)
                        if t.value.id in ("self", "doc") and (
                            t.attr == "status"
                            or t.attr.startswith("custom_")
                            or (
                                event_name == "on_update_after_submit"
                                and t.attr != "flags"
                                and not t.attr.startswith("_")
                            )
                        ):
                            val_s = _safe_unparse(stmt.value, 60)
                            rules.append(
                                LogicRule(
                                    kind="field_mutation",
                                    summary=f"Sets `{t.value.id}.{t.attr} = {val_s}`",
                                    file_path=rel_path,
                                    line=stmt.lineno,
                                    condition=_current_cond(),
                                    field_name=t.attr,
                                    ignore_mandatory=self_ignore_after_submit,
                                    event_name=event_name,
                                )
                            )
                    elif (
                        isinstance(t, ast.Attribute)
                        and isinstance(t.value, ast.Attribute)
                        and t.value.attr == "flags"
                        and isinstance(t.value.value, ast.Name)
                    ):
                        root_nm = t.value.value.id
                        if t.attr == "ignore_permissions":
                            var_ignore_perms.add(root_nm)
                        elif t.attr == "ignore_mandatory":
                            var_ignore_mand.add(root_nm)
                        elif (
                            t.attr == "ignore_validate_update_after_submit"
                            and root_nm in ("self", "doc")
                        ):
                            self_ignore_after_submit = True

            # Inspect call expressions in statement (shallow order before deeper helper walk)
            called_helpers: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
            for sub in ast.walk(stmt):
                if not isinstance(sub, ast.Call):
                    continue
                dotted = _dotted_name(sub.func)
                short = dotted.rsplit(".", 1)[-1]

                if dotted in ("frappe.throw", "frappe.msgprint"):
                    msg = _unwrap_str_expr(sub.args[0]) if sub.args else ""
                    title_kw = next((kw.value for kw in sub.keywords if kw.arg == "title"), None)
                    title_s = _unwrap_str_expr(title_kw)
                    summary = title_s or msg or dotted
                    if title_s and msg and title_s != msg:
                        summary = f"{title_s}: {msg[:100]}"
                    rules.append(
                        LogicRule(
                            kind="validation_guard",
                            summary=f"`{dotted}` — {summary}",
                            file_path=rel_path,
                            line=sub.lineno,
                            condition=_current_cond(),
                        )
                    )
                elif (
                    dotted in ("frappe.new_doc", "frappe.get_doc", "get_mapped_doc")
                    or short == "get_mapped_doc"
                ):
                    dt = _doc_creation_from_call(sub)
                    if dt:
                        verb = "Maps to" if short == "get_mapped_doc" else "Builds"
                        rules.append(
                            LogicRule(
                                kind="doc_creation",
                                summary=f"{verb} `{dt}`",
                                file_path=rel_path,
                                line=sub.lineno,
                                target_doctype=dt,
                                condition=_current_cond(),
                            )
                        )
                elif dotted in ("frappe.set_user", "set_user") and sub.args:
                    u_val = _unwrap_str_expr(sub.args[0])
                    admin_user_active = u_val == "Administrator"
                elif short in ("insert", "save", "submit", "cancel") and isinstance(
                    sub.func, ast.Attribute
                ):
                    recv = _dotted_name(sub.func.value)
                    target_dt = doc_vars.get(recv, "")
                    inline_keys: set[str] = set()
                    if not target_dt and isinstance(sub.func.value, ast.Call):
                        target_dt = _doc_creation_from_call(sub.func.value)
                        inline_keys = _extract_call_dict_keys(sub.func.value)
                    if target_dt or (recv in ("doc", "self") and short in ("submit", "cancel")):
                        kw_ig_perm = _call_has_truthy_kw(sub, "ignore_permissions")
                        kw_ig_mand = _call_has_truthy_kw(sub, "ignore_mandatory")
                        if recv in doc_vars and short in ("insert", "save"):
                            # In Document.insert/save, ignore flags persist on doc.flags
                            if kw_ig_perm:
                                var_ignore_perms.add(recv)
                            if kw_ig_mand:
                                var_ignore_mand.add(recv)
                        ig_perm = admin_user_active or (recv in var_ignore_perms) or kw_ig_perm
                        ig_mand = (recv in var_ignore_mand) or kw_ig_mand
                        assigned_all = tuple(
                            sorted(var_assigned.get(recv, set()) | inline_keys)
                        )
                        summary_tgt = target_dt or recv
                        summary_recv = recv or target_dt
                        rules.append(
                            LogicRule(
                                kind="doc_action",
                                summary=f"Calls `{summary_recv}.{short}()` on `{summary_tgt}`",
                                file_path=rel_path,
                                line=sub.lineno,
                                target_doctype=target_dt,
                                condition=_current_cond(),
                                ignore_permissions=ig_perm,
                                ignore_mandatory=ig_mand,
                                assigned_fields=assigned_all,
                                event_name=event_name,
                            )
                        )
                elif dotted == "frappe.db.set_value" or short == "db_set":
                    target_dt = ""
                    literal_fields: list[str] = []
                    if dotted == "frappe.db.set_value" and len(sub.args) >= 3:
                        if isinstance(sub.args[0], ast.Constant) and isinstance(
                            sub.args[0].value, str
                        ):
                            target_dt = sub.args[0].value.strip()
                        fld_arg = sub.args[2]
                        if isinstance(fld_arg, ast.Constant) and isinstance(
                            fld_arg.value, str
                        ):
                            cand = fld_arg.value.strip()
                            if cand.isidentifier():
                                literal_fields.append(cand)
                        elif isinstance(fld_arg, ast.Dict):
                            for dk in fld_arg.keys:
                                if isinstance(dk, ast.Constant) and isinstance(dk.value, str):
                                    cand = dk.value.strip()
                                    if cand.isidentifier():
                                        literal_fields.append(cand)
                    elif short == "db_set" and sub.args:
                        fld_arg = sub.args[0]
                        if isinstance(fld_arg, ast.Constant) and isinstance(
                            fld_arg.value, str
                        ):
                            cand = fld_arg.value.strip()
                            if cand.isidentifier():
                                literal_fields.append(cand)
                    for field_s in literal_fields:
                        rules.append(
                            LogicRule(
                                kind="field_mutation",
                                summary=f"Updates `{field_s}` via `{short}`"
                                + (f" on `{target_dt}`" if target_dt else ""),
                                file_path=rel_path,
                                line=sub.lineno,
                                target_doctype=target_dt,
                                condition=_current_cond(),
                                field_name=field_s,
                                event_name=event_name,
                            )
                        )
                elif dotted == "frappe.enqueue":
                    job_arg = _unwrap_str_expr(sub.args[0]) if sub.args else "background job"
                    rules.append(
                        LogicRule(
                            kind="async_job",
                            summary=f"Enqueues async job `{job_arg}`",
                            file_path=rel_path,
                            line=sub.lineno,
                            condition=_current_cond(),
                        )
                    )
                elif dotted in ("frappe.sendmail", "frappe.publish_realtime"):
                    rules.append(
                        LogicRule(
                            kind="notification",
                            summary=f"Sends `{dotted}` notification",
                            file_path=rel_path,
                            line=sub.lineno,
                            condition=_current_cond(),
                        )
                    )
                elif depth < 2:
                    helper_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
                    if isinstance(sub.func, ast.Name) and sub.func.id in fn_map:
                        helper_fn = fn_map[sub.func.id]
                    elif (
                        isinstance(sub.func, ast.Attribute)
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id == "self"
                        and sub.func.attr in class_methods
                    ):
                        helper_fn = class_methods[sub.func.attr]
                    if helper_fn is not None and helper_fn.name not in seen_funcs:
                        seen_funcs.add(helper_fn.name)
                        helper_calls.append(helper_fn.name)
                        called_helpers.append((helper_fn.name, helper_fn))

            for _hname, hnode in called_helpers:
                self._walk_fn_logic(
                    py_path=py_path,
                    rel_path=rel_path,
                    fn_node=hnode,
                    fn_map=fn_map,
                    class_methods=class_methods,
                    rules=rules,
                    helper_calls=helper_calls,
                    seen_funcs=seen_funcs,
                    depth=depth + 1,
                    event_name=event_name,
                    initial_admin_user=admin_user_active,
                )

        for top_stmt in fn_node.body:
            _visit_stmt(top_stmt)


def _safe_unparse(node: ast.AST, max_len: int = 100) -> str:
    try:
        txt = ast.unparse(node).replace("\n", " ")
    except Exception:
        return ""
    return txt[:max_len]


def _is_settings_early_return(stmt: ast.If) -> bool:
    test_s = _safe_unparse(stmt.test, 120)
    if "settings" not in test_s.lower():
        return False
    return any(isinstance(s, ast.Return) for s in stmt.body)


def _doc_creation_from_call(call: ast.Call) -> str:
    dotted = _dotted_name(call.func)
    short = dotted.rsplit(".", 1)[-1]
    if dotted == "frappe.new_doc" and call.args:
        return _unwrap_str_expr(call.args[0]).strip("'\"")
    if dotted == "frappe.get_doc" and call.args and isinstance(call.args[0], ast.Dict):
        return _extract_dict_doctype(call.args[0])
    if short == "get_mapped_doc":
        for arg in call.args[2:4]:
            dt = _extract_mapper_target(arg)
            if dt:
                return dt
        for kw in call.keywords:
            if kw.arg == "table_maps":
                dt = _extract_mapper_target(kw.value)
                if dt:
                    return dt
    return ""


def _extract_call_dict_keys(call: ast.Call) -> set[str]:
    keys: set[str] = set()
    if call.args and isinstance(call.args[0], ast.Dict):
        for k in call.args[0].keys:
            if isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value != "doctype":
                keys.add(k.value)
    for kw in call.keywords:
        if kw.arg and isinstance(kw.value, ast.Dict):
            for k in kw.value.keys:
                if (
                    isinstance(k, ast.Constant)
                    and isinstance(k.value, str)
                    and k.value != "doctype"
                ):
                    keys.add(k.value)
    return keys


def _call_has_truthy_kw(call: ast.Call, kw_name: str) -> bool:
    for kw in call.keywords:
        if kw.arg == kw_name:
            if isinstance(kw.value, ast.Constant):
                return bool(kw.value.value)
            return True
    return False


def _strip_js_comments_keep_lines(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        return "\n" * m.group(0).count("\n")

    return re.sub(r"//[^\n]*|/\*[\s\S]*?\*/", _repl, text)


def _extract_balanced_braces(text: str, open_idx: int) -> str:
    depth = 0
    in_quote: str | None = None
    escaped = False
    start = open_idx + 1
    for i in range(open_idx, len(text)):
        ch = text[i]
        if escaped:
            escaped = False
            continue
        if in_quote:
            if ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in {"'", '"', "`"}:
            in_quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
    return text[start:]


def _extract_client_triggers(
    repo_root: Path,
    hooks_list: list[HookBindings],
    known_doctypes: set[str] | frozenset[str] = frozenset(),
) -> list[ClientTriggerFlow]:
    """Scan non-minified JS/TS client files for ``frappe.ui.form.on`` triggers & buttons."""
    js_to_dts: dict[str, list[str]] = {}
    for hooks in hooks_list:
        for dt, paths in hooks.all_doctype_js().items():
            for rel_js in paths:
                norm = rel_js.replace("\\", "/").lstrip("./")
                bucket = js_to_dts.setdefault(norm, [])
                if dt not in bucket:
                    bucket.append(dt)
        for dt, paths in hooks.all_doctype_list_js().items():
            for rel_js in paths:
                norm = rel_js.replace("\\", "/").lstrip("./")
                bucket = js_to_dts.setdefault(norm, [])
                if dt not in bucket:
                    bucket.append(dt)

    known_set = set(known_doctypes)
    flows: list[ClientTriggerFlow] = []
    for dirpath, dirnames, filenames in os.walk(repo_root, topdown=True, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d not in _IGNORED_DIRS
        )
        base = Path(dirpath)
        for fname in sorted(filenames):
            if not fname.endswith((".js", ".ts")):
                continue
            fpath = base / fname
            try:
                if not fpath.is_file() or fpath.stat().st_size > _MAX_FLOW_FILE_BYTES:
                    continue
                rel = fpath.relative_to(repo_root).as_posix()
            except (OSError, ValueError):
                continue
            if _is_test_path(rel) or is_minified_or_built_asset(fpath, rel):
                continue
            try:
                text = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if "frappe." not in text and "frm." not in text:
                continue

            form_matches = list(_FORM_ON_RE.finditer(text))
            cleaned_js = _strip_js_comments_keep_lines(text)
            buttons = sorted(set(_JS_BUTTON_RE.findall(cleaned_js)))
            call_lines: dict[str, int] = {}
            for regex in (_JS_FRM_CALL_RE, _JS_FRM_CALL_OBJ_RE, _JS_FRAPPE_CALL_RE):
                for cm in regex.finditer(cleaned_js):
                    method_s = cm.group(1).strip()
                    if method_s and method_s not in call_lines:
                        call_lines[method_s] = cleaned_js[: cm.start()].count("\n") + 1
            calls = sorted(call_lines.keys())
            routes = sorted(
                {
                    ", ".join(p.strip(" '\"") for p in r.split(",")[:2])
                    for r in _JS_ROUTE_RE.findall(cleaned_js)
                }
            )

            if form_matches:
                seen_dts: set[str] = set()
                for m in form_matches:
                    dt_name = m.group(1).strip()
                    if dt_name == "*":
                        continue
                    block = _extract_balanced_braces(text, m.end() - 1)
                    events = sorted(
                        {
                            hk
                            for hk in _JS_HANDLER_KEY_RE.findall(block)
                            if hk not in _JS_HANDLER_IGNORE
                        }
                    )
                    if dt_name in seen_dts:
                        for prev in flows:
                            if prev.file_path == rel and prev.doctype == dt_name:
                                prev.events = sorted(set(prev.events) | set(events))
                        continue
                    seen_dts.add(dt_name)
                    flows.append(
                        ClientTriggerFlow(
                            doctype=dt_name,
                            file_path=rel,
                            events=events,
                            custom_buttons=buttons,
                            server_calls=calls,
                            routes=routes,
                            server_call_lines=call_lines,
                        )
                    )
            else:
                hinted_dts: list[str] = []
                for mapped_suffix, dts in js_to_dts.items():
                    if rel.endswith(mapped_suffix):
                        for dt in dts:
                            if dt not in hinted_dts:
                                hinted_dts.append(dt)
                # Never fabricate fake DocTypes from shared utility filenames like `ticket_origin`.
                if not hinted_dts:
                    stem_title = Path(rel).stem.replace("_", " ").title()
                    if stem_title in known_set:
                        hinted_dts.append(stem_title)
                for h_dt in hinted_dts:
                    flows.append(
                        ClientTriggerFlow(
                            doctype=h_dt,
                            file_path=rel,
                            events=[],
                            custom_buttons=buttons,
                            server_calls=calls,
                            routes=routes,
                            server_call_lines=call_lines,
                        )
                    )
    return flows


def extract_business_flow(
    repo_root: str | Path,
    *,
    dep_index: DependencyAppIndex | None = None,
    process_graph: ProcessGraph | None = None,
    schema_graph: SchemaGraph | None = None,
) -> BusinessFlowReport:
    """Extract full business flow, Frappe lifecycle/workflows, ERD schema, and AST logic rules."""
    root = Path(repo_root).resolve()
    if not root.exists():
        return BusinessFlowReport()

    if dep_index is None:
        try:
            dep_index = resolve_frappe_dependencies(root, fetch_deps=False)
        except Exception:
            dep_index = None

    if schema_graph is None:
        try:
            schema_graph = extract_schema_graph(root, dep_index=dep_index)
        except Exception:
            schema_graph = None

    if (
        process_graph is None
        and dep_index is not None
        and (dep_index.doctypes or dep_index.hooks_by_app)
    ):
        try:
            process_graph = extract_frappe_process_graph(root, dep_index=dep_index)
        except Exception:
            process_graph = None

    is_frappe = bool(dep_index is not None and (dep_index.hooks_by_app or dep_index.doctypes))
    if not is_frappe:
        non_frappe = _extract_non_frappe_flow(root)
        non_frappe.repo_root = str(root)
        non_frappe.schema_graph = schema_graph
        return non_frappe

    assert dep_index is not None
    custom_apps = [a for a in dep_index.apps if a.is_custom]
    if not custom_apps:
        for a in dep_index.apps:
            try:
                if Path(a.root).resolve().is_relative_to(root):
                    custom_apps.append(a)
            except OSError:
                continue
    custom_app_names = [a.name for a in custom_apps]
    dep_app_names = [a.name for a in dep_index.apps if a.name not in custom_app_names]
    app_roots: dict[str, Path] = {a.name: Path(a.root) for a in dep_index.apps}
    ast_cache = _ModuleASTCache(root, app_roots)

    workflows_by_dt: dict[str, WorkflowSpec] = {}
    if process_graph is not None:
        workflows_by_dt.update(process_graph.workflows)
        for pnode in process_graph.nodes.values():
            if pnode.workflow is not None:
                workflows_by_dt.setdefault(pnode.doctype, pnode.workflow)
    workflows = sorted(workflows_by_dt.values(), key=lambda w: w.name.lower())

    custom_hooks_list = [
        dep_index.hooks_by_app[app_name]
        for app_name in custom_app_names
        if app_name in dep_index.hooks_by_app
    ]
    client_flows = _extract_client_triggers(
        root,
        custom_hooks_list,
        known_doctypes=set(dep_index.doctypes.keys()),
    )
    client_by_dt: dict[str, list[ClientTriggerFlow]] = {}
    for cf in client_flows:
        client_by_dt.setdefault(cf.doctype, []).append(cf)

    # Identify all DocTypes belonging to custom apps OR touched by custom app hooks/JS/workflows.
    touched_doctypes: set[str] = set()
    for dt_name, dt_meta in dep_index.doctypes.items():
        if dt_meta.app in custom_app_names:
            touched_doctypes.add(dt_name)
    for hooks in custom_hooks_list:
        touched_doctypes.update(dt for dt in hooks.doc_events if dt != "*")
        touched_doctypes.update(hooks.override_doctype_class.keys())
        touched_doctypes.update(hooks.extend_doctype_class.keys())
        touched_doctypes.update(hooks.all_doctype_js().keys())
        touched_doctypes.update(hooks.all_doctype_list_js().keys())
        touched_doctypes.update(hooks.permission_query_conditions.keys())
        touched_doctypes.update(hooks.has_permission.keys())
    touched_doctypes.update(workflows_by_dt.keys())
    for cf in client_flows:
        if cf.doctype in dep_index.doctypes or cf.events:
            touched_doctypes.add(cf.doctype)

    doctype_flows: dict[str, DocTypeFlowProfile] = {}
    for dt_name in sorted(touched_doctypes):
        meta: DocTypeMeta | None = dep_index.doctypes.get(dt_name)
        is_custom_dt = bool(meta is not None and meta.app in custom_app_names)
        app_name = (
            meta.app if meta is not None else (custom_app_names[0] if custom_app_names else "")
        )
        module_name = meta.module if meta is not None else _domain_lane(dt_name)

        class_overrides: list[str] = []
        hook_events: dict[str, list[FunctionLogicProfile]] = {}
        perm_hooks: list[str] = []

        for c_app in custom_app_names:
            hb = dep_index.hooks_by_app.get(c_app)
            if hb is None:
                continue
            if dt_name in hb.override_doctype_class:
                class_overrides.append(hb.override_doctype_class[dt_name])
            for ext_cls in hb.extend_doctype_class.get(dt_name, []):
                if ext_cls not in class_overrides:
                    class_overrides.append(ext_cls)
            if dt_name in hb.permission_query_conditions:
                perm_hooks.append(f"pqc: {hb.permission_query_conditions[dt_name]}")
            if dt_name in hb.has_permission:
                perm_hooks.append(f"has_permission: {hb.has_permission[dt_name]}")

            for ev_dt in (dt_name, "*"):
                events_map = hb.doc_events.get(ev_dt, {})
                for ev_name, dotted_list in events_map.items():
                    for dotted in dotted_list:
                        if ev_dt == "*" and not _wildcard_applies_to_doctype(
                            ast_cache,
                            dotted=dotted,
                            dt_name=dt_name,
                            meta=meta,
                            workflows_by_dt=workflows_by_dt,
                        ):
                            continue
                        prof = _resolve_and_analyze_dotted(
                            ast_cache,
                            dotted=dotted,
                            event_or_kind=ev_name,
                            doctype=dt_name,
                        )
                        hook_events.setdefault(ev_name, []).append(prof)

        controller_methods = _extract_controller_methods(
            ast_cache,
            dt_name=dt_name,
            meta=meta if is_custom_dt else None,
            class_overrides=class_overrides,
        )

        doctype_flows[dt_name] = DocTypeFlowProfile(
            doctype=dt_name,
            app=app_name,
            module=module_name,
            is_custom_doctype=is_custom_dt,
            is_submittable=bool(meta.is_submittable) if meta else False,
            is_single=bool(meta.issingle) if meta else False,
            workflow=workflows_by_dt.get(dt_name),
            class_overrides=class_overrides,
            controller_methods=controller_methods,
            hook_events=hook_events,
            client_triggers=client_by_dt.get(dt_name, []),
            permission_hooks=perm_hooks,
        )

    whitelisted_apis: list[FunctionLogicProfile] = []
    scheduler_jobs: list[FunctionLogicProfile] = []
    install_migrate_hooks: list[FunctionLogicProfile] = []

    for c_app in custom_app_names:
        app_root = app_roots.get(c_app)
        if app_root is None:
            continue
        # Scan @frappe.whitelist endpoints across custom app Python modules
        for py_path in _iter_custom_python(app_root):
            tree = ast_cache.parse(py_path)
            if tree is None:
                continue
            rel = ast_cache.rel_path(py_path)
            mod_dotted = rel.removesuffix(".py").replace("/", ".")
            for ast_node in tree.body:
                if isinstance(ast_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    is_wl, allow_guest = _has_frappe_whitelist(ast_node)
                    if is_wl:
                        whitelisted_apis.append(
                            ast_cache.extract_function_profile(
                                py_path,
                                ast_node,
                                symbol=f"{mod_dotted}.{ast_node.name}",
                                event_or_kind="whitelist_api",
                                doctype="",
                                allow_guest=allow_guest,
                            )
                        )
                elif isinstance(ast_node, ast.ClassDef):
                    cls_methods = {
                        m.name: m
                        for m in ast_node.body
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                    }
                    for m in ast_node.body:
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            is_wl, allow_guest = _has_frappe_whitelist(m)
                            if is_wl:
                                whitelisted_apis.append(
                                    ast_cache.extract_function_profile(
                                        py_path,
                                        m,
                                        symbol=f"{ast_node.name}.{m.name}",
                                        event_or_kind="whitelist_api",
                                        doctype="",
                                        class_methods=cls_methods,
                                        allow_guest=allow_guest,
                                    )
                                )

        hb = dep_index.hooks_by_app.get(c_app)
        if hb is not None:
            for sched_kind, handlers in hb.scheduler_events.items():
                for dotted in handlers:
                    scheduler_jobs.append(
                        _resolve_and_analyze_dotted(
                            ast_cache,
                            dotted=dotted,
                            event_or_kind=sched_kind,
                            doctype="",
                        )
                    )
            for hook_kind, dotted_list in (
                ("after_install", hb.after_install),
                ("after_migrate", hb.after_migrate),
            ):
                for dotted in dotted_list:
                    install_migrate_hooks.append(
                        _resolve_and_analyze_dotted(
                            ast_cache,
                            dotted=dotted,
                            event_or_kind=hook_kind,
                            doctype="",
                        )
                    )

    raw_transitions: list[dict[str, Any]] = []
    if process_graph is not None:
        raw_transitions = list(
            process_graph.to_summary_dict(max_transitions=900).get("transitions") or []
        )

    custom_transitions = [
        tr
        for tr in raw_transitions
        if tr.get("is_custom_app")
        and str(tr.get("from") or "").strip().lower() not in (NEW_SENTINEL, "?", "")
        and str(tr.get("from") or "").strip() not in FLOW_METADATA_NOISE
        and str(tr.get("to") or "").strip() not in FLOW_METADATA_NOISE
        and str(tr.get("from") or "").strip() != str(tr.get("to") or "").strip()
        and is_runtime_flow_source(str(tr.get("source") or ""))
    ]
    original_transitions = [
        tr
        for tr in raw_transitions
        if not tr.get("is_custom_app")
        and str(tr.get("kind") or "")
        in ("Mapper", "HookTrigger", "WhitelistedAPI", "HandBuilt", "Workflow")
        and str(tr.get("from") or "").strip().lower() not in (NEW_SENTINEL, "?", "")
        and str(tr.get("to") or "").strip().lower() not in (NEW_SENTINEL, "?", "")
        and str(tr.get("from") or "").strip() not in FLOW_METADATA_NOISE
        and str(tr.get("to") or "").strip() not in FLOW_METADATA_NOISE
        and is_runtime_flow_source(str(tr.get("source") or ""))
    ]
    if not custom_transitions:
        custom_transitions = [
            tr
            for tr in raw_transitions
            if str(tr.get("from") or "").strip().lower() not in (NEW_SENTINEL, "?", "")
            and is_runtime_flow_source(str(tr.get("source") or ""))
        ]

    # Include core DocTypes participating in required_apps business cycles alongside custom ones
    _cycle_member_dts: set[str] = set()
    if process_graph is not None:
        for cyc in process_graph.cycles:
            if not cyc.is_emergent:
                _cycle_member_dts.update(cyc.member_nodes)
    for tr in original_transitions:
        src_n = str(tr.get("from") or "").strip()
        dst_n = str(tr.get("to") or "").strip()
        app_n = str(tr.get("app") or "").strip()
        if app_n in ("erpnext", "india_compliance", "helpdesk") or (
            src_n in touched_doctypes or dst_n in touched_doctypes
        ):
            is_core_link = (
                tr.get("kind") == "Mapper"
                or src_n in _cycle_member_dts
                or dst_n in _cycle_member_dts
            )
            if is_core_link:
                if src_n in dep_index.doctypes:
                    touched_doctypes.add(src_n)
                if dst_n in dep_index.doctypes:
                    touched_doctypes.add(dst_n)

    child_owner_map, parent_children_map = build_child_owner_map(dep_index)
    # Materialize DocTypeFlowProfile for newly added required_apps DocTypes too
    for dt_name in sorted(touched_doctypes):
        if dt_name in doctype_flows:
            continue
        meta = dep_index.doctypes.get(dt_name)
        if meta is None or meta.istable:
            continue
        dep_hook_notes = _collect_dep_hooks_for_doctype(
            dep_index, custom_app_names, dt_name
        )
        doctype_flows[dt_name] = DocTypeFlowProfile(
            doctype=dt_name,
            app=meta.app,
            module=meta.module or _domain_lane(dt_name),
            is_custom_doctype=False,
            is_submittable=bool(meta.is_submittable),
            is_single=bool(meta.issingle),
            workflow=workflows_by_dt.get(dt_name),
            dependency_hooks=dep_hook_notes,
        )
    for dt_name, dt_prof in doctype_flows.items():
        if not dt_prof.dependency_hooks:
            dt_prof.dependency_hooks = _collect_dep_hooks_for_doctype(
                dep_index, custom_app_names, dt_name
            )

    lineage = FieldLineageExtractor(
        repo_root=root,
        dep_index=dep_index,
        custom_app_names=custom_app_names,
        touched_doctypes=touched_doctypes,
        standard_transitions=original_transitions,
    ).extract()

    proc_summary = process_graph.to_summary_dict(max_transitions=120) if process_graph else {}
    report = BusinessFlowReport(
        is_frappe=True,
        app_names=custom_app_names,
        dependency_apps=dep_app_names,
        doctype_flows=doctype_flows,
        workflows=workflows,
        whitelisted_apis=whitelisted_apis,
        scheduler_jobs=scheduler_jobs,
        install_migrate_hooks=install_migrate_hooks,
        client_flows=client_flows,
        custom_transitions=custom_transitions[:160],
        original_transitions=original_transitions[:240],
        child_owner_map=child_owner_map,
        parent_children_map=parent_children_map,
        cycles=list(proc_summary.get("cycles") or []),
        field_movements=lineage.field_movements,
        field_overrides=lineage.field_overrides,
        doctype_field_specs=lineage.doctype_field_specs,
        hooks_overview=lineage.hooks_overview,
        repo_root=str(root),
        schema_graph=schema_graph,
    )
    try:
        state_audit = FrappeStateAndDormancyAnalyzer(root, report, dep_index)
        report.dormant_doctypes = state_audit.detect_dormant_doctypes()
        report.custom_status_lifecycles = state_audit.extract_custom_status_lifecycles()
        report.cascade_flows = state_audit.extract_cascade_flows()
    except Exception:
        pass
    try:
        report.rbac_model = extract_rbac_model(
            root,
            dep_index=dep_index,
            process_graph=process_graph,
            field_specs=report.doctype_field_specs,
        )
    except Exception:
        report.rbac_model = None
    try:
        report.unused_functions = scan_unused_functions(root, dep_index=dep_index)
    except Exception:
        report.unused_functions = []
    report.erp_processes = classify_erp_processes(report)
    try:
        report.erp_process_routes = build_erp_process_routes(
            report, process_graph=process_graph, dep_index=dep_index
        )
    except Exception:
        report.erp_process_routes = []
    try:
        report.functional_breakages = audit_functional_breakages(
            report, dep_index=dep_index, process_graph=process_graph
        )
    except Exception:
        report.functional_breakages = []
    return report


def _collect_dep_hooks_for_doctype(
    dep_index: DependencyAppIndex,
    custom_app_names: list[str],
    dt_name: str,
) -> list[str]:
    notes: list[str] = []
    for app in dep_index.apps:
        if app.name in custom_app_names:
            continue
        hb = dep_index.hooks_by_app.get(app.name)
        if hb is None:
            continue
        if dt_name in hb.doc_events:
            evs = ", ".join(sorted(hb.doc_events[dt_name].keys()))
            notes.append(f"[{app.name}] doc_events: {evs}")
        if dt_name in hb.override_doctype_class:
            notes.append(
                f"[{app.name}] override: {hb.override_doctype_class[dt_name].rsplit('.', 1)[-1]}"
            )
        for ext in hb.extend_doctype_class.get(dt_name, ()):
            notes.append(f"[{app.name}] extend: {ext.rsplit('.', 1)[-1]}")
    return notes


def _wildcard_applies_to_doctype(
    ast_cache: _ModuleASTCache,
    *,
    dotted: str,
    dt_name: str,
    meta: DocTypeMeta | None,
    workflows_by_dt: dict[str, WorkflowSpec],
) -> bool:
    """Avoid spraying wildcard `doc_events['*']` workflow guards on unrelated tables."""
    resolved = ast_cache.resolve_dotted_module_file(dotted)
    if resolved is None:
        return bool(dt_name in workflows_by_dt or (meta and meta.is_submittable))
    py_path, fn_name = resolved
    ast_cache.parse(py_path)
    fn_node = ast_cache._funcs.get(py_path, {}).get(fn_name)
    if fn_node is None:
        return True
    src_low = ast.unparse(fn_node).lower()
    if any(k in src_low for k in ("workflow_state", "approval", "docstatus", "direct_submit")):
        if meta is not None and meta.istable:
            return False
        if dt_name in workflows_by_dt:
            return True
        if "approval" in dotted.lower():
            return False
        return bool(meta and meta.is_submittable)
    return not (meta is not None and meta.istable)


def _iter_custom_python(app_root: Path) -> list[Path]:
    found: list[Path] = []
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
                rel = fpath.relative_to(app_root).as_posix()
            except ValueError:
                continue
            if _is_test_path(rel):
                continue
            found.append(fpath)
    return found


def _resolve_and_analyze_dotted(
    ast_cache: _ModuleASTCache,
    *,
    dotted: str,
    event_or_kind: str,
    doctype: str,
) -> FunctionLogicProfile:
    resolved = ast_cache.resolve_dotted_module_file(dotted)
    if resolved is None:
        return FunctionLogicProfile(
            symbol=dotted,
            event_or_kind=event_or_kind,
            doctype=doctype,
            file_path="",
            line_start=1,
        )
    py_path, fn_name = resolved
    tree = ast_cache.parse(py_path)
    if tree is None:
        return FunctionLogicProfile(
            symbol=dotted,
            event_or_kind=event_or_kind,
            doctype=doctype,
            file_path=ast_cache.rel_path(py_path),
            line_start=1,
        )
    fn_map = ast_cache._funcs.get(py_path, {})
    fn_node = fn_map.get(fn_name)
    if fn_node is None:
        return FunctionLogicProfile(
            symbol=dotted,
            event_or_kind=event_or_kind,
            doctype=doctype,
            file_path=ast_cache.rel_path(py_path),
            line_start=1,
        )
    return ast_cache.extract_function_profile(
        py_path,
        fn_node,
        symbol=dotted,
        event_or_kind=event_or_kind,
        doctype=doctype,
    )


def _extract_controller_methods(
    ast_cache: _ModuleASTCache,
    *,
    dt_name: str,
    meta: DocTypeMeta | None,
    class_overrides: list[str],
) -> list[FunctionLogicProfile]:
    profiles: list[FunctionLogicProfile] = []
    targets: list[tuple[Path, str | None]] = []
    if meta is not None and meta.controller_file:
        ctrl_path = Path(meta.controller_file)
        if ctrl_path.is_file():
            targets.append((ctrl_path, None))
    for ov in class_overrides:
        res = ast_cache.resolve_dotted_module_file(ov)
        if res is not None:
            targets.append(res)

    for py_path, cls_hint in targets:
        tree = ast_cache.parse(py_path)
        if tree is None:
            continue
        cls_map = ast_cache._classes.get(py_path, {})
        cls_nodes: list[ast.ClassDef] = []
        if cls_hint and cls_hint in cls_map:
            cls_nodes = [cls_map[cls_hint]]
        elif cls_map:
            cls_nodes = list(cls_map.values())
        for cls in cls_nodes:
            cls_methods = {
                m.name: m
                for m in cls.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            ordered_methods = sorted(
                cls_methods.values(),
                key=lambda m: (
                    0 if m.name in _LIFECYCLE_SET else 1,
                    _LIFECYCLE_RANK.get(m.name, 99),
                    m.lineno,
                ),
            )
            for m in ordered_methods:
                if m.name.startswith("_"):
                    continue
                is_wl, allow_guest = _has_frappe_whitelist(m)
                ev_kind = (
                    "lifecycle"
                    if m.name in _LIFECYCLE_SET
                    else ("whitelist_api" if is_wl else "method")
                )
                profiles.append(
                    ast_cache.extract_function_profile(
                        py_path,
                        m,
                        symbol=f"{cls.name}.{m.name}",
                        event_or_kind=ev_kind,
                        doctype=dt_name,
                        class_methods=cls_methods,
                        allow_guest=allow_guest,
                    )
                )
    return profiles


def _extract_non_frappe_flow(repo_root: Path) -> BusinessFlowReport:
    """Fallback analyzer extracting routes, CLI entrypoints, and logic guards for generic Python."""
    ast_cache = _ModuleASTCache(repo_root, {})
    entrypoints: list[FunctionLogicProfile] = []
    for py_path in _iter_custom_python(repo_root):
        tree = ast_cache.parse(py_path)
        if tree is None:
            continue
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            route_lbl = _route_decorator_label(node)
            if route_lbl or (not node.name.startswith("_") and len(node.body) >= 4):
                prof = ast_cache.extract_function_profile(
                    py_path,
                    node,
                    symbol=node.name,
                    event_or_kind=route_lbl or "service",
                    doctype="",
                )
                if route_lbl or prof.rules:
                    entrypoints.append(prof)
    try:
        unused = scan_unused_functions(repo_root)
    except Exception:
        unused = []
    return BusinessFlowReport(
        is_frappe=False,
        app_names=[repo_root.name],
        service_entrypoints=entrypoints[:80],
        unused_functions=unused,
    )
