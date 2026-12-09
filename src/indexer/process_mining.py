"""Framework-agnostic static business process mining graph, cycle discovery, and diffing."""

from __future__ import annotations

import hashlib
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any

NEW_SENTINEL = "__new__"

FLOW_METADATA_NOISE: frozenset[str] = frozenset(
    {
        "DocType",
        "Custom Field",
        "Property Setter",
        "Workflow",
        "Workflow State",
        "Has Role",
        "Desktop Layout",
        "Sidebar",
        "Workspace",
        "Dashboard",
        "Dashboard Chart",
        "Dashboard Chart Link",
        "Number Card",
        "Number Card Link",
        "List View Settings",
        "Print Format",
        "Print Settings",
        "Letter Head",
        "Auto Repeat",
        "File",
        "Version",
        "Error Log",
        "Activity Log",
        "Comment",
    }
)

PAYMENT_REF_TARGETS: dict[str, frozenset[str]] = {
    "Payment Entry Reference": frozenset(
        {
            "Sales Order",
            "Sales Invoice",
            "Purchase Order",
            "Purchase Invoice",
            "Journal Entry",
            "Dunning",
            "Expense Claim",
            "Employee Advance",
        }
    ),
    "Journal Entry Account": frozenset({"Payroll Entry", "Employee Advance", "Expense Claim"}),
}

DIRECT_ONLY_LINKS: dict[tuple[str, str], str] = {
    ("Purchase Order", "Purchase Invoice"): "purchase_receipt",
    ("Sales Order", "Sales Invoice"): "delivery_note",
}

STANDARD_FRAPPE_APPS: frozenset[str] = frozenset(
    {
        "frappe",
        "erpnext",
        "hrms",
        "crm",
        "payments",
        "lending",
        "india_compliance",
        "education",
        "healthcare",
        "webshop",
        "helpdesk",
        "wiki",
        "insights",
        "builder",
        "drive",
        "telephony",
        "print_designer",
        "raven",
        "gameplan",
    }
)


@dataclass(frozen=True)
class LinkSpecDef:
    """Curated inter-document reference rule that mappers alone do not declare."""

    kind: str
    child_doctype: str
    name_field: str
    doctype_field: str = ""
    source_doctype: str = ""
    target_doctype: str = ""
    cycle: str = ""


SEEDED_LINK_SPECS: tuple[LinkSpecDef, ...] = (
    LinkSpecDef(
        kind="Payment Reference",
        child_doctype="Payment Entry Reference",
        name_field="reference_name",
        doctype_field="reference_doctype",
        target_doctype="Payment Entry",
    ),
    LinkSpecDef(
        kind="Payment Reference",
        child_doctype="Journal Entry Account",
        name_field="reference_name",
        doctype_field="reference_type",
        target_doctype="Journal Entry",
        cycle="HRMS",
    ),
    LinkSpecDef(
        kind="Header Link",
        child_doctype="Purchase Invoice",
        name_field="bill_no",
        source_doctype="",
        target_doctype="Purchase Invoice",
    ),
    LinkSpecDef(
        kind="Return",
        child_doctype="Sales Invoice",
        name_field="return_against",
        cycle="O2C",
    ),
    LinkSpecDef(
        kind="Return",
        child_doctype="Delivery Note",
        name_field="return_against",
        cycle="O2C",
    ),
    LinkSpecDef(
        kind="Return",
        child_doctype="Purchase Invoice",
        name_field="return_against",
        cycle="P2P",
    ),
    LinkSpecDef(
        kind="Return",
        child_doctype="Purchase Receipt",
        name_field="return_against",
        cycle="P2P",
    ),
    LinkSpecDef(
        kind="Return",
        child_doctype="Stock Entry",
        name_field="return_against",
        cycle="INV",
    ),
)

SEEDED_SETTING_GATES: tuple[tuple[str, str, str, str, str, str, str], ...] = (
    (
        "Buying Settings",
        "po_required",
        "Yes",
        "Blocks",
        NEW_SENTINEL,
        "Purchase Invoice",
        "PO required before Purchase Invoice",
    ),
    (
        "Buying Settings",
        "pr_required",
        "Yes",
        "Blocks",
        "Purchase Order",
        "Purchase Invoice",
        "Purchase Receipt required before Purchase Invoice",
    ),
    (
        "Selling Settings",
        "so_required",
        "Yes",
        "Blocks",
        NEW_SENTINEL,
        "Sales Invoice",
        "Sales Order required before Sales Invoice",
    ),
    (
        "Selling Settings",
        "dn_required",
        "Yes",
        "Blocks",
        "Sales Order",
        "Sales Invoice",
        "Delivery Note required before Sales Invoice",
    ),
)

SEEDED_CYCLES: dict[str, dict[str, Any]] = {
    "P2P": {
        "title": "Procure-to-Pay",
        "anchor": "Purchase Order",
        "members": (
            "Material Request",
            "Request for Quotation",
            "Supplier Quotation",
            "Purchase Order",
            "Purchase Receipt",
            "Purchase Invoice",
            "Payment Entry",
        ),
    },
    "O2C": {
        "title": "Order-to-Cash",
        "anchor": "Sales Order",
        "members": (
            "Quotation",
            "Sales Order",
            "Delivery Note",
            "Sales Invoice",
            "Payment Entry",
        ),
    },
    "MFG": {
        "title": "Manufacturing",
        "anchor": "Work Order",
        "members": (
            "Sales Order",
            "Material Request",
            "BOM",
            "Work Order",
            "Job Card",
            "Stock Entry",
            "Quality Inspection",
        ),
    },
    "HRMS": {
        "title": "Hire-to-Payroll & Claims",
        "anchor": "Salary Slip",
        "members": (
            "Employee Advance",
            "Expense Claim",
            "Salary Slip",
            "Payroll Entry",
            "Additional Salary",
            "Journal Entry",
            "Payment Entry",
        ),
    },
}


def transition_fingerprint(from_node: str, to_node: str, kind: str, method: str) -> str:
    """Compute a stable SHA-1 transition fingerprint matching Flowlane Intel."""
    raw = "|".join((from_node, to_node, kind, method))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _sanitize_mermaid_text(text: str) -> str:
    """Escape characters that could break Mermaid node/edge labels."""
    return re.sub(r'["`\[\]\r\n|]', " ", text).strip()


def _mermaid_node_id(name: str) -> str:
    """Map an arbitrary DocType/node label into a safe Mermaid identifier."""
    slug = re.sub(r"[^A-Za-z0-9_]", "_", name)
    return slug or "node"


@dataclass
class WorkflowTransitionRule:
    """Single transition edge inside a document approval workflow."""

    state: str
    action: str
    next_state: str
    allowed_role: str
    condition: str = ""
    machine_checkable: bool = False
    parsed_field: str | None = None
    parsed_op: str | None = None
    parsed_value: Any = None
    allowed_roles: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.allowed_roles and self.allowed_role:
            parts = [p.strip() for p in self.allowed_role.split(",") if p.strip()]
            self.allowed_roles = [p for p in parts if p != "(+)"]


@dataclass
class WorkflowSpec:
    """Parsed active Workflow definition for a DocType."""

    name: str
    doctype: str
    states: list[str] = field(default_factory=list)
    transitions: list[WorkflowTransitionRule] = field(default_factory=list)
    requesters: list[str] = field(default_factory=list)
    direct_approvers: list[str] = field(default_factory=list)
    approvers: list[str] = field(default_factory=list)
    state_docstatus: dict[str, int] = field(default_factory=dict)
    state_update_fields: dict[str, str] = field(default_factory=dict)


@dataclass
class SettingGate:
    """Configuration gate controlling whether a transition is permitted or blocked."""

    settings_doctype: str
    fieldname: str
    expected_value: str
    effect: str
    from_node: str
    to_node: str
    plain_label: str


@dataclass
class ProcessNode:
    """Node (DocType or sub-typed step) in the static business-process graph."""

    node_id: str
    label: str
    doctype: str
    lane: str = "Unassigned"
    lane_source: str = "hint"
    roles: list[str] = field(default_factory=list)
    subtype: str | None = None
    is_custom: bool = False
    is_submittable: bool = False
    workflow: WorkflowSpec | None = None
    app: str = ""


@dataclass
class ProcessTransition:
    """Directed transition between two process entities extracted statically."""

    fingerprint: str
    from_node: str
    to_node: str
    kind: str
    method: str
    app: str = ""
    source_file: str = ""
    source_line: int = 1
    link_child_doctype: str | None = None
    link_field: str | None = None
    requires_submitted: bool = False
    partial_allowed: bool = False
    condition_text: str = ""
    is_dynamic: bool = False
    is_custom_app: bool = False
    inferred_via: str = ""
    overridden_by: str | None = None
    missing_link_target: bool = False

    def semantic_key(self) -> tuple[str, str, str, str]:
        """Stable key used for base-vs-head diffing."""
        return (self.from_node, self.to_node, self.kind, self.method)


@dataclass
class ProcessCycle:
    """Named or emergent business-process cycle grouping related DocTypes."""

    cycle_id: str
    title: str
    anchor_node: str
    member_nodes: list[str] = field(default_factory=list)
    transition_fingerprints: list[str] = field(default_factory=list)
    is_emergent: bool = False


@dataclass
class ProcessDiff:
    """Structural delta between base and head ProcessGraphs on a PR."""

    added_transitions: list[ProcessTransition] = field(default_factory=list)
    removed_transitions: list[ProcessTransition] = field(default_factory=list)
    modified_transitions: list[tuple[ProcessTransition, ProcessTransition]] = field(
        default_factory=list
    )
    affected_cycles: list[str] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        """Return True when the PR adds, removes, or changes process transitions."""
        return bool(self.added_transitions or self.removed_transitions or self.modified_transitions)

    def to_dict(self) -> dict[str, Any]:
        """Serialize process diff cleanly into report dictionaries."""
        return {
            "added_count": len(self.added_transitions),
            "removed_count": len(self.removed_transitions),
            "modified_count": len(self.modified_transitions),
            "affected_cycles": list(self.affected_cycles),
            "added": [
                {
                    "from": t.from_node,
                    "to": t.to_node,
                    "kind": t.kind,
                    "method": t.method,
                    "source": f"{t.source_file}:{t.source_line}" if t.source_file else t.method,
                    "link_field": t.link_field,
                    "is_custom_app": t.is_custom_app,
                }
                for t in self.added_transitions
            ],
            "removed": [
                {
                    "from": t.from_node,
                    "to": t.to_node,
                    "kind": t.kind,
                    "method": t.method,
                }
                for t in self.removed_transitions
            ],
            "modified": [
                {
                    "from": after.from_node,
                    "to": after.to_node,
                    "kind": after.kind,
                    "before_method": before.method,
                    "after_method": after.method,
                }
                for before, after in self.modified_transitions
            ],
        }


@dataclass
class ProcessGraph:
    """Complete static business-process model extracted for a repo & its dependencies."""

    nodes: dict[str, ProcessNode] = field(default_factory=dict)
    transitions: list[ProcessTransition] = field(default_factory=list)
    cycles: list[ProcessCycle] = field(default_factory=list)
    setting_gates: list[SettingGate] = field(default_factory=list)
    workflows: dict[str, WorkflowSpec] = field(default_factory=dict)
    custom_app_names: list[str] = field(default_factory=list)
    dependency_app_names: list[str] = field(default_factory=list)

    def add_node(self, node: ProcessNode) -> None:
        """Register or update a ProcessNode without dropping custom flags."""
        existing = self.nodes.get(node.node_id)
        if existing is None:
            self.nodes[node.node_id] = node
            return
        if node.is_custom:
            existing.is_custom = True
        if node.roles and not existing.roles:
            existing.roles = list(node.roles)
            existing.lane = node.lane
            existing.lane_source = node.lane_source
        if node.workflow and existing.workflow is None:
            existing.workflow = node.workflow
        if node.is_submittable:
            existing.is_submittable = True

    def add_transition(self, transition: ProcessTransition) -> None:
        """Insert a transition deduplicated by its SHA-1 fingerprint."""
        if any(t.fingerprint == transition.fingerprint for t in self.transitions):
            return
        self.transitions.append(transition)

    def transitions_for_node(
        self, node_id: str
    ) -> tuple[list[ProcessTransition], list[ProcessTransition]]:
        """Return `(inbound, outbound)` transitions touching `node_id`."""
        inbound = [t for t in self.transitions if t.to_node == node_id]
        outbound = [t for t in self.transitions if t.from_node == node_id]
        return inbound, outbound

    def discover_cycles(self) -> list[ProcessCycle]:
        """Populate seeded ERPNext/HRMS cycles and emergent custom-app cycles."""
        cycles: list[ProcessCycle] = []
        active = [t for t in self.transitions if t.from_node != "?" and t.to_node != "?"]

        for cid, spec in SEEDED_CYCLES.items():
            members_set = set(spec["members"])
            present = sorted(m for m in members_set if m in self.nodes)
            if len(present) < 2:
                continue
            c_trans = [
                t.fingerprint
                for t in active
                if (t.from_node in members_set or t.from_node == NEW_SENTINEL)
                and t.to_node in members_set
            ]
            if not c_trans:
                continue
            cycles.append(
                ProcessCycle(
                    cycle_id=cid,
                    title=str(spec["title"]),
                    anchor_node=str(spec["anchor"]),
                    member_nodes=present,
                    transition_fingerprints=c_trans,
                    is_emergent=False,
                )
            )

        # Build connected components seeded by custom-app nodes / custom-app transitions.
        adj: dict[str, set[str]] = {}
        custom_nodes: set[str] = {nid for nid, n in self.nodes.items() if n.is_custom}
        for t in active:
            if t.from_node != NEW_SENTINEL and t.is_custom_app:
                custom_nodes.add(t.from_node)
                custom_nodes.add(t.to_node)
        for t in active:
            if t.from_node == NEW_SENTINEL or t.kind in ("Return", "Amend"):
                continue
            # Traverse custom edges or edges touching custom nodes without pulling all of ERPNext.
            if t.is_custom_app or t.from_node in custom_nodes or t.to_node in custom_nodes:
                adj.setdefault(t.from_node, set()).add(t.to_node)
                adj.setdefault(t.to_node, set()).add(t.from_node)

        visited: set[str] = set()
        emergent_idx = 1
        for seed in sorted(custom_nodes):
            if seed in visited or seed not in adj:
                continue
            comp: set[str] = set()
            q: deque[str] = deque([seed])
            while q:
                cur = q.popleft()
                if cur in visited:
                    continue
                visited.add(cur)
                comp.add(cur)
                for nxt in sorted(adj.get(cur, ())):
                    if nxt not in visited:
                        q.append(nxt)
            if len(comp) < 2:
                continue
            c_trans = [t.fingerprint for t in active if t.from_node in comp and t.to_node in comp]
            if not c_trans:
                continue
            cycles.append(
                ProcessCycle(
                    cycle_id=f"CUSTOM-{emergent_idx}",
                    title=f"Custom Process Flow ({seed})",
                    anchor_node=seed,
                    member_nodes=sorted(comp),
                    transition_fingerprints=c_trans,
                    is_emergent=True,
                )
            )
            emergent_idx += 1

        self.cycles = cycles
        return cycles

    def to_mermaid(
        self,
        *,
        cycle_id: str | None = None,
        max_edges: int = 30,
        include_all: bool = False,
    ) -> str:
        """Render the process graph (or one selected cycle) as a Mermaid flowchart."""
        by_fp = {t.fingerprint: t for t in self.transitions}
        if cycle_id:
            selected_fps = next(
                (set(c.transition_fingerprints) for c in self.cycles if c.cycle_id == cycle_id),
                set(),
            )
            edges = [by_fp[fp] for fp in selected_fps if fp in by_fp]
        else:
            custom_first = sorted(
                self.transitions,
                key=lambda t: (
                    not t.is_custom_app,
                    t.kind == "Manual",
                    t.kind == "Dashboard",
                    t.from_node,
                    t.to_node,
                ),
            )
            all_valid = [
                t
                for t in custom_first
                if t.from_node not in (NEW_SENTINEL, "?") and t.to_node != "?"
            ]
            if self.custom_app_names and not include_all:
                custom_nodes = {nid for nid, n in self.nodes.items() if n.is_custom}
                filtered = [
                    t
                    for t in all_valid
                    if (t.is_custom_app or t.from_node in custom_nodes or t.to_node in custom_nodes)
                    and not (
                        t.from_node == t.to_node
                        and not t.is_custom_app
                        and t.kind in ("HandBuilt", "Amend")
                    )
                ]
                edges = filtered if filtered else all_valid
            else:
                edges = all_valid
        if not edges:
            return ""

        lines = ["```mermaid", "flowchart LR"]
        declared: set[str] = set()
        for t in edges[:max_edges]:
            for raw_node in (t.from_node, t.to_node):
                if raw_node in declared:
                    continue
                declared.add(raw_node)
                nid = _mermaid_node_id(raw_node)
                node_obj = self.nodes.get(raw_node)
                lane_suffix = (
                    f" [{_sanitize_mermaid_text(node_obj.lane)}]"
                    if node_obj and node_obj.lane and node_obj.lane != "Unassigned"
                    else ""
                )
                label = _sanitize_mermaid_text(f"{raw_node}{lane_suffix}")
                lines.append(f'    {nid}["{label}"]')
            src_id = _mermaid_node_id(t.from_node)
            dst_id = _mermaid_node_id(t.to_node)
            short_method = t.method.rsplit(".", 1)[-1] if t.method else ""
            if t.kind in ("HandBuilt", "HookTrigger", "WhitelistedAPI") and short_method:
                base_lbl = f"{short_method} ({t.kind})"
                if t.link_field:
                    base_lbl = f"{base_lbl}: {t.link_field}"
            else:
                base_lbl = f"{t.kind}: {t.link_field}" if t.link_field else t.kind
            edge_lbl = _sanitize_mermaid_text(base_lbl)
            arrow = "-.->" if t.is_custom_app else "-->"
            lines.append(f'    {src_id} {arrow}|"{edge_lbl}"| {dst_id}')
        lines.append("```")
        return "\n".join(lines)

    def to_summary_dict(self, *, max_transitions: int = 80) -> dict[str, Any]:
        """Produce a compact JSON-serializable summary for reports and MCP responses."""
        kind_rank = {
            "Mapper": 0,
            "HookTrigger": 1,
            "WhitelistedAPI": 2,
            "HandBuilt": 3,
            "Workflow": 4,
            "Rework": 5,
            "Dashboard": 6,
            "Return": 7,
            "Amend": 8,
            "Manual": 9,
        }
        ordered = sorted(
            self.transitions,
            key=lambda t: (
                not t.is_custom_app,
                t.is_dynamic,
                t.from_node in (NEW_SENTINEL, "?"),
                kind_rank.get(t.kind, 6),
                t.from_node,
                t.to_node,
                t.kind,
            ),
        )
        return {
            "custom_apps": list(self.custom_app_names),
            "dependency_apps": list(self.dependency_app_names),
            "node_count": len(self.nodes),
            "transition_count": len(self.transitions),
            "custom_transition_count": sum(1 for t in self.transitions if t.is_custom_app),
            "dynamic_transition_count": sum(1 for t in self.transitions if t.is_dynamic),
            "cycles": [
                {
                    "cycle_id": c.cycle_id,
                    "title": c.title,
                    "anchor": c.anchor_node,
                    "members": c.member_nodes,
                    "transition_count": len(c.transition_fingerprints),
                    "is_emergent": c.is_emergent,
                }
                for c in self.cycles
            ],
            "transitions": [
                {
                    "from": t.from_node,
                    "to": t.to_node,
                    "kind": t.kind,
                    "app": t.app,
                    "method": t.method,
                    "source": f"{t.source_file}:{t.source_line}" if t.source_file else "",
                    "link_child_doctype": t.link_child_doctype,
                    "link_field": t.link_field,
                    "requires_submitted": t.requires_submitted,
                    "partial_allowed": t.partial_allowed,
                    "is_dynamic": t.is_dynamic,
                    "is_custom_app": t.is_custom_app,
                    "inferred_via": t.inferred_via,
                    "overridden_by": t.overridden_by,
                }
                for t in ordered[:max_transitions]
            ],
        }


def diff_process_graphs(base: ProcessGraph, head: ProcessGraph) -> ProcessDiff:
    """Compare two ProcessGraphs cleanly, surfacing added, removed, and modified transitions."""
    base_by_fp = {t.fingerprint: t for t in base.transitions}
    head_by_fp = {t.fingerprint: t for t in head.transitions}
    base_by_pair: dict[tuple[str, str, str], list[ProcessTransition]] = {}
    for t in base.transitions:
        base_by_pair.setdefault((t.from_node, t.to_node, t.kind), []).append(t)

    added: list[ProcessTransition] = []
    modified: list[tuple[ProcessTransition, ProcessTransition]] = []
    matched_base_fps: set[str] = set()

    for fp, h_tr in head_by_fp.items():
        if fp in base_by_fp:
            matched_base_fps.add(fp)
            b_tr = base_by_fp[fp]
            if (
                b_tr.link_field != h_tr.link_field
                or b_tr.overridden_by != h_tr.overridden_by
                or b_tr.requires_submitted != h_tr.requires_submitted
            ):
                modified.append((b_tr, h_tr))
            continue
        pair_candidates = base_by_pair.get((h_tr.from_node, h_tr.to_node, h_tr.kind), [])
        unmatched = next((b for b in pair_candidates if b.fingerprint not in head_by_fp), None)
        if unmatched is not None:
            matched_base_fps.add(unmatched.fingerprint)
            modified.append((unmatched, h_tr))
        else:
            added.append(h_tr)

    removed = [
        b_tr
        for fp, b_tr in base_by_fp.items()
        if fp not in head_by_fp and fp not in matched_base_fps
    ]

    touched_nodes = {t.from_node for t in [*added, *removed]} | {
        t.to_node for t in [*added, *removed]
    }
    affected_cycles = [
        c.cycle_id for c in head.cycles if any(m in touched_nodes for m in c.member_nodes)
    ]
    return ProcessDiff(
        added_transitions=sorted(added, key=lambda t: (t.from_node, t.to_node, t.kind)),
        removed_transitions=sorted(removed, key=lambda t: (t.from_node, t.to_node, t.kind)),
        modified_transitions=modified,
        affected_cycles=affected_cycles,
    )
