"""Repo-agnostic multi-branch ERP process route graph and named PATHS (N) builder."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from indexer.erp_processes import (
    ERPProcessCoverage,
    ERPProcessSpec,
    classify_erp_processes,
    get_erp_process_spec,
)
from indexer.frappe_static_eval import is_runtime_flow_source
from indexer.process_mining import FLOW_METADATA_NOISE, NEW_SENTINEL, ProcessGraph, SettingGate

if TYPE_CHECKING:
    from indexer.business_flow import BusinessFlowReport, DocTypeFlowProfile
    from indexer.frappe_deps import DependencyAppIndex, DocTypeMeta

_LANE_LABELS_BY_MODULE: dict[str, str] = {
    "buying": "Purchase",
    "stock": "Stock",
    "accounts": "Accounts",
    "selling": "Sales",
    "crm": "Sales",
    "manufacturing": "Manufacturing",
    "hr": "HR",
    "payroll": "HR",
    "support": "Support",
    "helpdesk": "Support",
    "assets": "Assets",
    "gst india": "Accounts",
    "regional": "Accounts",
}

_LANE_ORDER_DEFAULT: tuple[str, ...] = (
    "Start",
    "Support",
    "Sales",
    "Stock",
    "Purchase",
    "Manufacturing",
    "HR",
    "Accounts",
    "Assets",
    "Operations",
)

_LANE_ORDER_PROCUREMENT: tuple[str, ...] = (
    "Start",
    "Stock",
    "Purchase",
    "Manufacturing",
    "Accounts",
    "Sales",
    "Support",
    "HR",
    "Assets",
    "Operations",
)

_DEFAULT_ENTRY_TARGETS: frozenset[str] = frozenset(
    {
        "Lead",
        "CRM Deal",
        "Opportunity",
        "Quotation",
        "Sales Order",
        "Material Request",
        "Purchase Order",
        "Work Order",
        "BOM",
        "Production Plan",
        "Issue",
        "HD Ticket",
        "Employee",
        "Job Opening",
        "Journal Entry",
        "Stock Entry",
        "Asset",
    }
)

_TERMINAL_SETTLEMENT_DTS: frozenset[str] = frozenset(
    {
        "Payment Entry",
        "Purchase Invoice",
        "Sales Invoice",
        "Salary Slip",
        "Full and Final Statement",
        "Stock Entry",
        "Stock Reconciliation",
        "Journal Entry",
        "Payment Reconciliation",
        "Period Closing Voucher",
    }
)

_SKIP_STEP_LABELS: dict[tuple[str, str], str] = {
    ("Purchase Order", "Purchase Invoice"): "Skip receipt",
    ("Sales Order", "Sales Invoice"): "Skip delivery",
}

_DIRECT_SHORT_LABELS: dict[str, str] = {
    "Purchase Order": "Direct PO",
    "Sales Order": "Direct SO",
    "Material Request": "Direct MR",
    "Purchase Invoice": "Direct invoice",
    "Sales Invoice": "Direct invoice",
    "Work Order": "Direct Work Order",
    "Delivery Note": "Direct delivery",
    "Purchase Receipt": "Direct receipt",
}

_ROUTE_NOISE_DTS: frozenset[str] = frozenset(
    {
        "Communication",
        "Event",
        "ToDo",
        "Note",
        "Item",
        "Operation",
        "Plant Floor",
        "Email Queue",
    }
)


@dataclass(slots=True)
class ProcessRouteNode:
    """Single node (`__start__` or DocType) inside a process route swimlane graph."""

    id: str
    label: str
    lane: str
    col: int
    is_start: bool = False
    is_custom_doctype: bool = False
    can_cancel_amend: bool = False
    supports_returns: bool = False
    has_custom_rule: bool = False
    has_workflow: bool = False
    workflow_name: str = ""
    custom_rules_count: int = 0
    custom_overlay_summary: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ProcessRouteEdge:
    """Directed semantic transition between two nodes in an ERP process route graph."""

    id: str
    src: str
    dst: str
    edge_kind: str  # standard | new_no_source | setting_gated | blocked | inferred_code
    partial_allowed: bool = False
    setting_gate: str = ""
    blocked_by: str = ""
    method: str = ""
    source_location: str = ""
    label: str = ""
    is_custom_app: bool = False


@dataclass(slots=True)
class ProcessRouteVariant:
    """Named execution path surfaced inside the `PATHS (N)` explorer panel."""

    id: str
    name: str
    is_default: bool = False
    step_count: int = 1
    kind: str = "standard"  # standard | shortcut | setting_gated | custom | blocked
    node_ids: list[str] = field(default_factory=list)
    edge_ids: list[str] = field(default_factory=list)
    description: str = ""


@dataclass(slots=True)
class ERPProcessRouteGraph:
    """Complete multi-branch swimlane graph + named paths for one ERP process."""

    process_code: str
    title: str
    subtitle: str
    status: str
    lanes: list[str] = field(default_factory=list)
    nodes: list[ProcessRouteNode] = field(default_factory=list)
    edges: list[ProcessRouteEdge] = field(default_factory=list)
    paths: list[ProcessRouteVariant] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize for HTML Studio payload and MCP JSON responses."""
        return asdict(self)


def build_erp_process_routes(
    report: BusinessFlowReport,
    *,
    process_graph: ProcessGraph | None = None,
    dep_index: DependencyAppIndex | None = None,
) -> list[ERPProcessRouteGraph]:
    """Build multi-branch swimlane graphs and named `PATHS (N)` for active ERP processes."""
    if not report.is_frappe:
        return []
    return ERPProcessRouteBuilder(
        report=report,
        process_graph=process_graph,
        dep_index=dep_index,
    ).build_all()


class ERPProcessRouteBuilder:
    """Synthesizes multi-path process route graphs from ProcessGraph & BusinessFlowReport."""

    def __init__(
        self,
        *,
        report: BusinessFlowReport,
        process_graph: ProcessGraph | None,
        dep_index: DependencyAppIndex | None,
    ) -> None:
        self.report = report
        self.process_graph = process_graph
        self.dep_index = dep_index
        self.dormant = {d.doctype for d in report.dormant_doctypes}
        self.child_map = dict(report.child_owner_map)
        self.workflows_by_dt = {wf.doctype: wf for wf in report.workflows if wf.doctype}
        self.setting_gates_by_pair: dict[tuple[str, str], SettingGate] = {}
        if process_graph is not None:
            for sg in process_graph.setting_gates:
                src = "__start__" if sg.from_node in ("__new__", NEW_SENTINEL) else sg.from_node
                self.setting_gates_by_pair[(src, sg.to_node)] = sg

        self.node_caps = self._index_node_capabilities()
        self.raw_transitions = self._collect_normalized_transitions()

    def build_all(self) -> list[ERPProcessRouteGraph]:
        covs = list(self.report.erp_processes or classify_erp_processes(self.report))
        graphs: list[ERPProcessRouteGraph] = []
        for cov in covs:
            if cov.status == "absent":
                continue
            if cov.status == "dependency_only" and not cov.has_distinct_scope():
                if cov.code in ("Q2C", "S2P"):
                    continue
            spec = get_erp_process_spec(cov.code)
            if spec is None:
                continue
            g = self._build_for_process(cov, spec)
            if len(g.nodes) >= 3 or g.edges:
                graphs.append(g)
        return graphs

    def _build_for_process(
        self,
        cov: ERPProcessCoverage,
        spec: ERPProcessSpec,
    ) -> ERPProcessRouteGraph:
        scope_dts, feeder_dts = self._select_process_doctypes(cov, spec)
        all_dts = list(dict.fromkeys([*scope_dts, *feeder_dts]))
        dt_set = set(all_dts)

        # Build deduplicated multi-semantic edges strictly inside selected process scope
        raw_edges = self._build_process_edges(dt_set, scope_dts, spec)
        backbone_set = set(spec.backbone)
        if backbone_set & dt_set:
            bb_linked = {
                n
                for e in raw_edges
                if e.src in backbone_set or e.dst in backbone_set
                for n in (e.src, e.dst)
                if n != "__start__"
            } | (backbone_set & dt_set)
            all_dts = [dt for dt in all_dts if dt in bb_linked]
            feeder_dts = [dt for dt in feeder_dts if dt in bb_linked]
            scope_dts = [dt for dt in scope_dts if dt in bb_linked]
            kept_set = set(all_dts)
            raw_edges = [
                e
                for e in raw_edges
                if (e.src == "__start__" or e.src in kept_set) and e.dst in kept_set
            ]
        has_start_edges = any(e.src == "__start__" for e in raw_edges)

        # Assign topological columns & de-collided lane rows
        cols = self._assign_columns(all_dts, feeder_dts, spec, raw_edges, has_start_edges)
        nodes: list[ProcessRouteNode] = []
        if has_start_edges:
            nodes.append(
                ProcessRouteNode(
                    id="__start__",
                    label="Start",
                    lane="Start",
                    col=0,
                    is_start=True,
                )
            )

        lane_col_used: set[tuple[str, int]] = {("Start", 0)} if has_start_edges else set()
        raw_coords: dict[str, tuple[str, int]] = {}
        for dt_name in all_dts:
            lane = self._resolve_lane(dt_name)
            col = cols.get(dt_name, 1)
            while (lane, col) in lane_col_used:
                col += 1
            lane_col_used.add((lane, col))
            raw_coords[dt_name] = (lane, col)

        # Compact any sparse column gaps (keeping __start__ anchored at col=0)
        used_non_start = sorted({c for _, c in raw_coords.values()})
        base_c = 1 if has_start_edges else 0
        col_remap = {c: base_c + idx for idx, c in enumerate(used_non_start)}

        for dt_name in all_dts:
            lane, raw_c = raw_coords[dt_name]
            col = col_remap[raw_c]
            caps = self.node_caps.get(dt_name, {})
            wf = self.workflows_by_dt.get(dt_name)
            prof = self.report.doctype_flows.get(dt_name)
            rules_cnt = len(prof.all_rules()) if prof else 0
            overlay = self._node_overlay_notes(prof, wf)
            nodes.append(
                ProcessRouteNode(
                    id=dt_name,
                    label=dt_name,
                    lane=lane,
                    col=col,
                    is_start=False,
                    is_custom_doctype=bool(prof and prof.is_custom_doctype),
                    can_cancel_amend=bool(caps.get("amend", False)),
                    supports_returns=bool(caps.get("return", False)),
                    has_custom_rule=bool(caps.get("custom_rule", False)),
                    has_workflow=wf is not None,
                    workflow_name=wf.name if wf else "",
                    custom_rules_count=rules_cnt,
                    custom_overlay_summary=overlay[:5],
                )
            )

        lane_order = (
            _LANE_ORDER_PROCUREMENT
            if cov.code in ("P2P", "S2P", "M2M", "P2I")
            else _LANE_ORDER_DEFAULT
        )
        used_lanes = {n.lane for n in nodes}
        ordered_lanes = [ln for ln in lane_order if ln in used_lanes]
        for n in nodes:
            if n.lane not in ordered_lanes:
                ordered_lanes.append(n.lane)

        paths = _ProcessPathEnumerator(
            spec=spec,
            nodes=nodes,
            edges=raw_edges,
            feeder_dts=set(feeder_dts),
        ).enumerate()

        return ERPProcessRouteGraph(
            process_code=cov.code,
            title=spec.name,
            subtitle=spec.story_subtitle,
            status=cov.status,
            lanes=ordered_lanes,
            nodes=sorted(nodes, key=lambda n: (ordered_lanes.index(n.lane), n.col, n.label)),
            edges=raw_edges,
            paths=paths,
        )

    def _select_process_doctypes(
        self,
        cov: ERPProcessCoverage,
        spec: ERPProcessSpec,
    ) -> tuple[list[str], list[str]]:
        known_dts = self._known_doctypes()
        noise_dts = FLOW_METADATA_NOISE | _ROUTE_NOISE_DTS
        primary: list[str] = []
        for candidate in [*spec.backbone, *cov.custom_doctypes, *cov.active_doctypes]:
            if (
                candidate in known_dts
                and candidate not in noise_dts
                and candidate not in self.dormant
                and candidate not in primary
                and not self._is_single_or_settings(candidate)
            ):
                primary.append(candidate)
        if len(primary) > 12:
            backbone_set = set(spec.backbone)
            primary = sorted(
                primary,
                key=lambda dt: (
                    0 if dt in backbone_set else 1,
                    spec.backbone.index(dt) if dt in backbone_set else 99,
                    dt,
                ),
            )[:12]
        scope_set = set(primary)

        # Find upstream cross-process feeders connecting directly via forward code/Mapper edges
        feeders: list[str] = []
        backbone_targets = set(spec.backbone[:5]) | set(spec.distinctive_doctypes)
        for tr in self.raw_transitions:
            if (
                tr["from"] in (NEW_SENTINEL, "__start__", "?")
                or tr["from"] in scope_set
                or tr["from"] in self.dormant
            ):
                continue
            if tr["to"] not in (scope_set & backbone_targets):
                continue
            if tr["kind"] in ("Dashboard", "Return", "Amend", "Rework"):
                continue
            if (
                tr["from"] in known_dts
                and tr["from"] not in noise_dts
                and not self._is_single_or_settings(tr["from"])
            ):
                if tr["from"] not in feeders:
                    feeders.append(tr["from"])
        return primary, feeders[:3]

    def _build_process_edges(
        self,
        dt_set: set[str],
        scope_dts: list[str],
        spec: ERPProcessSpec,
    ) -> list[ProcessRouteEdge]:
        by_key: dict[tuple[str, str, str], ProcessRouteEdge] = {}
        explicit_pairs: set[tuple[str, str]] = set()
        for tr in self.raw_transitions:
            if tr["from"] != "__start__" and tr["kind"] != "Dashboard":
                explicit_pairs.add((tr["from"], tr["to"]))

        for tr in self.raw_transitions:
            src, dst, kind = tr["from"], tr["to"], tr["kind"]
            if kind in ("Return", "Amend", "Rework") or src == dst:
                continue
            if dst not in dt_set:
                continue
            if src != "__start__" and src not in dt_set:
                continue
            if kind == "Dashboard":
                # Keep Dashboard only for forward settlement hops lacking explicit mappers
                is_settlement = dst == "Payment Entry" or dst in _TERMINAL_SETTLEMENT_DTS
                if (
                    not is_settlement
                    or (src, dst) in explicit_pairs
                    or src in _TERMINAL_SETTLEMENT_DTS
                ):
                    continue

            edge_kind, gate_lbl, blocked_by = self._classify_transition(tr, src, dst)
            if src == "__start__" and dst not in set(spec.backbone) and not tr["is_custom_app"]:
                continue
            key = (src, dst, edge_kind)
            existing = by_key.get(key)
            if existing is not None:
                if tr["partial_allowed"]:
                    existing.partial_allowed = True
                if tr["is_custom_app"] and not existing.is_custom_app:
                    existing.is_custom_app = True
                    existing.method = tr["method"]
                    existing.source_location = tr["source"]
                continue
            by_key[key] = ProcessRouteEdge(
                id=f"e_{len(by_key)}_{_slug(src)}_{_slug(dst)}",
                src=src,
                dst=dst,
                edge_kind=edge_kind,
                partial_allowed=bool(tr["partial_allowed"]),
                setting_gate=gate_lbl,
                blocked_by=blocked_by,
                method=tr["method"],
                source_location=tr["source"],
                label=gate_lbl or ("partial" if tr["partial_allowed"] else ""),
                is_custom_app=bool(tr["is_custom_app"]),
            )

        # Ensure Start -> primary entry and gated entries appear cleanly
        for cand_dt in scope_dts:
            if ("__start__", cand_dt) in self.setting_gates_by_pair:
                sg = self.setting_gates_by_pair[("__start__", cand_dt)]
                key = ("__start__", cand_dt, "setting_gated")
                by_key.setdefault(
                    key,
                    ProcessRouteEdge(
                        id=f"e_{len(by_key)}_start_{_slug(cand_dt)}",
                        src="__start__",
                        dst=cand_dt,
                        edge_kind="setting_gated",
                        setting_gate=sg.plain_label,
                        method=f"{sg.settings_doctype}.{sg.fieldname}",
                        label=sg.plain_label,
                    ),
                )
            elif cand_dt in _DEFAULT_ENTRY_TARGETS and (
                (bool(spec.backbone) and cand_dt == spec.backbone[0])
                or cand_dt in ("Purchase Order", "Sales Order", "Work Order", "Material Request")
            ):
                if not any(k[0] == "__start__" and k[1] == cand_dt for k in by_key):
                    by_key[("__start__", cand_dt, "new_no_source")] = ProcessRouteEdge(
                        id=f"e_{len(by_key)}_start_{_slug(cand_dt)}",
                        src="__start__",
                        dst=cand_dt,
                        edge_kind="new_no_source",
                        method="+ New (No source)",
                    )

        return sorted(
            by_key.values(),
            key=lambda e: (e.src != "__start__", e.src, e.dst, e.edge_kind),
        )

    def _classify_transition(
        self,
        tr: dict[str, Any],
        src: str,
        dst: str,
    ) -> tuple[str, str, str]:
        ov = str(tr.get("overridden_by") or "")
        if ov and ("block" in ov.lower() or "disable" in ov.lower()):
            return "blocked", "", ov
        sg = self.setting_gates_by_pair.get((src, dst))
        if sg is not None:
            return "setting_gated", sg.plain_label, ""
        # Check custom settings_gate rules referencing dst
        prof = self.report.doctype_flows.get(src)
        if prof is not None:
            for r in prof.all_rules():
                if r.kind == "settings_gate" and dst.lower() in r.summary.lower():
                    gate_txt = r.summary.replace("Gated by setting check ", "").strip("`")
                    return "setting_gated", gate_txt, ""
        if src == "__start__":
            return "new_no_source", "", ""
        if tr["kind"] in ("HookTrigger", "WhitelistedAPI", "HandBuilt") or tr["is_custom_app"]:
            return "inferred_code", "", ""
        return "standard", "", ""

    def _assign_columns(
        self,
        all_dts: list[str],
        feeder_dts: list[str],
        spec: ERPProcessSpec,
        edges: list[ProcessRouteEdge],
        has_start: bool,
    ) -> dict[str, int]:
        backbone_idx = {dt: i + 2 for i, dt in enumerate(spec.backbone)}
        feeder_set = set(feeder_dts)
        cols: dict[str, int] = {}
        base_off = 1 if has_start else 0
        for dt in all_dts:
            if dt in feeder_set:
                cols[dt] = base_off
            elif dt in backbone_idx:
                cols[dt] = base_off + backbone_idx[dt] - 1
            else:
                cols[dt] = base_off + 2

        # Push non-backbone targets right without letting feeder/cross-lane loops skew backbone
        for _ in range(3):
            changed = False
            for e in edges:
                if e.src == "__start__" or e.edge_kind == "blocked":
                    continue
                if e.src in backbone_idx and e.dst in backbone_idx:
                    if backbone_idx[e.src] > backbone_idx[e.dst]:
                        continue
                elif e.dst in backbone_idx:
                    continue
                s_col = cols.get(e.src, base_off)
                d_col = cols.get(e.dst, base_off)
                if d_col <= s_col and e.dst not in feeder_set:
                    cols[e.dst] = s_col + 1
                    changed = True
            if not changed:
                break
        return cols

    def _collect_normalized_transitions(self) -> list[dict[str, Any]]:
        if self.process_graph is None:
            raw = [*self.report.custom_transitions, *self.report.original_transitions]
        else:
            raw = list(
                self.process_graph.to_summary_dict(max_transitions=1600).get("transitions") or []
            )
        out: list[dict[str, Any]] = []
        noise = FLOW_METADATA_NOISE | _ROUTE_NOISE_DTS
        for tr in raw:
            src_raw = str(tr.get("from") or "").strip()
            dst = str(tr.get("to") or "").strip()
            src = "__start__" if src_raw in (NEW_SENTINEL, "__new__") else src_raw
            if not src or not dst or src == "?" or dst == "?":
                continue
            src = self.child_map.get(src, src)
            dst = self.child_map.get(dst, dst)
            if src in noise or dst in noise:
                continue
            src_loc = str(tr.get("source") or "")
            if src_loc and not is_runtime_flow_source(src_loc):
                continue
            out.append(
                {
                    "from": src,
                    "to": dst,
                    "kind": str(tr.get("kind") or ""),
                    "method": str(tr.get("method") or ""),
                    "source": src_loc,
                    "partial_allowed": bool(tr.get("partial_allowed")),
                    "is_custom_app": bool(tr.get("is_custom_app")),
                    "overridden_by": tr.get("overridden_by"),
                }
            )
        return out

    def _index_node_capabilities(self) -> dict[str, dict[str, bool]]:
        caps: dict[str, dict[str, bool]] = defaultdict(dict)
        if self.dep_index is not None:
            for dt_name, meta in self.dep_index.doctypes.items():
                if meta.istable:
                    continue
                if meta.is_submittable or "amended_from" in meta.link_fields:
                    caps[dt_name]["amend"] = True
                if "return_against" in meta.link_fields:
                    caps[dt_name]["return"] = True
        if self.process_graph is not None:
            for tr in self.process_graph.transitions:
                if tr.kind == "Amend":
                    caps[tr.to_node]["amend"] = True
                elif tr.kind == "Return":
                    caps[tr.to_node]["return"] = True
                if tr.is_custom_app or tr.overridden_by:
                    if tr.from_node not in (NEW_SENTINEL, "?"):
                        caps[tr.from_node]["custom_rule"] = True
                    caps[tr.to_node]["custom_rule"] = True
        for dt_name, prof in self.report.doctype_flows.items():
            if (
                prof.is_custom_doctype
                or prof.hook_events
                or prof.class_overrides
                or prof.client_triggers
                or prof.all_rules()
            ):
                caps[dt_name]["custom_rule"] = True
            if prof.is_submittable:
                caps[dt_name]["amend"] = True
        return caps

    def _known_doctypes(self) -> set[str]:
        known = set(self.report.doctype_flows)
        for wf in self.report.workflows:
            if wf.doctype:
                known.add(wf.doctype)
        if self.dep_index is not None:
            for dt_name, meta in self.dep_index.doctypes.items():
                if not meta.istable:
                    known.add(dt_name)
        return known

    def _is_single_or_settings(self, dt_name: str) -> bool:
        if dt_name.endswith(" Settings"):
            return True
        prof = self.report.doctype_flows.get(dt_name)
        if prof and prof.is_single:
            return True
        if self.dep_index is not None:
            meta: DocTypeMeta | None = self.dep_index.doctypes.get(dt_name)
            if meta is not None and meta.issingle:
                return True
        return False

    def _resolve_lane(self, dt_name: str) -> str:
        mod = ""
        if self.dep_index is not None and dt_name in self.dep_index.doctypes:
            mod = self.dep_index.doctypes[dt_name].module or ""
        elif dt_name in self.report.doctype_flows:
            mod = self.report.doctype_flows[dt_name].module or ""
        low = f"{mod} {dt_name}".lower()
        for kw, lane in _LANE_LABELS_BY_MODULE.items():
            if kw in low:
                return lane
        return "Operations"

    @staticmethod
    def _node_overlay_notes(prof: DocTypeFlowProfile | None, wf: Any) -> list[str]:
        notes: list[str] = []
        if wf is not None:
            notes.append(f"Workflow: {wf.name}")
        if prof is not None:
            for ov in prof.class_overrides[:2]:
                notes.append(f"Override: {ov.rsplit('.', 1)[-1]}")
            for ev, hs in list(prof.hook_events.items())[:2]:
                notes.append(f"Hook {ev}: {hs[0].symbol.rsplit('.', 1)[-1]}" if hs else ev)
            for ct in prof.client_triggers[:1]:
                if ct.custom_buttons:
                    notes.append(f"Buttons: {', '.join(ct.custom_buttons[:2])}")
        return notes


class _ProcessPathEnumerator:
    """Derive crisp, named execution variants (`PATHS (N)`) from a multi-branch route graph."""

    def __init__(
        self,
        *,
        spec: ERPProcessSpec,
        nodes: list[ProcessRouteNode],
        edges: list[ProcessRouteEdge],
        feeder_dts: set[str],
    ) -> None:
        self.spec = spec
        self.node_map = {n.id: n for n in nodes}
        self.edges = edges
        self.feeder_dts = feeder_dts
        self.out_edges: dict[str, list[ProcessRouteEdge]] = defaultdict(list)
        for e in edges:
            self.out_edges[e.src].append(e)
        self.backbone_idx = {dt: i for i, dt in enumerate(spec.backbone)}

    def enumerate(self) -> list[ProcessRouteVariant]:
        variants: list[ProcessRouteVariant] = []
        seen_names: set[str] = set()
        seen_sigs: set[tuple[str, ...]] = set()

        def _add_variant(
            name: str,
            kind: str,
            node_ids: list[str],
            edge_ids: list[str],
            *,
            is_default: bool = False,
            desc: str = "",
        ) -> None:
            if not edge_ids or name in seen_names:
                return
            sig = tuple(edge_ids)
            if sig in seen_sigs:
                return
            seen_names.add(name)
            seen_sigs.add(sig)
            variants.append(
                ProcessRouteVariant(
                    id=f"path_{len(variants)}_{_slug(name)}",
                    name=name,
                    is_default=is_default,
                    step_count=len(edge_ids),
                    kind=kind,
                    node_ids=list(dict.fromkeys(node_ids)),
                    edge_ids=list(edge_ids),
                    description=desc,
                )
            )

        # 1. Default happy path + alternative multi-step planning routes from backbone start
        backbone_present = [dt for dt in self.spec.backbone if dt in self.node_map]
        if backbone_present:
            self._discover_backbone_paths(backbone_present, _add_variant)

        # 2. Cross-process feeder entries (e.g., Make-to-order direct / Make-to-order via MR)
        primary_order = next(
            (
                dt
                for dt in self.spec.backbone
                if dt in self.node_map and ("Order" in dt or "Work" in dt)
            ),
            backbone_present[0] if backbone_present else "",
        )
        for f_dt in sorted(self.feeder_dts):
            for e in self.out_edges.get(f_dt, ()):
                if e.edge_kind == "blocked":
                    continue
                if e.dst == primary_order and e.edge_kind != "setting_gated":
                    nm = (
                        "Make-to-order direct"
                        if f_dt == "Sales Order" and primary_order == "Purchase Order"
                        else f"Direct from {f_dt}"
                    )
                    _add_variant(
                        nm,
                        "shortcut",
                        [f_dt, e.dst],
                        [e.id],
                        desc=f"{f_dt} directly generates {e.dst}.",
                    )
                else:
                    # Try 2-hop Feeder -> Mid -> PrimaryOrder
                    for e2 in self.out_edges.get(e.dst, ()):
                        if e2.dst == primary_order and e2.edge_kind != "blocked":
                            short_mid = "MR" if e.dst == "Material Request" else e.dst
                            nm = (
                                f"Make-to-order via {short_mid}"
                                if f_dt == "Sales Order"
                                else f"From {f_dt} via {short_mid}"
                            )
                            _add_variant(
                                nm,
                                "shortcut",
                                [f_dt, e.dst, e2.dst],
                                [e.id, e2.id],
                                desc=f"{f_dt} triggers {e.dst}, which proceeds to {e2.dst}.",
                            )
                            break

        # 3. Direct standalone entry shortcuts from __start__ + setting-gated & skip routes
        for e in self.out_edges.get("__start__", ()):
            if backbone_present and e.dst == backbone_present[0] and e.edge_kind != "setting_gated":
                continue
            nm = _DIRECT_SHORT_LABELS.get(e.dst, f"Direct {e.dst}")
            v_kind = "setting_gated" if e.edge_kind == "setting_gated" else "shortcut"
            desc = (
                f"Requires setting: {e.setting_gate}"
                if e.setting_gate
                else f"Create {e.dst} directly via + New without an upstream source."
            )
            _add_variant(nm, v_kind, ["__start__", e.dst], [e.id], desc=desc)

        for e in self.edges:
            if e.src == "__start__" or e.edge_kind == "blocked":
                continue
            if e.edge_kind == "setting_gated":
                nm = _SKIP_STEP_LABELS.get((e.src, e.dst), f"Setting: {e.src} -> {e.dst}")
                _add_variant(
                    nm,
                    "setting_gated",
                    [e.src, e.dst],
                    [e.id],
                    desc=f"Open only when setting permits ({e.setting_gate}).",
                )
            elif e.dst == "Payment Entry" and "Invoice" not in e.src:
                short_s = (
                    "PO"
                    if e.src == "Purchase Order"
                    else ("SO" if e.src == "Sales Order" else e.src)
                )
                _add_variant(
                    f"Advance payment against {short_s}",
                    "shortcut",
                    [e.src, e.dst],
                    [e.id],
                    desc=f"Record advance payment referencing {e.src} prior to invoicing.",
                )
            elif e.edge_kind == "inferred_code" and e.is_custom_app:
                _add_variant(
                    f"Custom: {e.src} -> {e.dst}",
                    "custom",
                    [e.src, e.dst],
                    [e.id],
                    desc=f"Custom-app code link ({e.source_location or e.method}).",
                )

        # 4. Blocked paths explicitly called out
        for e in self.edges:
            if e.edge_kind == "blocked":
                _add_variant(
                    f"Blocked: {e.src} -> {e.dst}",
                    "blocked",
                    [e.src, e.dst],
                    [e.id],
                    desc=f"Standard flow blocked by `{e.blocked_by}`.",
                )

        return variants[:16]

    def _discover_backbone_paths(
        self,
        backbone_present: list[str],
        add_fn: Any,
    ) -> None:
        terminals = {
            dt
            for dt in backbone_present
            if dt in _TERMINAL_SETTLEMENT_DTS or not self.out_edges.get(dt)
        }
        if not terminals and backbone_present:
            terminals.add(backbone_present[-1])

        candidates: list[tuple[list[str], list[ProcessRouteEdge]]] = []

        def _dfs(cur: str, n_ids: list[str], e_objs: list[ProcessRouteEdge]) -> None:
            if cur in terminals and e_objs:
                candidates.append((list(n_ids), list(e_objs)))
            if len(e_objs) >= 6:
                return
            c_idx = self.backbone_idx.get(cur, -1)
            for e in self.out_edges.get(cur, ()):
                if e.edge_kind in ("blocked", "setting_gated"):
                    continue
                if e.dst in n_ids:
                    continue
                d_idx = self.backbone_idx.get(e.dst, 999)
                # Follow forward topological or custom branches without looping backwards
                if c_idx >= 0 and d_idx < c_idx and not e.is_custom_app:
                    continue
                _dfs(e.dst, [*n_ids, e.dst], [*e_objs, e])

        # Try top early backbone anchors so disconnected prefixes don't mask M2M/H2R
        for seed in backbone_present[:5]:
            _dfs(seed, [seed], [])
        if not candidates:
            return

        distinctive = set(self.spec.distinctive_doctypes)
        planning_extras = {"Request for Quotation", "Supplier Quotation", "CRM Deal"}
        std_pick = max(
            candidates,
            key=lambda pair: (
                any(n in _TERMINAL_SETTLEMENT_DTS for n in pair[0]),
                not any(n in planning_extras for n in pair[0]),
                sum(1 for n in pair[0] if n in distinctive),
                sum(1 for n in pair[0] if n in self.backbone_idx),
                pair[0][0] == backbone_present[0],
                -abs(len(pair[1]) - 4),
            ),
        )
        add_fn(
            "Standard",
            "standard",
            std_pick[0],
            [e.id for e in std_pick[1]],
            is_default=True,
            desc=" -> ".join(std_pick[0]),
        )

        # Named planning-led / custom variants; prefer routes from main anchor via order_node
        order_node = next(
            (dt for dt in ("Purchase Order", "Sales Order", "Work Order") if dt in self.node_map),
            "",
        )
        ordered_cands = sorted(
            candidates,
            key=lambda p: (
                not (order_node and order_node in p[0]),
                0 if (backbone_present and p[0][0] == backbone_present[0]) else 1,
                len(p[1]),
            ),
        )
        for n_ids, e_objs in ordered_cands:
            n_set = set(n_ids)
            if "Request for Quotation" in n_set and "Supplier Quotation" in n_set:
                trim_idx = (
                    n_ids.index(order_node) + 1
                    if order_node and order_node in n_set
                    else len(n_ids)
                )
                add_fn(
                    "RFQ-led",
                    "standard",
                    n_ids[:trim_idx],
                    [e.id for e in e_objs[: max(1, trim_idx - 1)]],
                    desc=" -> ".join(n_ids[:trim_idx]),
                )
            elif "Supplier Quotation" in n_set and "Request for Quotation" not in n_set:
                trim_idx = (
                    n_ids.index(order_node) + 1
                    if order_node and order_node in n_set
                    else len(n_ids)
                )
                add_fn(
                    "Quotation-led",
                    "standard",
                    n_ids[:trim_idx],
                    [e.id for e in e_objs[: max(1, trim_idx - 1)]],
                    desc=" -> ".join(n_ids[:trim_idx]),
                )
            elif any(self.node_map[n].is_custom_doctype for n in n_ids if n in self.node_map):
                custom_n = next(n for n in n_ids if self.node_map[n].is_custom_doctype)
                add_fn(
                    f"Via {custom_n}",
                    "custom",
                    n_ids,
                    [e.id for e in e_objs],
                    desc=" -> ".join(n_ids),
                )


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text.lower()).strip("_")[:32]
