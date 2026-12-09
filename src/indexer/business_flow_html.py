"""Generic interactive HTML workflow studio generator with horizontal swimlane layout."""

from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from indexer.erp_processes import ERPProcessCoverage, get_erp_process_spec
from indexer.frappe_static_eval import is_runtime_flow_source
from indexer.process_mining import FLOW_METADATA_NOISE, NEW_SENTINEL
from indexer.swimlane_flow import (
    LANE_ORDER,
    LANE_SPECS,
    PLAIN_STEP_TITLES,
    classify_doctype_lane,
)

if TYPE_CHECKING:
    from indexer.business_flow import BusinessFlowReport, DocTypeFlowProfile
    from indexer.field_lineage import DocTypeFieldSpec, FieldMovement, FieldPropertyOverride

_TEMPLATE_PATH = Path(__file__).parent / "templates" / "business_flow_studio.html"
_MAX_CANVAS_NODES = 30
_MAX_FIELDS_PER_NODE = 24
_SWIM_TAB_W = 54
_SWIM_START_X = 122
_SWIM_PITCH_X = 312
_SWIM_PITCH_Y = 160
_SWIM_BAND_PAD_Y = 22
_SWIM_BAND_GAP = 6
_META_NOISE_NODES = FLOW_METADATA_NOISE
_PRIORITY_ORIG_FIELDS: frozenset[str] = frozenset(
    {
        "name",
        "customer",
        "supplier",
        "company",
        "item_code",
        "qty",
        "rate",
        "amount",
        "grand_total",
        "net_total",
        "status",
        "against_sales_order",
        "sales_order",
        "purchase_order",
        "material_request",
        "quotation",
        "delivery_note",
        "purchase_receipt",
        "prevdoc_docname",
        "reference_name",
    }
)


def render_business_flow_html(report: BusinessFlowReport) -> str:
    """Render a standalone offline-safe interactive HTML studio for any BusinessFlowReport."""
    payload = build_studio_payload(report)
    template = _TEMPLATE_PATH.read_text(encoding="utf-8")
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return template.replace("__ASTRAEA_FLOW_DATA__", safe_json, 1)


def build_studio_payload(report: BusinessFlowReport) -> dict[str, Any]:
    """Convert a BusinessFlowReport into a normalized, auto-laid-out Studio JSON payload."""
    app_title = ", ".join(report.app_names) if report.app_names else "Repository"
    all_apps = [*report.app_names, *report.dependency_apps]
    child_map = _resolve_child_map(report)
    edges_raw = _collect_studio_edges(report, child_map)
    selected_dts = _select_canvas_doctypes(report, edges_raw, child_map)
    edges = [e for e in edges_raw if e["src"] in selected_dts and e["dst"] in selected_dts]

    # Collect per-parent child sub-DocTypes that folded into each canvas DocType
    folded_children_by_parent: dict[str, list[str]] = defaultdict(list)
    for c_dt, p_dt in sorted(child_map.items()):
        if p_dt in selected_dts and c_dt not in folded_children_by_parent[p_dt]:
            folded_children_by_parent[p_dt].append(c_dt)
    for p_dt in selected_dts:
        for c_dt in report.parent_children_map.get(p_dt, []):
            if c_dt in child_map and child_map[c_dt] == p_dt:
                if c_dt not in folded_children_by_parent[p_dt]:
                    folded_children_by_parent[p_dt].append(c_dt)

    # Partition into connected clusters so multi-domain apps get crisp workflow tabs & layout.
    clusters = _cluster_components(selected_dts, edges)
    dt_to_cluster: dict[str, str] = {}
    for cid, members in clusters:
        for dt in members:
            dt_to_cluster[dt] = cid

    for e in edges:
        cid = dt_to_cluster.get(e["src"]) or dt_to_cluster.get(e["dst"]) or "cluster_0"
        e["groups"] = ["ALL", cid]

    coords, dt_to_lane, swim_lanes = _layout_swimlanes(selected_dts, edges, report)

    overrides_by_dt: dict[str, list[FieldPropertyOverride]] = defaultdict(list)
    for ov in report.field_overrides:
        parent_dt = child_map.get(ov.doctype, ov.doctype)
        overrides_by_dt[parent_dt].append(ov)

    touched_fields_by_dt: dict[str, set[str]] = defaultdict(set)
    for e in edges:
        touched_fields_by_dt[e["src"]].add(e["sf"])
        touched_fields_by_dt[e["dst"]].add(e["tf"])

    nodes: list[dict[str, Any]] = []
    for dt_name in sorted(selected_dts):
        prof = report.doctype_flows.get(dt_name)
        x, y = coords.get(dt_name, (_SWIM_START_X, 40))
        sub_dts = folded_children_by_parent.get(dt_name, [])
        nodes.append(
            _build_node_dict(
                dt_name=dt_name,
                prof=prof,
                specs=report.doctype_field_specs.get(dt_name, []),
                sub_specs={
                    sdt: report.doctype_field_specs.get(sdt, []) for sdt in sub_dts
                },
                subtypes=sub_dts,
                overrides=overrides_by_dt.get(dt_name, []),
                referenced_fields=touched_fields_by_dt.get(dt_name, set()),
                x=x,
                y=y,
                group_id=dt_to_cluster.get(dt_name, "cluster_0"),
                lane_id=dt_to_lane.get(dt_name, "OPERATIONS"),
            )
        )

    workflows, presets, default_preset = _build_storyboards_and_presets(
        app_title,
        clusters,
        nodes,
        edges,
        dt_to_lane,
        erp_processes=getattr(report, "erp_processes", ()) or (),
    )
    swimlanes = [b.to_dict() for b in report.to_swimlane_boards()]
    rbac_dict = (
        report.rbac_model.to_studio_dict(focus_doctypes=selected_dts)
        if report.rbac_model is not None
        else {}
    )
    dep_txt = (
        f" + {', '.join(report.dependency_apps[:4])}" if report.dependency_apps else ""
    )
    return {
        "appName": app_title,
        "allApps": all_apps,
        "title": f"{app_title} Business Flow",
        "subtitle": (
            f"{len(nodes)} Core DocTypes{dep_txt} · {len(edges)} Field Carries & Links"
        ),
        "defaultPreset": default_preset,
        "nodes": nodes,
        "edges": edges,
        "workflows": workflows,
        "presets": presets,
        "swimLanes": swim_lanes,
        "swimlanes": swimlanes,
        "rbac": rbac_dict,
        "unusedFunctions": [
            {
                "symbol": u.symbol,
                "file": u.file_path,
                "line": u.line,
                "endLine": u.end_line,
                "lineSpan": u.line_span,
                "language": u.language,
                "category": u.category,
                "container": u.container,
                "reason": u.reason,
                "commentedHook": u.commented_hook,
                "testRefsOnly": u.test_refs_only,
                "severity": u.severity,
            }
            for u in getattr(report, "unused_functions", ()) or ()
        ],
        "dormantDoctypes": [
            {
                "doctype": d.doctype,
                "reason": d.reason,
                "evidenceFile": d.evidence_file,
                "isCustom": d.is_custom_doctype,
            }
            for d in getattr(report, "dormant_doctypes", ()) or ()
        ],
        "erpProcesses": [
            p.to_dict() for p in getattr(report, "erp_processes", ()) or ()
        ],
        "erpProcessRoutes": [
            r.to_dict() for r in getattr(report, "erp_process_routes", ()) or ()
        ],
        "functionalBreakages": [
            b.to_dict() for b in getattr(report, "functional_breakages", ()) or ()
        ],
    }


def _resolve_child_map(report: BusinessFlowReport) -> dict[str, str]:
    mapping = dict(report.child_owner_map)
    if report.schema_graph is not None:
        for rel in report.schema_graph.relations:
            if rel.rel_kind == "child_table" and rel.target not in mapping:
                ent = report.schema_graph.entities.get(rel.target)
                if ent is not None and ent.is_child_table:
                    mapping[rel.target] = rel.source
    return mapping


def _rollup_endpoint(
    dt_name: str, field_name: str, child_map: dict[str, str]
) -> tuple[str, str, str]:
    """Fold owned child sub-DocType `(ChildDT, field)` -> `(ParentDT, ChildDT.field, ChildDT)`."""
    parent = child_map.get(dt_name, "")
    if parent and parent != dt_name:
        return parent, f"{dt_name}.{field_name}", dt_name
    return dt_name, field_name, ""


def _collect_studio_edges(
    report: BusinessFlowReport,
    child_map: dict[str, str],
) -> list[dict[str, Any]]:
    edges: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    covered_pairs: set[tuple[str, str]] = set()
    orig_pair_count: dict[tuple[str, str], int] = defaultdict(int)
    dormant = {d.doctype for d in report.dormant_doctypes}

    ordered_moves = sorted(
        report.field_movements,
        key=lambda m: (
            not m.is_custom_app,
            0
            if (m.source_field in _PRIORITY_ORIG_FIELDS or m.target_field in _PRIORITY_ORIG_FIELDS)
            else 1,
            m.source_doctype,
            m.target_doctype,
            m.source_field,
        ),
    )

    for idx, mv in enumerate(ordered_moves):
        if not (mv.source_doctype and mv.target_doctype and mv.source_field and mv.target_field):
            continue
        src_p, sf_full, src_sub = _rollup_endpoint(mv.source_doctype, mv.source_field, child_map)
        dst_p, tf_full, dst_sub = _rollup_endpoint(mv.target_doctype, mv.target_field, child_map)
        if src_p == dst_p or src_p in dormant or dst_p in dormant:
            continue
        if src_p in _META_NOISE_NODES or dst_p in _META_NOISE_NODES:
            continue

        if not mv.is_custom_app:
            if orig_pair_count[(src_p, dst_p)] >= 6:
                continue
            orig_pair_count[(src_p, dst_p)] += 1
            layer = "Original"
        else:
            layer = _classify_layer(mv)

        eid = _unique_id(f"fm_{idx}_{src_p}_{dst_p}", seen_ids)
        covered_pairs.add((src_p, dst_p))
        p_sf = _human_field_label(sf_full)
        p_tf = _human_field_label(tf_full)
        p_sum = p_sf if p_sf == p_tf else f"{p_sf} -> {p_tf}"
        edges.append(
            {
                "id": eid,
                "src": src_p,
                "sf": sf_full,
                "dst": dst_p,
                "tf": tf_full,
                "plainSf": p_sf,
                "plainTf": p_tf,
                "plainSummary": _clean_short(p_sum, 28),
                "srcSub": src_sub,
                "dstSub": dst_sub,
                "layer": layer,
                "origin": "custom" if mv.is_custom_app else "original",
                "originApp": mv.origin_app or (report.app_names[0] if report.app_names else ""),
                "bundleLabel": _bundle_label(
                    mv.mechanism, mv.hook_or_trigger, dst_p, origin_app=mv.origin_app
                ),
                "mech": mv.mechanism,
                "hook": mv.hook_or_trigger,
                "file": f"{mv.file_path}:{mv.line}" if mv.file_path else "",
                "groups": ["ALL"],
            }
        )

    # Supplement with clean runtime custom + original transitions when no carry links (src, dst)
    combined_tr = [
        *report.custom_transitions,
        *report.original_transitions,
    ]
    for idx, tr in enumerate(combined_tr):
        src_raw = str(tr.get("from") or "").strip()
        dst_raw = str(tr.get("to") or "").strip()
        source_loc = str(tr.get("source") or "")
        if (
            not src_raw
            or not dst_raw
            or src_raw.lower() in (NEW_SENTINEL, "?")
            or dst_raw.lower() in (NEW_SENTINEL, "?")
            or not is_runtime_flow_source(source_loc)
        ):
            continue
        src_p, _, _ = _rollup_endpoint(src_raw, "name", child_map)
        dst_p, _, _ = _rollup_endpoint(dst_raw, "name", child_map)
        if src_p == dst_p or src_p in dormant or dst_p in dormant:
            continue
        if src_p in _META_NOISE_NODES or dst_p in _META_NOISE_NODES:
            continue
        overridden = str(tr.get("overridden_by") or "").strip()
        is_cust = bool(tr.get("is_custom_app"))
        if (src_p, dst_p) in covered_pairs and not overridden:
            continue
        covered_pairs.add((src_p, dst_p))
        method = str(tr.get("method") or "transition").rsplit(".", 1)[-1]
        kind = str(tr.get("kind") or "Flow")
        app_n = str(tr.get("app") or "")
        low = f"{kind} {method}".lower()
        if overridden:
            layer = "Gate"
            b_lbl = _clean_short(f"Override: {overridden.rsplit('.', 1)[-1]}", 22)
        elif not is_cust:
            layer = "Original"
            prefix = f"{app_n}: " if app_n else ""
            b_lbl = _clean_short(f"{prefix}{method.replace('_', ' ').title()}", 24)
        elif any(k in low for k in ("gate", "cron", "check", "guard")):
            layer = "Gate"
            b_lbl = _clean_short(method.replace("_", " ").title(), 22)
        else:
            layer = "Python"
            b_lbl = _clean_short(method.replace("_", " ").title(), 22)

        link_child = str(tr.get("link_child_doctype") or "")
        link_f = str(tr.get("link_field") or "name")
        tf_val = f"{link_child}.{link_f}" if link_child and link_child in child_map else link_f
        plain_tf = _human_field_label(tf_val)
        if overridden and "block" in overridden.lower():
            p_tr_sum = f"Blocked -> {dst_p}"
        elif tf_val != "name":
            p_tr_sum = plain_tf
        else:
            p_tr_sum = f"Creates {PLAIN_STEP_TITLES.get(dst_p, (dst_p,))[0]}"
        eid = _unique_id(f"tr_{idx}_{src_p}_{dst_p}", seen_ids)
        edges.append(
            {
                "id": eid,
                "src": src_p,
                "sf": "name",
                "dst": dst_p,
                "tf": tf_val,
                "plainSf": "ID",
                "plainTf": plain_tf,
                "plainSummary": _clean_short(p_tr_sum, 24),
                "layer": layer,
                "origin": "overridden" if overridden else ("custom" if is_cust else "original"),
                "originApp": app_n,
                "bundleLabel": b_lbl,
                "mech": kind + (f" [overridden -> {overridden}]" if overridden else ""),
                "hook": method,
                "file": source_loc,
                "groups": ["ALL"],
            }
        )

    # Explicit parent -> unmerged shared child-table edges so no sub-DocType floats unlinked
    for e in list(edges):
        for ep_dt in (e["src"], e["dst"]):
            if ep_dt not in child_map and report.schema_graph is not None:
                ent = report.schema_graph.entities.get(ep_dt)
                if ent is not None and ent.is_child_table:
                    for rel in report.schema_graph.relations:
                        if rel.rel_kind == "child_table" and rel.target == ep_dt:
                            if (rel.source, ep_dt) not in covered_pairs:
                                covered_pairs.add((rel.source, ep_dt))
                                edges.append(
                                    {
                                        "id": _unique_id(f"sub_{rel.source}_{ep_dt}", seen_ids),
                                        "src": rel.source,
                                        "sf": rel.label or "items",
                                        "dst": ep_dt,
                                        "tf": "name",
                                        "layer": "JSON",
                                        "origin": "original",
                                        "originApp": ent.app,
                                        "bundleLabel": "Sub-DocType Table",
                                        "mech": "child_table",
                                        "hook": f"Table -> {ep_dt}",
                                        "file": ent.source_file,
                                        "groups": ["ALL"],
                                    }
                                )
    return edges


def _select_canvas_doctypes(
    report: BusinessFlowReport,
    edges: list[dict[str, Any]],
    child_map: dict[str, str],
) -> set[str]:
    """Select core active flow DocTypes, excluding uncustomized noise modules."""
    dormant = {d.doctype for d in report.dormant_doctypes} | _META_NOISE_NODES
    custom_touched: set[str] = set()
    for dt_name, prof in report.doctype_flows.items():
        if dt_name in dormant or dt_name in child_map:
            continue
        if (
            prof.is_custom_doctype
            or prof.hook_events
            or prof.client_triggers
            or prof.class_overrides
            or prof.workflow is not None
        ):
            custom_touched.add(dt_name)
    for wf in report.workflows:
        if wf.doctype and wf.doctype not in dormant and wf.doctype not in child_map:
            custom_touched.add(wf.doctype)
    for e in edges:
        if e.get("origin") in ("custom", "overridden"):
            if e["src"] not in dormant and e["src"] not in child_map:
                custom_touched.add(e["src"])
            if e["dst"] not in dormant and e["dst"] not in child_map:
                custom_touched.add(e["dst"])

    score: dict[str, int] = defaultdict(int)
    neighbors: dict[str, set[str]] = defaultdict(set)
    custom_edge_deg: dict[str, int] = defaultdict(int)
    touched_orig_deg: dict[str, int] = defaultdict(int)

    for e in edges:
        src, dst = e["src"], e["dst"]
        neighbors[src].add(dst)
        neighbors[dst].add(src)
        if e.get("origin") in ("custom", "overridden"):
            custom_edge_deg[src] += 1
            custom_edge_deg[dst] += 1
        elif not custom_touched or src in custom_touched or dst in custom_touched:
            touched_orig_deg[src] += 1
            touched_orig_deg[dst] += 1

    for dt_name, prof in report.doctype_flows.items():
        if dt_name in dormant or dt_name in child_map:
            continue
        if dt_name in custom_touched:
            score[dt_name] += 40
            if prof.workflow is not None:
                score[dt_name] += 24
            if prof.is_custom_doctype:
                score[dt_name] += 12
            score[dt_name] += min(len(prof.hook_events) * 6, 24)
            score[dt_name] += min(len(prof.client_triggers) * 4, 12)
            score[dt_name] += min(len(prof.class_overrides) * 8, 16)
        score[dt_name] += min(custom_edge_deg[dt_name] * 10, 50)
        score[dt_name] += min(touched_orig_deg[dt_name] * 5, 25)
    for dt_name in custom_touched:
        if dt_name not in report.doctype_flows:
            score[dt_name] += 40
    for cov in getattr(report, "erp_processes", ()) or ():
        if cov.status != "customized":
            continue
        boosted = 0
        for dt_name in (*cov.custom_doctypes, *cov.active_doctypes):
            if (
                dt_name not in dormant
                and dt_name not in child_map
                and dt_name in report.doctype_flows
            ):
                score[dt_name] += 8
                boosted += 1
                if boosted >= 3:
                    break

    ranked = sorted(
        (d for d in score if d not in dormant and d not in child_map and score[d] > 0),
        key=lambda d: (-score[d], d.lower()),
    )
    if not ranked:
        ranked = sorted(
            (d for d in report.doctype_flows if d not in dormant and d not in child_map),
            key=str.lower,
        )
    chosen = set(ranked[:_MAX_CANVAS_NODES])

    # Avoid stranding half-edges for direct 1-hop neighbors
    connected_candidates = [
        d for d in ranked if d not in chosen and any(nb in chosen for nb in neighbors.get(d, ()))
    ]
    isolated_chosen = sorted(
        (
            d
            for d in chosen
            if not (neighbors.get(d, set()) & chosen)
            and (report.doctype_flows.get(d) is None or report.doctype_flows[d].workflow is None)
        ),
        key=lambda d: (score[d], d.lower()),
    )
    for add_dt, drop_dt in zip(connected_candidates, isolated_chosen, strict=False):
        chosen.remove(drop_dt)
        chosen.add(add_dt)
    return chosen


def _cluster_components(
    selected_dts: set[str],
    edges: list[dict[str, Any]],
) -> list[tuple[str, list[str]]]:
    adj: dict[str, set[str]] = {dt: set() for dt in selected_dts}
    for e in edges:
        adj[e["src"]].add(e["dst"])
        adj[e["dst"]].add(e["src"])

    visited: set[str] = set()
    raw_comps: list[list[str]] = []
    for dt in sorted(selected_dts):
        if dt in visited:
            continue
        comp: list[str] = []
        q: deque[str] = deque([dt])
        visited.add(dt)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in sorted(adj[cur]):
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        raw_comps.append(comp)

    # Group tiny 1-node islands into one clean "Standalone" cluster so sidebar stays uncluttered
    connected = [c for c in raw_comps if len(c) > 1]
    isolated = [c[0] for c in raw_comps if len(c) == 1]
    connected.sort(key=lambda c: (-len(c), c[0].lower()))
    if isolated:
        connected.append(sorted(isolated))

    return [(f"cluster_{i}", members) for i, members in enumerate(connected)]


def _layout_swimlanes(
    selected_dts: set[str],
    edges: list[dict[str, Any]],
    report: BusinessFlowReport,
) -> tuple[dict[str, tuple[int, int]], dict[str, str], list[dict[str, Any]]]:
    """Lay out DocTypes left-to-right across horizontal actor swimlane bands."""
    lane_rank = {lid: idx for idx, lid in enumerate(LANE_ORDER)}
    dt_to_lane: dict[str, str] = {}
    for dt in selected_dts:
        prof = report.doctype_flows.get(dt)
        dt_to_lane[dt] = classify_doctype_lane(dt, prof.module if prof else "")

    members = sorted(selected_dts)
    out_adj: dict[str, list[str]] = defaultdict(list)
    in_adj: dict[str, list[str]] = defaultdict(list)
    seen_pairs: set[tuple[str, str]] = set()
    for e in edges:
        pair = (e["src"], e["dst"])
        if pair not in seen_pairs and e["src"] in selected_dts and e["dst"] in selected_dts:
            seen_pairs.add(pair)
            out_adj[e["src"]].append(e["dst"])
            in_adj[e["dst"]].append(e["src"])

    # Break cycles before computing left-to-right topological stage columns
    dag_out: dict[str, list[str]] = defaultdict(list)
    dag_in: dict[str, list[str]] = defaultdict(list)
    state: dict[str, int] = {}

    def _dfs(u: str) -> None:
        state[u] = 1
        for v in sorted(out_adj.get(u, [])):
            if state.get(v, 0) == 1:
                continue
            dag_out[u].append(v)
            dag_in[v].append(u)
            if state.get(v, 0) == 0:
                _dfs(v)
        state[u] = 2

    roots = sorted(
        members,
        key=lambda n: (
            len(in_adj.get(n, [])),
            -len(out_adj.get(n, [])),
            lane_rank.get(dt_to_lane[n], 99),
            n.lower(),
        ),
    )
    for node in roots:
        if state.get(node, 0) == 0:
            _dfs(node)

    indeg = {n: len(dag_in.get(n, [])) for n in members}
    rank: dict[str, int] = {n: 0 for n in members}
    q: deque[str] = deque(sorted(n for n in members if indeg[n] == 0))
    while q:
        u = q.popleft()
        for v in dag_out.get(u, []):
            rank[v] = max(rank[v], rank[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    connected = [n for n in members if out_adj.get(n) or in_adj.get(n)]
    isolated_by_lane: dict[str, list[str]] = defaultdict(list)
    for n in members:
        if not out_adj.get(n) and not in_adj.get(n):
            isolated_by_lane[dt_to_lane[n]].append(n)

    used_ranks = sorted({rank[n] for n in connected}) or [0]
    raw_idx = {r: idx for idx, r in enumerate(used_ranks)}
    n_ranks = len(used_ranks)
    max_cols = 9
    if n_ranks > max_cols:
        col_compact = {
            r: min(max_cols - 1, (raw_idx[r] * max_cols) // n_ranks) for r in used_ranks
        }
    else:
        col_compact = raw_idx
    conn_by_lane_col: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
    for n in connected:
        conn_by_lane_col[dt_to_lane[n]][col_compact.get(rank[n], 0)].append(n)

    deg = {n: len(out_adj.get(n, [])) + len(in_adj.get(n, [])) for n in members}
    lane_grid_cols = max_cols

    def _alloc_cell(
        pref_col: int,
        occupied: set[tuple[int, int]],
        grid_cols: int,
        max_stack: int = 2,
    ) -> tuple[int, int]:
        # Prefer stacking up to max_stack in preferred column before spilling to nearby free columns
        for sr in range(max_stack):
            if (pref_col, sr) not in occupied:
                return pref_col, sr
        for offset in range(1, grid_cols + 4):
            for cand_col in (pref_col + offset, pref_col - offset):
                if 0 <= cand_col < grid_cols:
                    for sr in range(max_stack):
                        if (cand_col, sr) not in occupied:
                            return cand_col, sr
        sr = max_stack
        while (pref_col, sr) in occupied:
            sr += 1
        return pref_col, sr

    coords: dict[str, tuple[int, int]] = {}
    swim_lanes: list[dict[str, Any]] = []
    cursor_y = 32
    used_lanes = {dt_to_lane[n] for n in members}

    for lid in LANE_ORDER:
        if lid not in used_lanes:
            continue
        lane_cols = conn_by_lane_col.get(lid, {})
        placed_in_lane: list[tuple[str, int, int]] = []
        occupied_cells: set[tuple[int, int]] = set()
        max_conn_sr = -1

        for col in sorted(lane_cols):
            col_nodes = sorted(lane_cols[col], key=lambda dt: (-deg[dt], dt.lower()))
            for dt in col_nodes:
                c_col, sr = _alloc_cell(col, occupied_cells, lane_grid_cols, max_stack=2)
                occupied_cells.add((c_col, sr))
                placed_in_lane.append((dt, c_col, sr))
                max_conn_sr = max(max_conn_sr, sr)

        iso_nodes = sorted(isolated_by_lane.get(lid, []), key=str.lower)
        iso_start_sr = max_conn_sr + 1
        max_sr = max_conn_sr
        for idx, dt in enumerate(iso_nodes):
            col = idx % lane_grid_cols
            sr = iso_start_sr + (idx // lane_grid_cols)
            while (col, sr) in occupied_cells:
                sr += 1
            occupied_cells.add((col, sr))
            placed_in_lane.append((dt, col, sr))
            max_sr = max(max_sr, sr)

        total_rows = max(1, max_sr + 1)
        band_h = _SWIM_BAND_PAD_Y * 2 + total_rows * _SWIM_PITCH_Y - 32
        for dt, col, sr in placed_in_lane:
            x = _SWIM_START_X + col * _SWIM_PITCH_X
            y = cursor_y + _SWIM_BAND_PAD_Y + sr * _SWIM_PITCH_Y
            coords[dt] = (x, y)

        spec = LANE_SPECS[lid]
        swim_lanes.append(
            {
                "id": lid,
                "label": spec[0],
                "accent": spec[1],
                "cardBg": spec[2],
                "cardInk": spec[3],
                "y": cursor_y,
                "h": band_h,
            }
        )
        cursor_y += band_h + _SWIM_BAND_GAP

    return coords, dt_to_lane, swim_lanes


def _build_node_dict(
    *,
    dt_name: str,
    prof: DocTypeFlowProfile | None,
    specs: list[DocTypeFieldSpec],
    sub_specs: dict[str, list[DocTypeFieldSpec]],
    subtypes: list[str],
    overrides: list[FieldPropertyOverride],
    referenced_fields: set[str],
    x: int,
    y: int,
    group_id: str,
    lane_id: str,
) -> dict[str, Any]:
    hooks: list[str] = []
    dep_hooks: list[str] = []
    guards: list[str] = []
    workflow_dict: dict[str, Any] | None = None
    origin = "original"
    app_name = prof.app if prof else ""
    kind = "DocType"

    if prof is not None:
        if prof.is_custom_doctype:
            origin = "custom"
            kind = "Custom DT"
        elif prof.hook_events or prof.class_overrides or prof.client_triggers or prof.workflow:
            origin = "extended"
            app_lbl = prof.app.upper() if len(prof.app) <= 4 else prof.app.title()
            kind = f"{app_lbl} + Custom" if app_lbl else "Extended DT"
        else:
            app_lbl = prof.app.upper() if len(prof.app) <= 4 else prof.app.title()
            kind = app_lbl or "DocType"

        for ov in prof.class_overrides:
            hooks.append(f"override/mixin: {ov.rsplit('.', 1)[-1]}")
        for ev, handlers in sorted(prof.hook_events.items()):
            names = ", ".join(h.symbol.rsplit(".", 1)[-1] for h in handlers[:3])
            hooks.append(f"doc_events.{ev}: {names}")
        for ct in prof.client_triggers[:2]:
            hooks.append(f"doctype_js: {Path(ct.file_path).name}")
        for p in prof.permission_hooks[:2]:
            hooks.append(p)
        dep_hooks = list(prof.dependency_hooks[:4])
        for r in prof.all_rules():
            if r.kind in ("validation_guard", "settings_gate"):
                guards.append(f"{r.summary} ({r.file_path}:{r.line})")
        if prof.workflow is not None:
            workflow_dict = {
                "name": prof.workflow.name,
                "field": "workflow_state",
                "states": list(prof.workflow.states[:8]),
            }

    ov_by_field: dict[str, list[FieldPropertyOverride]] = defaultdict(list)
    for fov in overrides:
        fkey = fov.fieldname if fov.doctype == dt_name else f"{fov.doctype}.{fov.fieldname}"
        ov_by_field[fkey].append(fov)

    # Parent fields first, then child sub-DocType fields prefixed as `ChildDT.fieldname`
    spec_map = {s.fieldname: s for s in specs}
    child_spec_map: dict[str, tuple[str, DocTypeFieldSpec]] = {}
    for sdt, s_list in sub_specs.items():
        for sp in s_list:
            child_spec_map[f"{sdt}.{sp.fieldname}"] = (sdt, sp)

    ordered_parent: list[str] = []
    ordered_child: list[str] = []
    for fn in sorted(referenced_fields):
        if "." in fn and fn.split(".", 1)[0] in sub_specs:
            if fn not in ordered_child:
                ordered_child.append(fn)
        elif fn not in ordered_parent:
            ordered_parent.append(fn)

    for s in specs:
        if s.fieldname not in ordered_parent and (
            s.is_custom
            or s.fetch_from
            or s.depends_on
            or s.mandatory_depends_on
            or s.fieldname in ov_by_field
            or s.fieldtype in ("Table", "Table MultiSelect")
        ):
            ordered_parent.append(s.fieldname)
    for s in specs:
        if s.fieldname not in ordered_parent:
            ordered_parent.append(s.fieldname)

    # Order prioritized child sub-DocType fields right after parent fields
    for key, (_sdt, sp) in child_spec_map.items():
        if key not in ordered_child and (
            sp.is_custom or sp.fetch_from or sp.reqd or key in ov_by_field
        ):
            ordered_child.append(key)
    for key in child_spec_map:
        if key not in ordered_child:
            ordered_child.append(key)

    def _make_field_entry(fn: str, sp: DocTypeFieldSpec | None, sub_dt: str = "") -> dict[str, Any]:
        f_ovs = ov_by_field.get(fn, [])
        tags: list[str] = []
        note_parts: list[str] = []
        ftype = "Data"
        if sp is not None:
            ftype = (
                f"{sp.fieldtype} -> {sp.options}"
                if sp.fieldtype in ("Link", "Table", "Table MultiSelect") and sp.options
                else sp.fieldtype
            )
            if sp.is_custom:
                tags.append("CF")
                if not prof or not prof.is_custom_doctype:
                    pass
            if sp.reqd:
                tags.append("RQ")
            if sp.read_only:
                tags.append("RO")
            if sp.allow_on_submit:
                tags.append("SB")
            if sp.unique:
                tags.append("UQ")
            if sp.fetch_from:
                tags.append("FT")
                note_parts.append(f"fetch_from={sp.fetch_from}")
            if sp.depends_on or sp.mandatory_depends_on or sp.read_only_depends_on:
                tags.append("DP")
                expr = sp.mandatory_depends_on or sp.depends_on or sp.read_only_depends_on
                note_parts.append(f"depends_on: {expr}")
        elif fn == "name":
            tags.append("PK")
            note_parts.append("Primary DocType identifier")
        if any(o.source_kind.startswith("JS") for o in f_ovs):
            if "JS!" not in tags:
                tags.append("JS!")
        for o in f_ovs[:2]:
            note_parts.append(f"{o.source_kind}: {o.property_name}={o.override_value}")
        entry: dict[str, Any] = {
            "name": fn,
            "label": _human_field_label(fn),
            "type": ftype,
            "permlevel": int(sp.permlevel or 0) if sp is not None else 0,
            "tags": tags[:4],
            "note": "; ".join(note_parts) if note_parts else f"Field on {sub_dt or dt_name}",
        }
        if sub_dt:
            entry["subDoctype"] = sub_dt
        return entry

    fields_out: list[dict[str, Any]] = [
        _make_field_entry(fn, spec_map.get(fn)) for fn in ordered_parent[:14]
    ]
    for c_key in ordered_child[:12]:
        sdt, c_sp = child_spec_map.get(c_key, (c_key.split(".", 1)[0], None))
        fields_out.append(_make_field_entry(c_key, c_sp, sub_dt=sdt))

    # Prioritize core named/custom subtypes (e.g. `Quotation Item`, `Material Request OPP`) cleanly
    ordered_subtypes = sorted(
        subtypes,
        key=lambda s: (
            0
            if any(f.get("subDoctype") == s and "CF" in f.get("tags", ()) for f in fields_out)
            else 1,
            0 if s.lower().startswith(dt_name.lower()) else 1,
            s.lower(),
        ),
    )
    if origin == "original" and any("CF" in f.get("tags", ()) for f in fields_out):
        origin = "extended"
        app_lbl = (prof.app.upper() if len(prof.app) <= 4 else prof.app.title()) if prof else ""
        kind = f"{app_lbl} + Custom" if app_lbl else "Extended DT"

    subtitle = _infer_subtitle(dt_name, prof)
    return {
        "id": dt_name,
        "plainTitle": _human_step_title(dt_name, prof),
        "stageRank": _node_stage_rank(dt_name),
        "x": x,
        "y": y,
        "icon": _infer_icon(dt_name, prof.module if prof else ""),
        "kind": kind,
        "origin": origin,
        "app": app_name,
        "subtypes": ordered_subtypes[:6],
        "subtitle": subtitle,
        "hooks": hooks[:8],
        "depHooks": dep_hooks,
        "guards": guards[:6],
        "workflow": workflow_dict,
        "fields": fields_out,
        "groups": ["ALL", group_id],
        "laneId": lane_id,
    }


def _node_stage_rank(dt_name: str) -> int:
    """Return generic lifecycle stage rank (0..12) for chronological Storyboard layout."""
    low = dt_name.lower()
    if any(k in low for k in ("website", "rfq ")) or low in (
        "hd ticket",
        "lead",
        "contact",
        "communication",
        "event",
        "issue",
    ):
        return 0
    if low in ("customer", "supplier", "item", "address"):
        return 1
    if "opportunity" in low:
        return 2
    if low == "quotation" or (
        "quotation" in low and "supplier" not in low and "request" not in low
    ):
        return 3
    if "sales order" in low:
        return 4
    if "material request" in low or "cancellation" in low:
        return 5
    if "request for quotation" in low:
        return 6
    if "supplier quotation" in low:
        return 7
    if "purchase order" in low:
        return 8
    if any(
        k in low
        for k in ("stock entry", "delivery note", "purchase receipt", "stock reconciliation")
    ):
        return 9
    if "sales invoice" in low or "purchase invoice" in low:
        return 10
    if any(k in low for k in ("payment", "journal", "expense claim")):
        return 11
    if any(k in low for k in ("branch", "company", "cost center", "warehouse", "employee", "todo")):
        return 12
    return 6


_FIELD_HUMAN_LABELS: dict[str, str] = {
    "name": "ID",
    "party_name": "Customer / Party",
    "customer": "Customer",
    "supplier": "Supplier",
    "company": "Company",
    "branch": "Branch",
    "custom_location": "Branch",
    "custom_branch_code": "Branch Code",
    "custom_hd_ticket": "Support Ticket",
    "custom_supplier": "Supplier",
    "item_code": "Item Code",
    "item_name": "Item Name",
    "qty": "Quantity",
    "uom": "Unit (UOM)",
    "rate": "Unit Price",
    "price_list_rate": "List Price",
    "amount": "Amount",
    "net_total": "Net Total",
    "grand_total": "Grand Total",
    "taxes_and_charges": "GST Tax Template",
    "company_address": "Branch Address",
    "customer_address": "Customer Address",
    "supplier_address": "Supplier Address",
    "cost_center": "Branch Cost Center",
    "warehouse": "Warehouse",
    "prevdoc_docname": "Source Document",
    "sales_order": "Sales Order Link",
    "purchase_order": "Purchase Order Link",
    "material_request": "Material Request Link",
    "quotation": "Quotation Link",
    "delivery_note": "Delivery Note Link",
    "purchase_receipt": "Purchase Receipt (GRN)",
    "reference_name": "Linked Invoice / Order",
    "ewaybill": "e-Waybill No.",
    "lr_no": "LR / Transport No.",
    "vehicle_no": "Vehicle No.",
    "workflow_state": "Approval Status",
    "status": "Status",
    "raised_by": "Sender Email / Phone",
    "contact_person": "Contact Person",
    "sales_team": "Sales Team",
}


def _human_field_label(raw_field: str) -> str:
    if "." in raw_field:
        sub, fname = raw_field.split(".", 1)
        clean_sub = sub.split()[-1] if sub.endswith(" Item") else sub
        inner = _human_field_label(fname)
        return f"{clean_sub} {inner}" if clean_sub == "Item" else f"[{clean_sub}] {inner}"
    if raw_field in _FIELD_HUMAN_LABELS:
        return _FIELD_HUMAN_LABELS[raw_field]
    stripped = raw_field[7:] if raw_field.startswith("custom_") else raw_field
    return stripped.replace("_", " ").strip().title() or raw_field


def _human_step_title(dt_name: str, prof: DocTypeFlowProfile | None) -> str:
    if dt_name in PLAIN_STEP_TITLES:
        return PLAIN_STEP_TITLES[dt_name][0]
    if prof is not None and prof.is_single:
        return f"{dt_name} Rules"
    return dt_name


def _build_storyboards_and_presets(
    app_title: str,
    clusters: list[tuple[str, list[str]]],
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    dt_to_lane: dict[str, str],
    *,
    erp_processes: Sequence[ERPProcessCoverage] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    if len(nodes) <= 10:
        workflows, presets = _build_workflows_and_presets(app_title, clusters, edges, len(nodes))
        return workflows, presets, "ALL"

    deg: dict[str, int] = defaultdict(int)
    for e in edges:
        boost = 3 if e.get("origin") in ("custom", "overridden") else 1
        deg[e["src"]] += boost
        deg[e["dst"]] += boost
    by_id = {n["id"]: n for n in nodes}

    def _is_sales_node(dt: str) -> bool:
        low = dt.lower()
        lane = dt_to_lane.get(dt, "OPERATIONS")
        if any(k in low for k in ("purchase", "supplier", "rfq", "bill of entry", "stock entry")):
            return False
        if lane in ("CUSTOMER", "SUPPORT", "SALES"):
            return True
        return any(
            k in low
            for k in ("delivery", "sales invoice", "payment entry", "order item cancellation")
        )

    _BUYING_CORE_KW = (
        "material request",
        "request for quotation",
        "supplier quotation",
        "purchase order",
        "purchase receipt",
        "purchase invoice",
        "payment entry",
        "sales order",
        "supplier",
    )

    def _is_buying_core(dt: str) -> bool:
        low = dt.lower()
        return low == "item" or any(k in low for k in _BUYING_CORE_KW)

    def _is_buying_node(dt: str) -> bool:
        low = dt.lower()
        lane = dt_to_lane.get(dt, "OPERATIONS")
        if any(
            k in low for k in ("quotation", "opportunity", "lead", "customer", "hd ticket")
        ) and ("supplier" not in low and "request for quotation" not in low):
            return False
        if _is_buying_core(dt):
            return True
        if lane == "BUYING":
            return True
        return lane == "STOCKS" and "delivery" not in low

    def _pick_story(pred: Any, cap: int = 10, prioritize_buying: bool = False) -> set[str]:
        cands = [n["id"] for n in nodes if pred(n["id"])]
        cands.sort(
            key=lambda dt: (
                0 if not prioritize_buying or _is_buying_core(dt) else 1,
                0 if by_id[dt].get("origin") in ("custom", "extended") else 1,
                -deg[dt],
                dt.lower(),
            )
        )
        return set(cands[:cap])

    story_specs: list[tuple[str, str, str, set[str]]] = [
        (
            "story_sales",
            "1. Sales & Customer Journey",
            "How customer enquiries become quotes, orders, deliveries & bills.",
            _pick_story(_is_sales_node, cap=10),
        ),
        (
            "story_buying",
            "2. Buying & Warehouse (GRN)",
            "How requests get vendor quotes, approved POs, GRN & vendor bills.",
            _pick_story(_is_buying_node, cap=10, prioritize_buying=True),
        ),
    ]
    covered_main = story_specs[0][3] | story_specs[1][3]
    ops_set = _pick_story(
        lambda dt: (
            dt not in covered_main
            or dt
            in (
                "Branch",
                "Warehouse",
                "Address",
                "Buying Settings",
                "Stock Reconciliation",
                "Stock Entry",
                "Cost Center",
                "Company",
            )
        ),
        cap=10,
    )
    if ops_set:
        story_specs.append(
            (
                "story_ops",
                "3. Branch Rules, Taxes & Setup",
                "Branch location locks, tax alignment, settings & master controls.",
                ops_set,
            )
        )

    node_ids = {n["id"] for n in nodes}
    seen_sids = {s[0] for s in story_specs}
    for cov in erp_processes:
        if cov.status != "customized" or cov.code in ("O2C", "P2P") or cov.story_id in seen_sids:
            continue
        if not cov.has_distinct_scope():
            continue
        active_or_custom = set(cov.active_doctypes) | set(cov.custom_doctypes)
        members = {nid for nid in node_ids if nid in active_or_custom}
        if not members:
            continue
        expanded = set(members)
        for e in edges:
            if e.get("origin") in ("custom", "overridden"):
                if e["src"] in members:
                    expanded.add(e["dst"])
                elif e["dst"] in members:
                    expanded.add(e["src"])
        if len(expanded) >= 2:
            spec = get_erp_process_spec(cov.code)
            sub_txt = spec.story_subtitle if spec else cov.description
            story_specs.append((cov.story_id, cov.short_label, sub_txt, expanded))
            seen_sids.add(cov.story_id)

    active_stories = [
        (sid, title, sub, members)
        for sid, title, sub, members in story_specs
        if len(members) >= 2
    ]
    if not active_stories:
        workflows, presets = _build_workflows_and_presets(app_title, clusters, edges, len(nodes))
        return workflows, presets, "ALL"

    node_stories: dict[str, list[str]] = {n["id"]: ["ALL"] for n in nodes}
    for sid, _title, _sub, members in active_stories:
        for dt in members:
            if sid not in node_stories[dt]:
                node_stories[dt].append(sid)
    for n in nodes:
        n["groups"] = node_stories[n["id"]]

    for e in edges:
        src_g = set(node_stories.get(e["src"], ()))
        dst_g = set(node_stories.get(e["dst"], ()))
        e["groups"] = [
            "ALL",
            *(sid for sid, _, _, _ in active_stories if sid in src_g and sid in dst_g),
        ]

    story_presets: list[dict[str, Any]] = []
    story_workflows: list[dict[str, Any]] = []
    for sid, title, sub, members in active_stories:
        c_edges = [e for e in edges if sid in (e.get("groups") or [])]
        cnt_sub = f"{len(members)} steps · {len(c_edges)} field links — {sub}"
        story_presets.append(
            {"id": sid, "title": title, "subtitle": cnt_sub, "count": len(members)}
        )
        story_workflows.append(
            {
                "id": sid,
                "title": title,
                "subtitle": f"{len(members)} steps · {len(c_edges)} links",
            }
        )

    story_presets.append(
        {
            "id": "ALL",
            "title": "All Core DocTypes",
            "subtitle": f"Combined overview of {len(nodes)} core DocTypes & {len(edges)} carries.",
            "count": len(nodes),
        }
    )
    return story_workflows, story_presets, active_stories[0][0]


def _build_workflows_and_presets(
    app_title: str,
    clusters: list[tuple[str, list[str]]],
    edges: list[dict[str, Any]],
    total_nodes: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    workflows: list[dict[str, Any]] = []
    presets: list[dict[str, Any]] = [
        {
            "id": "ALL",
            "title": f"{app_title} Business Flow",
            "subtitle": f"Overview of {total_nodes} DocTypes, Hooks & {len(edges)} Field Carries.",
            "count": total_nodes,
        }
    ]
    for idx, (cid, members) in enumerate(clusters[:6]):
        c_edges = [e for e in edges if cid in (e.get("groups") or [])]
        if not c_edges:
            title = "Standalone DocTypes"
        elif len(members) >= 3:
            deg_map: dict[str, int] = defaultdict(int)
            for ce in c_edges:
                deg_map[ce["src"]] += 1
                deg_map[ce["dst"]] += 1
            hub = max(members, key=lambda m: (deg_map[m], m.lower()))
            title = _clean_short(f"{hub} Flow", 30)
        else:
            lead = members[0] if members else f"Flow {idx + 1}"
            title = f"{lead} Flow" if len(members) > 1 else "Standalone DocTypes"
        sub = f"{len(members)} DocTypes · {len(c_edges)} carries"
        presets.append({"id": cid, "title": title, "subtitle": sub, "count": len(members)})
        if len(workflows) < 4 and c_edges:
            workflows.append({"id": cid, "title": title, "subtitle": sub})
    return workflows, presets


def _classify_layer(mv: FieldMovement) -> str:
    if mv.mechanism == "fetch_from":
        return "JSON"
    if mv.mechanism.startswith("js_") or "doctype_js" in mv.hook_or_trigger:
        return "JS"
    if "scheduler" in mv.hook_or_trigger.lower() or "gate" in mv.mechanism.lower():
        return "Gate"
    return "Python"


def _bundle_label(
    mechanism: str, trigger: str, target_dt: str, *, origin_app: str = ""
) -> str:
    prefix = f"{origin_app}: " if origin_app and mechanism == "get_mapped_doc.field_map" else ""
    if mechanism == "fetch_from":
        return "Fetch From"
    if mechanism == "doc_events.source_link":
        return "Location Sync"
    if mechanism == "doc_events.chain_carry":
        return "Ticket Carry"
    if mechanism == "js_new_doc":
        return _clean_short(f"New {target_dt}", 20)
    if mechanism == "js_set_value":
        return "JS Set Value"
    if "get_mapped_doc" in mechanism:
        return _clean_short(f"{prefix}Mapped Doc", 22)
    if "scheduler" in trigger.lower():
        return "Scheduled Job"
    if "on_submit" in trigger:
        return "On Submit"
    if "before_submit" in trigger:
        return "Before Submit"
    if "validate" in trigger:
        return "Validate Sync"
    if "db.set_value" in mechanism or "db_set" in mechanism:
        return "DB Sync"
    return _clean_short(mechanism.replace("_", " ").title(), 20)


def _infer_icon(dt_name: str, module: str) -> str:
    low = f"{dt_name} {module}".lower()
    if any(k in low for k in ("sales order", "purchase order", "quotation")):
        return "order"
    if any(k in low for k in ("bom", "bill of material")):
        return "bom"
    if any(k in low for k in ("work order", "job card", "manufactur")):
        return "wo"
    if "project" in low:
        return "project"
    if any(k in low for k in ("stock", "warehouse", "material", "batch", "serial")):
        return "stock"
    if any(k in low for k in ("quality", "inspection", "qa")):
        return "qa"
    if any(k in low for k in ("licence", "license", "compliance", "permit")):
        return "licence"
    if any(k in low for k in ("delivery", "shipment", "dispatch", "transport")):
        return "dispatch"
    if any(k in low for k in ("invoice", "payment", "journal", "ledger", "account")):
        return "invoice"
    if any(k in low for k in ("setting", "cron", "schedul")):
        return "cron"
    if any(k in low for k in ("wage", "salary", "payroll")):
        return "wage"
    if any(k in low for k in ("employee", "user", "customer", "supplier", "lead", "contact")):
        return "user"
    if any(k in low for k in ("register", "twin", "asset", "tanker")):
        return "twin"
    return "spec"


def _infer_subtitle(dt_name: str, prof: DocTypeFlowProfile | None) -> str:
    if prof is None:
        return "Linked DocType"
    if prof.workflow is not None:
        return f"Workflow · {prof.workflow.name}"
    if prof.is_single:
        return "Single Settings DocType"
    if prof.hook_events:
        evs = ", ".join(list(prof.hook_events.keys())[:2])
        return f"{prof.module or 'Frappe'} · {evs}"
    if prof.module:
        return f"{prof.module} DocType"
    return f"{dt_name} DocType"


def _unique_id(raw: str, seen: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_")[:48] or "edge"
    cand = base
    n = 2
    while cand in seen:
        cand = f"{base}_{n}"
        n += 1
    seen.add(cand)
    return cand


def _clean_short(text: str, limit: int) -> str:
    s = re.sub(r"\s+", " ", text).strip()
    return s if len(s) <= limit else s[: limit - 2].rstrip() + ".."
