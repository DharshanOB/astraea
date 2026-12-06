"""Generic interactive HTML workflow studio generator with Sugiyama auto-layout."""

from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import TYPE_CHECKING, Any

from indexer.frappe_static_eval import is_runtime_flow_source
from indexer.process_mining import NEW_SENTINEL

if TYPE_CHECKING:
    from indexer.business_flow import BusinessFlowReport, DocTypeFlowProfile
    from indexer.field_lineage import DocTypeFieldSpec, FieldMovement, FieldPropertyOverride

_TEMPLATE_PATH = Path(__file__).parent / "templates" / "business_flow_studio.html"
_MAX_CANVAS_NODES = 48
_MAX_FIELDS_PER_NODE = 18
_PITCH_X = 360
_PITCH_Y = 212
_CLUSTER_GAP_X = 160


def render_business_flow_html(report: BusinessFlowReport) -> str:
    """Render a standalone offline-safe interactive HTML studio for any BusinessFlowReport."""
    payload = build_studio_payload(report)
    template = _TEMPLATE_PATH.read_text(encoding="utf-8")
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return template.replace("__ASTRAEA_FLOW_DATA__", safe_json, 1)


def build_studio_payload(report: BusinessFlowReport) -> dict[str, Any]:
    """Convert a BusinessFlowReport into a normalized, auto-laid-out Studio JSON payload."""
    app_title = ", ".join(report.app_names) if report.app_names else "Repository"
    edges_raw = _collect_studio_edges(report)
    selected_dts = _select_canvas_doctypes(report, edges_raw)
    edges = [e for e in edges_raw if e["src"] in selected_dts and e["dst"] in selected_dts]

    # Partition into connected clusters so multi-domain apps get crisp workflow tabs & layout.
    clusters = _cluster_components(selected_dts, edges)
    dt_to_cluster: dict[str, str] = {}
    for cid, members in clusters:
        for dt in members:
            dt_to_cluster[dt] = cid

    for e in edges:
        cid = dt_to_cluster.get(e["src"]) or dt_to_cluster.get(e["dst"]) or "cluster_0"
        e["groups"] = ["ALL", cid]

    coords = _layout_components(clusters, edges)

    overrides_by_dt: dict[str, list[FieldPropertyOverride]] = defaultdict(list)
    for ov in report.field_overrides:
        overrides_by_dt[ov.doctype].append(ov)

    touched_fields_by_dt: dict[str, set[str]] = defaultdict(set)
    for e in edges:
        touched_fields_by_dt[e["src"]].add(e["sf"])
        touched_fields_by_dt[e["dst"]].add(e["tf"])

    nodes: list[dict[str, Any]] = []
    for dt_name in sorted(selected_dts):
        prof = report.doctype_flows.get(dt_name)
        x, y = coords.get(dt_name, (80, 40))
        nodes.append(
            _build_node_dict(
                dt_name=dt_name,
                prof=prof,
                specs=report.doctype_field_specs.get(dt_name, []),
                overrides=overrides_by_dt.get(dt_name, []),
                referenced_fields=touched_fields_by_dt.get(dt_name, set()),
                x=x,
                y=y,
                group_id=dt_to_cluster.get(dt_name, "cluster_0"),
            )
        )

    workflows, presets = _build_workflows_and_presets(app_title, clusters, edges, len(nodes))
    return {
        "appName": app_title,
        "title": f"{app_title} Business Flow",
        "subtitle": f"{len(nodes)} DocTypes · {len(edges)} Carries · Frappe Hooks & Field Lineage",
        "nodes": nodes,
        "edges": edges,
        "workflows": workflows,
        "presets": presets,
    }


def _collect_studio_edges(report: BusinessFlowReport) -> list[dict[str, Any]]:
    edges: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    covered_pairs: set[tuple[str, str]] = set()

    for idx, mv in enumerate(report.field_movements):
        if not (mv.source_doctype and mv.target_doctype and mv.source_field and mv.target_field):
            continue
        if mv.source_doctype == mv.target_doctype:
            continue
        layer = _classify_layer(mv)
        eid = _unique_id(f"fm_{idx}_{mv.source_doctype}_{mv.target_doctype}", seen_ids)
        covered_pairs.add((mv.source_doctype, mv.target_doctype))
        edges.append(
            {
                "id": eid,
                "src": mv.source_doctype,
                "sf": mv.source_field,
                "dst": mv.target_doctype,
                "tf": mv.target_field,
                "layer": layer,
                "bundleLabel": _bundle_label(mv.mechanism, mv.hook_or_trigger, mv.target_doctype),
                "mech": mv.mechanism,
                "hook": mv.hook_or_trigger,
                "file": f"{mv.file_path}:{mv.line}" if mv.file_path else "",
                "groups": ["ALL"],
            }
        )

    # Supplement with clean runtime custom transitions when no field carry already links (src, dst)
    for idx, tr in enumerate(report.custom_transitions):
        if tr.get("is_custom_app") is False:
            continue
        src = str(tr.get("from") or "").strip()
        dst = str(tr.get("to") or "").strip()
        source_loc = str(tr.get("source") or "")
        if (
            not src
            or not dst
            or src == dst
            or src.lower() in (NEW_SENTINEL, "?")
            or dst.lower() in (NEW_SENTINEL, "?")
            or not is_runtime_flow_source(source_loc)
        ):
            continue
        if (src, dst) in covered_pairs:
            continue
        covered_pairs.add((src, dst))
        method = str(tr.get("method") or "transition").rsplit(".", 1)[-1]
        kind = str(tr.get("kind") or "Flow")
        low = f"{kind} {method}".lower()
        layer = "Gate" if any(k in low for k in ("gate", "cron", "check", "guard")) else "Python"
        eid = _unique_id(f"tr_{idx}_{src}_{dst}", seen_ids)
        edges.append(
            {
                "id": eid,
                "src": src,
                "sf": "name",
                "dst": dst,
                "tf": "name",
                "layer": layer,
                "bundleLabel": _clean_short(method.replace("_", " ").title(), 22),
                "mech": kind,
                "hook": method,
                "file": source_loc,
                "groups": ["ALL"],
            }
        )
    return edges


def _select_canvas_doctypes(
    report: BusinessFlowReport,
    edges: list[dict[str, Any]],
) -> set[str]:
    """Select high-value connected flow nodes & workflow masters while preserving edge endpoints."""
    score: dict[str, int] = defaultdict(int)
    neighbors: dict[str, set[str]] = defaultdict(set)
    edge_pairs: list[tuple[str, str]] = []
    for e in edges:
        src, dst = e["src"], e["dst"]
        neighbors[src].add(dst)
        neighbors[dst].add(src)
        edge_pairs.append((src, dst))

    for dt, nbrs in neighbors.items():
        score[dt] += len(nbrs) * 14
    for src, dst in edge_pairs:
        score[src] += 4
        score[dst] += 4

    # Exclude statically retired/dormant DocTypes so canvas matches runtime flow
    dormant = {d.doctype for d in report.dormant_doctypes}
    for dt_name, prof in report.doctype_flows.items():
        if dt_name in dormant:
            continue
        non_guard_rules = sum(1 for r in prof.all_rules() if r.kind != "validation_guard")
        hook_pts = min(len(prof.hook_events) * 2, 12) + min(non_guard_rules, 8)
        score[dt_name] += hook_pts + min(len(prof.client_triggers) * 2, 6)
        if prof.is_custom_doctype and dt_name in neighbors:
            score[dt_name] += 6
        if prof.workflow is not None:
            score[dt_name] += 18
    for wf in report.workflows:
        if wf.doctype and wf.doctype not in dormant:
            score[wf.doctype] += 18

    ranked = sorted(
        (d for d in score if d not in dormant),
        key=lambda d: (-score[d], d.lower()),
    )
    chosen = set(ranked[:_MAX_CANVAS_NODES])

    # Avoid stranding half-edges when an already-chosen node drops its linked helper target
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


def _layout_components(
    clusters: list[tuple[str, list[str]]],
    edges: list[dict[str, Any]],
) -> dict[str, tuple[int, int]]:
    coords: dict[str, tuple[int, int]] = {}
    cursor_x = 80
    cursor_y = 36
    row_max_h = 0
    max_row_w = 2100

    for _cid, members in clusters:
        mem_set = set(members)
        comp_edges = [e for e in edges if e["src"] in mem_set and e["dst"] in mem_set]
        comp_coords, comp_w, comp_h = _sugiyama_layout(
            members, comp_edges, origin_x=cursor_x, origin_y=cursor_y
        )
        if cursor_x > 80 and cursor_x + comp_w > max_row_w:
            cursor_x = 80
            cursor_y += row_max_h + 150
            row_max_h = 0
            comp_coords, comp_w, comp_h = _sugiyama_layout(
                members, comp_edges, origin_x=cursor_x, origin_y=cursor_y
            )
        coords.update(comp_coords)
        cursor_x += comp_w + _CLUSTER_GAP_X
        row_max_h = max(row_max_h, comp_h)

    return coords


def _sugiyama_layout(
    members: list[str],
    edges: list[dict[str, Any]],
    *,
    origin_x: int,
    origin_y: int = 36,
) -> tuple[dict[str, tuple[int, int]], int, int]:
    """Topological row assignment + barycenter column sorting for clean orthogonal routing."""
    if len(members) == 1:
        return {members[0]: (origin_x, origin_y)}, _PITCH_X, _PITCH_Y

    out_adj: dict[str, list[str]] = defaultdict(list)
    in_adj: dict[str, list[str]] = defaultdict(list)
    seen_pairs: set[tuple[str, str]] = set()
    for e in edges:
        pair = (e["src"], e["dst"])
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            out_adj[e["src"]].append(e["dst"])
            in_adj[e["dst"]].append(e["src"])

    # Break cycles via DFS back-edge detection before longest-path rank assignment.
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

    roots = sorted(members, key=lambda n: (len(in_adj.get(n, [])), -len(out_adj.get(n, [])), n))
    for node in roots:
        if state.get(node, 0) == 0:
            _dfs(node)

    # Longest-path layering (Kahn topological walk)
    indeg = {n: len(dag_in.get(n, [])) for n in members}
    rank: dict[str, int] = {n: 0 for n in members}
    q: deque[str] = deque(sorted([n for n in members if indeg[n] == 0]))
    while q:
        u = q.popleft()
        for v in dag_out.get(u, []):
            rank[v] = max(rank[v], rank[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    rows_map: dict[int, list[str]] = defaultdict(list)
    for n in members:
        rows_map[rank[n]].append(n)

    # Wrap wide rows (> 4 nodes) into extra sub-rows so graphs never stretch wildly horizontally
    wrapped_rows: list[list[str]] = []
    max_per_row = 4
    for r_idx in sorted(rows_map):
        row_nodes = sorted(rows_map[r_idx])
        for start in range(0, len(row_nodes), max_per_row):
            wrapped_rows.append(row_nodes[start : start + max_per_row])

    # Barycenter crossing-reduction sweep (top-down)
    col_pos: dict[str, float] = {}
    for r_idx, row_nodes in enumerate(wrapped_rows):
        if r_idx > 0:
            row_nodes.sort(
                key=lambda n: (
                    sum(col_pos.get(p, 0.0) for p in dag_in.get(n, []))
                    / max(1, len(dag_in.get(n, [])))
                    if dag_in.get(n)
                    else 999.0,
                    n.lower(),
                )
            )
        for c_idx, n in enumerate(row_nodes):
            col_pos[n] = float(c_idx)

    max_cols = max((len(r) for r in wrapped_rows), default=1)
    total_w = max_cols * _PITCH_X
    total_h = max(1, len(wrapped_rows)) * _PITCH_Y
    coords: dict[str, tuple[int, int]] = {}
    for r_idx, row_nodes in enumerate(wrapped_rows):
        row_offset_x = int(((max_cols - len(row_nodes)) * _PITCH_X) / 2)
        y = origin_y + r_idx * _PITCH_Y
        for c_idx, n in enumerate(row_nodes):
            x = origin_x + row_offset_x + c_idx * _PITCH_X
            coords[n] = (x, y)
    return coords, total_w, total_h


def _build_node_dict(
    *,
    dt_name: str,
    prof: DocTypeFlowProfile | None,
    specs: list[DocTypeFieldSpec],
    overrides: list[FieldPropertyOverride],
    referenced_fields: set[str],
    x: int,
    y: int,
    group_id: str,
) -> dict[str, Any]:
    hooks: list[str] = []
    guards: list[str] = []
    workflow_dict: dict[str, Any] | None = None
    kind = "Custom DT" if (prof and prof.is_custom_doctype) else "DocType"

    if prof is not None:
        for ov in prof.class_overrides:
            hooks.append(f"override/mixin: {ov.rsplit('.', 1)[-1]}")
        for ev, handlers in sorted(prof.hook_events.items()):
            names = ", ".join(h.symbol.rsplit(".", 1)[-1] for h in handlers[:3])
            hooks.append(f"doc_events.{ev}: {names}")
        for ct in prof.client_triggers[:2]:
            hooks.append(f"doctype_js: {Path(ct.file_path).name}")
        for p in prof.permission_hooks[:2]:
            hooks.append(p)
        for r in prof.all_rules():
            if r.kind in ("validation_guard", "settings_gate"):
                guards.append(f"{r.summary} ({r.file_path}:{r.line})")
        if prof.workflow is not None:
            workflow_dict = {
                "name": prof.workflow.name,
                "field": "workflow_state",
                "states": list(prof.workflow.states[:8]),
            }
        if not prof.is_custom_doctype and prof.app:
            kind = prof.app.upper() if len(prof.app) <= 4 else prof.app.title()

    ov_by_field: dict[str, list[FieldPropertyOverride]] = defaultdict(list)
    for fov in overrides:
        ov_by_field[fov.fieldname].append(fov)

    # Prioritize referenced movement fields + custom/dynamic fields, then remaining specs
    spec_map = {s.fieldname: s for s in specs}
    ordered_names: list[str] = []
    for fn in sorted(referenced_fields):
        if fn not in ordered_names:
            ordered_names.append(fn)
    for s in specs:
        if s.fieldname not in ordered_names and (
            s.is_custom
            or s.fetch_from
            or s.depends_on
            or s.mandatory_depends_on
            or s.fieldname in ov_by_field
        ):
            ordered_names.append(s.fieldname)
    for s in specs:
        if s.fieldname not in ordered_names:
            ordered_names.append(s.fieldname)

    fields_out: list[dict[str, Any]] = []
    for fn in ordered_names[:_MAX_FIELDS_PER_NODE]:
        sp = spec_map.get(fn)
        f_ovs = ov_by_field.get(fn, [])
        tags: list[str] = []
        note_parts: list[str] = []
        ftype = "Data"
        if sp is not None:
            ftype = (
                f"{sp.fieldtype} -> {sp.options}"
                if sp.fieldtype in ("Link", "Table") and sp.options
                else sp.fieldtype
            )
            if sp.is_custom:
                tags.append("CF")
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

        fields_out.append(
            {
                "name": fn,
                "type": ftype,
                "tags": tags[:4],
                "note": "; ".join(note_parts) if note_parts else f"Field on {dt_name}",
            }
        )

    subtitle = _infer_subtitle(dt_name, prof)
    return {
        "id": dt_name,
        "x": x,
        "y": y,
        "icon": _infer_icon(dt_name, prof.module if prof else ""),
        "kind": kind,
        "subtitle": subtitle,
        "hooks": hooks[:8],
        "guards": guards[:6],
        "workflow": workflow_dict,
        "fields": fields_out,
        "groups": ["ALL", group_id],
    }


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


def _bundle_label(mechanism: str, trigger: str, target_dt: str) -> str:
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
        return "Mapped Doc"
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
