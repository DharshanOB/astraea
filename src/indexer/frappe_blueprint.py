"""Generic Frappe blueprint renderer for staged flowcharts, workflows, and verification links."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

from indexer.frappe_blueprint_erd import FrappeDomainSchemaRenderer
from indexer.frappe_static_eval import is_runtime_flow_source
from indexer.process_mining import NEW_SENTINEL

if TYPE_CHECKING:
    from indexer.business_flow import BusinessFlowReport
    from indexer.process_mining import WorkflowSpec

_STAGE_LABELS: tuple[tuple[str, str], ...] = (
    ("stage_1_inbound", "1. Inbound Channels & Lead Follow-Up"),
    ("stage_2_support", "2. Intake & Helpdesk Hub"),
    ("stage_3_master", "3. Party, Governance & Master Anchor"),
    ("stage_4_selling", "4. Selling Pipeline"),
    ("stage_5_sourcing", "5. Sourcing & Buying Pipeline"),
    ("stage_6_ops", "6. Cancellation, Stock & Finance"),
)

_FLOW_NOISE_NODES: frozenset[str] = frozenset(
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
        "Dashboard Chart Link",
        "Number Card Link",
        "File",
        "HD Agent",
        "User Permission",
        "Notification Log",
    }
)

_BACKBONE_CARRY_FIELDS: frozenset[str] = frozenset(
    {
        "branch",
        "custom_location",
        "custom_hd_ticket",
        "cost_center",
        "branch_code",
        "custom_branch_code",
        "company",
    }
)
_FLOW_GLUE_SKIP: frozenset[str] = frozenset(
    {"Company", "Currency", "Price List", "UOM", "Country", "Territory", "Customer Group"}
)
_UI_CYCLE_MEMBERS: frozenset[str] = frozenset(
    {
        "Workspace",
        "Dashboard",
        "Desktop Layout",
        "Sidebar",
        "Dashboard Chart Link",
        "Number Card Link",
        "Custom Field",
        "Workflow",
    }
)


class FrappeBlueprintRenderer:
    """Render clean staged flowcharts, domain ERDs, grouped lifecycles, and source links."""

    def __init__(self, report: BusinessFlowReport) -> None:
        self.report = report
        self.dormant_names = {d.doctype for d in report.dormant_doctypes}

    def md_file_link(self, rel_or_abs: str, label: str = "") -> str:
        """Render clickable file:// Markdown link when repo_root is known."""
        clean = rel_or_abs.strip()
        if not clean:
            return "-"
        disp = label or Path(clean).name
        if not self.report.repo_root:
            return f"`{clean}`"
        p = Path(clean)
        abs_p = p if p.is_absolute() else (Path(self.report.repo_root) / p)
        return f"[{disp}](file://{abs_p.resolve().as_posix()})"

    def render_verification_callout(self, lines: list[str]) -> None:
        """Append compact source-verification callout at top of Markdown report."""
        hooks_files = list(self.report.hooks_overview.get("hooks_files") or [])
        links: list[str] = []
        for hf in hooks_files[:2]:
            links.append(self.md_file_link(str(hf)))
        key_files = self._collect_categorized_files()
        for fpath in (
            key_files["custom_fields"][:2] + key_files["workflows"][:1] + key_files["core"][:2]
        ):
            lnk = self.md_file_link(fpath)
            if lnk not in links:
                links.append(lnk)
        if not links:
            return
        active_dt_cnt = sum(1 for dt in self.report.doctype_flows if dt not in self.dormant_names)
        summary_bits = [f"{active_dt_cnt} active DocTypes"]
        if self.report.dormant_doctypes:
            summary_bits.append(f"{len(self.report.dormant_doctypes)} dormant/retired")
        if self.report.schema_graph is not None:
            summary_bits.append(f"{len(self.report.schema_graph.entities)} indexed schema entities")
        lines.extend(
            [
                "> [!NOTE]",
                f"> Verified statically across {', '.join(summary_bits)} ({', '.join(links[:6])}).",
                "",
            ]
        )

    def render_staged_flowchart(self, *, max_edges: int = 75) -> str:
        """Render staged business flowchart (`flowchart TD`) with workflow & guard badges."""
        edges = self._collect_flowchart_edges(max_edges=max_edges)
        if not edges:
            return ""

        nodes: set[str] = set()
        for src, dst, _lbl, _style in edges:
            nodes.add(src)
            nodes.add(dst)

        erp_hits = sum(
            1
            for n in nodes
            if any(
                k in n.lower()
                for k in ("sales ", "purchase ", "quotation", "opportunity", "hd ticket")
            )
        )
        by_stage: dict[str, list[str]] = defaultdict(list)
        for n in sorted(nodes):
            stage_id, stage_title = self._classify_stage(n, erp_mode=(erp_hits >= 3))
            by_stage[f"{stage_id}::{stage_title}"].append(n)

        lines: list[str] = ["flowchart TD"]
        stage_lookup: dict[str, str] = {}
        for key in sorted(by_stage):
            sid, stitle = key.split("::", 1)
            stage_lookup[sid] = stitle
            lines.append(f'    subgraph {sid}["{_clean_lbl(stitle, 48)}"]')
            for dt_name in by_stage[key]:
                nid = _node_id(dt_name)
                lbl = self._annotated_node_label(dt_name)
                lines.append(f'        {nid}["{lbl}"]')
            lines.append("    end")

        for src, dst, lbl, kind in edges:
            arrow = "-.->" if kind in ("guard", "custom") else "-->"
            lines.append(f'    {_node_id(src)} {arrow}|"{_clean_lbl(lbl, 46)}"| {_node_id(dst)}')
        return "\n".join(lines)

    def render_erd_subsections(self, lines: list[str]) -> None:
        """Render Master Architecture ERD and Domain-Split attribute ERDs into Section 1."""
        erd_renderer = FrappeDomainSchemaRenderer(
            self.report.schema_graph,
            dormant_infos=self.report.dormant_doctypes,
        )
        master_mmd = erd_renderer.render_master_erd(max_entities=58)
        if master_mmd:
            lines.extend(
                [
                    "### Master Architecture ERD (High-Level Cross-Domain Map)",
                    "",
                    "High-level cross-domain relationship map (domain ERDs follow below).",
                    "",
                    "```mermaid",
                    master_mmd,
                    "```",
                    "",
                ]
            )

        domain_blocks = erd_renderer.render_domain_erds(max_fields_per_entity=24)
        for idx, (dom_title, dom_mmd, dom_entities) in enumerate(domain_blocks, start=1):
            preview = ", ".join(f"`{e}`" for e in dom_entities[:12])
            if len(dom_entities) > 12:
                preview += f" *(+{len(dom_entities) - 12} more)*"
            lines.extend(
                [
                    f"### Domain {idx} ERD — {dom_title}",
                    "",
                    f"Covers {len(dom_entities)} entities: {preview}.",
                    "",
                    "```mermaid",
                    dom_mmd,
                    "```",
                    "",
                ]
            )

        dormant_mmd = erd_renderer.render_dormant_erd(max_fields_per_entity=18)
        if self.report.dormant_doctypes:
            lines.extend(
                [
                    "### Legacy / Dormant DocTypes & Retired Extensions",
                    "",
                    "| DocType | Detection Reason | Evidence |",
                    "| :--- | :--- | :--- |",
                ]
            )
            for info in self.report.dormant_doctypes:
                ev_link = self.md_file_link(info.evidence_file) if info.evidence_file else "-"
                lines.append(f"| `{info.doctype}` | {info.reason} | {ev_link} |")
            lines.append("")
            if dormant_mmd:
                lines.extend(["```mermaid", dormant_mmd, "```", ""])

    def render_erp_processes_section(self, lines: list[str]) -> None:
        """Append End-to-End ERP Process Coverage matrix covering all 11 standard ERP flows."""
        processes = getattr(self.report, "erp_processes", ()) or ()
        if not processes:
            return
        routes_by_code = {
            r.process_code: r
            for r in (getattr(self.report, "erp_process_routes", ()) or ())
        }
        status_labels = {
            "customized": "Customized",
            "dependency_only": "Dependency Only",
            "absent": "Absent",
        }
        lines.extend(
            [
                "### 1B. End-to-End ERP Process Coverage",
                "",
                "| Code | Process | Status | Key DocTypes | Discovered Paths & Rules |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for p in processes:
            dts = [
                *p.custom_doctypes,
                *(d for d in p.active_doctypes if d not in p.custom_doctypes),
            ]
            dt_str = ", ".join(f"`{d}`" for d in dts[:5]) or "-"
            wf_str = ", ".join(p.workflows[:2])
            route = routes_by_code.get(p.code)
            meta_parts: list[str] = []
            if route and route.paths:
                top_names = ", ".join(vp.name for vp in route.paths[:3])
                meta_parts.append(f"{len(route.paths)} paths ({top_names})")
            if p.custom_rule_count:
                meta_parts.append(f"{p.custom_rule_count} rules")
            if wf_str:
                meta_parts.append(wf_str)
            meta_str = " · ".join(meta_parts) or "-"
            st_lbl = status_labels.get(p.status, p.status)
            lines.append(
                f"| `{p.code}` | {p.name} | {st_lbl} | {dt_str} | {meta_str} |"
            )
        lines.append("")

    def render_functional_breakages_section(self, lines: list[str]) -> None:
        """Append static functional breakage, deadlock, and mismatch findings (Section 1C)."""
        breakages = list(getattr(self.report, "functional_breakages", ()) or ())
        lines.extend(["### 1C. Detected Functional Breakages", ""])
        if not breakages:
            lines.extend(
                [
                    "No static hook, JS->API, field-lineage, workflow/RBAC, or dormant-reference "
                    "breakages detected.",
                    "",
                ]
            )
            return
        hi_c = sum(1 for b in breakages if b.severity == "HIGH")
        med_c = sum(1 for b in breakages if b.severity == "MEDIUM")
        low_c = sum(1 for b in breakages if b.severity == "LOW")
        lines.extend(
            [
                f"- **Summary:** **{len(breakages)}** total "
                f"(**{hi_c}** HIGH, **{med_c}** MEDIUM, **{low_c}** LOW)",
                "",
                "| Severity | Rule | Category | Process | DocType | Detail & Fix | Evidence |",
                "| :--- | :--- | :--- | :---: | :--- | :--- | :--- |",
            ]
        )
        for b in breakages[:80]:
            ev = (
                self.md_file_link(
                    f"{b.file_path}:{b.line}" if b.line > 1 else b.file_path,
                    f"{b.file_path}:{b.line}" if b.line > 1 else b.file_path,
                )
                if b.file_path
                else (b.evidence or "-")
            )
            proc = f"`{b.process_code}`" if b.process_code else "-"
            dt = f"`{b.doctype}`" if b.doctype else "-"
            detail = f"{b.summary} *Fix:* {b.remediation}" if b.remediation else b.summary
            lines.append(
                f"| **{b.severity}** | `{b.code}` | {b.category} | {proc} | {dt} | "
                f"{detail.replace('|', '/')} | {ev} |"
            )
        lines.append("")

    def render_filtered_cycles(self, lines: list[str]) -> None:
        """Append meaningful domain cycles while filtering metadata/UI cycles."""
        real_cycles = [
            c
            for c in self.report.cycles
            if not set(c.get("members") or []).intersection(_UI_CYCLE_MEMBERS)
        ]
        if not real_cycles:
            return
        lines.extend(
            [
                "### Discovered Process Cycles",
                "",
                "| Cycle ID | Title | Anchor | Kind | Members |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for cyc in real_cycles:
            members = ", ".join(str(m) for m in (cyc.get("members") or [])[:10])
            kind_lbl = "Emergent" if cyc.get("is_emergent") else "Standard"
            lines.append(
                f"| `{cyc.get('cycle_id', '')}` | {cyc.get('title', '')} | "
                f"`{cyc.get('anchor', '')}` | {kind_lbl} | {members} |"
            )
        lines.append("")

    def render_grouped_workflows_section(
        self, lines: list[str], wf_mermaids: dict[str, str]
    ) -> None:
        """Render Section 3 with grouped Approval Workflows, status lifecycles, and cascades."""
        if not (
            self.report.workflows
            or self.report.custom_status_lifecycles
            or self.report.cascade_flows
        ):
            return
        lines.extend(["## 3. Approval Workflows & State Machines", ""])

        if self.report.workflows:
            wf_files = self._collect_categorized_files().get("workflows", [])
            wf_src = f" ({self.md_file_link(wf_files[0])})" if wf_files else ""
            lines.extend([f"### 3A. Approval Workflows{wf_src}", ""])
            lines.extend(
                [
                    f"Applies across **{len(self.report.workflows)} DocType(s)**.",
                    "",
                    "| Workflow | DocType | States | Approver / Transition Roles |",
                    "| :--- | :--- | :--- | :--- |",
                ]
            )
            groups: dict[tuple[tuple[str, str, str], ...], list[WorkflowSpec]] = defaultdict(list)
            for wf in self.report.workflows:
                prog_extra = self._programmatic_workflow_transitions(wf)
                sig = tuple(
                    dict.fromkeys(
                        [
                            *((t.state, t.action, t.next_state) for t in wf.transitions),
                            *((s, a, d) for s, a, d, _r in prog_extra),
                        ]
                    )
                )
                groups[sig].append(wf)
                roles = ", ".join(
                    dict.fromkeys(
                        tok.strip()
                        for t in wf.transitions
                        if t.allowed_role
                        for tok in t.allowed_role.split(",")
                        if tok.strip()
                    )
                )
                states_s = " -> ".join(f"`{s}`" for s in wf.states)
                lines.append(f"| **{wf.name}** | `{wf.doctype}` | {states_s} | {roles or '-'} |")
            lines.append("")

            # Emit one clean stateDiagram-v2 per distinct workflow skeleton instead of N clones
            for sig, grp_wfs in groups.items():
                dt_list = ", ".join(f"`{w.doctype}`" for w in grp_wfs)
                title = (
                    grp_wfs[0].name
                    if len(grp_wfs) == 1
                    else f"Shared Approval Flow ({len(grp_wfs)} DocTypes)"
                )
                lines.append(f"#### {title}: {dt_list}")
                lines.append("")
                if (
                    len(grp_wfs) == 1
                    and grp_wfs[0].name in wf_mermaids
                    and not self._programmatic_workflow_transitions(grp_wfs[0])
                ):
                    diag = wf_mermaids[grp_wfs[0].name]
                else:
                    diag = self._render_group_state_diagram(grp_wfs[0], sig)
                if diag:
                    lines.extend(["```mermaid", diag, "```", ""])

            lines.extend(["<details>", "<summary>Show Per-DocType Transition Rules</summary>", ""])
            for wf in self.report.workflows:
                lines.extend(
                    [
                        f"##### {wf.name} (`{wf.doctype}`)",
                        "",
                        "| From State | Action | Next State | Allowed Roles | Condition |",
                        "| :--- | :--- | :--- | :--- | :--- |",
                    ]
                )
                for tr in wf.transitions:
                    lines.append(
                        f"| `{tr.state}` | **{tr.action}** | `{tr.next_state}` | "
                        f"{tr.allowed_role or '-'} | `{tr.condition or '-'}` |"
                    )
                for src_s, act_s, dst_s, hook_s in self._programmatic_workflow_transitions(wf):
                    lines.append(
                        f"| `{src_s}` | **{act_s}** | `{dst_s}` | Programmatic Hook | `{hook_s}` |"
                    )
                lines.append("")
            lines.extend(["</details>", ""])

        for lc in self.report.custom_status_lifecycles:
            src_links = ", ".join(self.md_file_link(p) for p in lc.source_files[:3])
            lines.extend([f"### 3B. {lc.title}" + (f" ({src_links})" if src_links else ""), ""])
            if lc.states:
                lines.append(f"**States:** {' -> '.join(f'`{s}`' for s in lc.states)}")
                lines.append("")
            mmd_lines = ["flowchart LR"]
            for st in lc.states:
                mmd_lines.append(f'    {_node_id(st)}["{_clean_lbl(st, 36)}"]')
            for src_s, act_s, dst_s, _loc in lc.transitions:
                mmd_lines.append(
                    f'    {_node_id(src_s)} -->|"{_clean_lbl(act_s, 42)}"| {_node_id(dst_s)}'
                )
            lines.extend(["```mermaid", "\n".join(mmd_lines), "```", ""])

        for cf in self.report.cascade_flows:
            src_lnk = self.md_file_link(cf.file_path)
            lines.extend([f"### 3C. {cf.title} ({src_lnk})", ""])
            mmd_lines = ["flowchart TD"]
            for sid, skind, slbl in cf.steps:
                c_lbl = _clean_lbl(slbl, 60)
                if skind == "decision":
                    mmd_lines.append(f'    {sid}{{"{c_lbl}"}}')
                else:
                    mmd_lines.append(f'    {sid}["{c_lbl}"]')
            for s0, elbl, s1 in cf.edges:
                if elbl:
                    mmd_lines.append(f'    {s0} -->|"{_clean_lbl(elbl, 24)}"| {s1}')
                else:
                    mmd_lines.append(f"    {s0} --> {s1}")
            lines.extend(["```mermaid", "\n".join(mmd_lines), "```", ""])

    def render_rbac_section(self, lines: list[str]) -> None:
        """Append User Role Level, workflow authority, permlevels, and branch guard tables."""
        rbac = getattr(self.report, "rbac_model", None)
        if rbac is None or not (rbac.roles or rbac.workflows or rbac.guards):
            return

        lines.extend(["### 7B. User Role Level, Approvals & Branch Security", ""])
        roles = sorted(
            rbac.roles.values(),
            key=lambda r: (
                0 if r.is_custom_role else 1,
                -(r.can_approve_count * 3 + r.can_write_count),
                r.role.lower(),
            ),
        )
        if roles:
            lines.extend(
                [
                    "| Job Role | Category | Absorbs / Companion | Branch Scope | "
                    "Write Docs | Approver Docs |",
                    "| :--- | :--- | :--- | :--- | ---: | ---: |",
                ]
            )
            for rs in roles[:30]:
                ext = []
                if rs.absorbed_roles:
                    ext.append(f"absorbs: {', '.join(rs.absorbed_roles[:3])}")
                if rs.companion_roles:
                    ext.append(f"+ {', '.join(rs.companion_roles)}")
                ext_s = "; ".join(ext) or "-"
                scope_s = (
                    "All Branches"
                    if rs.branch_scope == "all_branches"
                    else (
                        "Own Branch (writes)"
                        if rs.branch_scope == "own_branch_write"
                        else "Global"
                    )
                )
                lines.append(
                    f"| `{rs.role}` | {rs.category} | {ext_s} | {scope_s} | "
                    f"{rs.can_write_count} | {rs.can_approve_count} |"
                )
            lines.append("")

        if rbac.workflows:
            lines.extend(
                [
                    "#### Workflow Approval Authority by DocType",
                    "",
                    "| DocType | Workflow | Requesters (Draft) | Direct Approvers | Approvers |",
                    "| :--- | :--- | :--- | :--- | :--- |",
                ]
            )
            for dt_name, wf in sorted(rbac.workflows.items()):
                req_s = ", ".join(f"`{r}`" for r in wf.requesters) or "-"
                dir_s = ", ".join(f"`{r}`" for r in wf.direct_approvers) or "-"
                app_s = ", ".join(f"`{r}`" for r in wf.approvers) or "-"
                lines.append(f"| `{dt_name}` | {wf.workflow_name} | {req_s} | {dir_s} | {app_s} |")
            lines.append("")

        if rbac.field_permlevels:
            lines.extend(
                [
                    "#### Field `permlevel > 0` Access Restrictions",
                    "",
                    "| DocType | Level | Restricted Fields | Can Read | Can Edit |",
                    "| :--- | ---: | :--- | :--- | :--- |",
                ]
            )
            for dt_name, groups in sorted(rbac.field_permlevels.items())[:25]:
                for grp in groups:
                    f_s = ", ".join(f"`{fn}`" for fn, _ in grp.fields[:6])
                    if len(grp.fields) > 6:
                        f_s += f" *(+{len(grp.fields) - 6} more)*"
                    r_s = ", ".join(grp.read_roles[:4]) or "-"
                    w_s = ", ".join(grp.write_roles[:4]) or "-"
                    lines.append(f"| `{dt_name}` | L{grp.permlevel} | {f_s} | {r_s} | {w_s} |")
            lines.append("")

        if rbac.guards:
            lines.append("#### Runtime Role & Branch Security Guards")
            lines.append("")
            for g in rbac.guards[:25]:
                loc = self.md_file_link(f"{g.file_path}:{g.line}", f"{g.file_path}:{g.line}")
                lines.append(f"- **`[{g.kind}]`** {g.plain_summary} ({loc})")
            lines.append("")

    def render_unused_functions_section(self, lines: list[str]) -> None:
        """Render unused / dead functions, unreferenced APIs, and test-only helpers."""
        unused = list(getattr(self.report, "unused_functions", ()) or ())
        if not unused:
            return
        cat_labels = {
            "dead_function": "Dead Function",
            "dead_private": "Dead Private Helper",
            "dead_js": "Dead JS/TS Function",
            "unreferenced_api": "Unreferenced API",
            "test_only": "Test-Only (Unused at Runtime)",
        }
        dead_cnt = sum(
            1 for u in unused if u.category in ("dead_function", "dead_private", "dead_js")
        )
        api_cnt = sum(1 for u in unused if u.category == "unreferenced_api")
        test_cnt = sum(1 for u in unused if u.category == "test_only")
        hook_comment_cnt = sum(1 for u in unused if u.commented_hook)
        lines.extend(
            [
                "### 7C. Unused & Dead Functions (Static Call & Hook Audit)",
                "",
                f"- **Summary:** **{dead_cnt}** dead internal functions/helpers | "
                f"**{api_cnt}** unreferenced `@whitelist`/route endpoints | "
                f"**{test_cnt}** test-only functions | "
                f"**{hook_comment_cnt}** commented-out `hooks.py` handlers",
                "",
                "| Function | Category | Language | Span | Location | Reason |",
                "| :--- | :--- | :--- | :---: | :--- | :--- |",
            ]
        )
        for u in unused[:80]:
            lbl = cat_labels.get(u.category, u.category)
            if u.commented_hook:
                lbl += " (Commented Hook)"
            loc = self.md_file_link(f"{u.file_path}:{u.line}", f"{u.file_path}:{u.line}")
            fn_name = f"`{u.container}.{u.symbol}`" if u.container else f"`{u.symbol}`"
            reason = u.reason.replace("|", "\\|")
            lines.append(
                f"| {fn_name} | {lbl} | {u.language} | {u.line_span}L | {loc} | {reason} |"
            )
        if len(unused) > 80:
            lines.append("")
            lines.append(
                f"*(Showing first 80 of {len(unused)} unused/dead functions; "
                "inspect the full searchable list in the interactive HTML Studio.)*"
            )
        lines.append("")

    def render_source_verification_index(self, lines: list[str]) -> None:
        """Append categorized clickable source file index at the end of the report."""
        cats = self._collect_categorized_files()
        hooks_files = [str(h) for h in (self.report.hooks_overview.get("hooks_files") or []) if h]
        has_any = any([hooks_files, *cats.values()])
        if not has_any:
            return
        lines.extend(["## 8. Source Verification Index", ""])
        sections = [
            ("Hook wiring, doc events & overrides", hooks_files),
            ("Custom fields & property overrides", cats["custom_fields"]),
            ("Approval workflows & permission setup", cats["workflows"]),
            ("Branch / location governance & security", cats["governance"]),
            ("Core lifecycle, status & cascade modules", cats["core"]),
            ("Client form & list scripts", cats["client_js"]),
            ("Custom DocType JSON schemas", cats["doctype_jsons"]),
        ]
        for label, paths in sections:
            if not paths:
                continue
            shown = ", ".join(self.md_file_link(p) for p in paths[:8])
            extra = f" *(+{len(paths) - 8} more)*" if len(paths) > 8 else ""
            lines.append(f"- **{label} ({len(paths)}):** {shown}{extra}")
        lines.append("")

    # --- Internal Stage, Edge, Workflow, and File Classification Helpers ---

    def _child_to_parent_map(self) -> dict[str, str]:
        mapping: dict[str, str] = {}
        graph = self.report.schema_graph
        if graph is None:
            return mapping
        for rel in graph.relations:
            if rel.rel_kind == "child_table" and rel.target in graph.entities:
                if graph.entities[rel.target].is_child_table:
                    mapping.setdefault(rel.target, rel.source)
        return mapping

    def _rollup_parent(self, dt_name: str, child_map: dict[str, str]) -> str:
        return child_map.get(dt_name, dt_name)

    def _collect_flowchart_edges(self, *, max_edges: int) -> list[tuple[str, str, str, str]]:
        edges: list[tuple[str, str, str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()
        seen_keys: set[tuple[str, str, str]] = set()
        setup_prefixes = ("_ensure", "ensure_", "_upsert", "install", "setup")
        child_map = self._child_to_parent_map()
        skip_nodes = _FLOW_NOISE_NODES | _FLOW_GLUE_SKIP

        for tr in self.report.custom_transitions:
            src = self._rollup_parent(str(tr.get("from") or "").strip(), child_map)
            dst = self._rollup_parent(str(tr.get("to") or "").strip(), child_map)
            kind = str(tr.get("kind") or "Flow").strip()
            method = str(tr.get("method") or "").rsplit(".", 1)[-1]
            src_loc = str(tr.get("source") or "")
            is_cust = bool(tr.get("is_custom_app"))
            if not is_cust and self.report.doctype_flows:
                if src not in self.report.doctype_flows and dst not in self.report.doctype_flows:
                    continue
            if not src or not dst or src in (NEW_SENTINEL, "?") or dst == "?":
                continue
            if src in self.dormant_names or dst in self.dormant_names:
                continue
            if src in skip_nodes or dst in skip_nodes:
                continue
            if src == dst and kind not in ("Rework", "WhitelistedAPI"):
                continue
            if "/setup/" in src_loc or method.lower().startswith(setup_prefixes):
                continue
            lbl = (
                f"{method} ({kind})"
                if method and kind in {"HandBuilt", "HookTrigger", "WhitelistedAPI"}
                else kind
            )
            key = (src, dst, lbl)
            if key not in seen_keys:
                seen_keys.add(key)
                seen_pairs.add((src, dst))
                edges.append((src, dst, lbl, "custom" if is_cust else "std"))

        for dt_name, prof in sorted(self.report.doctype_flows.items()):
            if dt_name in self.dormant_names or dt_name in skip_nodes:
                continue
            src_parent = self._rollup_parent(dt_name, child_map)
            for handler in [
                *prof.controller_methods,
                *(h for hs in prof.hook_events.values() for h in hs),
            ]:
                if not is_runtime_flow_source(handler.file_path):
                    continue
                for rule in handler.rules:
                    if rule.kind == "doc_creation" and rule.target_doctype:
                        tgt = self._rollup_parent(rule.target_doctype, child_map)
                        if tgt in self.dormant_names or tgt in skip_nodes or tgt == src_parent:
                            continue
                        if (src_parent, tgt) not in seen_pairs:
                            lbl = f"{handler.symbol.rsplit('.', 1)[-1]}: creates"
                            seen_pairs.add((src_parent, tgt))
                            edges.append((src_parent, tgt, lbl, "custom"))
                    elif rule.kind == "validation_guard":
                        guard_src = self._extract_blocking_guard_source(
                            src_parent, handler.symbol, rule.summary
                        )
                        if guard_src and (guard_src, src_parent) not in seen_pairs:
                            mod_short = (
                                Path(handler.file_path).name if handler.file_path else "guard"
                            )
                            seen_pairs.add((guard_src, src_parent))
                            edges.append(
                                (guard_src, src_parent, f"{mod_short} throws (blocked)", "guard")
                            )

        # Add clean structural spine edges from non-hub field_movements (e.g. SO -> DN)
        for mv in self.report.field_movements:
            src = self._rollup_parent(mv.source_doctype, child_map)
            dst = self._rollup_parent(mv.target_doctype, child_map)
            if not (src and dst) or src == dst:
                continue
            if src in self.dormant_names or dst in self.dormant_names:
                continue
            if src in skip_nodes or dst in skip_nodes or src in {"Item", "Warehouse"}:
                continue
            if (
                mv.source_field in _BACKBONE_CARRY_FIELDS
                or mv.target_field in _BACKBONE_CARRY_FIELDS
            ):
                continue
            if (src, dst) not in seen_pairs and (
                src in self.report.doctype_flows and dst in self.report.doctype_flows
            ):
                seen_pairs.add((src, dst))
                edges.append((src, dst, f"{mv.target_field} ({mv.mechanism})", "std"))

        # Add structural document-progression links across active transactional DocTypes
        if self.report.schema_graph is not None:
            for rel in self.report.schema_graph.relations:
                if rel.rel_kind != "link":
                    continue
                src = self._rollup_parent(rel.target, child_map)
                dst = self._rollup_parent(rel.source, child_map)
                if not (src and dst) or src == dst:
                    continue
                if src in self.dormant_names or dst in self.dormant_names:
                    continue
                if src in skip_nodes or dst in skip_nodes:
                    continue
                if not (src in self.report.doctype_flows and dst in self.report.doctype_flows):
                    continue
                if (src, dst) in seen_pairs:
                    continue
                allow_spine = (
                    rel.label
                    in {
                        "against_sales_order",
                        "prevdoc_docname",
                        "delivery_note",
                        "purchase_receipt",
                        "request_for_quotation",
                        "supplier_quotation",
                        "ticket",
                        "erpnext_customer",
                    }
                    or (
                        rel.label == "purchase_order"
                        and dst in {"Purchase Receipt", "Purchase Invoice"}
                    )
                    or (
                        rel.label == "material_request"
                        and dst in {"Request for Quotation", "Supplier Quotation", "Purchase Order"}
                    )
                    or (
                        rel.label == "sales_order"
                        and dst
                        in {"Sales Invoice", "Material Request", "Order Item Cancellation Log"}
                    )
                    or (rel.label == "opportunity" and dst in {"Website RFQ", "Material Request"})
                    or (rel.label == "custom_hd_ticket" and dst == "Opportunity")
                    or (rel.label == "customer" and dst == "Opportunity")
                )
                if allow_spine:
                    seen_pairs.add((src, dst))
                    edges.append((src, dst, rel.label, "std"))

        edges.sort(
            key=lambda e: (0 if e[3] == "std" else (1 if e[3] == "custom" else 2), e[0], e[1])
        )
        return edges[:max_edges]

    def _extract_blocking_guard_source(self, target_dt: str, sym: str, summary: str) -> str:
        low_sym = sym.lower()
        low_sum = summary.lower()
        if "block_" not in low_sym and "prevent" not in low_sym and "block" not in low_sum:
            return ""
        for dt_name in self.report.doctype_flows:
            if dt_name == target_dt or dt_name in self.dormant_names:
                continue
            if dt_name.lower() in low_sym or f"from {dt_name.lower()}" in low_sum:
                return dt_name
        return ""

    def _classify_stage(self, dt_name: str, *, erp_mode: bool) -> tuple[str, str]:
        low = dt_name.lower()
        if not erp_mode:
            prof = self.report.doctype_flows.get(dt_name)
            mod = prof.module if prof and prof.module else "Application"
            return _node_id(f"stage_{mod}"), mod
        if "cancellation" in low or "stock " in low or "bank " in low or "journal" in low:
            return _STAGE_LABELS[5]
        if "lead" in low or "email account" in low or "communication" in low or "crm " in low:
            return _STAGE_LABELS[0]
        if any(k in low for k in ("website rfq", "hd ", "ticket", "enquiry", "issue")):
            return _STAGE_LABELS[1]
        if any(
            k in low
            for k in (
                "supplier quotation",
                "request for quotation",
                "material request",
                "purchase",
                "payment entry",
            )
        ):
            return _STAGE_LABELS[4]
        if any(
            k in low
            for k in (
                "opportunity",
                "quotation",
                "sales order",
                "delivery note",
                "sales invoice",
            )
        ):
            return _STAGE_LABELS[3]
        if any(
            k in low
            for k in (
                "branch",
                "settings",
                "customer",
                "contact",
                "supplier",
                "item",
                "brand",
                "employee",
                "cost center",
                "warehouse",
            )
        ):
            return _STAGE_LABELS[2]
        return _STAGE_LABELS[5]

    def _annotated_node_label(self, dt_name: str) -> str:
        prof = self.report.doctype_flows.get(dt_name)
        badges: list[str] = []
        if prof and prof.workflow:
            states = prof.workflow.states
            post = [
                s for s in states if s not in {"Draft", "Pending Approval", "Rejected", "Cancelled"}
            ]
            if post:
                badges.append(f"Workflow: {' -> '.join(post[:3])}")
        label = dt_name + (f" ({'; '.join(badges)})" if badges else "")
        return _clean_lbl(label, 58)

    def _programmatic_workflow_transitions(
        self, wf: WorkflowSpec
    ) -> list[tuple[str, str, str, str]]:
        extras: list[tuple[str, str, str, str]] = []
        seen = {(t.state, t.action, t.next_state) for t in wf.transitions}
        extra_states = [
            s
            for s in wf.states
            if s not in {t.state for t in wf.transitions} | {t.next_state for t in wf.transitions}
        ]
        # 1) Direct before_cancel workflow_state=Cancelled hook on this specific DocType
        prof_self = self.report.doctype_flows.get(wf.doctype)
        if prof_self and "Cancelled" in wf.states:
            approved_states = [
                s
                for s in wf.states
                if s not in {"Draft", "Pending Approval", "Rejected", "Cancelled", "Converted"}
            ]
            cancel_handlers = prof_self.hook_events.get("before_cancel", [])
            for h in cancel_handlers:
                if any(
                    "workflow_state" in r.summary or "cancel" in h.symbol.lower() for r in h.rules
                ):
                    fn_short = h.symbol.rsplit(".", 1)[-1]
                    for cur in approved_states[:2]:
                        if (cur, "Cancel", "Cancelled") not in seen:
                            seen.add((cur, "Cancel", "Cancelled"))
                            extras.append((cur, f"Cancel ({fn_short})", "Cancelled", h.file_path))
                    break

        if not extra_states:
            return extras
        # 2) Programmatic transitions explicitly targeting `wf.doctype` & assigning `st`
        non_cancel_extras = [s for s in extra_states if s != "Cancelled"]
        if not non_cancel_extras:
            return extras
        for other_dt, prof in self.report.doctype_flows.items():
            for ev_handlers in [*prof.hook_events.values(), prof.controller_methods]:
                handlers = ev_handlers if isinstance(ev_handlers, list) else [ev_handlers]
                for h in handlers:
                    for r in h.rules:
                        if "workflow_state" not in r.summary:
                            continue
                        targets_this_dt = r.target_doctype == wf.doctype or (
                            other_dt == wf.doctype and not r.target_doctype
                        )
                        if not targets_this_dt:
                            continue
                        for st in non_cancel_extras:
                            if st.lower() not in r.summary.lower() and (
                                st.upper().replace(" ", "_") not in r.summary
                            ):
                                continue
                            for cur in wf.states:
                                if (
                                    cur != st
                                    and cur not in {"Draft", "Rejected", "Cancelled"}
                                    and (cur, h.symbol.rsplit(".", 1)[-1], st) not in seen
                                ):
                                    seen.add((cur, h.symbol.rsplit(".", 1)[-1], st))
                                    fn_short = h.symbol.rsplit(".", 1)[-1]
                                    extras.append(
                                        (
                                            cur,
                                            f"{other_dt} hook: {fn_short}",
                                            st,
                                            h.file_path,
                                        )
                                    )
        return extras[:4]

    @staticmethod
    def _render_group_state_diagram(wf: WorkflowSpec, sig: tuple[tuple[str, str, str], ...]) -> str:
        lines = ["stateDiagram-v2"]
        all_states: list[str] = list(wf.states)
        for s0, _act, s1 in sig:
            for st in (s0, s1):
                if st and st not in all_states:
                    all_states.append(st)
        declared: set[str] = set()
        for st in all_states:
            alias = _node_id(st)
            if st and alias not in declared:
                declared.add(alias)
                clean = _clean_lbl(st, 48)
                if clean != alias:
                    lines.append(f'    state "{clean}" as {alias}')
        if all_states:
            lines.append(f"    [*] --> {_node_id(all_states[0])}")
        seen_e: set[tuple[str, str, str]] = set()
        for s0, act, s1 in sig:
            if not (s0 and s1):
                continue
            k = (_node_id(s0), _node_id(s1), act)
            if k not in seen_e:
                seen_e.add(k)
                act_s = _clean_lbl(act, 48).replace(":", "-")
                lines.append(f"    {_node_id(s0)} --> {_node_id(s1)} : {act_s}")
        return "\n".join(lines)

    def _collect_categorized_files(self) -> dict[str, list[str]]:
        cats: dict[str, list[str]] = {
            "custom_fields": [],
            "workflows": [],
            "governance": [],
            "core": [],
            "client_js": [],
            "doctype_jsons": [],
        }

        def _add(bucket: str, rel: str) -> None:
            c = rel.strip()
            if c and c not in cats[bucket]:
                cats[bucket].append(c)

        custom_apps = set(self.report.app_names)
        for specs in self.report.doctype_field_specs.values():
            for sp in specs:
                if not sp.source_file:
                    continue
                if sp.source_file.endswith(".json") and "/doctype/" in sp.source_file:
                    # Exclude external cloned dependency JSONs unless stored in this repo
                    in_custom_app = not custom_apps or any(
                        sp.source_file.startswith(f"{a}/") for a in custom_apps
                    )
                    if in_custom_app and (
                        not self.report.repo_root
                        or (Path(self.report.repo_root) / sp.source_file).is_file()
                    ):
                        _add("doctype_jsons", sp.source_file)
                elif "custom_field" in sp.source_file or sp.is_custom:
                    _add("custom_fields", sp.source_file)

        for ov in self.report.field_overrides:
            if "property_setter" in ov.file_path:
                _add("custom_fields", ov.file_path)

        for lc in self.report.custom_status_lifecycles:
            for sf in lc.source_files:
                _add("core", sf)
        for cf in self.report.cascade_flows:
            _add("core", cf.file_path)
        for ih in [*self.report.install_migrate_hooks, *self.report.scheduler_jobs]:
            if not ih.file_path:
                continue
            low = ih.file_path.lower()
            if "workflow" in low or "rbac" in low:
                _add("workflows", ih.file_path)
            elif "custom_field" in low or "property_setter" in low:
                _add("custom_fields", ih.file_path)
            elif any(k in low for k in ("location", "user_permissions")):
                _add("governance", ih.file_path)
            else:
                _add("core", ih.file_path)

        for dt_name in sorted(self.report.doctype_flows):
            prof = self.report.doctype_flows[dt_name]
            for ct in prof.client_triggers:
                _add("client_js", ct.file_path)
            for handlers in prof.hook_events.values():
                for h in handlers:
                    if not h.file_path:
                        continue
                    low = h.file_path.lower()
                    if "workflow" in low:
                        _add("workflows", h.file_path)
                    elif any(
                        k in low for k in ("location", "branch_security", "rbac", "permission")
                    ):
                        _add("governance", h.file_path)
                    else:
                        _add("core", h.file_path)

        for bucket in cats:
            cats[bucket].sort()
        return cats


def _node_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw.strip()).strip("_")
    if not cleaned:
        return "Node"
    if cleaned[0].isdigit():
        return f"N_{cleaned}"
    return cleaned


def _clean_lbl(raw: str, max_len: int = 48) -> str:
    txt = " ".join(raw.replace('"', "'").replace("\n", " ").split())
    if len(txt) > max_len:
        return txt[: max_len - 3].rstrip() + "..."
    return txt
