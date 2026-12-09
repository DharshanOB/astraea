"""Compiler-aware GitHub PR diff analyzer (AST + CPG + LLVM IR + Machine Code)."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import tempfile
from collections import deque
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from indexer.asset_filter import is_minified_or_built_asset
from indexer.business_flow import BusinessFlowReport, extract_business_flow
from indexer.frappe_cross_app import inspect_cross_app_overrides_data
from indexer.frappe_deps import DependencyAppIndex, resolve_frappe_dependencies
from indexer.frappe_process import extract_frappe_process_graph
from indexer.models import ASTChunkNode, CPGEdgeKind, IRStatus, Language, UnifiedCodeUnit
from indexer.permission_auditor import (
    _is_test_path,
    _iter_repo_files,
    audit_repository_permissions_and_security,
)
from indexer.permission_auditor import (
    _rel_path as _auditor_rel_path,
)
from indexer.process_mining import ProcessGraph, diff_process_graphs
from indexer.schema_erd import SchemaGraph, extract_schema_graph
from mcp_server.code_index_server import CodeIndexPipeline
from pr_bot.skill_loader import build_skills_context
from storage.hybrid_store import compute_wl_ir_vector, cosine_similarity

logger = logging.getLogger(__name__)

_DIFF_OLD_FILE_RE = re.compile(r"^--- a/(.+)$")
_DIFF_FILE_RE = re.compile(r"^\+\+\+ b/(.+)$")
_DIFF_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_CONTAINER_NODE_TYPES: frozenset[str] = frozenset(
    {
        "class_definition",
        "class_specifier",
        "struct_specifier",
        "impl_item",
        "struct_item",
        "trait_item",
        "enum_specifier",
    }
)


def _is_nested_chunk(a: ASTChunkNode, b: ASTChunkNode) -> bool:
    """Return True if chunk `a` and `b` are in the same file and one encloses the other."""
    if a.file_path != b.file_path:
        return False
    a_in_b = b.line_start <= a.line_start and a.line_end <= b.line_end
    b_in_a = a.line_start <= b.line_start and b.line_end <= a.line_end
    return a_in_b or b_in_a


def _collect_connected_sources(
    pipe: CodeIndexPipeline,
    unit: UnifiedCodeUnit,
    root: Path,
    max_neighbors: int | None = None,
    max_chars: int | None = None,
) -> list[dict[str, Any]]:
    """Collect 1-hop caller and callee source snippets for a code unit."""
    if unit.scip_symbol is None:
        return []
    self_uri = unit.scip_symbol.symbol_uri
    slices = pipe.cpg.k_hop_slice(
        self_uri,
        max_hops=1,
        edge_kinds=frozenset({CPGEdgeKind.CALLS}),
        direction="both",
    )
    connected: list[dict[str, Any]] = []
    seen_uids: set[str] = {unit.unit_id}
    for edge in slices:
        src_uri = str(edge["source"])
        dst_uri = str(edge["target"])
        if src_uri == self_uri and dst_uri != self_uri:
            neighbor_uri, relation = dst_uri, "callee"
        elif dst_uri == self_uri and src_uri != self_uri:
            neighbor_uri, relation = src_uri, "caller"
        else:
            continue
        uid = pipe.symbol_to_unit.get(neighbor_uri)
        if not uid or uid in seen_uids:
            continue
        neighbor = pipe.store.units.get(uid)
        if neighbor is None or neighbor.ast_chunk.node_kind in _CONTAINER_NODE_TYPES:
            continue
        seen_uids.add(uid)
        n_ast = neighbor.ast_chunk
        src_snippet = n_ast.source_text if max_chars is None else n_ast.source_text[:max_chars]
        connected.append(
            {
                "relation": relation,
                "symbol_name": n_ast.symbol_name or "<anonymous>",
                "file_path": _rel_path(n_ast.file_path, root),
                "line_start": n_ast.line_start,
                "source_text": src_snippet,
            }
        )
        if max_neighbors is not None and len(connected) >= max_neighbors:
            break
    return connected


_GIT_REF_RE = re.compile(r"^[A-Za-z0-9._/][A-Za-z0-9._/~^-]{0,255}$")


def validate_git_ref(ref: str) -> str:
    """Validate a git revision ref, rejecting option-injection leading dashes and control chars."""
    cleaned = ref.strip()
    if ".." in cleaned or not _GIT_REF_RE.match(cleaned):
        raise ValueError(f"Invalid or unsafe git ref: {ref!r}")
    return cleaned


def _sanitize_md_inline(text: object) -> str:
    """Sanitize dynamic strings interpolated into Markdown tables, bullets, and Mermaid nodes."""
    raw = str(text).replace("\r", " ").replace("\n", " ")
    return raw.replace("`", "'").replace("|", "/").replace('"', "'")


_SEVERITY_RANK: dict[str, int] = {"HIGH": 0, "MEDIUM": 1, "INFO": 2}


def _sort_findings(findings: list[ReviewFinding]) -> list[ReviewFinding]:
    """Order findings by severity (`HIGH` -> `MEDIUM` -> `INFO`), then location."""
    return sorted(
        findings,
        key=lambda f: (_SEVERITY_RANK.get(f.severity, 3), f.file_path, f.line, f.category),
    )


def _append_permission_inventory_markdown(
    lines: list[str], inventory: list[dict[str, Any]]
) -> None:
    """Render gathered permission grants and bypasses across repository files."""
    if not inventory:
        return
    ordered = sorted(
        inventory,
        key=lambda item: (
            _SEVERITY_RANK.get(str(item.get("severity", "INFO")), 3),
            str(item.get("file_path", "")),
            int(item.get("line", 1)),
        ),
    )
    high_or_med = sum(1 for i in ordered if i.get("severity") in ("HIGH", "MEDIUM"))
    lines.extend(
        [
            f"### Permission & Privilege Inventory ({len(ordered)} total, {high_or_med} flagged)",
            "",
        ]
    )
    wrap_details = len(ordered) > 12 or high_or_med == 0
    if wrap_details:
        lines.extend(
            ["<details>", f"<summary>Show {len(ordered)} permission entry/entries</summary>", ""]
        )
    lines.extend(
        [
            "| Severity | Scope | Permission | Location | Symbol | Notes |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for item in ordered[:50]:
        sev = _sanitize_md_inline(item.get("severity", "INFO"))
        scope = _sanitize_md_inline(item.get("role_or_scope", ""))
        perm = _sanitize_md_inline(item.get("permission", ""))
        loc = f"{_sanitize_md_inline(item.get('file_path', ''))}:{int(item.get('line', 1))}"
        sym = _sanitize_md_inline(item.get("symbol_name", ""))
        reason = _sanitize_md_inline(item.get("reason", ""))
        lines.append(
            f"| **{sev}** | {scope} | `{perm}` | `{loc}` | `{sym}` | {reason} |"
        )
    if wrap_details:
        lines.extend(["", "</details>"])
    lines.append("")


def _append_witness_paths_markdown(
    lines: list[str], witness_paths: list[dict[str, Any]]
) -> None:
    """Render compact Source->Sink witness spines for unsanitized privilege escalations."""
    if not witness_paths:
        return
    lines.extend(["### Unsanitized Source-to-Sink Witness Paths", ""])
    for wp in witness_paths[:15]:
        steps = wp.get("steps") or []
        chain = " -> ".join(
            f"`{_sanitize_md_inline(s.get('file_path', ''))}:"
            f"{_sanitize_md_inline(s.get('symbol_name', ''))}`"
            + (
                f" _({ _sanitize_md_inline(s.get('edge_kind', '')) })_"
                if s.get("edge_kind") and s.get("edge_kind") != "SOURCE"
                else ""
            )
            for s in steps
        )
        sinks_str = ", ".join(_sanitize_md_inline(s) for s in (wp.get("sinks") or []))
        lines.append(
            f"- **{int(wp.get('hops', 1))}-hop escalation** to `{sinks_str}`: {chain}"
        )
    lines.append("")


def _append_findings_markdown(lines: list[str], findings: list[ReviewFinding]) -> None:
    """Render findings grouped into a clean actionable table plus collapsible INFO section."""
    if not findings:
        return
    ordered = _sort_findings(findings)
    actionable = [f for f in ordered if f.severity in ("HIGH", "MEDIUM")]
    info_only = [f for f in ordered if f.severity not in ("HIGH", "MEDIUM")]

    lines.extend(["### Findings", ""])
    if actionable:
        lines.extend(
            [
                "| Severity | Category | Location | Symbol | Details |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for f in actionable[:50]:
            loc = f"{_sanitize_md_inline(f.file_path)}:{f.line}"
            lines.append(
                f"| **{f.severity}** | `{_sanitize_md_inline(f.category)}` | `{loc}` | "
                f"`{_sanitize_md_inline(f.symbol_name)}` | {_sanitize_md_inline(f.message)} |"
            )
        lines.append("")
    else:
        lines.extend(["No HIGH or MEDIUM issues detected.", ""])

    if info_only:
        lines.extend(
            [
                "<details>",
                f"<summary>Informational Findings ({len(info_only)})</summary>",
                "",
            ]
        )
        for f in info_only[:40]:
            safe_file = _sanitize_md_inline(f.file_path)
            safe_sym = _sanitize_md_inline(f.symbol_name)
            safe_msg = _sanitize_md_inline(f.message)
            loc_str = f"`{safe_file}:{f.line}`" if safe_file else f"`{safe_sym}`"
            lines.append(
                f"- **[{f.severity}] {f.category}** ({loc_str} in `{safe_sym}`): {safe_msg}"
            )
        lines.extend(["", "</details>", ""])


class ReviewFinding(BaseModel):
    """Actionable PR finding anchored to a file and line."""

    severity: str = Field(description="HIGH, MEDIUM, or INFO")
    category: str = Field(
        description="BLAST_RADIUS, CLONE, LOWERING_REGRESSION, COMPLEXITY_SPIKE, or NFC_VERIFIED"
    )
    file_path: str
    line: int = Field(ge=1)
    symbol_name: str
    message: str
    side: str = Field(default="RIGHT", description="RIGHT or LEFT")


class FunctionDelta(BaseModel):
    """Cross-layer comparison of a modified function between base and head."""

    file_path: str
    symbol_name: str
    line_start: int
    line_end: int
    complexity_before: int | None = None
    complexity_after: int
    ir_similarity: float | None = None
    binary_blocks_before: int | None = None
    binary_blocks_after: int = 0
    nfc_verified: bool = False
    blast_radius_callers: list[str] = Field(default_factory=list)
    semantic_clones: list[str] = Field(default_factory=list)


class PRReviewReport(BaseModel):
    """Complete multi-layer PR review report with Markdown and GitHub inline comments."""

    base_ref: str = "base"
    head_ref: str = "head"
    has_native_lowering: bool = False
    has_frappe_context: bool = False
    changed_functions: list[FunctionDelta] = Field(default_factory=list)
    modified_sources: list[dict[str, Any]] = Field(default_factory=list)
    connected_sources: list[dict[str, Any]] = Field(default_factory=list)
    permission_inventory: list[dict[str, Any]] = Field(default_factory=list)
    witness_paths: list[dict[str, Any]] = Field(default_factory=list)
    candidate_helpers: list[dict[str, Any]] = Field(default_factory=list)
    dependency_apps: list[dict[str, Any]] = Field(default_factory=list)
    cross_app_overrides: list[dict[str, Any]] = Field(default_factory=list)
    process_summary: dict[str, Any] = Field(default_factory=dict)
    process_diff: dict[str, Any] = Field(default_factory=dict)
    process_mermaid: str = ""
    schema_summary: dict[str, Any] = Field(default_factory=dict)
    schema_erd: str = ""
    schema_module_erds: dict[str, str] = Field(default_factory=dict)
    schema_full_mmd: str = Field(default="", exclude=True)
    schema_prompt_summary: str = Field(default="", exclude=True)
    business_flow_summary: dict[str, Any] = Field(default_factory=dict)
    business_flow_mermaid: str = ""
    frappe_lifecycle_mermaid: str = ""
    field_flow_mermaid: str = ""
    workflow_state_mermaids: dict[str, str] = Field(default_factory=dict)
    business_flow_full_md: str = Field(default="", exclude=True)
    business_flow_html: str = Field(default="", exclude=True)
    business_flow_swimlane_svg: str = Field(default="", exclude=True)
    business_flow_prompt_summary: str = Field(default="", exclude=True)
    active_skills: list[str] = Field(default_factory=list)
    findings: list[ReviewFinding] = Field(default_factory=list)
    changed_hunks: dict[str, list[tuple[int, int]]] = Field(default_factory=dict, exclude=True)
    indexed_file_lines: dict[str, int] = Field(default_factory=dict, exclude=True)
    indexed_symbols: set[str] = Field(default_factory=set, exclude=True)
    repo_root_hint: str = Field(default="", exclude=True)
    skills_dirs_config: list[str] = Field(default_factory=list, exclude=True)

    def to_markdown(self) -> str:
        """Render a clean GitHub PR summary comment with compiler, CPG, and permission checks."""
        safe_base = _sanitize_md_inline(self.base_ref)
        safe_head = _sanitize_md_inline(self.head_ref)
        high_n = sum(1 for f in self.findings if f.severity == "HIGH")
        med_n = sum(1 for f in self.findings if f.severity == "MEDIUM")
        lines: list[str] = [
            "## Astraea 4-Layer PR Review (AST -> CPG -> LLVM IR -> Machine Code)",
            "",
            f"**Base:** `{safe_base}` | **Head:** `{safe_head}` | "
            f"**Modified Functions:** {len(self.changed_functions)} | "
            f"**HIGH:** {high_n} | **MEDIUM:** {med_n} | **Total Findings:** {len(self.findings)}",
            "",
        ]
        if self.changed_functions:
            lines.extend(
                [
                    "### Modified Functions & Lowering Delta",
                    "",
                    "| Function | File | Complexity (Δ) | IR Sim | BBs | Callers | Status |",
                    "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
                ]
            )
            for fn in self.changed_functions:
                c_before = fn.complexity_before if fn.complexity_before is not None else "-"
                c_delta = (
                    f"{c_before} -> {fn.complexity_after}"
                    if fn.complexity_before is not None
                    else f"new ({fn.complexity_after})"
                )
                ir_sim = f"{fn.ir_similarity:.3f}" if fn.ir_similarity is not None else "n/a"
                bb_str = (
                    f"{fn.binary_blocks_before} -> {fn.binary_blocks_after}"
                    if fn.binary_blocks_before is not None
                    else str(fn.binary_blocks_after)
                )
                status = "NFC Verified" if fn.nfc_verified else "Modified"
                safe_sym = _sanitize_md_inline(fn.symbol_name)
                safe_file = _sanitize_md_inline(fn.file_path)
                lines.append(
                    f"| `{safe_sym}` | `{safe_file}` | {c_delta} | {ir_sim} | "
                    f"{bb_str} | {len(fn.blast_radius_callers)} callers | {status} |"
                )
            lines.append("")

        _append_findings_markdown(lines, self.findings)
        _append_witness_paths_markdown(lines, self.witness_paths)
        _append_permission_inventory_markdown(lines, self.permission_inventory)
        _append_process_markdown(
            lines,
            dependency_apps=self.dependency_apps,
            cross_app_overrides=self.cross_app_overrides,
            process_summary=self.process_summary,
            process_diff=self.process_diff,
            process_mermaid=self.process_mermaid,
        )
        _append_schema_erd_markdown(
            lines,
            schema_summary=self.schema_summary,
            schema_erd=self.schema_erd,
            schema_module_erds=self.schema_module_erds,
        )
        _append_business_flow_markdown(
            lines,
            business_flow_summary=self.business_flow_summary,
            business_flow_mermaid=self.business_flow_mermaid,
            frappe_lifecycle_mermaid=self.frappe_lifecycle_mermaid,
            field_flow_mermaid=self.field_flow_mermaid,
            workflow_state_mermaids=self.workflow_state_mermaids,
        )
        if self.active_skills:
            skills_str = ", ".join(f"`{_sanitize_md_inline(s)}`" for s in self.active_skills)
            lines.extend(
                [f"**Active Review Skills ({len(self.active_skills)}):** {skills_str}", ""]
            )

        callers_edges = [
            (_sanitize_md_inline(fn.symbol_name), _sanitize_md_inline(caller))
            for fn in self.changed_functions
            for caller in fn.blast_radius_callers
        ]
        if callers_edges:
            lines.extend(["### Blast Radius Graph", "", "```mermaid", "flowchart LR"])
            for sym, caller in callers_edges[:20]:
                lines.append(f'    "{caller}" -->|CALLS| "{sym}"')
            lines.extend(["```", ""])

        return "\n".join(lines)

    def to_github_review_comments(self) -> list[dict[str, Any]]:
        """Format actionable findings as GitHub PR inline review comment payloads."""
        return [
            {
                "path": f.file_path,
                "line": f.line,
                "side": f.side,
                "body": f"**[{f.severity}] {f.category}** (`{f.symbol_name}`)\n\n{f.message}",
            }
            for f in self.findings
            if f.severity in ("HIGH", "MEDIUM")
        ]


class RepoReviewReport(BaseModel):
    """Full-repository periodic health, complexity, clone, and permission audit report."""

    repo_path: str
    indexed_units: int
    degraded_units: int
    has_native_lowering: bool = False
    has_frappe_context: bool = False
    degraded_details: list[dict[str, str]] = Field(default_factory=list)
    hotspots: list[dict[str, Any]] = Field(default_factory=list)
    hotspot_sources: list[dict[str, Any]] = Field(default_factory=list)
    clone_pairs: list[dict[str, Any]] = Field(default_factory=list)
    clone_clusters: list[dict[str, Any]] = Field(default_factory=list)
    permission_inventory: list[dict[str, Any]] = Field(default_factory=list)
    witness_paths: list[dict[str, Any]] = Field(default_factory=list)
    candidate_helpers: list[dict[str, Any]] = Field(default_factory=list)
    dependency_apps: list[dict[str, Any]] = Field(default_factory=list)
    cross_app_overrides: list[dict[str, Any]] = Field(default_factory=list)
    process_summary: dict[str, Any] = Field(default_factory=dict)
    process_mermaid: str = ""
    schema_summary: dict[str, Any] = Field(default_factory=dict)
    schema_erd: str = ""
    schema_module_erds: dict[str, str] = Field(default_factory=dict)
    schema_full_mmd: str = Field(default="", exclude=True)
    schema_prompt_summary: str = Field(default="", exclude=True)
    business_flow_summary: dict[str, Any] = Field(default_factory=dict)
    business_flow_mermaid: str = ""
    frappe_lifecycle_mermaid: str = ""
    field_flow_mermaid: str = ""
    workflow_state_mermaids: dict[str, str] = Field(default_factory=dict)
    business_flow_full_md: str = Field(default="", exclude=True)
    business_flow_html: str = Field(default="", exclude=True)
    business_flow_swimlane_svg: str = Field(default="", exclude=True)
    business_flow_prompt_summary: str = Field(default="", exclude=True)
    active_skills: list[str] = Field(default_factory=list)
    delta_summary: dict[str, Any] = Field(default_factory=dict)
    findings: list[ReviewFinding] = Field(default_factory=list)
    indexed_file_lines: dict[str, int] = Field(default_factory=dict, exclude=True)
    indexed_symbols: set[str] = Field(default_factory=set, exclude=True)
    repo_root_hint: str = Field(default="", exclude=True)
    skills_dirs_config: list[str] = Field(default_factory=list, exclude=True)

    def snapshot(self) -> dict[str, Any]:
        """Return a compact baseline snapshot for run-to-run diffing."""
        return {
            "degraded_units": self.degraded_units,
            "hotspots": {
                f"{h['file_path']}::{h['symbol_name']}": int(h["complexity"])
                for h in self.hotspots
            },
        }

    def to_markdown(self) -> str:
        """Render a clean, grouped repository health & security review in Markdown."""
        title = (
            "## Astraea Periodic 4-Layer Repository Review"
            if self.has_native_lowering
            else "## Astraea Periodic Repository Review"
        )
        high_n = sum(1 for f in self.findings if f.severity == "HIGH")
        med_n = sum(1 for f in self.findings if f.severity == "MEDIUM")
        perm_flagged = sum(
            1 for p in self.permission_inventory if p.get("severity") in ("HIGH", "MEDIUM")
        )
        lines: list[str] = [
            title,
            "",
            f"**Indexed Units:** {self.indexed_units} | "
            f"**Degraded:** {self.degraded_units} | "
            f"**HIGH:** {high_n} | **MEDIUM:** {med_n} | "
            f"**Permissions Flagged:** {perm_flagged}",
            "",
        ]
        _append_findings_markdown(lines, self.findings)
        _append_witness_paths_markdown(lines, self.witness_paths)
        _append_permission_inventory_markdown(lines, self.permission_inventory)
        _append_process_markdown(
            lines,
            dependency_apps=self.dependency_apps,
            cross_app_overrides=self.cross_app_overrides,
            process_summary=self.process_summary,
            process_diff=None,
            process_mermaid=self.process_mermaid,
        )
        _append_schema_erd_markdown(
            lines,
            schema_summary=self.schema_summary,
            schema_erd=self.schema_erd,
            schema_module_erds=self.schema_module_erds,
        )
        _append_business_flow_markdown(
            lines,
            business_flow_summary=self.business_flow_summary,
            business_flow_mermaid=self.business_flow_mermaid,
            frappe_lifecycle_mermaid=self.frappe_lifecycle_mermaid,
            field_flow_mermaid=self.field_flow_mermaid,
            workflow_state_mermaids=self.workflow_state_mermaids,
        )
        if self.active_skills:
            skills_str = ", ".join(f"`{_sanitize_md_inline(s)}`" for s in self.active_skills)
            lines.extend(
                [f"**Active Review Skills ({len(self.active_skills)}):** {skills_str}", ""]
            )

        if self.delta_summary:
            lines.extend(["### Changes Since Last Run", ""])
            if "baseline_error" in self.delta_summary:
                safe_err = _sanitize_md_inline(self.delta_summary["baseline_error"])
                lines.append(f"- **Baseline Warning:** Failed to load baseline ({safe_err})")
            else:
                new_h = self.delta_summary.get("new_hotspots", [])
                worsened = self.delta_summary.get("worsened_hotspots", [])
                resolved = self.delta_summary.get("resolved_hotspots", [])
                lines.append(
                    f"- **New Hotspots:** {len(new_h)} | "
                    f"**Worsened:** {len(worsened)} | "
                    f"**Resolved:** {len(resolved)}"
                )
                for item in new_h[:10]:
                    safe_key = _sanitize_md_inline(item["key"])
                    lines.append(f"  - `[NEW]` `{safe_key}` (CC={item['complexity']})")
                for item in worsened[:10]:
                    safe_key = _sanitize_md_inline(item["key"])
                    lines.append(
                        f"  - `[WORSENED]` `{safe_key}` (CC {item['before']} -> {item['after']})"
                    )
            lines.append("")

        if self.hotspots:
            lines.extend(
                [
                    "### Complexity & Blast-Radius Hotspots",
                    "",
                    "| Function | File | Complexity | Callers |",
                    "| :--- | :--- | :---: | :---: |",
                ]
            )
            for h in self.hotspots[:15]:
                safe_h_sym = _sanitize_md_inline(h["symbol_name"])
                safe_h_file = _sanitize_md_inline(h["file_path"])
                lines.append(
                    f"| `{safe_h_sym}` | `{safe_h_file}` | "
                    f"{h['complexity']} | {h['callers']} |"
                )
            lines.append("")

        if self.clone_clusters:
            lines.extend(["### Semantic / IR Clone Clusters", ""])
            for cl in self.clone_clusters[:20]:
                members = ", ".join(f"`{_sanitize_md_inline(m)}`" for m in cl["members"])
                lines.append(
                    f"- **Cluster ({len(cl['members'])} members, "
                    f"similarity={cl['min_similarity']:.3f}–{cl['max_similarity']:.3f}):** "
                    f"{members}"
                )
            lines.append("")
        elif self.clone_pairs:
            lines.extend(["### Semantic / IR Clone Pairs", ""])
            for c in self.clone_pairs[:30]:
                safe_src = _sanitize_md_inline(c["source"])
                safe_dst = _sanitize_md_inline(c["target"])
                lines.append(f"- `{safe_src}` ↔ `{safe_dst}` (similarity={c['similarity']:.3f})")
            lines.append("")

        if self.degraded_details:
            shown = min(len(self.degraded_details), 20)
            lines.extend(
                [
                    f"### Degraded Units ({len(self.degraded_details)})",
                    "",
                    "<details>",
                    f"<summary>Show {shown} degraded unit(s)</summary>",
                    "",
                ]
            )
            for d in self.degraded_details[:20]:
                safe_d_file = _sanitize_md_inline(d["file_path"])
                safe_d_sym = _sanitize_md_inline(d["symbol_name"])
                safe_d_reason = _sanitize_md_inline(d["reason"])
                lines.append(f"- `{safe_d_file}` (`{safe_d_sym}`): {safe_d_reason}")
            lines.extend(["", "</details>", ""])
        return "\n".join(lines)


def _append_process_markdown(
    lines: list[str],
    *,
    dependency_apps: list[dict[str, Any]],
    cross_app_overrides: list[dict[str, Any]],
    process_summary: dict[str, Any],
    process_diff: dict[str, Any] | None,
    process_mermaid: str,
) -> None:
    """Append dependent-app, override, and static business-process intelligence sections."""
    ext_deps = [d for d in dependency_apps if not d.get("is_custom")]
    if ext_deps:
        dep_str = ", ".join(
            f"`{_sanitize_md_inline(d['name'])}` ({d.get('source', 'local')})"
            for d in ext_deps
        )
        lines.extend([f"**Dependent Frappe Apps:** {dep_str}", ""])

    if cross_app_overrides:
        lines.extend(
            [
                f"### Cross-App Class & Hook Overrides ({len(cross_app_overrides)})",
                "",
                "| Hook Kind | DocType / Target | Override | Methods Overridden | `super()` |",
                "| :--- | :--- | :--- | :---: | :---: |",
            ]
        )
        for ov in cross_app_overrides[:25]:
            methods = ov.get("methods") or []
            base_ov = [m for m in methods if m.get("overrides_base")]
            if not base_ov:
                super_cell = "n/a"
            elif all(m.get("calls_super") for m in base_ov):
                super_cell = "Yes"
            else:
                super_cell = "Missing"
            target_lbl = str(ov.get("doctype") or ov.get("target") or "")
            lines.append(
                f"| `{_sanitize_md_inline(ov.get('hook_kind', ''))}` | "
                f"`{_sanitize_md_inline(target_lbl)}` | "
                f"`{_sanitize_md_inline(ov.get('override', ''))}` | "
                f"{len(base_ov)} | {super_cell} |"
            )
        lines.append("")

    if process_diff and (
        process_diff.get("added")
        or process_diff.get("removed")
        or process_diff.get("modified")
    ):
        lines.extend(["### Business Process Flow Changes", ""])
        affected = process_diff.get("affected_cycles") or []
        if affected:
            lines.append(
                f"**Affected Cycles:** {', '.join(f'`{_sanitize_md_inline(c)}`' for c in affected)}"
            )
            lines.append("")
        added = sorted(
            process_diff.get("added") or [],
            key=lambda x: (0 if x.get("is_custom_app") else 1, str(x.get("from", ""))),
        )
        removed = sorted(
            process_diff.get("removed") or [],
            key=lambda x: (0 if x.get("is_custom_app") else 1, str(x.get("from", ""))),
        )
        modified = process_diff.get("modified") or []
        if process_diff.get("dependency_scope_changed"):
            lines.append(
                "> *(Dependent `required_apps` changed in this PR; showing custom-app process "
                "changes to avoid base ERPNext/HRMS baseline noise.)*"
            )
            lines.append("")
        lines.append(
            f"- **Added Transitions:** {len(added)} | "
            f"**Removed:** {len(removed)} | **Modified:** {len(modified)}"
        )
        for item in added[:20]:
            src = _sanitize_md_inline(item.get("source", item.get("method", "")))
            lines.append(
                f"  - `[ADDED]` `{_sanitize_md_inline(item['from'])}` -> "
                f"`{_sanitize_md_inline(item['to'])}` ({item['kind']}, `{src}`)"
            )
        for item in removed[:15]:
            lines.append(
                f"  - `[REMOVED]` `{_sanitize_md_inline(item['from'])}` -> "
                f"`{_sanitize_md_inline(item['to'])}` ({item['kind']})"
            )
        lines.append("")

    cycles = (process_summary or {}).get("cycles") or []
    t_count = int((process_summary or {}).get("transition_count", 0) or 0)
    if cycles or t_count > 0:
        lines.extend(
            [
                "### Business Process Intelligence",
                "",
                f"**DocType Nodes:** {int(process_summary.get('node_count', 0))} | "
                f"**Static Transitions:** {t_count} | "
                f"**Discovered Cycles:** {len(cycles)}",
                "",
            ]
        )
        if cycles:
            lines.extend(
                [
                    "| Cycle | Title | Anchor | Kind | Members |",
                    "| :--- | :--- | :--- | :--- | :--- |",
                ]
            )
            for cyc in cycles[:15]:
                kind_lbl = "Emergent" if cyc.get("is_emergent") else "Standard"
                raw_members = cyc.get("members") or cyc.get("member_nodes") or []
                members = ", ".join(str(m) for m in raw_members[:8])
                if len(raw_members) > 8:
                    members += ", ..."
                anchor_lbl = str(cyc.get("anchor") or cyc.get("anchor_node") or "")
                lines.append(
                    f"| `{_sanitize_md_inline(cyc.get('cycle_id', ''))}` | "
                    f"{_sanitize_md_inline(cyc.get('title', ''))} | "
                    f"`{_sanitize_md_inline(anchor_lbl)}` | "
                    f"{kind_lbl} | {_sanitize_md_inline(members)} |"
                )
            lines.append("")

    if process_mermaid:
        mermaid_body = (
            process_mermaid.strip()
            if process_mermaid.lstrip().startswith("```")
            else f"```mermaid\n{process_mermaid.strip()}\n```"
        )
        lines.extend(
            [
                "<details>",
                "<summary>Show Business Process Flowchart (Mermaid)</summary>",
                "",
                mermaid_body,
                "",
                "</details>",
                "",
            ]
        )


def _append_schema_erd_markdown(
    lines: list[str],
    *,
    schema_summary: dict[str, Any],
    schema_erd: str,
    schema_module_erds: dict[str, str] | None = None,
) -> None:
    entity_count = int(schema_summary.get("entity_count", 0) or 0)
    if entity_count <= 0 and not schema_erd:
        return
    sources = ", ".join(str(s) for s in (schema_summary.get("sources_detected") or [])) or "static"
    rel_count = int(schema_summary.get("relation_count", 0) or 0)
    local_count = int(schema_summary.get("local_entity_count", entity_count) or 0)
    ext_count = int(schema_summary.get("external_entity_count", 0) or 0)
    lines.extend(
        [
            "### Schema & Entity-Relationship Diagram (ERD)",
            "",
            f"**Entities:** {entity_count} ({local_count} local, {ext_count} linked/external) | "
            f"**Relationships:** {rel_count} | **Sources:** `{_sanitize_md_inline(sources)}`",
            "",
        ]
    )
    custom_entities = schema_summary.get("custom_field_entities") or []
    if custom_entities:
        custom_str = ", ".join(f"`{_sanitize_md_inline(e)}`" for e in custom_entities[:25])
        if len(custom_entities) > 25:
            custom_str += f" *(+{len(custom_entities) - 25} more)*"
        lines.extend([f"**Extended via Custom Fields:** {custom_str}", ""])

    if schema_erd:
        erd_body = (
            schema_erd.strip()
            if schema_erd.lstrip().startswith("```")
            else f"```mermaid\n{schema_erd.strip()}\n```"
        )
        lines.extend(
            [
                "<details>",
                "<summary>Show Full-Stack Schema ERD (Mermaid)</summary>",
                "",
                erd_body,
                "",
                "</details>",
                "",
            ]
        )
    if schema_module_erds:
        for mod_name, mod_mermaid in list(schema_module_erds.items())[:12]:
            mod_body = (
                mod_mermaid.strip()
                if mod_mermaid.lstrip().startswith("```")
                else f"```mermaid\n{mod_mermaid.strip()}\n```"
            )
            mod_label = _sanitize_md_inline(mod_name)
            lines.extend(
                [
                    "<details>",
                    f"<summary>Show Module ERD: {mod_label} (Mermaid)</summary>",
                    "",
                    mod_body,
                    "",
                    "</details>",
                    "",
                ]
            )


def _append_business_flow_markdown(
    lines: list[str],
    *,
    business_flow_summary: dict[str, Any],
    business_flow_mermaid: str,
    frappe_lifecycle_mermaid: str,
    field_flow_mermaid: str = "",
    workflow_state_mermaids: dict[str, str] | None = None,
) -> None:
    dt_count = int(business_flow_summary.get("doctype_flow_count", 0) or 0)
    wf_count = int(business_flow_summary.get("workflow_count", 0) or 0)
    ep_count = int(business_flow_summary.get("service_entrypoint_count", 0) or 0)
    rule_count = int(business_flow_summary.get("extracted_logic_rule_count", 0) or 0)
    if (
        dt_count <= 0
        and wf_count <= 0
        and ep_count <= 0
        and not business_flow_mermaid
        and not frappe_lifecycle_mermaid
        and not field_flow_mermaid
    ):
        return

    lines.extend(["### Full Business Flow, Frappe Lifecycle & Logic", ""])
    if business_flow_summary.get("is_frappe"):
        hook_count = int(business_flow_summary.get("doc_event_doctype_count", 0) or 0)
        js_count = int(business_flow_summary.get("doctype_js_count", 0) or 0)
        api_count = int(business_flow_summary.get("whitelisted_api_count", 0) or 0)
        sched_count = int(business_flow_summary.get("scheduler_job_count", 0) or 0)
        fm_count = int(business_flow_summary.get("field_movement_count", 0) or 0)
        fo_count = int(business_flow_summary.get("field_override_count", 0) or 0)
        lines.extend(
            [
                f"**DocType Lifecycles:** {dt_count} | **Workflows:** {wf_count} | "
                f"**`doc_events` DocTypes:** {hook_count} | **Client JS:** {js_count} | "
                f"**Whitelisted APIs:** {api_count} | **Scheduler Jobs:** {sched_count} | "
                f"**Extracted Logic Rules:** {rule_count} | **Field Carries:** {fm_count} | "
                f"**Field Overrides:** {fo_count}",
                "",
            ]
        )
    else:
        lines.extend(
            [
                f"**Service Entrypoints:** {ep_count} | **Extracted Logic Rules:** {rule_count}",
                "",
            ]
        )

    for summary_lbl, diagram in (
        ("Show End-to-End Business Flow (Mermaid)", business_flow_mermaid),
        ("Show Frappe Execution & Hook Flow (Mermaid)", frappe_lifecycle_mermaid),
        ("Show Field-Level Data Flow Diagram (Mermaid)", field_flow_mermaid),
    ):
        if not diagram:
            continue
        body = (
            diagram.strip()
            if diagram.lstrip().startswith("```")
            else f"```mermaid\n{diagram.strip()}\n```"
        )
        lines.extend(
            [
                "<details>",
                f"<summary>{summary_lbl}</summary>",
                "",
                body,
                "",
                "</details>",
                "",
            ]
        )

    if workflow_state_mermaids:
        for wf_name, wf_diag in workflow_state_mermaids.items():
            wf_body = (
                wf_diag.strip()
                if wf_diag.lstrip().startswith("```")
                else f"```mermaid\n{wf_diag.strip()}\n```"
            )
            wf_label = _sanitize_md_inline(wf_name)
            lines.extend(
                [
                    "<details>",
                    f"<summary>Show Workflow State Machine: {wf_label} (Mermaid)</summary>",
                    "",
                    wf_body,
                    "",
                    "</details>",
                    "",
                ]
            )


def _collect_pr_schema_focus_entities(
    *,
    schema_graph: SchemaGraph,
    changed_files: list[str],
    dep_index: DependencyAppIndex | None,
    process_diff: dict[str, Any] | None = None,
) -> set[str]:
    """Identify schema entity names touched by a PR so ERDs focus on changed models + 1-hop."""
    focus: set[str] = set()
    changed_norm = {f.replace("\\", "/").lstrip("./") for f in changed_files}
    if dep_index is not None:
        for dt_meta in dep_index.doctypes.values():
            if (
                dt_meta.json_path in changed_norm
                or dt_meta.controller_rel_path in changed_norm
            ):
                focus.add(dt_meta.name)

    for rel in changed_norm:
        base_stem = Path(rel).stem.lower()
        for ent_name, ent in schema_graph.entities.items():
            if ent.source_file and ent.source_file.replace("\\", "/") == rel:
                focus.add(ent_name)
                continue
            ent_snake = re.sub(r"[^a-z0-9]+", "_", ent_name.lower()).strip("_")
            if base_stem and base_stem == ent_snake:
                focus.add(ent_name)

    if process_diff:
        for bucket in ("added", "removed", "modified"):
            for item in process_diff.get(bucket) or []:
                for k in ("from", "to"):
                    val = str(item.get(k) or "").strip()
                    if val and val in schema_graph.entities:
                        focus.add(val)
    return focus


def truncate_markdown_for_github(
    markdown: str,
    max_chars: int,
    *,
    full_artifact_note: str | None = None,
) -> str:
    """Cap Markdown length under GitHub's 65KB comment limit without broken tags or fences."""
    if max_chars <= 0 or len(markdown) <= max_chars:
        return markdown

    note = (
        f"\n\n> **Note:** Output capped at {max_chars} chars to fit GitHub's 65KB comment limit."
    )
    if full_artifact_note:
        note = f"{note} {full_artifact_note}"

    # Pass 1: collapse large optional blocks (<details> flowcharts/ERDs) first.
    trimmed = re.sub(
        r"\n<details>\s*\n<summary>Show (?:Business Process Flowchart"
        r"|Full-Stack Schema ERD|Module ERD:|End-to-End Business Flow"
        r"|Frappe Execution & Hook Flow|Workflow State Machine:).*?</details>\s*\n",
        "\n> *(Mermaid diagram omitted from summary comment due to GitHub comment size cap.)*\n\n",
        markdown,
        flags=re.DOTALL,
    )
    if len(trimmed) <= max_chars:
        return trimmed

    budget = max(500, max_chars - len(note) - 48)
    sliced = trimmed[:budget]
    nl = sliced.rfind("\n")
    if nl > budget // 2:
        sliced = sliced[:nl]

    # Balance any unclosed triple-backtick fences and HTML details blocks.
    if sliced.count("```") % 2 == 1:
        sliced += "\n```"
    open_details = sliced.count("<details>") - sliced.count("</details>")
    if open_details > 0:
        sliced += "\n</details>" * open_details

    return f"{sliced.rstrip()}{note}\n"


def _infer_local_bench_path(repo_root: Path) -> Path | None:
    """Detect sibling Frappe apps directory when running locally inside a bench."""
    for parent in (repo_root.parent, repo_root.parent / "apps"):
        if not parent.is_dir():
            continue
        for child in parent.iterdir():
            if child == repo_root or not child.is_dir():
                continue
            if (child / child.name / "hooks.py").is_file() or (child / "hooks.py").is_file():
                return parent
    return None


def _resolve_frappe_analysis_context(
    root: Path,
    *,
    bench_path: str | Path | None = None,
    dep_apps: list[str | Path] | None = None,
    deps_map: dict[str, str | Path] | None = None,
    fetch_deps: bool = False,
) -> tuple[DependencyAppIndex | None, ProcessGraph | None, list[dict[str, Any]]]:
    b_path = Path(bench_path).expanduser() if bench_path else None
    d_apps = [Path(p).expanduser() for p in dep_apps] if dep_apps else None
    d_map = {str(k): Path(v).expanduser() for k, v in deps_map.items()} if deps_map else None
    dep_index = resolve_frappe_dependencies(
        root,
        bench_path=b_path,
        dep_apps=d_apps,
        deps_map=d_map,
        fetch_deps=fetch_deps,
    )
    if not dep_index.apps and not dep_index.hooks_by_app and not dep_index.doctypes:
        return None, None, []
    proc_graph = extract_frappe_process_graph(root, dep_index=dep_index)
    overrides = inspect_cross_app_overrides_data(dep_index)
    return dep_index, proc_graph, overrides


def _merge_cross_app_ground_truth(
    dep_index: DependencyAppIndex | None,
    overrides: list[dict[str, Any]],
    file_lines: dict[str, int],
    symbols: set[str],
) -> None:
    if dep_index is None:
        return
    for ov in overrides:
        for m in ov.get("methods") or ():
            sym = str(m.get("method", "") or "")
            if sym:
                symbols.add(sym)
            base_file = str(m.get("base_file", "") or "")
            base_app = str(m.get("base_app", "") or "")
            if base_file and base_app:
                app = dep_index.get_app(base_app)
                if app is not None:
                    fpath = Path(app.root) / base_file
                    if fpath.is_file():
                        try:
                            txt = fpath.read_text(encoding="utf-8", errors="ignore")
                            cnt = len(txt.splitlines())
                            if cnt > 0:
                                file_lines[base_file] = max(file_lines.get(base_file, 1), cnt)
                        except OSError:
                            pass


def parse_unified_diff(diff_text: str) -> dict[str, list[tuple[int, int]]]:
    """Parse unified diff text into {relative_file_path: [(start_line, end_line), ...]}."""
    changed: dict[str, list[tuple[int, int]]] = {}
    current_file: str | None = None
    for raw_line in diff_text.splitlines():
        file_match = _DIFF_FILE_RE.match(raw_line)
        if file_match:
            current_file = file_match.group(1)
            changed.setdefault(current_file, [])
            continue
        if raw_line.startswith("+++ "):
            current_file = None
            continue
        if current_file is None:
            continue
        hunk_match = _DIFF_HUNK_RE.match(raw_line)
        if hunk_match:
            start = int(hunk_match.group(1))
            raw_count = hunk_match.group(2)
            count = int(raw_count) if raw_count is not None else 1
            if count == 0:
                if start <= 0:
                    changed[current_file].append((1, 1))
                else:
                    changed[current_file].append((start, start + 1))
            else:
                end = start + count - 1
                changed[current_file].append((start, end))
    return changed


def _parse_deleted_files(diff_text: str) -> set[str]:
    """Return relative file paths removed in diff_text (`--- a/<p>` then `+++ /dev/null`)."""
    deleted: set[str] = set()
    pending_old: str | None = None
    for raw_line in diff_text.splitlines():
        old_m = _DIFF_OLD_FILE_RE.match(raw_line)
        if old_m:
            pending_old = old_m.group(1)
            continue
        if raw_line == "+++ /dev/null" and pending_old is not None:
            deleted.add(pending_old)
        pending_old = None
    return deleted


def _rel_path(full_path: str, root: Path) -> str:
    try:
        return str(Path(full_path).resolve().relative_to(root.resolve()))
    except ValueError:
        return full_path


def _container_scope(scope_header: str) -> str:
    """Keep enclosing scope lines from scope_header, ignoring volatile imports/includes."""
    import_prefixes = ("import ", "from ", "#include", "use ", "using ")
    kept = [
        s
        for line in scope_header.splitlines()
        if (s := line.strip()) and not s.startswith(import_prefixes)
    ]
    return "\n".join(kept)


def _index_units_by_key(
    pipeline: CodeIndexPipeline, root: Path
) -> dict[tuple[str, str, str], UnifiedCodeUnit]:
    mapping: dict[tuple[str, str, str], UnifiedCodeUnit] = {}
    counts: dict[tuple[str, str, str], int] = {}
    ordered = sorted(
        pipeline.store.units.values(),
        key=lambda u: (_rel_path(u.ast_chunk.file_path, root), u.ast_chunk.line_start),
    )
    for unit in ordered:
        rel = _rel_path(unit.ast_chunk.file_path, root)
        sym = unit.ast_chunk.symbol_name
        if not sym or unit.ast_chunk.node_kind in _CONTAINER_NODE_TYPES:
            continue
        scope = _container_scope(unit.ast_chunk.scope_header)
        base_key = (rel, scope, sym)
        idx = counts.get(base_key, 0)
        counts[base_key] = idx + 1
        key = base_key if idx == 0 else (rel, scope, f"{sym}#{idx}")
        mapping[key] = unit
    return mapping


_NON_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".o",
        ".a",
        ".so",
        ".dylib",
        ".dll",
        ".exe",
        ".bin",
        ".pyc",
        ".pyo",
        ".sqlite",
        ".db",
        ".woff",
        ".woff2",
        ".ttf",
    }
)
_FRAPPE_INVENTORY_SCOPES: tuple[str, ...] = ("DocType", "Python Endpoint (Guest)")
_FRAPPE_FINDING_CATEGORIES: frozenset[str] = frozenset(
    {
        "GUEST_PERMISSION",
        "GUEST_PRIVILEGE_ESCALATION",
        "PERMISSION_BYPASS",
        "PERMISSION_HOOK",
    }
)


def _detect_frappe_context(
    pipe: CodeIndexPipeline,
    root: Path,
    inventory: list[dict[str, Any]],
    findings: list[ReviewFinding],
    extra_files: list[str] | None = None,
) -> bool:
    """Return True if repository units, audit outputs, or files use Frappe patterns."""
    if any(
        any(str(item.get("role_or_scope", "")).startswith(p) for p in _FRAPPE_INVENTORY_SCOPES)
        for item in inventory
    ):
        return True
    if any(f.category in _FRAPPE_FINDING_CATEGORIES for f in findings):
        return True
    if any(Path(fp).name == "hooks.py" for fp in (extra_files or ())):
        return True
    for unit in pipe.store.units.values():
        ast = unit.ast_chunk
        if Path(ast.file_path).name == "hooks.py":
            return True
        if (
            "frappe." in ast.source_text
            or "@frappe." in ast.source_text
            or bool(
                re.search(
                    r"^\s*(?:import|from)\s+frappe\b",
                    ast.source_text,
                    flags=re.MULTILINE,
                )
            )
        ):
            return True
    for fpath in _iter_repo_files(root, include_dot_github=True):
        if fpath.name == "hooks.py":
            return True
    return False


def _collect_ground_truth(
    pipe: CodeIndexPipeline,
    root: Path,
    extra_items: list[dict[str, Any]] | None = None,
    extra_files: list[str] | None = None,
) -> tuple[dict[str, int], set[str]]:
    """Build exact file-line bounds and symbol names across repo files, units, and audit items."""
    file_lines: dict[str, int] = {}
    symbols: set[str] = set()
    abs_seen: dict[str, Path] = {}

    for unit in pipe.store.units.values():
        ast = unit.ast_chunk
        rel = _rel_path(ast.file_path, root)
        abs_seen.setdefault(rel, Path(ast.file_path))
        file_lines[rel] = max(file_lines.get(rel, 1), ast.line_end)
        if ast.symbol_name:
            symbols.add(ast.symbol_name)

    for fpath in _iter_repo_files(root, include_dot_github=True):
        if fpath.suffix.lower() in _NON_TEXT_EXTENSIONS:
            continue
        rel = _auditor_rel_path(fpath, root)
        abs_seen.setdefault(rel, fpath)

    for rel in extra_files or ():
        if rel:
            cand = (root / rel).resolve()
            if cand.is_file():
                abs_seen.setdefault(rel, cand)

    for item in extra_items or ():
        rel = str(item.get("file_path", ""))
        if rel:
            line = int(item.get("line", 1))
            file_lines[rel] = max(file_lines.get(rel, 1), line)
            cand = (root / rel).resolve()
            if cand.is_file():
                abs_seen.setdefault(rel, cand)
        sym = str(item.get("symbol_name", ""))
        if sym:
            symbols.add(sym)

    for rel, fpath in abs_seen.items():
        if fpath.suffix.lower() in _NON_TEXT_EXTENSIONS:
            continue
        try:
            n_lines = len(fpath.read_text(encoding="utf-8", errors="ignore").splitlines())
            if n_lines > 0:
                file_lines[rel] = max(file_lines.get(rel, 1), n_lines)
        except OSError:
            pass

    return file_lines, symbols


def _first_hunk_line(ast: ASTChunkNode, hunks: list[tuple[int, int]]) -> int:
    """Return a line inside both the AST chunk and diff hunks for GitHub inline comments."""
    for h_start, h_end in hunks:
        if h_end >= ast.line_start and h_start <= ast.line_end:
            return max(ast.line_start, min(h_start, ast.line_end))
    return ast.line_start


def _compute_function_ir_equivalence(
    base_unit: UnifiedCodeUnit | None,
    head_unit: UnifiedCodeUnit,
) -> tuple[float | None, bool]:
    """Compare lowered LLVM IR vectors, edges, and binary basic blocks for NFC equivalence."""
    if not (
        base_unit is not None
        and base_unit.ir_status == IRStatus.OK
        and head_unit.ir_status == IRStatus.OK
        and base_unit.ir_graph is not None
        and head_unit.ir_graph is not None
    ):
        return None, False

    v_base = compute_wl_ir_vector(base_unit.ir_graph)
    v_head = compute_wl_ir_vector(head_unit.ir_graph)
    ir_sim = round(cosine_similarity(v_base, v_head), 4)
    base_edges = sorted((e.flow_type, e.position) for e in base_unit.ir_graph.edges)
    head_edges = sorted((e.flow_type, e.position) for e in head_unit.ir_graph.edges)
    has_base_bin = bool(base_unit.binary_blocks)
    has_head_bin = bool(head_unit.binary_blocks)
    if has_base_bin != has_head_bin:
        bin_match = False
    elif has_base_bin and has_head_bin:
        bin_match = [b.normalized_instructions for b in base_unit.binary_blocks] == [
            b.normalized_instructions for b in head_unit.binary_blocks
        ]
    else:
        bin_match = True
    nfc_verified = (
        ir_sim >= 0.99
        and base_unit.ir_graph.canonical_tokens == head_unit.ir_graph.canonical_tokens
        and base_edges == head_edges
        and bin_match
    )
    return ir_sim, nfc_verified


def _collect_deleted_function_blast_findings(
    base_units: dict[tuple[str, str, str], UnifiedCodeUnit],
    head_units: dict[tuple[str, str, str], UnifiedCodeUnit],
    base_pipe: CodeIndexPipeline,
    deleted_files: set[str],
    changed_hunks: dict[str, list[tuple[int, int]]],
) -> list[ReviewFinding]:
    """Flag functions removed in the PR that had downstream callers in the base CPG."""
    findings: list[ReviewFinding] = []
    for (rel_file, scope_hdr, sym_key), base_unit in sorted(base_units.items()):
        if (rel_file, scope_hdr, sym_key) in head_units:
            continue
        if rel_file not in deleted_files and rel_file not in changed_hunks:
            continue
        b_ast = base_unit.ast_chunk
        if b_ast.node_kind in _CONTAINER_NODE_TYPES or base_unit.scip_symbol is None:
            continue
        base_slices = base_pipe.cpg.k_hop_slice(
            base_unit.scip_symbol.symbol_uri,
            max_hops=2,
            edge_kinds=frozenset({CPGEdgeKind.CALLS}),
            direction="backward",
        )
        base_callers = sorted({str(s["source"]) for s in base_slices})
        if base_callers:
            sym_name = b_ast.symbol_name or sym_key
            findings.append(
                ReviewFinding(
                    severity="HIGH",
                    category="BLAST_RADIUS",
                    file_path=rel_file,
                    line=b_ast.line_start,
                    symbol_name=sym_name,
                    message=(
                        f"Deleted function had {len(base_callers)} downstream caller(s) "
                        "in base CPG."
                    ),
                    side="LEFT",
                )
            )
    return findings


def analyze_pr_directories(
    base_dir: Path,
    head_dir: Path,
    diff_text: str,
    base_ref: str = "base",
    head_ref: str = "head",
    compile_commands_path: Path | None = None,
    head_compile_commands_path: Path | None = None,
    *,
    bench_path: str | Path | None = None,
    dep_apps: list[str | Path] | None = None,
    deps_map: dict[str, str | Path] | None = None,
    fetch_deps: bool = False,
    skills_dirs: list[str | Path] | None = None,
) -> PRReviewReport:
    """Compare base_dir vs head_dir across all 4 layers for files/lines touched in diff_text."""
    changed_hunks = parse_unified_diff(diff_text)
    deleted_files = _parse_deleted_files(diff_text)

    base_pipe = CodeIndexPipeline()
    base_pipe.index_workspace(base_dir, compile_commands_path=compile_commands_path)
    base_units = _index_units_by_key(base_pipe, base_dir)

    head_pipe = CodeIndexPipeline()
    head_pipe.index_workspace(
        head_dir,
        compile_commands_path=head_compile_commands_path or compile_commands_path,
    )
    head_units = _index_units_by_key(head_pipe, head_dir)

    deltas: list[FunctionDelta] = []
    modified_sources: list[dict[str, Any]] = []
    findings: list[ReviewFinding] = []
    pr_connected: list[dict[str, Any]] = []
    seen_pr_conn: set[tuple[str, str]] = set()
    has_native_lowering = False

    for (rel_file, scope_hdr, sym_key), head_unit in sorted(head_units.items()):
        hunks = changed_hunks.get(rel_file)
        if hunks is None:
            continue
        ast = head_unit.ast_chunk
        if not any(h_end >= ast.line_start and h_start <= ast.line_end for h_start, h_end in hunks):
            continue

        sym_name = ast.symbol_name or sym_key
        comment_line = _first_hunk_line(ast, hunks)
        base_unit = base_units.get((rel_file, scope_hdr, sym_key))
        c_before = base_unit.ast_chunk.cyclomatic_complexity if base_unit else None
        c_after = ast.cyclomatic_complexity

        if ast.language in (Language.C, Language.CPP, Language.RUST) and (
            head_unit.ir_status == IRStatus.OK
            or (base_unit is not None and base_unit.ir_status == IRStatus.OK)
        ):
            has_native_lowering = True

        ir_sim, nfc_verified = _compute_function_ir_equivalence(base_unit, head_unit)

        bb_before = len(base_unit.binary_blocks) if base_unit else None
        bb_after = len(head_unit.binary_blocks)

        callers: list[str] = []
        if head_unit.scip_symbol is not None:
            slices = head_pipe.cpg.k_hop_slice(
                head_unit.scip_symbol.symbol_uri,
                max_hops=2,
                edge_kinds=frozenset({CPGEdgeKind.CALLS}),
                direction="backward",
            )
            callers = sorted({str(s["source"]) for s in slices})

        clones_raw = head_pipe.store.find_clones(
            head_unit.unit_id, modality="ir_structural", threshold=0.92, top_k=3
        )
        if not clones_raw:
            clones_raw = head_pipe.store.find_clones(
                head_unit.unit_id, modality="ast_dense", threshold=0.92, top_k=3
            )
        clone_names = [
            f"{head_pipe.store.units[cid].ast_chunk.symbol_name} ({score:.2f})"
            for cid, score in clones_raw
            if cid in head_pipe.store.units
            and head_pipe.store.units[cid].ast_chunk.symbol_name != sym_name
        ]

        deltas.append(
            FunctionDelta(
                file_path=rel_file,
                symbol_name=sym_name,
                line_start=ast.line_start,
                line_end=ast.line_end,
                complexity_before=c_before,
                complexity_after=c_after,
                ir_similarity=ir_sim,
                binary_blocks_before=bb_before,
                binary_blocks_after=bb_after,
                nfc_verified=nfc_verified,
                blast_radius_callers=callers,
                semantic_clones=clone_names,
            )
        )

        if nfc_verified:
            findings.append(
                ReviewFinding(
                    severity="INFO",
                    category="NFC_VERIFIED",
                    file_path=rel_file,
                    line=comment_line,
                    symbol_name=sym_name,
                    message=(
                        f"LLVM IR equivalence verified (similarity={ir_sim:.4f}): "
                        "refactor produces identical lowered SSA IR."
                    ),
                )
            )
        if c_before is not None and c_after - c_before >= 3:
            findings.append(
                ReviewFinding(
                    severity="MEDIUM",
                    category="COMPLEXITY_SPIKE",
                    file_path=rel_file,
                    line=comment_line,
                    symbol_name=sym_name,
                    message=f"Cyclomatic complexity jumped from {c_before} to {c_after}.",
                )
            )
        if bb_before is not None and bb_after > bb_before:
            findings.append(
                ReviewFinding(
                    severity="MEDIUM",
                    category="LOWERING_REGRESSION",
                    file_path=rel_file,
                    line=comment_line,
                    symbol_name=sym_name,
                    message=(
                        f"Compiled machine-code basic blocks increased from {bb_before} "
                        f"to {bb_after} (possible lost branchless lowering)."
                    ),
                )
            )
        if callers:
            findings.append(
                ReviewFinding(
                    severity="HIGH" if len(callers) >= 3 else "INFO",
                    category="BLAST_RADIUS",
                    file_path=rel_file,
                    line=comment_line,
                    symbol_name=sym_name,
                    message=f"Modified function has {len(callers)} downstream caller(s) in CPG.",
                )
            )
        if clone_names:
            findings.append(
                ReviewFinding(
                    severity="MEDIUM",
                    category="CLONE",
                    file_path=rel_file,
                    line=comment_line,
                    symbol_name=sym_name,
                    message=f"Potential semantic clone(s) detected: {', '.join(clone_names)}.",
                )
            )

        fn_connected = _collect_connected_sources(head_pipe, head_unit, head_dir)
        modified_sources.append(
            {
                "symbol_name": sym_name,
                "file_path": rel_file,
                "line_start": ast.line_start,
                "line_end": ast.line_end,
                "complexity": c_after,
                "nfc_verified": nfc_verified,
                "source_text": ast.source_text,
                "connected_sources": fn_connected,
            }
        )
        for conn in fn_connected:
            key = (str(conn["file_path"]), str(conn["symbol_name"]))
            if key not in seen_pr_conn:
                seen_pr_conn.add(key)
                pr_connected.append({**conn, "for_symbol": sym_name})

    findings.extend(
        _collect_deleted_function_blast_findings(
            base_units, head_units, base_pipe, deleted_files, changed_hunks
        )
    )

    base_dep_index, base_proc_graph, _ = _resolve_frappe_analysis_context(
        base_dir,
        bench_path=bench_path,
        dep_apps=dep_apps,
        deps_map=deps_map,
        fetch_deps=fetch_deps,
    )
    head_dep_index, head_proc_graph, cross_app_overrides = _resolve_frappe_analysis_context(
        head_dir,
        bench_path=bench_path,
        dep_apps=dep_apps,
        deps_map=deps_map,
        fetch_deps=fetch_deps,
    )

    # Audit base vs head permissions & security risks so PR catches new Guest/bypass issues.
    base_perm_res = audit_repository_permissions_and_security(
        base_dir,
        base_pipe.store.units.values(),
        base_pipe.cpg,
        base_pipe.symbol_to_unit,
        dep_index=base_dep_index,
        process_graph=base_proc_graph,
    )
    head_perm_res = audit_repository_permissions_and_security(
        head_dir,
        head_pipe.store.units.values(),
        head_pipe.cpg,
        head_pipe.symbol_to_unit,
        dep_index=head_dep_index,
        process_graph=head_proc_graph,
    )
    base_perm_keys = {
        (f["category"], f["file_path"], f["symbol_name"], f["message"])
        for f in base_perm_res.findings
    }
    pr_perm_inv = [
        item
        for item in head_perm_res.inventory
        if item["file_path"] in changed_hunks or item.get("severity") == "HIGH"
    ]
    new_global_risk_cats = frozenset(
        {
            "GUEST_PRIVILEGE_ESCALATION",
            "BROKEN_HOOK_PATH",
            "HOOK_SIGNATURE_MISMATCH",
            "OVERRIDE_MISSING_SUPER",
        }
    )
    for item in head_perm_res.findings:
        perm_key = (item["category"], item["file_path"], item["symbol_name"], item["message"])
        is_new_global = item["category"] in new_global_risk_cats or (
            item["category"] == "DEAD_CODE" and "0 incoming CPG callers" in item["message"]
        )
        if (item["file_path"] in changed_hunks or is_new_global) and (
            perm_key not in base_perm_keys
        ):
            findings.append(ReviewFinding(**item))

    proc_diff_dict: dict[str, Any] = {}
    if base_proc_graph is not None and head_proc_graph is not None:
        dep_scope_changed = set(base_proc_graph.dependency_app_names) != set(
            head_proc_graph.dependency_app_names
        )
        proc_diff = diff_process_graphs(base_proc_graph, head_proc_graph)
        if dep_scope_changed:
            proc_diff.added_transitions = [
                t for t in proc_diff.added_transitions if t.is_custom_app
            ]
            proc_diff.removed_transitions = [
                t for t in proc_diff.removed_transitions if t.is_custom_app
            ]
        if proc_diff.has_changes or dep_scope_changed:
            proc_diff_dict = proc_diff.to_dict()
            if dep_scope_changed:
                proc_diff_dict["dependency_scope_changed"] = True
    proc_summary = (
        head_proc_graph.to_summary_dict()
        if head_proc_graph is not None and head_proc_graph.transitions
        else {}
    )
    proc_mermaid = (
        head_proc_graph.to_mermaid()
        if head_proc_graph is not None and head_proc_graph.transitions
        else ""
    )
    dep_apps_summary = (
        head_dep_index.to_metadata_summary() if head_dep_index is not None else []
    )

    def _wp_sig(wp: dict[str, Any]) -> tuple[Any, Any, Any, Any]:
        return (
            wp.get("source_file"),
            wp.get("source_symbol"),
            wp.get("sink_file"),
            wp.get("sink_symbol"),
        )

    base_wp_sigs = {_wp_sig(wp) for wp in base_perm_res.witness_paths}
    pr_witness_paths = [
        wp for wp in head_perm_res.witness_paths if _wp_sig(wp) not in base_wp_sigs
    ]
    pr_helper_keys = {
        (str(step.get("file_path", "")), str(step.get("symbol_name", "")))
        for wp in pr_witness_paths
        for step in (wp.get("steps") or [])[1:-1]
    }
    pr_candidate_helpers = [
        h
        for h in head_perm_res.candidate_helpers
        if (str(h.get("file_path", "")), str(h.get("symbol_name", ""))) in pr_helper_keys
    ]

    indexed_file_lines, indexed_symbols = _collect_ground_truth(
        head_pipe,
        head_dir,
        pr_perm_inv + [f.model_dump() for f in findings],
        extra_files=list(changed_hunks.keys()),
    )
    _merge_cross_app_ground_truth(
        head_dep_index, cross_app_overrides, indexed_file_lines, indexed_symbols
    )
    has_frappe_context = _detect_frappe_context(
        head_pipe,
        head_dir,
        pr_perm_inv,
        findings,
        extra_files=list(changed_hunks.keys()),
    ) or bool(head_dep_index and (head_dep_index.hooks_by_app or head_dep_index.doctypes))

    resolved_skill_dirs = [str(Path(p).expanduser()) for p in (skills_dirs or ())]
    skill_sel = build_skills_context(
        "pr",
        has_frappe=has_frappe_context,
        file_paths=list(changed_hunks.keys()) + [f.file_path for f in findings],
        code_context="\n".join(str(m.get("source_text", "")) for m in modified_sources)
        + "\n"
        + diff_text,
        finding_categories=[f.category for f in findings],
        budget_chars=None,
        repo_root=head_dir,
        extra_skills_dirs=resolved_skill_dirs,
    )

    schema_graph: SchemaGraph = extract_schema_graph(head_dir, dep_index=head_dep_index)
    focus_entities = _collect_pr_schema_focus_entities(
        schema_graph=schema_graph,
        changed_files=list(changed_hunks.keys()),
        dep_index=head_dep_index,
        process_diff=proc_diff_dict,
    )
    schema_summary = schema_graph.to_summary_dict()
    schema_erd = schema_graph.to_mermaid(
        focus_entities=focus_entities or None,
        include_1hop=True,
        max_entities=60,
    )
    schema_module_erds = (
        schema_graph.to_module_mermaids()
        if len(schema_graph.entities) > 60
        else {}
    )
    schema_full_mmd = schema_graph.to_full_mmd(focus_entities=focus_entities or None)
    schema_prompt_summary = schema_graph.to_prompt_summary(
        focus_entities=focus_entities or None
    )

    bf_report: BusinessFlowReport = extract_business_flow(
        head_dir,
        dep_index=head_dep_index,
        process_graph=head_proc_graph,
        schema_graph=schema_graph,
    )
    bf_summary = bf_report.to_summary_dict()
    bf_mermaid = bf_report.to_business_flowchart_mermaid()
    bf_lifecycle_mermaid = bf_report.to_frappe_lifecycle_mermaid()
    bf_field_mermaid = bf_report.to_field_flow_mermaid()
    bf_wf_mermaids = bf_report.to_workflow_state_mermaids()
    bf_full_md = bf_report.to_full_markdown()
    bf_html = bf_report.to_interactive_html()
    bf_swim_svg = bf_report.to_swimlane_svg()
    bf_prompt_summary = bf_report.to_prompt_summary(focus_files=list(changed_hunks.keys()))
    _merge_functional_breakage_findings(
        findings,
        bf_report,
        changed_files=set(changed_hunks.keys()),
    )

    return PRReviewReport(
        base_ref=base_ref,
        head_ref=head_ref,
        has_native_lowering=has_native_lowering,
        has_frappe_context=has_frappe_context,
        changed_functions=deltas,
        modified_sources=modified_sources,
        connected_sources=pr_connected,
        permission_inventory=pr_perm_inv,
        witness_paths=pr_witness_paths,
        candidate_helpers=pr_candidate_helpers,
        dependency_apps=dep_apps_summary,
        cross_app_overrides=cross_app_overrides,
        process_summary=proc_summary,
        process_diff=proc_diff_dict,
        process_mermaid=proc_mermaid,
        schema_summary=schema_summary,
        schema_erd=schema_erd,
        schema_module_erds=schema_module_erds,
        schema_full_mmd=schema_full_mmd,
        schema_prompt_summary=schema_prompt_summary,
        business_flow_summary=bf_summary,
        business_flow_mermaid=bf_mermaid,
        frappe_lifecycle_mermaid=bf_lifecycle_mermaid,
        field_flow_mermaid=bf_field_mermaid,
        workflow_state_mermaids=bf_wf_mermaids,
        business_flow_full_md=bf_full_md,
        business_flow_html=bf_html,
        business_flow_swimlane_svg=bf_swim_svg,
        business_flow_prompt_summary=bf_prompt_summary,
        active_skills=list(skill_sel.skills_used),
        findings=findings,
        changed_hunks=changed_hunks,
        indexed_file_lines=indexed_file_lines,
        indexed_symbols=indexed_symbols,
        repo_root_hint=str(head_dir),
        skills_dirs_config=resolved_skill_dirs,
    )


def _merge_functional_breakage_findings(
    findings: list[ReviewFinding],
    bf_report: BusinessFlowReport,
    *,
    changed_files: set[str] | None = None,
) -> None:
    """Append deduplicated HIGH/MEDIUM static functional breakages to ReviewFindings."""
    hook_dups = frozenset({"BROKEN_HOOK_PATH", "HOOK_SIGNATURE_MISMATCH", "OVERRIDE_MISSING_SUPER"})
    existing_keys = {(f.category, f.file_path, f.line, f.symbol_name) for f in findings}
    fallback_file = next(iter(bf_report.hooks_overview.get("hooks_files") or ()), "hooks.py")
    if bf_report.rbac_model and bf_report.rbac_model.custom_matrix_files:
        rbac_fallback = bf_report.rbac_model.custom_matrix_files[0]
    else:
        rbac_fallback = str(fallback_file)

    for b in bf_report.functional_breakages:
        if b.severity not in ("HIGH", "MEDIUM") or b.code in hook_dups:
            continue
        if changed_files is not None and b.file_path and b.file_path not in changed_files:
            continue
        fpath = b.file_path or (
            rbac_fallback if b.category == "Workflow & RBAC" else str(fallback_file)
        )
        sym = b.symbol or b.doctype or b.code
        line_no = max(1, int(b.line or 1))
        key = (b.code, fpath, line_no, sym)
        if key in existing_keys:
            continue
        existing_keys.add(key)
        fix_hint = f" Fix: {b.remediation}" if b.remediation else ""
        findings.append(
            ReviewFinding(
                severity=b.severity,
                category=b.code,
                file_path=fpath,
                line=line_no,
                symbol_name=sym,
                message=f"[{b.category}] {b.summary}{fix_hint}",
            )
        )


def resolve_merge_base(repo: Path, base_ref: str, head_ref: str) -> str:
    """Resolve the merge-base of base_ref and head_ref, falling back to base_ref."""
    base_ref = validate_git_ref(base_ref)
    head_ref = validate_git_ref(head_ref)
    proc = subprocess.run(
        ["git", "-C", str(repo), "merge-base", base_ref, head_ref],
        shell=False,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    logger.warning(
        "git merge-base failed for %s..%s (rc=%d); falling back to %s",
        base_ref,
        head_ref,
        proc.returncode,
        base_ref,
    )
    return base_ref


def _remap_compile_commands(
    cc_path: Path | None, repo_root: Path, worktree_root: Path, out_path: Path
) -> Path | None:
    """Rewrite compile_commands.json paths from repo_root to worktree_root."""
    if cc_path is None or not cc_path.exists():
        return None
    try:
        entries = json.loads(cc_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    repo_str = str(repo_root.resolve())
    wt_str = str(worktree_root.resolve())
    remapped: list[dict[str, Any]] = []
    for entry in entries:
        copy = dict(entry)
        for key in ("file", "directory"):
            if isinstance(copy.get(key), str):
                copy[key] = copy[key].replace(repo_str, wt_str)
        if isinstance(copy.get("arguments"), list):
            copy["arguments"] = [
                str(a).replace(repo_str, wt_str) for a in copy["arguments"]
            ]
        if isinstance(copy.get("command"), str):
            copy["command"] = copy["command"].replace(repo_str, wt_str)
        remapped.append(copy)
    out_path.write_text(json.dumps(remapped), encoding="utf-8")
    return out_path


def analyze_git_pr(
    repo_path: str | Path,
    base_ref: str = "HEAD~1",
    head_ref: str = "HEAD",
    compile_commands_path: str | Path | None = None,
    *,
    bench_path: str | Path | None = None,
    dep_apps: list[str | Path] | None = None,
    deps_map: dict[str, str | Path] | None = None,
    fetch_deps: bool = False,
    skills_dirs: list[str | Path] | None = None,
) -> PRReviewReport:
    """Run base-vs-head 4-layer PR analysis using isolated git worktrees."""
    base_ref = validate_git_ref(base_ref)
    head_ref = validate_git_ref(head_ref)
    repo = Path(repo_path).resolve()
    effective_bench = (
        bench_path
        if bench_path is not None
        else (_infer_local_bench_path(repo) if not dep_apps and not deps_map else None)
    )
    effective_base = resolve_merge_base(repo, base_ref, head_ref)
    diff_proc = subprocess.run(
        ["git", "-C", str(repo), "diff", "-U0", effective_base, head_ref],
        shell=False,
        capture_output=True,
        text=True,
        check=True,
    )
    cc_path = Path(compile_commands_path).resolve() if compile_commands_path else None

    with tempfile.TemporaryDirectory(prefix="astraea-pr-") as tmp_root:
        tmp_dir = Path(tmp_root)
        base_wt = tmp_dir / "base"
        head_wt = tmp_dir / "head"
        added_worktrees: list[Path] = []
        try:
            for wt_path, ref in ((base_wt, effective_base), (head_wt, head_ref)):
                subprocess.run(
                    ["git", "-C", str(repo), "worktree", "add", "--detach", str(wt_path), ref],
                    shell=False,
                    capture_output=True,
                    check=True,
                )
                added_worktrees.append(wt_path)
            base_cc = _remap_compile_commands(cc_path, repo, base_wt, tmp_dir / "cc_base.json")
            head_cc = _remap_compile_commands(cc_path, repo, head_wt, tmp_dir / "cc_head.json")
            report = analyze_pr_directories(
                base_dir=base_wt,
                head_dir=head_wt,
                diff_text=diff_proc.stdout,
                base_ref=base_ref,
                head_ref=head_ref,
                compile_commands_path=base_cc,
                head_compile_commands_path=head_cc,
                bench_path=effective_bench,
                dep_apps=dep_apps,
                deps_map=deps_map,
                fetch_deps=fetch_deps,
                skills_dirs=skills_dirs,
            )
            # Point prompt-time skill lookup at the persistent clone after temp worktrees close.
            report.repo_root_hint = str(repo)
            return report
        finally:
            for wt_path in added_worktrees:
                subprocess.run(
                    ["git", "-C", str(repo), "worktree", "remove", "--force", str(wt_path)],
                    shell=False,
                    capture_output=True,
                )


def _cluster_clones(clone_pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group pairwise clones into connected-component clusters."""
    adj: dict[str, list[tuple[str, float]]] = {}
    for pair in clone_pairs:
        src = str(pair["source"])
        dst = str(pair["target"])
        sim = float(pair["similarity"])
        adj.setdefault(src, []).append((dst, sim))
        adj.setdefault(dst, []).append((src, sim))

    visited: set[str] = set()
    clusters: list[dict[str, Any]] = []
    for node in sorted(adj):
        if node in visited:
            continue
        comp: list[str] = []
        sims: list[float] = []
        queue: deque[str] = deque([node])
        visited.add(node)
        while queue:
            curr = queue.popleft()
            comp.append(curr)
            for nxt, sim in adj.get(curr, []):
                sims.append(sim)
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        if len(comp) >= 2:
            avg_sim = round(sum(sims) / len(sims), 4) if sims else 1.0
            clusters.append(
                {
                    "members": sorted(comp),
                    "min_similarity": min(sims) if sims else 1.0,
                    "max_similarity": max(sims) if sims else 1.0,
                    "avg_similarity": avg_sim,
                }
            )
    clusters.sort(key=lambda c: len(c["members"]), reverse=True)
    return clusters


def _compute_baseline_delta(
    hotspots: list[dict[str, Any]],
    baseline_path: str | Path | None,
) -> dict[str, Any]:
    """Compare current hotspots against a prior baseline snapshot JSON."""
    if baseline_path is None:
        return {}
    path = Path(baseline_path)
    if not path.exists():
        return {}
    try:
        prev_data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load baseline JSON from %s: %s", path, exc)
        return {"baseline_error": str(exc)}

    prev_hotspots: dict[str, int] = {
        str(k): int(v) for k, v in (prev_data.get("hotspots") or {}).items()
    }
    curr_hotspots: dict[str, int] = {
        f"{h['file_path']}::{h['symbol_name']}": int(h["complexity"]) for h in hotspots
    }
    new_h = [
        {"key": k, "complexity": cc}
        for k, cc in curr_hotspots.items()
        if k not in prev_hotspots
    ]
    worsened = [
        {"key": k, "before": prev_hotspots[k], "after": cc}
        for k, cc in curr_hotspots.items()
        if k in prev_hotspots and cc > prev_hotspots[k]
    ]
    resolved = [k for k in prev_hotspots if k not in curr_hotspots]
    return {
        "new_hotspots": new_h,
        "worsened_hotspots": worsened,
        "resolved_hotspots": resolved,
    }


def analyze_repository(
    repo_path: str | Path,
    compile_commands_path: str | Path | None = None,
    complexity_threshold: int = 15,
    clone_threshold: float = 0.94,
    baseline_path: str | Path | None = None,
    *,
    bench_path: str | Path | None = None,
    dep_apps: list[str | Path] | None = None,
    deps_map: dict[str, str | Path] | None = None,
    fetch_deps: bool = False,
    skills_dirs: list[str | Path] | None = None,
) -> RepoReviewReport:
    """Run a full-repository audit for periodic or manual reviews."""
    root = Path(repo_path).resolve()
    pipe = CodeIndexPipeline()
    summary = pipe.index_workspace(root, compile_commands_path=compile_commands_path)

    has_native_lowering = False
    degraded_details: list[dict[str, str]] = []
    hotspots: list[dict[str, Any]] = []
    hotspot_candidates: list[dict[str, Any]] = []
    clone_pairs: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    findings: list[ReviewFinding] = []

    for unit in pipe.store.units.values():
        ast = unit.ast_chunk
        rel = _rel_path(ast.file_path, root)
        sym_name = ast.symbol_name or "<anonymous>"
        is_container = ast.node_kind in _CONTAINER_NODE_TYPES

        if (
            ast.language in (Language.C, Language.CPP, Language.RUST)
            and unit.ir_status == IRStatus.OK
        ):
            has_native_lowering = True

        if unit.ir_status == IRStatus.DEGRADED:
            if ast.has_syntax_error:
                reason = "Tree-sitter syntax error"
            elif unit.degraded_reason:
                reason = unit.degraded_reason
            else:
                reason = "Compiler/bytecode lowering unavailable or failed"
            degraded_details.append(
                {"file_path": rel, "symbol_name": sym_name, "reason": reason}
            )

        callers = 0
        if unit.scip_symbol is not None:
            slices = pipe.cpg.k_hop_slice(
                unit.scip_symbol.symbol_uri,
                max_hops=2,
                edge_kinds=frozenset({CPGEdgeKind.CALLS}),
                direction="backward",
            )
            callers = len({str(s["source"]) for s in slices})

        is_non_prod = _is_test_path(rel) or is_minified_or_built_asset(
            Path(ast.file_path), rel
        )

        if (
            not is_container
            and not is_non_prod
            and (ast.cyclomatic_complexity >= complexity_threshold or callers >= 3)
        ):
            hotspot_candidates.append(
                {
                    "unit": unit,
                    "symbol_name": sym_name,
                    "file_path": rel,
                    "line_start": ast.line_start,
                    "complexity": ast.cyclomatic_complexity,
                    "callers": callers,
                    "source_text": ast.source_text,
                }
            )
            hotspots.append(
                {
                    "symbol_name": sym_name,
                    "file_path": rel,
                    "complexity": ast.cyclomatic_complexity,
                    "callers": callers,
                }
            )
        if (
            not is_container
            and not is_non_prod
            and ast.cyclomatic_complexity >= complexity_threshold
        ):
            severity = (
                "HIGH"
                if (ast.cyclomatic_complexity >= 25 or callers >= 10)
                else "MEDIUM"
            )
            findings.append(
                ReviewFinding(
                    severity=severity,
                    category="HIGH_COMPLEXITY",
                    file_path=rel,
                    line=ast.line_start,
                    symbol_name=sym_name,
                    message=(
                        f"Cyclomatic complexity {ast.cyclomatic_complexity} "
                        f"with {callers} callers."
                    ),
                )
            )
        if ast.has_syntax_error:
            findings.append(
                ReviewFinding(
                    severity="HIGH",
                    category="SYNTAX_ERROR",
                    file_path=rel,
                    line=ast.line_start,
                    symbol_name=sym_name,
                    message="Tree-sitter detected syntax errors in this code unit.",
                )
            )

        line_span = ast.line_end - ast.line_start + 1
        if is_container or is_non_prod or line_span < 3 or len(ast.lexical_tokens) < 4:
            continue
        modality = "ir_structural" if unit.ir_status == IRStatus.OK else "ast_dense"
        for cid, score in pipe.store.find_clones(
            unit.unit_id, modality=modality, threshold=clone_threshold, top_k=5
        ):
            other = pipe.store.units.get(cid)
            if other is None:
                continue
            other_ast = other.ast_chunk
            other_span = other_ast.line_end - other_ast.line_start + 1
            if (
                other_ast.node_kind in _CONTAINER_NODE_TYPES
                or other_span < 3
                or len(other_ast.lexical_tokens) < 4
                or _is_nested_chunk(ast, other_ast)
            ):
                continue
            other_name = other_ast.symbol_name or "<anonymous>"
            other_rel = _rel_path(other_ast.file_path, root)
            if _is_test_path(other_rel) or is_minified_or_built_asset(
                Path(other_ast.file_path), other_rel
            ):
                continue
            src_label = f"{rel}::{sym_name}"
            dst_label = f"{other_rel}::{other_name}"
            if other.unit_id == unit.unit_id or src_label == dst_label:
                continue
            pair = (min(src_label, dst_label), max(src_label, dst_label))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                clone_pairs.append(
                    {"source": src_label, "target": dst_label, "similarity": score}
                )

    clone_clusters = _cluster_clones(clone_pairs)

    dep_index, proc_graph, cross_app_overrides = _resolve_frappe_analysis_context(
        root,
        bench_path=bench_path,
        dep_apps=dep_apps,
        deps_map=deps_map,
        fetch_deps=fetch_deps,
    )
    perm_res = audit_repository_permissions_and_security(
        root,
        pipe.store.units.values(),
        pipe.cpg,
        pipe.symbol_to_unit,
        dep_index=dep_index,
        process_graph=proc_graph,
    )
    for pf in perm_res.findings:
        findings.append(ReviewFinding(**pf))

    hotspots.sort(key=lambda h: (int(h["complexity"]), int(h["callers"])), reverse=True)
    hotspot_candidates.sort(
        key=lambda h: int(h["complexity"]) * max(1, int(h["callers"])),
        reverse=True,
    )
    hotspot_sources = [
        {
            "symbol_name": h["symbol_name"],
            "file_path": h["file_path"],
            "line_start": h["line_start"],
            "complexity": h["complexity"],
            "callers": h["callers"],
            "source_text": str(h["source_text"]),
            "connected_sources": _collect_connected_sources(pipe, h["unit"], root),
        }
        for h in hotspot_candidates
    ]
    delta_summary = _compute_baseline_delta(hotspots, baseline_path)

    indexed_file_lines, indexed_symbols = _collect_ground_truth(
        pipe, root, perm_res.inventory + perm_res.findings
    )
    _merge_cross_app_ground_truth(
        dep_index, cross_app_overrides, indexed_file_lines, indexed_symbols
    )
    has_frappe_context = _detect_frappe_context(
        pipe, root, perm_res.inventory, findings
    ) or bool(dep_index and (dep_index.hooks_by_app or dep_index.doctypes))

    proc_summary = (
        proc_graph.to_summary_dict()
        if proc_graph is not None and proc_graph.transitions
        else {}
    )
    proc_mermaid = (
        proc_graph.to_mermaid()
        if proc_graph is not None and proc_graph.transitions
        else ""
    )
    dep_apps_summary = dep_index.to_metadata_summary() if dep_index is not None else []
    resolved_skill_dirs = [str(Path(p).expanduser()) for p in (skills_dirs or ())]
    repo_code_parts = [str(h.get("source_text", "")) for h in hotspot_sources[:20]]
    if sum(len(p) for p in repo_code_parts) < 8000:
        for unit in list(pipe.store.units.values())[:40]:
            repo_code_parts.append(unit.ast_chunk.source_text[:1000])
    skill_sel = build_skills_context(
        "repo",
        has_frappe=has_frappe_context,
        file_paths=list(indexed_file_lines.keys()),
        code_context="\n".join(repo_code_parts),
        finding_categories=[f.category for f in findings],
        budget_chars=None,
        repo_root=root,
        extra_skills_dirs=resolved_skill_dirs,
    )

    schema_graph: SchemaGraph = extract_schema_graph(root, dep_index=dep_index)
    schema_summary = schema_graph.to_summary_dict()
    schema_erd = schema_graph.to_mermaid(max_entities=60)
    schema_module_erds = (
        schema_graph.to_module_mermaids()
        if len(schema_graph.entities) > 60
        else {}
    )
    schema_full_mmd = schema_graph.to_full_mmd()
    schema_prompt_summary = schema_graph.to_prompt_summary()

    bf_report: BusinessFlowReport = extract_business_flow(
        root,
        dep_index=dep_index,
        process_graph=proc_graph,
        schema_graph=schema_graph,
    )
    bf_summary = bf_report.to_summary_dict()
    bf_mermaid = bf_report.to_business_flowchart_mermaid()
    bf_lifecycle_mermaid = bf_report.to_frappe_lifecycle_mermaid()
    bf_field_mermaid = bf_report.to_field_flow_mermaid()
    bf_wf_mermaids = bf_report.to_workflow_state_mermaids()
    bf_full_md = bf_report.to_full_markdown()
    bf_html = bf_report.to_interactive_html()
    bf_swim_svg = bf_report.to_swimlane_svg()
    bf_prompt_summary = bf_report.to_prompt_summary()
    _merge_functional_breakage_findings(findings, bf_report)

    return RepoReviewReport(
        repo_path=str(root),
        indexed_units=int(summary.get("indexed_units", 0)),
        degraded_units=int(summary.get("degraded_units", 0)),
        has_native_lowering=has_native_lowering,
        has_frappe_context=has_frappe_context,
        degraded_details=degraded_details,
        hotspots=hotspots,
        hotspot_sources=hotspot_sources,
        clone_pairs=clone_pairs,
        clone_clusters=clone_clusters,
        permission_inventory=perm_res.inventory,
        witness_paths=perm_res.witness_paths,
        candidate_helpers=perm_res.candidate_helpers,
        dependency_apps=dep_apps_summary,
        cross_app_overrides=cross_app_overrides,
        process_summary=proc_summary,
        process_mermaid=proc_mermaid,
        schema_summary=schema_summary,
        schema_erd=schema_erd,
        schema_module_erds=schema_module_erds,
        schema_full_mmd=schema_full_mmd,
        schema_prompt_summary=schema_prompt_summary,
        business_flow_summary=bf_summary,
        business_flow_mermaid=bf_mermaid,
        frappe_lifecycle_mermaid=bf_lifecycle_mermaid,
        field_flow_mermaid=bf_field_mermaid,
        workflow_state_mermaids=bf_wf_mermaids,
        business_flow_full_md=bf_full_md,
        business_flow_html=bf_html,
        business_flow_swimlane_svg=bf_swim_svg,
        business_flow_prompt_summary=bf_prompt_summary,
        active_skills=list(skill_sel.skills_used),
        delta_summary=delta_summary,
        findings=findings,
        indexed_file_lines=indexed_file_lines,
        indexed_symbols=indexed_symbols,
        repo_root_hint=str(root),
        skills_dirs_config=resolved_skill_dirs,
    )
