"""Tests for hybrid Frappe dependency indexing, caching, and cross-app audits."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from indexer.frappe_deps import resolve_frappe_dependencies
from indexer.frappe_process import extract_frappe_process_graph
from indexer.models import CPGEdgeKind
from indexer.permission_auditor import audit_repository_permissions_and_security
from mcp_server.code_index_server import (
    CodeIndexPipeline,
    extract_process_flows,
    inspect_cross_app_overrides,
    trace_doctype_lifecycle,
)
from pr_bot.analyzer import analyze_pr_directories, analyze_repository, truncate_markdown_for_github
from pr_bot.prompts import build_review_prompt


def _setup_fake_bench(root: Path, *, calls_super: bool, bad_hook: bool = False) -> Path:
    erp = root / "erpnext"
    se_dir = erp / "erpnext" / "stock" / "doctype" / "stock_entry"
    se_dir.mkdir(parents=True)
    (erp / "erpnext" / "__init__.py").write_text("", encoding="utf-8")
    (erp / "erpnext" / "hooks.py").write_text('app_name = "erpnext"\n', encoding="utf-8")
    (se_dir / "__init__.py").write_text("", encoding="utf-8")
    (se_dir / "stock_entry.json").write_text(
        json.dumps(
            {
                "doctype": "DocType",
                "name": "Stock Entry",
                "module": "Stock",
                "is_submittable": 1,
                "fields": [{"fieldname": "purpose", "fieldtype": "Data"}],
                "permissions": [{"role": "Stock User", "read": 1, "write": 1}],
            }
        ),
        encoding="utf-8",
    )
    (se_dir / "stock_entry.py").write_text(
        "class StockEntry:\n"
        "    def validate(self):\n"
        "        self.set_stock_ledger()\n"
        "    def set_stock_ledger(self):\n"
        "        pass\n",
        encoding="utf-8",
    )
    # Initialize git repo in erpnext so commit-SHA cache activates
    subprocess.run(["git", "init", str(erp)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(erp), "config", "user.email", "t@e.co"], check=True)
    subprocess.run(["git", "-C", str(erp), "config", "user.name", "t"], check=True)
    subprocess.run(["git", "-C", str(erp), "add", "."], check=True)
    subprocess.run(["git", "-C", str(erp), "commit", "-m", "init"], check=True, capture_output=True)

    app = root / "fuel_custom"
    (app / "fuel_custom" / "overrides").mkdir(parents=True)
    (app / "fuel_custom" / "__init__.py").write_text("", encoding="utf-8")
    (app / "fuel_custom" / "overrides" / "__init__.py").write_text("", encoding="utf-8")

    extra_hook = (
        'doc_events = {"Stock Entry": {"on_update": "fuel_custom.events.missing_fn"}}\n'
        if bad_hook
        else 'doc_events = {"Stock Entry": {"on_update": "fuel_custom.events.one_arg_bad"}}\n'
    )
    (app / "fuel_custom" / "hooks.py").write_text(
        'app_name = "fuel_custom"\n'
        'required_apps = ["erpnext"]\n'
        'extend_doctype_class = {"Stock Entry": ["fuel_custom.overrides.se.CustomStockEntry"]}\n'
        + extra_hook,
        encoding="utf-8",
    )
    super_line = "        super().validate()\n" if calls_super else "        pass\n"
    (app / "fuel_custom" / "overrides" / "se.py").write_text(
        "class CustomStockEntry:\n"
        "    def validate(self):\n"
        f"{super_line}"
        "        self.custom_check()\n"
        "    def custom_check(self):\n"
        "        pass\n",
        encoding="utf-8",
    )
    (app / "fuel_custom" / "events.py").write_text(
        "def one_arg_bad(doc):\n    return doc.name\n",
        encoding="utf-8",
    )
    return app


def test_offline_dep_resolution_cache_and_lazy_ast(tmp_path: Path) -> None:
    """Resolve sibling bench offline, write SHA cache, and lazily inspect methods."""
    app = _setup_fake_bench(tmp_path, calls_super=True)
    cache_dir = tmp_path / "astraea_cache"

    idx1 = resolve_frappe_dependencies(app, cache_dir=cache_dir)
    assert idx1.app_names() == ["erpnext", "fuel_custom"]
    assert "Stock Entry" in idx1.doctypes
    assert (cache_dir / "dep_index").is_dir()
    cache_files = list((cache_dir / "dep_index").glob("erpnext-*.json"))
    assert len(cache_files) == 1

    # Second resolution loads from JSON cache even before lazy AST loading.
    idx2 = resolve_frappe_dependencies(app, cache_dir=cache_dir)
    assert "Stock Entry" in idx2.doctypes
    methods = idx2.load_controller_methods("Stock Entry", include_overrides=False)
    assert "validate" in methods
    assert methods["validate"].app == "erpnext"
    assert methods["validate"].line_start == 2


def test_cross_app_override_super_and_hook_validation(tmp_path: Path) -> None:
    """Detect missing super(), hook signature mismatch, broken hook, and OVERRIDES CPG edges."""
    app_bad = _setup_fake_bench(tmp_path / "case_bad", calls_super=False, bad_hook=True)
    idx_bad = resolve_frappe_dependencies(app_bad, cache_dir=tmp_path / "cache1")
    pipe = CodeIndexPipeline(storage_dir=tmp_path / "st1")
    pipe.index_workspace(app_bad)
    proc_graph = extract_frappe_process_graph(app_bad, dep_index=idx_bad)
    res_bad = audit_repository_permissions_and_security(
        app_bad,
        pipe.store.units.values(),
        pipe.cpg,
        pipe.symbol_to_unit,
        dep_index=idx_bad,
        process_graph=proc_graph,
    )
    pipe.store.close()
    cats_bad = {f["category"] for f in res_bad.findings}
    assert "OVERRIDE_MISSING_SUPER" in cats_bad
    assert "BROKEN_HOOK_PATH" in cats_bad
    override_edges = [
        e
        for _, _, e in pipe.cpg.graph.edges(data=True)
        if e.get("kind") == CPGEdgeKind.OVERRIDES.value
    ]
    assert len(override_edges) >= 1

    app_sig = _setup_fake_bench(tmp_path / "case_sig", calls_super=True, bad_hook=False)
    report = analyze_repository(app_sig)
    cats_sig = {f.category for f in report.findings}
    assert "OVERRIDE_MISSING_SUPER" not in cats_sig
    assert "HOOK_SIGNATURE_MISMATCH" in cats_sig
    # `validate` in extend_doctype_class must NOT be flagged DEAD_CODE
    assert not any(
        f.category == "DEAD_CODE" and f.symbol_name == "validate" for f in report.findings
    )
    assert len(report.cross_app_overrides) == 1
    assert "Stock Entry" in report.to_markdown()
    assert "Business Process & Cross-App Context" in build_review_prompt(report)


def test_pr_process_diff_mcp_tools_and_65kb_cap(
    tmp_path: Path, monkeypatch: object
) -> None:
    """Test PR process diff, new MCP process/override tools, and safe 65KB comment truncation."""
    bench_base = tmp_path / "b1"
    base_app = _setup_fake_bench(bench_base, calls_super=True)
    bench_head = tmp_path / "b2"
    head_app = _setup_fake_bench(bench_head, calls_super=False)
    # Add a new hand-built doc creation in head PR
    (head_app / "fuel_custom" / "events.py").write_text(
        "def one_arg_bad(doc, method=None):\n"
        "    frappe.new_doc('ToDo').insert()\n",
        encoding="utf-8",
    )
    diff = (
        "diff --git a/fuel_custom/events.py b/fuel_custom/events.py\n"
        "--- a/fuel_custom/events.py\n"
        "+++ b/fuel_custom/events.py\n"
        "@@ -1,2 +1,2 @@\n"
        "diff --git a/fuel_custom/overrides/se.py b/fuel_custom/overrides/se.py\n"
        "--- a/fuel_custom/overrides/se.py\n"
        "+++ b/fuel_custom/overrides/se.py\n"
        "@@ -1,4 +1,4 @@\n"
    )
    pr_report = analyze_pr_directories(
        base_app,
        head_app,
        diff,
        bench_path=bench_head,
    )
    assert pr_report.process_diff.get("added_count", 0) >= 1
    assert any(f.category == "OVERRIDE_MISSING_SUPER" for f in pr_report.findings)
    md = pr_report.to_markdown()
    assert "Business Process Flow Changes" in md
    assert "```mermaid\n```mermaid" not in md
    assert "`Stock Entry`" in md

    # Check 65KB truncation closes fences cleanly
    big_md = md + ("\n```mermaid\nA --> B\n" + ("x --> y\n" * 5000) + "\n```\n")
    capped = truncate_markdown_for_github(big_md, 4000, full_artifact_note="See artifacts.")
    assert len(capped) <= 4000
    assert capped.count("```") % 2 == 0
    assert "Output capped" in capped

    # Exercise new MCP tools directly
    monkeypatch.delenv("ASTRAEA_ALLOWED_ROOTS", raising=False)  # type: ignore[attr-defined]
    flows = extract_process_flows(str(head_app))
    assert flows["transition_count"] >= 1
    assert "mermaid" in flows
    lifecycle = trace_doctype_lifecycle("Stock Entry", str(head_app))
    assert lifecycle["doctype"] == "Stock Entry"
    assert len(lifecycle["hooks"]) >= 1
    overrides = inspect_cross_app_overrides(str(head_app))
    assert overrides["override_count"] == 1
