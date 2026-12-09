"""Tests for repo-agnostic 11-process ERP classification, swimlanes, and HTML/MCP output."""

from __future__ import annotations

import json
from pathlib import Path

from indexer.business_flow import extract_business_flow
from indexer.business_flow_html import build_studio_payload
from indexer.erp_processes import ERP_PROCESS_SPECS
from mcp_server.code_index_server import extract_business_flows


def _write_dt(app_pkg: Path, module: str, dt_name: str, fields: list[dict[str, object]]) -> None:
    slug = dt_name.lower().replace(" ", "_")
    dt_dir = app_pkg / module / "doctype" / slug
    dt_dir.mkdir(parents=True, exist_ok=True)
    (dt_dir / f"{slug}.json").write_text(
        json.dumps({"doctype": "DocType", "name": dt_name, "module": module, "fields": fields}),
        encoding="utf-8",
    )


def _make_full_dependency_bench(tmp_path: Path) -> Path:
    bench = tmp_path / "bench"
    erp_pkg = bench / "apps" / "erpnext" / "erpnext"
    erp_pkg.mkdir(parents=True, exist_ok=True)
    (erp_pkg / "__init__.py").write_text("", encoding="utf-8")
    (erp_pkg / "hooks.py").write_text('app_name = "erpnext"\n', encoding="utf-8")
    for mod, dt_name, extra in (
        ("selling", "Quotation", [{"fieldname": "party_name", "fieldtype": "Link"}]),
        ("selling", "Sales Order", [{"fieldname": "customer", "fieldtype": "Link"}]),
        ("stock", "Delivery Note", [{"fieldname": "customer", "fieldtype": "Link"}]),
        ("accounts", "Sales Invoice", [{"fieldname": "customer", "fieldtype": "Link"}]),
        ("accounts", "Payment Entry", [{"fieldname": "party", "fieldtype": "Dynamic Link"}]),
        ("buying", "Material Request", [{"fieldname": "company", "fieldtype": "Link"}]),
        ("buying", "Request for Quotation", [{"fieldname": "company", "fieldtype": "Link"}]),
        ("buying", "Supplier Quotation", [{"fieldname": "supplier", "fieldtype": "Link"}]),
        ("buying", "Purchase Order", [{"fieldname": "supplier", "fieldtype": "Link"}]),
        ("stock", "Purchase Receipt", [{"fieldname": "supplier", "fieldtype": "Link"}]),
        ("accounts", "Purchase Invoice", [{"fieldname": "supplier", "fieldtype": "Link"}]),
        ("buying", "Blanket Order", [{"fieldname": "supplier", "fieldtype": "Link"}]),
        ("buying", "Supplier Scorecard", [{"fieldname": "supplier", "fieldtype": "Link"}]),
        ("crm", "Opportunity", [{"fieldname": "party_name", "fieldtype": "Link"}]),
        ("crm", "Contract", [{"fieldname": "party_name", "fieldtype": "Link"}]),
        ("accounts", "Subscription", [{"fieldname": "party", "fieldtype": "Link"}]),
        ("manufacturing", "Production Plan", [{"fieldname": "company", "fieldtype": "Link"}]),
        ("manufacturing", "BOM", [{"fieldname": "item", "fieldtype": "Link"}]),
        ("manufacturing", "Work Order", [{"fieldname": "production_item", "fieldtype": "Link"}]),
        ("manufacturing", "Job Card", [{"fieldname": "work_order", "fieldtype": "Link"}]),
        ("stock", "Stock Entry", [{"fieldname": "work_order", "fieldtype": "Link"}]),
        (
            "stock",
            "Quality Inspection",
            [{"fieldname": "reference_name", "fieldtype": "Dynamic Link"}],
        ),
        ("support", "Issue", [{"fieldname": "customer", "fieldtype": "Link"}]),
        ("support", "Warranty Claim", [{"fieldname": "customer", "fieldtype": "Link"}]),
        ("accounts", "Journal Entry", [{"fieldname": "company", "fieldtype": "Link"}]),
        ("accounts", "Payment Reconciliation", [{"fieldname": "company", "fieldtype": "Link"}]),
        ("assets", "Asset", [{"fieldname": "item_code", "fieldtype": "Link"}]),
        ("assets", "Asset Maintenance", [{"fieldname": "asset_name", "fieldtype": "Link"}]),
        ("stock", "Pick List", [{"fieldname": "company", "fieldtype": "Link"}]),
        ("stock", "Stock Reconciliation", [{"fieldname": "company", "fieldtype": "Link"}]),
    ):
        _write_dt(erp_pkg, mod, dt_name, extra)

    hrms_pkg = bench / "apps" / "hrms" / "hrms"
    hrms_pkg.mkdir(parents=True, exist_ok=True)
    (hrms_pkg / "__init__.py").write_text("", encoding="utf-8")
    (hrms_pkg / "hooks.py").write_text('app_name = "hrms"\n', encoding="utf-8")
    for dt_name in ("Employee", "Leave Application", "Expense Claim", "Salary Slip"):
        _write_dt(hrms_pkg, "hr", dt_name, [{"fieldname": "employee", "fieldtype": "Link"}])
    return bench


def test_all_eleven_erp_processes_classified_and_synthesized(tmp_path: Path) -> None:
    bench = _make_full_dependency_bench(tmp_path)
    app_root = bench / "apps" / "acme_erp"
    pkg = app_root / "acme_erp"
    (pkg / "handlers").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")

    # Custom domain DocType dynamically attached to Work Order via Link + hook
    _write_dt(
        pkg,
        "ops",
        "Production Gate Sheet",
        [
            {"fieldname": "work_order", "fieldtype": "Link", "options": "Work Order"},
            {"fieldname": "status", "fieldtype": "Select"},
        ],
    )
    _write_dt(
        pkg,
        "sales",
        "Return Reason Log",
        [{"fieldname": "delivery_note", "fieldtype": "Link", "options": "Delivery Note"}],
    )

    hooked_doctypes = [
        "Quotation",
        "Opportunity",
        "Contract",
        "Sales Order",
        "Delivery Note",
        "Sales Invoice",
        "Payment Entry",
        "Material Request",
        "Blanket Order",
        "Supplier Scorecard",
        "Purchase Order",
        "Purchase Receipt",
        "Purchase Invoice",
        "Work Order",
        "Stock Entry",
        "Production Gate Sheet",
        "Employee",
        "Leave Application",
        "Salary Slip",
        "Issue",
        "Warranty Claim",
        "Journal Entry",
        "Asset",
        "Asset Maintenance",
        "Pick List",
        "Stock Reconciliation",
        "Return Reason Log",
    ]
    doc_events_entries = ",\n    ".join(
        f'"{dt}": {{"validate": "acme_erp.handlers.rules.validate_doc"}}'
        for dt in hooked_doctypes
    )
    (pkg / "hooks.py").write_text(
        'app_name = "acme_erp"\n'
        'required_apps = ["erpnext", "hrms"]\n'
        f"doc_events = {{\n    {doc_events_entries}\n}}\n",
        encoding="utf-8",
    )
    (pkg / "handlers" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "handlers" / "rules.py").write_text(
        """
import frappe

def validate_doc(doc, method=None):
    if doc.doctype == "Work Order":
        sheet = frappe.new_doc("Production Gate Sheet")
        sheet.work_order = doc.name
        sheet.insert()
    if doc.doctype in ("Delivery Note", "Sales Invoice") and getattr(doc, "is_return", 0):
        log = frappe.new_doc("Return Reason Log")
        log.delivery_note = doc.name
        log.insert()
    if not doc.company:
        frappe.throw("Company is required")
""",
        encoding="utf-8",
    )

    report = extract_business_flow(app_root)
    by_code = {p.code: p for p in report.erp_processes}
    assert len(by_code) == len(ERP_PROCESS_SPECS) == 11
    for code in ("O2C", "Q2C", "P2P", "S2P", "M2M", "H2R", "I2C", "R2R", "A2R", "P2I", "R2D"):
        assert by_code[code].status == "customized", f"Expected {code} to be customized"

    boards = {b.id: b for b in report.to_swimlane_boards()}
    for bid in (
        "o2c_swimlane",
        "q2c_swimlane",
        "p2p_swimlane",
        "s2p_swimlane",
        "m2m_swimlane",
        "h2r_swimlane",
        "i2c_swimlane",
        "r2r_swimlane",
        "a2r_swimlane",
        "p2i_swimlane",
        "r2d_swimlane",
    ):
        assert bid in boards, f"Missing expected swimlane board {bid}"
        assert len(boards[bid].nodes) >= 2

    m2m_dts = {n.doctype for n in boards["m2m_swimlane"].nodes if n.doctype}
    assert "Work Order" in m2m_dts
    assert "Production Gate Sheet" in m2m_dts

    md = report.to_full_markdown()
    assert "### 1B. End-to-End ERP Process Coverage" in md
    assert "`M2M`" in md and "`H2R`" in md and "`A2R`" in md

    payload = build_studio_payload(report)
    assert len(payload["nodes"]) <= 30
    assert len(payload["erpProcesses"]) == 11
    html_out = report.to_interactive_html()
    assert '"erpProcesses"' in html_out

    mcp_res = extract_business_flows(str(app_root), bench_path=str(bench))
    assert len(mcp_res["erp_processes"]) == 11


def test_minimal_sales_app_marks_untouched_deps_dependency_only(tmp_path: Path) -> None:
    bench = _make_full_dependency_bench(tmp_path)
    app_root = bench / "apps" / "sales_only"
    pkg = app_root / "sales_only"
    (pkg / "handlers").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "hooks.py").write_text(
        """
app_name = "sales_only"
required_apps = ["erpnext", "hrms"]
doc_events = {
    "Quotation": {"validate": "sales_only.handlers.sales.check_quote"},
    "Sales Order": {"on_submit": "sales_only.handlers.sales.sync_order"},
    "Sales Invoice": {"validate": "sales_only.handlers.sales.check_inv"},
}
""",
        encoding="utf-8",
    )
    (pkg / "handlers" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "handlers" / "sales.py").write_text(
        """
import frappe

def check_quote(doc, method=None):
    if not doc.customer_name:
        frappe.throw("Customer missing")

def sync_order(doc, method=None):
    doc.remarks = "synced"

def check_inv(doc, method=None):
    if doc.grand_total <= 0:
        frappe.throw("Total must be positive")
""",
        encoding="utf-8",
    )

    report = extract_business_flow(app_root)
    by_code = {p.code: p for p in report.erp_processes}
    assert by_code["O2C"].status == "customized"
    for untouched in ("M2M", "H2R", "A2R", "I2C", "P2I"):
        assert by_code[untouched].status == "dependency_only"

    board_ids = {b.id for b in report.to_swimlane_boards()}
    assert "o2c_swimlane" in board_ids
    for suppressed in (
        "q2c_swimlane",
        "m2m_swimlane",
        "h2r_swimlane",
        "a2r_swimlane",
        "i2c_swimlane",
    ):
        assert suppressed not in board_ids


def test_non_frappe_repo_leaves_erp_processes_empty(tmp_path: Path) -> None:
    repo = tmp_path / "plain_py"
    repo.mkdir()
    (repo / "app.py").write_text("def run_job():\n    return 42\n", encoding="utf-8")
    report = extract_business_flow(repo)
    assert report.is_frappe is False
    assert report.erp_processes == []
