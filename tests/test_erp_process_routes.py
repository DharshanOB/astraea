"""Tests for repo-agnostic ERP process route graphs, semantic edges, badges, and PATHS (N)."""

from __future__ import annotations

import json
from pathlib import Path

from indexer.business_flow import extract_business_flow
from indexer.business_flow_html import build_studio_payload
from indexer.erp_process_routes import build_erp_process_routes
from indexer.process_mining import (
    ProcessGraph,
    ProcessNode,
    ProcessTransition,
    transition_fingerprint,
)
from mcp_server.code_index_server import extract_business_flows


def _write_dt(
    app_pkg: Path,
    module: str,
    dt_name: str,
    fields: list[dict[str, object]],
    *,
    is_submittable: int = 1,
) -> None:
    slug = dt_name.lower().replace(" ", "_")
    dt_dir = app_pkg / module / "doctype" / slug
    dt_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "doctype": "DocType",
        "name": dt_name,
        "module": module,
        "is_submittable": is_submittable,
        "fields": fields,
        "permissions": [
            {"role": "Purchase Manager", "read": 1, "write": 1, "create": 1, "submit": 1}
        ],
    }
    (dt_dir / f"{slug}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_erp_process_routes_multi_branch_paths_and_badges(tmp_path: Path) -> None:
    bench = tmp_path / "bench"
    erp_pkg = bench / "apps" / "erpnext" / "erpnext"
    (erp_pkg / "stock" / "doctype" / "material_request").mkdir(parents=True)
    (erp_pkg / "stock" / "doctype" / "purchase_receipt").mkdir(parents=True)
    (erp_pkg / "buying" / "doctype" / "request_for_quotation").mkdir(parents=True)
    (erp_pkg / "buying" / "doctype" / "supplier_quotation").mkdir(parents=True)
    (erp_pkg / "buying" / "doctype" / "purchase_order").mkdir(parents=True)
    (erp_pkg / "accounts" / "doctype" / "purchase_invoice").mkdir(parents=True)
    (erp_pkg / "accounts" / "doctype" / "payment_entry").mkdir(parents=True)
    (erp_pkg / "selling" / "doctype" / "sales_order").mkdir(parents=True)
    (erp_pkg / "__init__.py").write_text("", encoding="utf-8")
    (erp_pkg / "hooks.py").write_text('app_name = "erpnext"\n', encoding="utf-8")

    _write_dt(erp_pkg, "selling", "Sales Order", [{"fieldname": "customer", "fieldtype": "Data"}])
    _write_dt(
        erp_pkg,
        "stock",
        "Material Request",
        [
            {"fieldname": "company", "fieldtype": "Data"},
            {"fieldname": "amended_from", "fieldtype": "Link", "options": "Material Request"},
        ],
    )
    _write_dt(
        erp_pkg,
        "buying",
        "Request for Quotation",
        [{"fieldname": "company", "fieldtype": "Data"}],
    )
    _write_dt(
        erp_pkg,
        "buying",
        "Supplier Quotation",
        [{"fieldname": "supplier", "fieldtype": "Data"}],
    )
    _write_dt(
        erp_pkg,
        "buying",
        "Purchase Order",
        [
            {"fieldname": "supplier", "fieldtype": "Data"},
            {"fieldname": "amended_from", "fieldtype": "Link", "options": "Purchase Order"},
        ],
    )
    _write_dt(
        erp_pkg,
        "stock",
        "Purchase Receipt",
        [
            {"fieldname": "supplier", "fieldtype": "Data"},
            {"fieldname": "return_against", "fieldtype": "Link", "options": "Purchase Receipt"},
        ],
    )
    _write_dt(
        erp_pkg,
        "accounts",
        "Purchase Invoice",
        [
            {"fieldname": "supplier", "fieldtype": "Data"},
            {"fieldname": "return_against", "fieldtype": "Link", "options": "Purchase Invoice"},
        ],
    )
    _write_dt(
        erp_pkg,
        "accounts",
        "Payment Entry",
        [{"fieldname": "party", "fieldtype": "Data"}],
    )
    _write_dt(
        erp_pkg,
        "accounts",
        "Payment Entry Reference",
        [{"fieldname": "reference_name", "fieldtype": "Dynamic Link"}],
        is_submittable=0,
    )

    (erp_pkg / "selling" / "doctype" / "sales_order" / "sales_order.py").write_text(
        """
from frappe.model.mapper import get_mapped_doc

def make_material_request(source_name):
    return get_mapped_doc(
        "Sales Order", source_name, {"Sales Order": {"doctype": "Material Request"}}
    )

def make_purchase_order(source_name):
    return get_mapped_doc(
        "Sales Order", source_name, {"Sales Order": {"doctype": "Purchase Order"}}
    )
""",
        encoding="utf-8",
    )
    (erp_pkg / "stock" / "doctype" / "material_request" / "material_request.py").write_text(
        """
from frappe.model.mapper import get_mapped_doc

def make_request_for_quotation(source_name):
    return get_mapped_doc(
        "Material Request", source_name, {"Material Request": {"doctype": "Request for Quotation"}}
    )

def make_supplier_quotation(source_name):
    return get_mapped_doc(
        "Material Request", source_name, {"Material Request": {"doctype": "Supplier Quotation"}}
    )

def make_purchase_order(source_name):
    return get_mapped_doc(
        "Material Request", source_name, {"Material Request": {"doctype": "Purchase Order"}}
    )
""",
        encoding="utf-8",
    )
    (
        erp_pkg / "buying" / "doctype" / "request_for_quotation" / "request_for_quotation.py"
    ).write_text(
        """
from frappe.model.mapper import get_mapped_doc

def make_supplier_quotation_from_rfq(source_name):
    return get_mapped_doc(
        "Request for Quotation",
        source_name,
        {"Request for Quotation": {"doctype": "Supplier Quotation"}},
    )
""",
        encoding="utf-8",
    )
    (erp_pkg / "buying" / "doctype" / "supplier_quotation" / "supplier_quotation.py").write_text(
        """
from frappe.model.mapper import get_mapped_doc

def make_purchase_order(source_name):
    return get_mapped_doc(
        "Supplier Quotation", source_name, {"Supplier Quotation": {"doctype": "Purchase Order"}}
    )
""",
        encoding="utf-8",
    )
    (erp_pkg / "buying" / "doctype" / "purchase_order" / "purchase_order.py").write_text(
        """
from frappe.model.mapper import get_mapped_doc

def set_missing_values(source, target):
    pass

def make_purchase_receipt(source_name):
    return get_mapped_doc(
        "Purchase Order",
        source_name,
        {
            "Purchase Order": {"doctype": "Purchase Receipt"},
            "Purchase Order Item": {
                "doctype": "Purchase Receipt Item",
                "condition": lambda doc: abs(doc.received_qty) < abs(doc.qty),
            },
        },
        postprocess=set_missing_values,
    )

def get_mapped_purchase_invoice(source_name):
    return get_mapped_doc(
        "Purchase Order", source_name, {"Purchase Order": {"doctype": "Purchase Invoice"}}
    )
""",
        encoding="utf-8",
    )
    (erp_pkg / "stock" / "doctype" / "purchase_receipt" / "purchase_receipt.py").write_text(
        """
from frappe.model.mapper import get_mapped_doc

def make_purchase_invoice(source_name):
    return get_mapped_doc(
        "Purchase Receipt", source_name, {"Purchase Receipt": {"doctype": "Purchase Invoice"}}
    )
""",
        encoding="utf-8",
    )

    app_root = bench / "apps" / "custom_procure"
    pkg = app_root / "custom_procure"
    (pkg / "handlers").mkdir(parents=True)
    (pkg / "fixtures").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "hooks.py").write_text(
        """
app_name = "custom_procure"
required_apps = ["erpnext"]
doc_events = {
    "Purchase Order": {"on_submit": "custom_procure.handlers.po.on_po_submit"}
}
""",
        encoding="utf-8",
    )
    (pkg / "fixtures" / "workflow.json").write_text(
        json.dumps(
            [
                {
                    "doctype": "Workflow",
                    "name": "PO Release Flow",
                    "workflow_name": "PO Release Flow",
                    "document_type": "Purchase Order",
                    "is_active": 1,
                    "states": [
                        {"state": "Draft", "doc_status": 0},
                        {"state": "Approved", "doc_status": 1},
                    ],
                    "transitions": [
                        {
                            "state": "Draft",
                            "action": "Approve",
                            "next_state": "Approved",
                            "allowed": "Purchase Manager",
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    (pkg / "handlers" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "handlers" / "po.py").write_text(
        """
import frappe

def on_po_submit(doc, method=None):
    pr = frappe.new_doc("Purchase Receipt")
    pr.insert(ignore_permissions=True)
""",
        encoding="utf-8",
    )

    report = extract_business_flow(app_root)
    assert report.to_summary_dict()["erp_process_route_count"] >= 1
    p2p = next((g for g in report.erp_process_routes if g.process_code == "P2P"), None)
    assert p2p is not None

    assert p2p.lanes[0] == "Start"
    assert {"Stock", "Purchase", "Accounts", "Sales"}.issubset(set(p2p.lanes))

    node_by_id = {n.id: n for n in p2p.nodes}
    assert node_by_id["__start__"].is_start
    assert node_by_id["Purchase Order"].has_workflow
    assert node_by_id["Purchase Order"].has_custom_rule
    assert node_by_id["Purchase Order"].can_cancel_amend
    assert node_by_id["Purchase Receipt"].supports_returns

    edge_kinds = {e.edge_kind for e in p2p.edges}
    assert {"standard", "new_no_source", "setting_gated", "inferred_code"}.issubset(edge_kinds)
    assert any(
        e.src == "Purchase Order" and e.dst == "Purchase Receipt" and e.partial_allowed
        for e in p2p.edges
    )

    path_names = {p.name for p in p2p.paths}
    assert any(p.is_default and p.name == "Standard" for p in p2p.paths)
    assert {
        "Standard",
        "RFQ-led",
        "Quotation-led",
        "Make-to-order direct",
        "Make-to-order via MR",
        "Direct PO",
        "Skip receipt",
        "Direct invoice",
        "Advance payment against PO",
    }.issubset(path_names)

    md = report.to_full_markdown()
    assert "### 1B. End-to-End ERP Process Coverage" in md
    assert "paths (" in md

    payload = build_studio_payload(report)
    assert any(r["process_code"] == "P2P" for r in payload["erpProcessRoutes"])
    html_out = report.to_interactive_html()
    assert "btn-mode-erp" in html_out
    assert "erp-controls-bar" in html_out
    assert "erp-svg-host" in html_out
    assert "btn-erp-proc-dd" in html_out
    assert "btn-erp-path-dd" in html_out
    assert "zoomAtPoint" in html_out
    assert '"erpProcessRoutes"' in html_out

    mcp_res = extract_business_flows(str(app_root), bench_path=str(bench))
    assert any(r["process_code"] == "P2P" for r in mcp_res["erp_process_routes"])


def test_blocked_transition_and_non_frappe_gating(tmp_path: Path) -> None:
    from indexer.business_flow import BusinessFlowReport, DocTypeFlowProfile
    from indexer.erp_processes import ERPProcessCoverage

    rep = BusinessFlowReport(
        is_frappe=True,
        app_names=["custom_app"],
        doctype_flows={
            "Lead": DocTypeFlowProfile(
                doctype="Lead", app="erpnext", module="CRM", is_custom_doctype=True
            ),
            "Opportunity": DocTypeFlowProfile(
                doctype="Opportunity", app="erpnext", module="CRM", is_custom_doctype=False
            ),
            "Sales Order": DocTypeFlowProfile(
                doctype="Sales Order", app="erpnext", module="Selling", is_custom_doctype=True
            ),
        },
        erp_processes=[
            ERPProcessCoverage(
                code="O2C",
                name="Order to Cash",
                short_label="O2C",
                status="customized",
                board_id="o2c_swimlane",
                story_id="story_sales",
                custom_doctypes=["Lead", "Sales Order"],
                active_doctypes=["Lead", "Opportunity", "Sales Order"],
            )
        ],
    )
    pg = ProcessGraph(
        nodes={
            "Lead": ProcessNode(node_id="Lead", label="Lead", doctype="Lead"),
            "Opportunity": ProcessNode(
                node_id="Opportunity", label="Opportunity", doctype="Opportunity"
            ),
            "Sales Order": ProcessNode(
                node_id="Sales Order", label="Sales Order", doctype="Sales Order"
            ),
        },
        transitions=[
            ProcessTransition(
                fingerprint=transition_fingerprint("Lead", "Opportunity", "Mapper", "make_opp"),
                from_node="Lead",
                to_node="Opportunity",
                kind="Mapper",
                method="erpnext.crm.lead.make_opp",
                overridden_by="custom_app.lead.block_direct_opp",
            ),
            ProcessTransition(
                fingerprint=transition_fingerprint(
                    "Opportunity", "Sales Order", "Mapper", "make_so"
                ),
                from_node="Opportunity",
                to_node="Sales Order",
                kind="Mapper",
                method="erpnext.crm.opp.make_so",
            ),
        ],
    )
    routes = build_erp_process_routes(rep, process_graph=pg)
    assert len(routes) == 1
    o2c = routes[0]
    assert any(e.edge_kind == "blocked" for e in o2c.edges)
    assert any(p.kind == "blocked" and "Lead -> Opportunity" in p.name for p in o2c.paths)

    plain = tmp_path / "plain_repo"
    plain.mkdir()
    (plain / "main.py").write_text("print(1)\n", encoding="utf-8")
    plain_rep = extract_business_flow(plain)
    assert plain_rep.erp_process_routes == []
