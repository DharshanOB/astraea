"""Tests for full business flow, Frappe lifecycle, workflow state machines, and logic rules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from indexer.business_flow import extract_business_flow
from mcp_server.code_index_server import extract_business_flows
from pr_bot.analyzer import RepoReviewReport, analyze_repository
from pr_bot.cli import main as cli_main
from pr_bot.prompts import build_review_prompt, build_system_instruction


def _make_sample_frappe_app(root: Path) -> None:
    app_pkg = root / "sample_app"
    (app_pkg / "setup").mkdir(parents=True)
    (app_pkg / "overrides").mkdir(parents=True)
    (app_pkg / "tasks").mkdir(parents=True)
    (app_pkg / "public" / "js").mkdir(parents=True)
    (app_pkg / "public" / "dist" / "assets").mkdir(parents=True)
    (app_pkg / "ops" / "doctype" / "fuel_entry").mkdir(parents=True)

    (app_pkg / "__init__.py").write_text("", encoding="utf-8")
    (app_pkg / "hooks.py").write_text(
        """
app_name = "sample_app"
doctype_js = {"Work Order": "public/js/work_order.js"}
doc_events = {
    "Work Order": {
        "before_submit": "sample_app.overrides.work_order.before_submit",
        "on_submit": "sample_app.overrides.work_order.on_submit",
    }
}
extend_doctype_class = {
    "Stock Entry": "sample_app.overrides.stock_entry.SampleStockEntryMixin",
}
scheduler_events = {
    "daily": ["sample_app.tasks.expiry.check_expiries"],
    "cron": {"0 2 * * *": ["sample_app.tasks.expiry.nightly_reconcile"]},
}
after_install = "sample_app.setup.install.after_install"
""",
        encoding="utf-8",
    )
    (app_pkg / "setup" / "install.py").write_text(
        "def after_install():\n    pass\n",
        encoding="utf-8",
    )
    (app_pkg / "setup" / "workflows.py").write_text(
        """
SPEC_STATES = (
    ("Pending Review", 0, "Design Engineer", "Warning"),
    ("Approved", 1, "Engineering Manager", "Success"),
)
SPEC_TRANSITIONS = (
    ("Pending Review", "Approve", "Approved", ("Engineering Manager", "System Manager")),
    ("Approved", "Revise", "Pending Review", ("System Manager",)),
)

def ensure_workflows():
    specs = (
        ("Spec Approval", "Fuel Entry", "status", SPEC_STATES, SPEC_TRANSITIONS),
    )
    return specs
""",
        encoding="utf-8",
    )
    (app_pkg / "overrides" / "work_order.py").write_text(
        """
import frappe

def _enforce_compliance_gate(doc):
    if not frappe.cint(doc.get("custom_cleared")):
        frappe.throw("Pre-Production Compliance Gate failed", title="Compliance Blocked")

def before_submit(doc, method=None):
    \"\"\"Verify compliance gate prior to Work Order submit.\"\"\"
    _enforce_compliance_gate(doc)

def on_submit(doc, method=None):
    settings = frappe.get_single("Fuel Settings")
    if not settings.auto_create_project:
        return
    proj = frappe.get_doc({"doctype": "Project", "project_name": doc.name})
    proj.insert(ignore_permissions=True)
    doc.db_set("project", proj.name)
""",
        encoding="utf-8",
    )
    (app_pkg / "overrides" / "stock_entry.py").write_text(
        """
import frappe

class SampleStockEntryMixin:
    def validate(self):
        if self.get("qty", 0) <= 0:
            frappe.throw("Quantity must be positive")
""",
        encoding="utf-8",
    )
    (app_pkg / "tasks" / "expiry.py").write_text(
        """
import frappe

@frappe.whitelist()
def trigger_manual_check(docname: str):
    frappe.enqueue("sample_app.tasks.expiry.check_expiries", docname=docname)

def check_expiries():
    frappe.sendmail(recipients=["ops@example.com"], subject="Expiry Alert")

def nightly_reconcile():
    frappe.db.set_value("Fuel Entry", "FE-001", "status", "Reconciled")
""",
        encoding="utf-8",
    )
    (app_pkg / "public" / "js" / "work_order.js").write_text(
        """
frappe.ui.form.on("Work Order", {
    refresh(frm) {
        frm.add_custom_button(__("Sync Spec"), () => {
            frm.call("sample_app.tasks.expiry.trigger_manual_check");
            frappe.set_route("List", "Fuel Entry");
        });
    },
    validate(frm) {}
});
""",
        encoding="utf-8",
    )
    # Built minified asset must be ignored
    (app_pkg / "public" / "dist" / "assets" / "bundle-abc123.js").write_text(
        'frappe.ui.form.on("IgnoredAsset", { refresh(frm) {} });\n',
        encoding="utf-8",
    )
    (app_pkg / "ops" / "doctype" / "fuel_entry" / "fuel_entry.json").write_text(
        json.dumps(
            {
                "doctype": "DocType",
                "name": "Fuel Entry",
                "module": "Ops",
                "is_submittable": 1,
                "fields": [{"fieldname": "title", "fieldtype": "Data", "reqd": 1}],
            }
        ),
        encoding="utf-8",
    )
    (app_pkg / "ops" / "doctype" / "fuel_entry" / "fuel_entry.py").write_text(
        """
import frappe
from frappe.model.document import Document

class FuelEntry(Document):
    def validate(self):
        \"\"\"Validate entry title.\"\"\"
        if not self.title:
            frappe.throw("Title is required")
""",
        encoding="utf-8",
    )


def test_full_frappe_business_flow_workflows_hooks_js_and_logic(tmp_path: Path) -> None:
    _make_sample_frappe_app(tmp_path)
    bf = extract_business_flow(tmp_path)
    summary = bf.to_summary_dict()

    assert summary["is_frappe"] is True
    assert "Spec Approval" in summary["workflow_names"]
    assert summary["doc_event_doctype_count"] >= 1
    assert summary["whitelisted_api_count"] == 1
    assert summary["scheduler_job_count"] == 2

    state_diags = bf.to_workflow_state_mermaids()
    assert "Spec Approval" in state_diags
    assert "stateDiagram-v2" in state_diags["Spec Approval"]
    assert "Pending_Review --> Approved : Approve" in state_diags["Spec Approval"]

    wo_flow = bf.doctype_flows["Work Order"]
    assert "before_submit" in wo_flow.hook_events
    assert "on_submit" in wo_flow.hook_events
    wo_rules = wo_flow.all_rules()
    assert any(r.kind == "validation_guard" and "Compliance Blocked" in r.summary for r in wo_rules)
    assert any(r.kind == "doc_creation" and r.target_doctype == "Project" for r in wo_rules)
    assert any(r.kind == "field_mutation" and "project" in r.summary for r in wo_rules)
    assert len(wo_flow.client_triggers) == 1
    assert "Sync Spec" in wo_flow.client_triggers[0].custom_buttons
    assert "refresh" in wo_flow.client_triggers[0].events
    assert all(ct.doctype != "IgnoredAsset" for ct in bf.client_flows)

    se_flow = bf.doctype_flows["Stock Entry"]
    assert any("SampleStockEntryMixin" in ov for ov in se_flow.class_overrides)
    assert any("Quantity must be positive" in r.summary for r in se_flow.all_rules())

    full_md = bf.to_full_markdown()
    assert "## 1. End-to-End Business Process Flow" in full_md
    assert "## 2. Frappe Execution & Hook Lifecycle Architecture" in full_md
    assert "## 3. Approval Workflows & State Machines" in full_md
    assert "## 4. DocType-by-DocType Frappe Flow & Business Logic" in full_md
    assert "## 5. Whitelisted API Endpoints" in full_md
    assert "## 6. Scheduler Jobs & Install/Migrate Automation" in full_md


def test_non_frappe_fallback_flow(tmp_path: Path) -> None:
    (tmp_path / "api.py").write_text(
        """
from fastapi import FastAPI
app = FastAPI()

@app.post("/orders")
def create_order(payload: dict):
    if not payload.get("amount"):
        raise ValueError("amount required")
    return {"ok": True}
""",
        encoding="utf-8",
    )
    bf = extract_business_flow(tmp_path)
    assert bf.is_frappe is False
    assert any(
        ep.symbol == "create_order" and "POST /orders" in ep.event_or_kind
        for ep in bf.service_entrypoints
    )
    md = bf.to_full_markdown()
    assert "Application Entrypoints & Extracted Domain Logic" in md


def test_mcp_cli_prompt_and_analyzer_business_flow_integration(tmp_path: Path) -> None:
    _make_sample_frappe_app(tmp_path)

    mcp_res = extract_business_flows(repo_path=str(tmp_path), doctype="Work Order")
    assert mcp_res["summary"]["workflow_count"] == 1
    assert "Work Order" in mcp_res["doctype_flows"]
    assert "stateDiagram-v2" in mcp_res["workflow_state_mermaids"]["Spec Approval"]

    report = analyze_repository(tmp_path)
    assert report.business_flow_summary["workflow_count"] == 1
    assert "Spec Approval" in report.workflow_state_mermaids
    md = report.to_markdown()
    assert "### Full Business Flow, Frappe Lifecycle & Logic" in md
    assert "Show Workflow State Machine: Spec Approval" in md

    sys_inst = build_system_instruction("repo", has_frappe=True)
    assert "business flow, Frappe lifecycle & domain logic" in sys_inst
    prompt = build_review_prompt(report)
    assert "### Full Business Flow, Frappe Lifecycle & Extracted Logic" in prompt
    assert "2. **Full Business Flow, Frappe Lifecycle & Domain Logic Architecture**" in prompt

    out_md = tmp_path / "repo_out.md"
    out_flow = tmp_path / "flow_out.md"
    out_html = tmp_path / "flow_out.html"
    rc = cli_main(
        [
            "--mode",
            "repo",
            "--repo",
            str(tmp_path),
            "--out-md",
            str(out_md),
            "--out-flow",
            str(out_flow),
            "--out-flow-html",
            str(out_html),
        ]
    )
    assert rc == 0
    flow_txt = out_flow.read_text(encoding="utf-8")
    assert "## 3. Approval Workflows & State Machines" in flow_txt
    assert "stateDiagram-v2" in flow_txt
    html_txt = out_html.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_txt
    assert 'id="astraea-flow-data"' in html_txt
    assert "__ASTRAEA_FLOW_DATA__" not in html_txt
    assert "Work Order" in html_txt

    # Keep mypy happy that RepoReviewReport typing matches
    assert isinstance(report, RepoReviewReport)


def test_field_level_movements_overrides_and_interactive_html(tmp_path: Path) -> None:
    app = tmp_path / "sample_field_app"
    (app / "overrides").mkdir(parents=True)
    (app / "public" / "js").mkdir(parents=True)
    (app / "fixtures").mkdir(parents=True)
    (app / "sample_field_app" / "doctype" / "tanker_spec").mkdir(parents=True)

    (app / "hooks.py").write_text(
        """
app_name = "sample_field_app"
fixtures = ["Property Setter", {"dt": "Custom Field"}]
doc_events = {
    "Work Order": {
        "on_submit": "sample_field_app.overrides.work_order.on_submit",
    }
}
doctype_js = {
    "Sales Order": "public/js/sales_order.js",
}
""",
        encoding="utf-8",
    )

    (app / "sample_field_app" / "doctype" / "tanker_spec" / "tanker_spec.json").write_text(
        json.dumps(
            {
                "doctype": "DocType",
                "name": "Tanker Spec",
                "module": "Engineering",
                "is_submittable": 1,
                "fields": [
                    {"fieldname": "sales_order", "fieldtype": "Link", "options": "Sales Order"},
                    {
                        "fieldname": "customer_name",
                        "fieldtype": "Data",
                        "fetch_from": "sales_order.customer",
                        "read_only": 1,
                    },
                    {
                        "fieldname": "chassis_no",
                        "fieldtype": "Data",
                        "mandatory_depends_on": "eval:doc.is_road_tanker==1",
                        "allow_on_submit": 1,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    (app / "fixtures" / "property_setter.json").write_text(
        json.dumps(
            [
                {
                    "doctype": "Property Setter",
                    "doc_type": "Sales Order",
                    "field_name": "delivery_date",
                    "property": "reqd",
                    "value": "1",
                    "property_type": "Check",
                }
            ]
        ),
        encoding="utf-8",
    )

    (app / "overrides" / "work_order.py").write_text(
        """
import frappe
from frappe.model.mapper import get_mapped_doc

def on_submit(doc, method=None):
    proj = frappe.get_doc({
        "doctype": "Project",
        "sales_order": doc.sales_order,
        "expected_start_date": doc.planned_start_date,
    })
    proj.insert()
    doc.db_set("project", proj.name)
    frappe.db.set_value("Tanker Spec", doc.tanker_spec, "work_order_ref", doc.name)

@frappe.whitelist()
def make_delivery(source_name):
    def postprocess(source, target):
        target.custom_spec = source.tanker_spec
    return get_mapped_doc(
        "Work Order",
        source_name,
        {
            "Work Order": {
                "doctype": "Delivery Note",
                "field_map": {"sales_order": "against_sales_order"},
            }
        },
        postprocess,
    )
""",
        encoding="utf-8",
    )

    (app / "public" / "js" / "sales_order.js").write_text(
        """
frappe.ui.form.on("Sales Order", {
    refresh(frm) {
        frm.set_df_property("delivery_date", "read_only", 1);
        frm.set_query("tanker_spec", () => ({ filters: { docstatus: 1 } }));
        frm.add_custom_button("Create Spec", () => {
            frappe.new_doc("Tanker Spec", {
                sales_order: frm.doc.name,
                requested_date: frm.doc.delivery_date
            });
        });
    }
});
""",
        encoding="utf-8",
    )

    bf = extract_business_flow(tmp_path)
    moves = {
        (m.source_doctype, m.source_field, m.target_doctype, m.target_field, m.mechanism)
        for m in bf.field_movements
    }
    assert ("Sales Order", "customer", "Tanker Spec", "customer_name", "fetch_from") in moves
    assert ("Sales Order", "delivery_date", "Tanker Spec", "requested_date", "js_new_doc") in moves
    assert ("Work Order", "sales_order", "Project", "sales_order", "frappe.get_doc") in moves
    assert ("Project", "name", "Work Order", "project", "doc.db_set") in moves
    assert (
        "Work Order",
        "name",
        "Tanker Spec",
        "work_order_ref",
        "frappe.db.set_value",
    ) in moves
    assert (
        "Work Order",
        "sales_order",
        "Delivery Note",
        "against_sales_order",
        "get_mapped_doc.field_map",
    ) in moves
    assert (
        "Work Order",
        "tanker_spec",
        "Delivery Note",
        "custom_spec",
        "doc_attr_assign",
    ) in moves

    ov_keys = {(o.doctype, o.fieldname, o.property_name, o.source_kind) for o in bf.field_overrides}
    assert ("Sales Order", "delivery_date", "reqd", "Property Setter") in ov_keys
    assert ("Sales Order", "delivery_date", "read_only", "JS set_df_property") in ov_keys
    assert ("Sales Order", "tanker_spec", "query_filter", "JS set_query") in ov_keys
    assert ("Tanker Spec", "chassis_no", "mandatory_depends_on", "Dynamic Expression") in ov_keys

    ff_mmd = bf.to_field_flow_mermaid()
    assert "flowchart LR" in ff_mmd
    assert "Tanker_Spec__customer_name" in ff_mmd

    html = bf.to_interactive_html()
    assert "<!DOCTYPE html>" in html
    assert "__ASTRAEA_FLOW_DATA__" not in html
    assert "cdn.tailwindcss" not in html
    assert "gstatic.com" not in html
    assert "Tanker Spec" in html

    mcp_res = extract_business_flows(repo_path=str(tmp_path), doctype="Tanker Spec")
    assert mcp_res["summary"]["field_movement_count"] >= 6
    assert mcp_res["summary"]["field_override_count"] >= 4
    assert "flowchart LR" in mcp_res["field_flow_mermaid"]
    assert "Tanker Spec" in mcp_res["doctype_field_specs"]
    assert "Property Setter" in mcp_res["hooks_overview"]["fixtures"]


def test_frappe_lowercase_loops_multiform_js_and_studio_cleanliness(tmp_path: Path) -> None:
    """Verify lowercase setup dicts, loops, workflows, multi-form JS, and clean HTML payload."""
    import re

    app = tmp_path / "erp_custom"
    for sub in (
        "utils",
        "custom_methods",
        "api",
        "public/js",
        "test",
        "erp_custom/doctype/opportunity",
        "erp_custom/doctype/opportunity_item",
        "erp_custom/doctype/sales_order",
        "erp_custom/doctype/purchase_order",
        "erp_custom/doctype/event",
        "erp_custom/doctype/event_participants",
        "erp_custom/doctype/grade",
    ):
        (app / sub).mkdir(parents=True)
    (app / "__init__.py").write_text("", encoding="utf-8")
    (app / "utils" / "__init__.py").write_text("", encoding="utf-8")
    (app / "custom_methods" / "__init__.py").write_text("", encoding="utf-8")
    (app / "api" / "__init__.py").write_text("", encoding="utf-8")

    # Minimal JSON schemas so child tables and Link fields resolve statically
    schemas = {
        "opportunity": {
            "doctype": "DocType",
            "name": "Opportunity",
            "module": "CRM",
            "fields": [
                {"fieldname": "custom_location", "fieldtype": "Link", "options": "Branch"},
                {"fieldname": "opportunity_from", "fieldtype": "Data"},
                {
                    "fieldname": "items",
                    "fieldtype": "Table",
                    "options": "Opportunity Item",
                },
            ],
        },
        "opportunity_item": {
            "doctype": "DocType",
            "name": "Opportunity Item",
            "istable": 1,
            "fields": [{"fieldname": "item_code", "fieldtype": "Link", "options": "Item"}],
        },
        "sales_order": {
            "doctype": "DocType",
            "name": "Sales Order",
            "module": "Selling",
            "is_submittable": 1,
            "fields": [
                {"fieldname": "custom_location", "fieldtype": "Link", "options": "Branch"},
                {
                    "fieldname": "company_name",
                    "fieldtype": "Data",
                    "mandatory_depends_on": "eval:(doc.a || doc.b)",
                },
            ],
        },
        "purchase_order": {
            "doctype": "DocType",
            "name": "Purchase Order",
            "module": "Buying",
            "is_submittable": 1,
            "fields": [{"fieldname": "branch", "fieldtype": "Link", "options": "Branch"}],
        },
        "event": {
            "doctype": "DocType",
            "name": "Event",
            "module": "Core",
            "fields": [
                {
                    "fieldname": "event_participants",
                    "fieldtype": "Table",
                    "options": "Event Participants",
                }
            ],
        },
        "event_participants": {
            "doctype": "DocType",
            "name": "Event Participants",
            "istable": 1,
            "fields": [{"fieldname": "reference_docname", "fieldtype": "Dynamic Link"}],
        },
        "grade": {
            "doctype": "DocType",
            "name": "Grade",
            "module": "Setup",
            "fields": [{"fieldname": "grade_name", "fieldtype": "Data", "reqd": 1}],
        },
    }
    for folder, payload in schemas.items():
        (app / "erp_custom" / "doctype" / folder / f"{folder}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    (app / "utils" / "location_doctypes.py").write_text(
        "LOCATION_LOCKED_DOCTYPES = {'Sales Order': 'custom_location', "
        "'Purchase Order': 'branch'}\n"
        "LOCATION_SOURCE_LINKS = {'Purchase Order': (('sales_order', 'Sales Order'),)}\n",
        encoding="utf-8",
    )
    (app / "hooks.py").write_text(
        'app_name = "erp_custom"\n'
        "from erp_custom.utils.location_doctypes import (\n"
        "    LOCATION_LOCKED_DOCTYPES, LOCATION_SOURCE_LINKS,\n"
        ")\n"
        'doctype_js = {"Opportunity": ["public/js/opportunity.js", '
        '"public/js/ticket_origin.js"]}\n'
        'doc_events = {"*": {"before_validate": '
        '["erp_custom.custom_methods.approval.validate_submit_through_workflow"]}}\n'
        "for _dt in LOCATION_SOURCE_LINKS:\n"
        "    doc_events.setdefault(_dt, {}).setdefault('before_validate', []).append(\n"
        "        'erp_custom.custom_methods.location_source.fill_location_from_source'\n"
        "    )\n",
        encoding="utf-8",
    )
    (app / "utils" / "custom_field.py").write_text(
        "custom_fields = {\n"
        "    'Opportunity': [\n"
        "        {'fieldname': 'custom_branch_code', 'fieldtype': 'Data', "
        "'fetch_from': 'custom_location.branch_code'},\n"
        "    ],\n"
        "}\n",
        encoding="utf-8",
    )
    (app / "utils" / "property_setter.py").write_text(
        "from frappe.custom.doctype.property_setter.property_setter import make_property_setter\n"
        "property_setters = [{'doctype': 'Opportunity', 'field_name': 'title', "
        "'property': 'hidden', 'value': 1, 'property_type': 'Check'}]\n"
        "for _fn in ('naming_series', 'status'):\n"
        "    property_setters.append({\n"
        "        'doctype': 'Sales Order', 'field_name': _fn, "
        "'property': 'read_only', 'value': 1, 'property_type': 'Check',\n"
        "    })\n"
        "def ensure_locks():\n"
        "    for fieldname in ('customer', 'branch'):\n"
        "        make_property_setter(\n"
        "            'Sales Order', fieldname, 'read_only_depends_on', 'eval:1', 'Data'\n"
        "        )\n",
        encoding="utf-8",
    )
    (app / "utils" / "workflow_setup.py").write_text(
        "APPROVAL_STATES = ('Draft', 'Approved', 'Rejected')\n"
        "WORKFLOW_DEFINITIONS = [\n"
        "    {\n"
        "        'doctype': 'Sales Order',\n"
        "        'workflow_name': 'Sales Order Approval',\n"
        "        'requesters': ['Sales User'],\n"
        "        'direct': ['Sales Manager'],\n"
        "        'approvers': ['Director'],\n"
        "        'extra_transitions': [('Approved', 'Close', 'Closed', ['Director'])],\n"
        "    },\n"
        "]\n"
        "def _transition(state, action, next_state, role, allow_self):\n"
        "    return {'state': state, 'action': action, 'next_state': next_state}\n"
        "def _apply():\n"
        "    return [\n"
        "        _transition('Draft', 'Approve', approved, 'Director', False),\n"
        "        _transition('Draft', 'Reject', 'Rejected', 'Director', False),\n"
        "    ]\n",
        encoding="utf-8",
    )
    (app / "custom_methods" / "approval.py").write_text(
        "APPROVAL_DOCTYPES = {'Sales Order'}\n"
        "def validate_submit_through_workflow(doc, method=None):\n"
        "    if doc.doctype not in APPROVAL_DOCTYPES:\n"
        "        return\n"
        "    frappe.throw('Approval needed')\n",
        encoding="utf-8",
    )
    (app / "custom_methods" / "location_source.py").write_text(
        "from erp_custom.utils.location_doctypes import (\n"
        "    LOCATION_LOCKED_DOCTYPES, LOCATION_SOURCE_LINKS,\n"
        ")\n"
        "def fill_location_from_source(doc, method=None):\n"
        "    pass\n",
        encoding="utf-8",
    )
    (app / "custom_methods" / "sales_order.py").write_text(
        "DISPATCH_FIELDS = ('po_no', 'lr_no')\n"
        "def copy_dispatch(doc, qt_name):\n"
        "    qt = frappe.get_cached_doc('Quotation', qt_name)\n"
        "    for f in DISPATCH_FIELDS:\n"
        "        doc.set(f, qt.get(f))\n",
        encoding="utf-8",
    )
    (app / "api" / "purchase_order.py").write_text(
        "from frappe.model.mapper import get_mapped_doc\n"
        "def make_po(source_name):\n"
        "    def set_missing(source, target):\n"
        "        target.branch = source.custom_location\n"
        "    child_map = {'name': 'sales_order_item'}\n"
        "    maps = {\n"
        "        'Sales Order': {'doctype': 'Purchase Order'},\n"
        "        'Sales Order Item': {'doctype': 'Purchase Order Item', 'field_map': child_map},\n"
        "    }\n"
        "    return get_mapped_doc('Sales Order', source_name, maps, None, set_missing)\n",
        encoding="utf-8",
    )
    (app / "public" / "js" / "opportunity.js").write_text(
        "const HIDDEN_OPP = ['source', 'campaign'];\n"
        "frappe.ui.form.on('Opportunity Item', { item_code(frm) {} });\n"
        "frappe.ui.form.on('Opportunity', {\n"
        "    setup(frm) {\n"
        "        frm.set_df_property('opportunity_from', 'read_only', 1);\n"
        "        HIDDEN_OPP.forEach((f) => frm.set_df_property(f, 'hidden', 1));\n"
        "    }\n"
        "});\n",
        encoding="utf-8",
    )
    (app / "public" / "js" / "purchase_order.js").write_text(
        "frappe.ui.form.on('Purchase Order', {\n"
        "    onload(frm) {\n"
        "        frappe.db.get_value('Supplier Quotation', 'SQ-1', 'custom_location')\n"
        "            .then((r) => frm.set_value('branch', r.message.custom_location));\n"
        "        frappe.db.get_value('Sales Order', 'SO-1', 'custom_location')\n"
        "            .then((r) => frm.set_value('branch', r.message.custom_location));\n"
        "    }\n"
        "});\n",
        encoding="utf-8",
    )
    (app / "public" / "js" / "customer.js").write_text(
        "frappe.ui.form.on('Customer', {\n"
        "    refresh(frm) {\n"
        "        frappe.new_doc('Event', {\n"
        "            event_participants: [{ reference_docname: frm.doc.name }]\n"
        "        });\n"
        "    }\n"
        "});\n",
        encoding="utf-8",
    )
    # Shared utility JS without form handler must never invent `ticket_origin` DocType
    (app / "public" / "js" / "ticket_origin.js").write_text(
        "function add_btns(frm) { frm.add_custom_button('Open in Helpdesk', () => {}); }\n",
        encoding="utf-8",
    )
    # Test utility must never leak into process graph or custom fields
    (app / "test" / "utils.py").write_text(
        "def make_grade():\n    frappe.get_doc({'doctype': 'Grade'}).insert()\n",
        encoding="utf-8",
    )

    bf = extract_business_flow(tmp_path)
    assert any(
        w.doctype == "Sales Order" and w.name == "Sales Order Approval" for w in bf.workflows
    )
    assert "ticket_origin" not in bf.doctype_flows
    assert "Grade" in bf.doctype_flows
    assert "before_validate" not in bf.doctype_flows["Grade"].hook_events
    assert "before_validate" in bf.doctype_flows["Sales Order"].hook_events

    moves = {
        (m.source_doctype, m.source_field, m.target_doctype, m.target_field, m.mechanism)
        for m in bf.field_movements
    }
    assert ("Branch", "branch_code", "Opportunity", "custom_branch_code", "fetch_from") in moves
    assert (
        "Sales Order",
        "custom_location",
        "Purchase Order",
        "branch",
        "doc_events.source_link",
    ) in moves
    assert (
        "Sales Order",
        "custom_location",
        "Purchase Order",
        "branch",
        "doc_attr_assign",
    ) in moves
    assert ("Sales Order", "custom_location", "Purchase Order", "branch", "js_set_value") in moves
    assert (
        "Supplier Quotation",
        "custom_location",
        "Purchase Order",
        "branch",
        "js_set_value",
    ) in moves
    assert ("Customer", "name", "Event Participants", "reference_docname", "js_new_doc") in moves

    ovs = {(o.doctype, o.fieldname, o.property_name, o.source_kind) for o in bf.field_overrides}
    assert ("Opportunity", "opportunity_from", "read_only", "JS set_df_property") in ovs
    assert ("Opportunity", "source", "hidden", "JS set_df_property") in ovs
    assert ("Opportunity Item", "opportunity_from", "read_only", "JS set_df_property") not in ovs
    assert ("Sales Order", "naming_series", "read_only", "Property Setter") in ovs
    assert ("Sales Order", "customer", "read_only_depends_on", "Property Setter") in ovs
    assert ("Sales Order", "(DocType)", "read_only_depends_on", "Property Setter") not in ovs

    md = bf.to_full_markdown()
    assert r"eval:(doc.a \|\| doc.b)" in md
    html = bf.to_interactive_html()
    m = re.search(r'<script[^>]*id="astraea-flow-data"[^>]*>(.*?)</script>', html, re.S)
    assert m is not None
    payload = json.loads(m.group(1))
    node_ids = {n["id"] for n in payload["nodes"]}
    assert "__new__" not in node_ids
    assert "ticket_origin" not in node_ids


def test_blueprint_erd_dormancy_grouped_workflows_status_and_cascade(tmp_path: Path) -> None:
    """Verify Master/Domain ERDs, dormant filtering, grouped workflows, status, and cascades."""
    app = tmp_path / "erp_blueprint"
    for sub in (
        "erp_blueprint/doctype/legacy_badge",
        "erp_blueprint/doctype/orphan_row",
        "erp_blueprint/doctype/cancel_log",
        "utils",
        "custom_methods",
        "api",
    ):
        (app / sub).mkdir(parents=True)

    (app / "__init__.py").write_text("", encoding="utf-8")
    (app / "hooks.py").write_text(
        """
app_name = "erp_blueprint"
doc_events = {
    "Quotation": {"before_cancel": "erp_blueprint.custom_methods.approval.mark_cancelled"},
    "Sales Order": {"before_cancel": "erp_blueprint.custom_methods.approval.mark_cancelled"},
    "HD Ticket": {"validate": "erp_blueprint.custom_methods.hd_status.enforce_status_rules"},
    # "CRM Deal": {"validate": "erp_blueprint.custom_methods.crm_deal.sync"},
}
after_migrate = [
    "erp_blueprint.utils.custom_field.setup_fields",
    "erp_blueprint.utils.workflow_setup.setup_workflows",
]
""",
        encoding="utf-8",
    )

    (app / "erp_blueprint" / "doctype" / "legacy_badge" / "legacy_badge.json").write_text(
        json.dumps(
            {
                "doctype": "DocType",
                "name": "Legacy Badge",
                "module": "Setup",
                "fields": [
                    {"fieldname": "badge_code", "fieldtype": "Data", "unique": 1, "reqd": 1}
                ],
            }
        ),
        encoding="utf-8",
    )
    (app / "erp_blueprint" / "doctype" / "orphan_row" / "orphan_row.json").write_text(
        json.dumps(
            {
                "doctype": "DocType",
                "name": "Orphan Row",
                "module": "Selling",
                "istable": 1,
                "fields": [{"fieldname": "item_code", "fieldtype": "Link", "options": "Item"}],
            }
        ),
        encoding="utf-8",
    )
    (app / "erp_blueprint" / "doctype" / "cancel_log" / "cancel_log.json").write_text(
        json.dumps(
            {
                "doctype": "DocType",
                "name": "Cancel Log",
                "module": "Selling",
                "fields": [
                    {
                        "fieldname": "sales_order",
                        "fieldtype": "Link",
                        "options": "Sales Order",
                        "reqd": 1,
                    },
                    {"fieldname": "reason", "fieldtype": "Text", "reqd": 1},
                ],
            }
        ),
        encoding="utf-8",
    )

    (app / "utils" / "custom_field.py").write_text(
        """
RETIRED_CUSTOM_FIELDS = {"Item": ["custom_legacy_badge"]}
custom_fields = {
    "Branch": [{"fieldname": "branch_code", "fieldtype": "Data", "unique": 1, "reqd": 1}],
    "Sales Order": [
        {"fieldname": "custom_location", "fieldtype": "Link", "options": "Branch", "reqd": 1},
        {
            "fieldname": "branch_code",
            "fieldtype": "Data",
            "fetch_from": "custom_location.branch_code",
        },
    ],
    "Quotation": [
        {"fieldname": "custom_location", "fieldtype": "Link", "options": "Branch", "reqd": 1},
    ],
    "Purchase Order": [
        {"fieldname": "custom_location", "fieldtype": "Link", "options": "Branch", "reqd": 1},
    ],
    "HD Ticket": [{"fieldname": "branch", "fieldtype": "Link", "options": "Branch"}],
    "CRM Deal": [{"fieldname": "branch", "fieldtype": "Link", "options": "Branch"}],
}
""",
        encoding="utf-8",
    )
    (app / "utils" / "workflow_setup.py").write_text(
        """
def _transition(s0, act, s1, role, self_app):
    return {"state": s0, "action": act, "next_state": s1, "allowed": role}

WORKFLOW_DEFINITIONS = [
    {
        "doctype": "Quotation",
        "workflow_name": "Quotation Approval",
        "approvers": ["Operation Manager"],
    },
    {
        "doctype": "Sales Order",
        "workflow_name": "Sales Order Approval",
        "approvers": ["Operation Manager"],
    },
    {
        "doctype": "Purchase Order",
        "workflow_name": "Purchase Order Approval",
        "approvers": ["Operation Manager"],
    },
]
def setup_workflows():
    _transition("Draft", "Approve", "Approved", "Operation Manager", False)
    _transition("Draft", "Reject", "Rejected", "Operation Manager", False)
""",
        encoding="utf-8",
    )
    (app / "custom_methods" / "approval.py").write_text(
        """
import frappe
def mark_cancelled(doc, method=None):
    frappe.db.set_value(doc.doctype, doc.name, "workflow_state", "Cancelled")
""",
        encoding="utf-8",
    )
    (app / "custom_methods" / "hd_status.py").write_text(
        """
import frappe
OPEN = "Open"
IN_PROGRESS = "In Progress"
WAITING_SUPPLIER = "Waiting for Supplier"
CLOSED = "Closed"
JUNK_REASON = "Junk"

def set_status(ticket, status):
    frappe.db.set_value("HD Ticket", ticket, "status", status)

def enforce_status_rules(doc, method=None):
    if doc.status == WAITING_SUPPLIER:
        set_status(doc.name, IN_PROGRESS)
""",
        encoding="utf-8",
    )
    (app / "api" / "hd_actions.py").write_text(
        """
import frappe
from erp_blueprint.custom_methods.hd_status import (
    CLOSED,
    IN_PROGRESS,
    OPEN,
    WAITING_SUPPLIER,
    set_status,
)

def hold(doc, status):
    doc.status = status
    doc.save()

@frappe.whitelist()
def wait_for_supplier(ticket):
    doc = frappe.get_doc("HD Ticket", ticket)
    if doc.status in (OPEN, IN_PROGRESS):
        hold(doc, WAITING_SUPPLIER)

@frappe.whitelist()
def close_ticket(ticket):
    doc = frappe.get_doc("HD Ticket", ticket)
    hold(doc, CLOSED)
""",
        encoding="utf-8",
    )
    (app / "custom_methods" / "cancel_cascade.py").write_text(
        """
import frappe

class OrderCancelRunner:
    def run(self, sales_order):
        so = frappe.get_doc("Sales Order", sales_order)
        po = frappe.get_doc("Purchase Order", "PO-1")
        if po.docstatus == 1:
            po.cancel()
        mr = frappe.get_doc("Material Request", "MR-1")
        mr.save()
        log = frappe.get_doc({"doctype": "Cancel Log", "sales_order": so.name, "reason": "drop"})
        log.insert()
        so.save()
""",
        encoding="utf-8",
    )

    bf = extract_business_flow(tmp_path)
    dormant_names = {d.doctype for d in bf.dormant_doctypes}
    assert {"Legacy Badge", "Orphan Row", "CRM Deal"}.issubset(dormant_names)
    assert len(bf.custom_status_lifecycles) == 1
    assert bf.custom_status_lifecycles[0].doctype == "HD Ticket"
    assert "Junk" not in bf.custom_status_lifecycles[0].states
    assert any("OrderCancelRunner.run" in c.symbol for c in bf.cascade_flows)

    md = bf.to_full_markdown()
    assert "### Master Architecture ERD (High-Level Cross-Domain Map)" in md
    assert "### Domain 1 ERD" in md
    assert "### Legacy / Dormant DocTypes & Retired Extensions" in md
    assert "### 3A. Approval Workflows" in md
    assert "Shared Approval Flow" in md
    assert "### 3B. HD Ticket Status & Closure Lifecycle" in md
    assert "### 3C." in md
    assert "## 8. Source Verification Index" in md
    assert "hooks.py" in md
    assert "cancel_log.json" in md
    assert "erDiagram" in md
    assert "flowchart TD" in md
    assert "### Executive Swimlane Flowcharts" in md

    boards = bf.to_swimlane_boards()
    assert len(boards) >= 3
    for board in boards:
        cells = [(n.lane_id, n.col) for n in board.nodes]
        assert len(cells) == len(set(cells)), f"Duplicate cell on {board.id}"
        mmd = board.to_mermaid()
        assert mmd.startswith("flowchart LR")
        assert "subgraph lane_" in mmd

    svg_default = bf.to_swimlane_svg(0)
    assert svg_default.startswith("<svg ")
    assert "#F8FAFC" in svg_default

    svg_navy = bf.to_swimlane_svg(0, theme="navy")
    assert svg_navy.startswith("<svg ")
    assert "Sales Process Swimlane Flowchart" in svg_navy
    assert "#082038" in svg_navy
    assert ">YES<" in svg_navy
    assert ">NO<" in svg_navy
    assert "<polygon " in svg_navy

    svg_light = bf.to_swimlane_svg(0, theme="light", technical_labels=True, compact=True)
    assert svg_light.startswith("<svg ")
    assert "#F8FAFC" in svg_light
    assert "Sales Order" in svg_light

    import re

    html_out = bf.to_interactive_html()
    assert 'role="tablist"' in html_out
    assert 'id="tweak-dock"' in html_out
    assert 'id="lineage-lanes-root"' in html_out
    assert "cdn.tailwindcss" not in html_out
    m = re.search(r'<script[^>]*id="astraea-flow-data"[^>]*>(.*?)</script>', html_out, re.S)
    assert m is not None
    studio_payload = json.loads(m.group(1))
    assert len(studio_payload["swimlanes"]) == len(boards)
    lane_bands = {b["id"]: b for b in studio_payload["swimLanes"]}
    assert lane_bands
    for node in studio_payload["nodes"]:
        lid = node["laneId"]
        assert lid in lane_bands
        band = lane_bands[lid]
        assert band["y"] <= node["y"] < band["y"] + band["h"]


def test_required_apps_original_plus_custom_and_folded_sub_doctypes(tmp_path: Path) -> None:
    """Verify original required_apps + custom overlay and parent+child sub-DocType folding."""
    from indexer.business_flow_html import build_studio_payload
    from indexer.frappe_deps import resolve_frappe_dependencies
    from indexer.frappe_process import extract_frappe_process_graph

    bench = tmp_path / "bench"
    base_app = bench / "apps" / "base_erp"
    custom_app = bench / "apps" / "custom_ext"

    for folder in (
        "base_erp/doctype/quotation",
        "base_erp/doctype/quotation_item",
        "base_erp/doctype/sales_order",
        "base_erp/doctype/sales_order_item",
    ):
        (base_app / folder).mkdir(parents=True)
    (base_app / "base_erp" / "__init__.py").write_text("", encoding="utf-8")
    (base_app / "base_erp" / "hooks.py").write_text('app_name = "base_erp"\n', encoding="utf-8")
    (base_app / "base_erp" / "doctype" / "quotation" / "quotation.json").write_text(
        json.dumps(
            {
                "doctype": "DocType",
                "name": "Quotation",
                "module": "Selling",
                "is_submittable": 1,
                "fields": [
                    {"fieldname": "party_name", "fieldtype": "Link", "options": "Customer"},
                    {"fieldname": "items", "fieldtype": "Table", "options": "Quotation Item"},
                ],
            }
        ),
        encoding="utf-8",
    )
    (base_app / "base_erp" / "doctype" / "quotation_item" / "quotation_item.json").write_text(
        json.dumps(
            {
                "doctype": "DocType",
                "name": "Quotation Item",
                "module": "Selling",
                "istable": 1,
                "fields": [{"fieldname": "item_code", "fieldtype": "Link", "options": "Item"}],
            }
        ),
        encoding="utf-8",
    )
    (base_app / "base_erp" / "doctype" / "quotation" / "quotation.py").write_text(
        """
from frappe.model.mapper import get_mapped_doc

def make_sales_order(source_name):
    return get_mapped_doc(
        "Quotation",
        source_name,
        {
            "Quotation": {
                "doctype": "Sales Order",
                "field_map": {"party_name": "customer"},
                "validation": {"docstatus": ["=", 1]},
            },
            "Quotation Item": {
                "doctype": "Sales Order Item",
                "field_map": {"item_code": "item_code"},
            },
        },
    )
""",
        encoding="utf-8",
    )
    (base_app / "base_erp" / "doctype" / "sales_order" / "sales_order.json").write_text(
        json.dumps(
            {
                "doctype": "DocType",
                "name": "Sales Order",
                "module": "Selling",
                "is_submittable": 1,
                "fields": [
                    {"fieldname": "customer", "fieldtype": "Link", "options": "Customer"},
                    {"fieldname": "items", "fieldtype": "Table", "options": "Sales Order Item"},
                ],
            }
        ),
        encoding="utf-8",
    )
    (base_app / "base_erp" / "doctype" / "sales_order_item" / "sales_order_item.json").write_text(
        json.dumps(
            {
                "doctype": "DocType",
                "name": "Sales Order Item",
                "module": "Selling",
                "istable": 1,
                "fields": [{"fieldname": "item_code", "fieldtype": "Link", "options": "Item"}],
            }
        ),
        encoding="utf-8",
    )

    (custom_app / "custom_ext" / "doctype" / "site_survey").mkdir(parents=True)
    (custom_app / "custom_ext" / "overrides").mkdir(parents=True)
    (custom_app / "custom_ext" / "__init__.py").write_text("", encoding="utf-8")
    (custom_app / "custom_ext" / "hooks.py").write_text(
        """
app_name = "custom_ext"
required_apps = ["base_erp"]
doc_events = {
    "Quotation": {"validate": "custom_ext.overrides.qt.carry_survey"}
}
""",
        encoding="utf-8",
    )
    (custom_app / "custom_ext" / "doctype" / "site_survey" / "site_survey.json").write_text(
        json.dumps(
            {
                "doctype": "DocType",
                "name": "Site Survey",
                "module": "Selling",
                "fields": [
                    {"fieldname": "survey_note", "fieldtype": "Data", "reqd": 1},
                ],
            }
        ),
        encoding="utf-8",
    )
    (custom_app / "custom_ext" / "overrides" / "qt.py").write_text(
        """
import frappe

def carry_survey(doc, method=None):
    sv = frappe.get_doc("Site Survey", doc.site_survey)
    so = frappe.new_doc("Sales Order")
    so.custom_survey_summary = sv.survey_note
""",
        encoding="utf-8",
    )

    dep_idx = resolve_frappe_dependencies(custom_app, bench_path=bench)
    proc = extract_frappe_process_graph(custom_app, dep_index=dep_idx)
    bf = extract_business_flow(custom_app, dep_index=dep_idx, process_graph=proc)

    assert "base_erp" in bf.dependency_apps
    assert any(
        tr["from"] == "Quotation" and tr["to"] == "Sales Order" and tr["app"] == "base_erp"
        for tr in bf.original_transitions
    )
    assert bf.child_owner_map.get("Quotation Item") == "Quotation"
    assert bf.child_owner_map.get("Sales Order Item") == "Sales Order"

    moves = {
        (m.source_doctype, m.source_field, m.target_doctype, m.target_field, m.is_custom_app)
        for m in bf.field_movements
    }
    assert ("Quotation", "party_name", "Sales Order", "customer", False) in moves
    assert ("Quotation Item", "item_code", "Sales Order Item", "item_code", False) in moves
    assert ("Site Survey", "survey_note", "Sales Order", "custom_survey_summary", True) in moves

    payload = build_studio_payload(bf)
    by_id = {n["id"]: n for n in payload["nodes"]}
    assert "Quotation" in by_id
    assert "Sales Order" in by_id
    assert by_id["Quotation"]["laneId"] == "SALES"
    assert by_id["Sales Order"]["laneId"] == "SALES"
    assert any(b["id"] == "SALES" for b in payload["swimLanes"])
    # Child tables live inside their owning parent node instead of floating separately
    assert "Quotation Item" not in by_id
    assert "Sales Order Item" not in by_id
    assert "Quotation Item" in by_id["Quotation"]["subtypes"]
    assert "Sales Order Item" in by_id["Sales Order"]["subtypes"]
    assert any(
        e["src"] == "Quotation"
        and e["sf"] == "Quotation Item.item_code"
        and e["dst"] == "Sales Order"
        and e["tf"] == "Sales Order Item.item_code"
        and e["layer"] == "Original"
        for e in payload["edges"]
    )
    assert any(
        e["src"] == "Site Survey" and e["dst"] == "Sales Order" and e["origin"] == "custom"
        for e in payload["edges"]
    )

    boards = bf.to_swimlane_boards()
    assert boards
    qt_nodes = [n for n in boards[0].nodes if n.doctype == "Quotation"]
    assert qt_nodes and "Quotation + Item" in qt_nodes[0].sub_doctype


def test_cross_module_helper_creation_and_metadata_noise_filtered(tmp_path: Path):
    from indexer.frappe_process import extract_frappe_process_graph

    app_root = tmp_path / "helper_app"
    pkg = app_root / "helper_app"
    (pkg / "api").mkdir(parents=True)
    (pkg / "custom_methods").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "hooks.py").write_text(
        """
app_name = "helper_app"
doc_events = {
    "Website RFQ": {"after_insert": "helper_app.api.website.on_rfq"},
    "Workspace": {"on_update": "helper_app.custom_methods.hd_source.sync_ws"},
}
""",
        encoding="utf-8",
    )
    (pkg / "api" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "api" / "website.py").write_text(
        """
import frappe
from helper_app.custom_methods.hd_source import create_ticket_from_quote

@frappe.whitelist(allow_guest=True)
def submit_quote_request(rfq_name):
    rfq = frappe.get_doc("Website RFQ", rfq_name)
    return create_ticket_from_quote(rfq)

def on_rfq(doc, method=None):
    return create_ticket_from_quote(doc)
""",
        encoding="utf-8",
    )
    (pkg / "custom_methods" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "custom_methods" / "hd_source.py").write_text(
        """
import frappe

def _insert_ticket(subject):
    tkt = frappe.new_doc("HD Ticket")
    tkt.subject = subject
    tkt.insert()
    return tkt

def create_ticket_from_quote(rfq):
    return _insert_ticket(rfq.subject)

def sync_ws(doc, method=None):
    cur = frappe.get_doc("Workspace", doc.name)
    nxt = frappe.new_doc("Workspace")
    nxt.title = cur.title
    chart = frappe.new_doc("Dashboard Chart")
    return nxt, chart
""",
        encoding="utf-8",
    )

    proc = extract_frappe_process_graph(app_root)
    assert any(
        tr.from_node == "Website RFQ" and tr.to_node == "HD Ticket"
        for tr in proc.transitions
    )

    bf = extract_business_flow(app_root, process_graph=proc)
    all_pairs = {
        (tr["from"], tr["to"])
        for tr in (bf.custom_transitions + bf.original_transitions)
    }
    assert ("Website RFQ", "HD Ticket") in all_pairs
    assert all(
        src != dst
        and src not in {"Workspace", "Dashboard Chart"}
        and dst not in {"Workspace", "Dashboard Chart"}
        for src, dst in all_pairs
    )


def _make_full_erplike_bench(tmp_path: Path) -> Path:
    bench = tmp_path / "bench"
    base_pkg = bench / "apps" / "base_erp" / "base_erp"
    custom_pkg = bench / "apps" / "custom_biz" / "custom_biz"

    for dt_name in (
        "Lead",
        "Customer",
        "Opportunity",
        "Quotation",
        "Sales Order",
        "Delivery Note",
        "Sales Invoice",
        "Payment Entry",
        "Material Request",
        "Request for Quotation",
        "Supplier Quotation",
        "Purchase Order",
        "Purchase Receipt",
        "Purchase Invoice",
        "Stock Entry",
        "Branch",
        "Cost Center",
        "Warehouse",
        "Work Order",
        "BOM",
        "Job Card",
        "Dunning",
        "POS Invoice",
        "Bill of Entry",
    ):
        slug = dt_name.lower().replace(" ", "_")
        d = base_pkg / "doctype" / slug
        d.mkdir(parents=True)
        (d / f"{slug}.json").write_text(
            json.dumps(
                {
                    "doctype": "DocType",
                    "name": dt_name,
                    "module": "ERP",
                    "fields": [{"fieldname": "naming_series", "fieldtype": "Data"}],
                }
            ),
            encoding="utf-8",
        )

    (base_pkg / "__init__.py").write_text("", encoding="utf-8")
    (base_pkg / "hooks.py").write_text('app_name = "base_erp"\n', encoding="utf-8")
    (base_pkg / "selling.py").write_text(
        """
from frappe.model.mapper import get_mapped_doc

def make_opportunity(source_name):
    return get_mapped_doc("Lead", source_name, {"Lead": {"doctype": "Opportunity"}})

def make_quotation_from_lead(source_name):
    return get_mapped_doc("Lead", source_name, {"Lead": {"doctype": "Quotation"}})

def make_quotation(source_name):
    return get_mapped_doc(
        "Opportunity",
        source_name,
        {"Opportunity": {"doctype": "Quotation", "field_map": {"party_name": "party_name"}}},
    )

def make_sales_order(source_name):
    return get_mapped_doc(
        "Quotation",
        source_name,
        {"Quotation": {"doctype": "Sales Order", "field_map": {"party_name": "customer"}}},
    )

def make_delivery_note(source_name):
    return get_mapped_doc(
        "Sales Order",
        source_name,
        {"Sales Order": {"doctype": "Delivery Note", "field_map": {"customer": "customer"}}},
    )

def make_sales_invoice(source_name):
    return get_mapped_doc(
        "Delivery Note",
        source_name,
        {"Delivery Note": {"doctype": "Sales Invoice", "field_map": {"customer": "customer"}}},
    )

def make_payment(source_name):
    return get_mapped_doc(
        "Sales Invoice",
        source_name,
        {"Sales Invoice": {"doctype": "Payment Entry", "field_map": {"customer": "party"}}},
    )

def make_mr(source_name):
    return get_mapped_doc(
        "Sales Order", source_name, {"Sales Order": {"doctype": "Material Request"}}
    )

def make_rfq(source_name):
    return get_mapped_doc(
        "Material Request",
        source_name,
        {"Material Request": {"doctype": "Request for Quotation"}},
    )

def make_sq(source_name):
    return get_mapped_doc(
        "Request for Quotation",
        source_name,
        {"Request for Quotation": {"doctype": "Supplier Quotation"}},
    )

def make_po(source_name):
    return get_mapped_doc(
        "Supplier Quotation",
        source_name,
        {"Supplier Quotation": {"doctype": "Purchase Order"}},
    )

def make_pr(source_name):
    return get_mapped_doc(
        "Purchase Order",
        source_name,
        {"Purchase Order": {"doctype": "Purchase Receipt"}},
    )

def make_pi(source_name):
    return get_mapped_doc(
        "Purchase Receipt",
        source_name,
        {"Purchase Receipt": {"doctype": "Purchase Invoice"}},
    )

def make_mfg(source_name):
    return get_mapped_doc("BOM", source_name, {"BOM": {"doctype": "Work Order"}})

def make_jc(source_name):
    return get_mapped_doc("Work Order", source_name, {"Work Order": {"doctype": "Job Card"}})
""",
        encoding="utf-8",
    )

    for sub in ("api", "custom_methods", "utils", "public/js"):
        (custom_pkg / sub).mkdir(parents=True)
    for dt_name in ("Website RFQ", "HD Ticket", "HD Ticket Closure"):
        slug = dt_name.lower().replace(" ", "_")
        d = custom_pkg / "doctype" / slug
        d.mkdir(parents=True)
        (d / f"{slug}.json").write_text(
            json.dumps(
                {
                    "doctype": "DocType",
                    "name": dt_name,
                    "module": "Support",
                    "fields": [{"fieldname": "subject", "fieldtype": "Data"}],
                }
            ),
            encoding="utf-8",
        )

    (custom_pkg / "__init__.py").write_text("", encoding="utf-8")
    (custom_pkg / "hooks.py").write_text(
        """
app_name = "custom_biz"
required_apps = ["base_erp"]
doctype_js = {"Sales Order": "public/js/sales_order.js"}
override_whitelisted_methods = {
    "base_erp.selling.make_opportunity": "custom_biz.api.lead.blocked_lead_opportunity",
    "base_erp.selling.make_quotation_from_lead": "custom_biz.api.lead.blocked_lead_quotation",
}
doc_events = {
    "Website RFQ": {"after_insert": "custom_biz.custom_methods.hd.on_rfq"},
    "HD Ticket": {"validate": "custom_biz.custom_methods.hd.on_ticket"},
    "HD Ticket Closure": {"on_update": "custom_biz.api.hd_closure.on_closure"},
    "Quotation": {"validate": "custom_biz.custom_methods.sales.on_qt"},
    "Sales Order": {"on_submit": "custom_biz.custom_methods.sales.on_so"},
    "Delivery Note": {"on_submit": "custom_biz.custom_methods.sales.on_dn"},
    "Sales Invoice": {"validate": "custom_biz.custom_methods.sales.on_si"},
    "Purchase Order": {"on_submit": "custom_biz.custom_methods.buying.on_po"},
    "Purchase Receipt": {"before_submit": "custom_biz.custom_methods.buying.on_pr"},
    "Stock Entry": {"validate": "custom_biz.custom_methods.stock.on_se"},
    "Branch": {"after_insert": "custom_biz.custom_methods.stock.on_branch"},
}
""",
        encoding="utf-8",
    )
    (custom_pkg / "public" / "js" / "sales_order.js").write_text(
        (
            'frappe.ui.form.on("Sales Order", { refresh(frm) '
            '{ frm.add_custom_button("Cancel Items", () => {}); } });'
        ),
        encoding="utf-8",
    )
    (custom_pkg / "api" / "__init__.py").write_text("", encoding="utf-8")
    (custom_pkg / "api" / "lead.py").write_text(
        (
            "import frappe\n"
            "def blocked_lead_opportunity(source_name):\n"
            '    frappe.throw("Convert Lead to Customer first")\n'
            "def blocked_lead_quotation(source_name):\n"
            '    frappe.throw("Convert Lead to Customer first")\n'
        ),
        encoding="utf-8",
    )
    (custom_pkg / "api" / "hd_closure.py").write_text(
        (
            "import frappe\n"
            "def on_closure(doc, method=None):\n"
            '    if doc.workflow_state == "Approved":\n'
            '        frappe.db.set_value("HD Ticket", doc.ticket, "status", "Closed")\n'
        ),
        encoding="utf-8",
    )
    (custom_pkg / "utils" / "workflows.py").write_text(
        """
WORKFLOWS = [
    {"doctype": "SO", "document_type": "Sales Order", "states": ["Pending", "Approved"]},
    {"doctype": "PO", "document_type": "Purchase Order", "states": ["Pending", "Approved"]},
    {"doctype": "HD", "document_type": "HD Ticket Closure", "states": ["Pending", "Approved"]},
]
def setup_workflows():
    return ("Sales Order", "Purchase Order", "HD Ticket Closure")
""",
        encoding="utf-8",
    )
    (custom_pkg / "custom_methods" / "__init__.py").write_text("", encoding="utf-8")
    (custom_pkg / "custom_methods" / "hd.py").write_text(
        """
import frappe
def on_rfq(doc, method=None):
    t = frappe.new_doc("HD Ticket")
    t.subject = doc.subject
    return t
def on_ticket(doc, method=None):
    if doc.create_opp:
        o = frappe.new_doc("Opportunity")
        o.party_name = doc.customer
        return o
""",
        encoding="utf-8",
    )
    (custom_pkg / "custom_methods" / "sales.py").write_text(
        """
import frappe
def on_qt(doc, method=None):
    if not doc.party_name:
        frappe.throw("Customer missing")
def on_so(doc, method=None):
    if not doc.customer:
        frappe.throw("Approval required")
def on_dn(doc, method=None):
    doc.pod_status = "Pending"
def on_si(doc, method=None):
    if not doc.ewaybill:
        frappe.throw("GST & e-Waybill required; POD proof missing")
""",
        encoding="utf-8",
    )
    (custom_pkg / "custom_methods" / "buying.py").write_text(
        """
import frappe
def on_po(doc, method=None):
    if doc.grand_total <= 0:
        frappe.throw("PO rate exceeds Sales Order lock")
def on_pr(doc, method=None):
    if not frappe.db.get_single_value("Buying Settings", "pr_required"):
        frappe.throw("GRN-First Lock: Purchase Receipt mandatory before Purchase Invoice")
""",
        encoding="utf-8",
    )
    (custom_pkg / "custom_methods" / "stock.py").write_text(
        """
import frappe
def on_se(doc, method=None):
    if doc.purpose == "Material Transfer" and not doc.ewaybill:
        frappe.throw("Inter-branch e-Waybill mandatory above threshold")
def on_branch(doc, method=None):
    cc = frappe.new_doc("Cost Center")
    cc.cost_center_name = doc.branch
    return cc
""",
        encoding="utf-8",
    )
    return bench / "apps" / "custom_biz"


def test_verified_swimlane_o2c_p2p_gst_and_actor_ownership(tmp_path: Path):
    from indexer.frappe_deps import resolve_frappe_dependencies
    from indexer.frappe_process import extract_frappe_process_graph

    custom_app = _make_full_erplike_bench(tmp_path)
    dep_idx = resolve_frappe_dependencies(custom_app, bench_path=tmp_path / "bench")
    proc = extract_frappe_process_graph(custom_app, dep_index=dep_idx)
    assert any(
        tr.from_node == "Lead" and tr.overridden_by
        for tr in proc.transitions
    )

    bf = extract_business_flow(custom_app, dep_index=dep_idx, process_graph=proc)
    boards = {b.id: b for b in bf.to_swimlane_boards()}
    o2c = boards["o2c_swimlane"]
    col_by_dt = {n.doctype: n.col for n in o2c.nodes if n.doctype}
    assert col_by_dt["Delivery Note"] < col_by_dt["Sales Invoice"] <= col_by_dt["Payment Entry"]
    assert not any(
        e.src == "n_hd" and e.dst == "n_lead" for e in o2c.edges
    )

    p2p = boards["p2p_swimlane"]
    assert all(n.doctype != "Bill of Entry" for n in p2p.nodes)

    if "gst_swimlane" in boards:
        gst = boards["gst_swimlane"]
        assert all(n.doctype != "Bill of Entry" for n in gst.nodes)

    if "status_0" in boards:
        owner_nodes = [
            n for n in boards["status_0"].nodes if "Owner" in n.label or "Closure" in n.label
        ]
        assert owner_nodes and all(n.lane_id == "SUPPORT" for n in owner_nodes)


def test_studio_payload_storyboards_plain_labels_and_noise_cap(tmp_path: Path):
    from indexer.business_flow_html import build_studio_payload
    from indexer.frappe_deps import resolve_frappe_dependencies
    from indexer.frappe_process import extract_frappe_process_graph

    custom_app = _make_full_erplike_bench(tmp_path)
    dep_idx = resolve_frappe_dependencies(custom_app, bench_path=tmp_path / "bench")
    proc = extract_frappe_process_graph(custom_app, dep_index=dep_idx)
    bf = extract_business_flow(custom_app, dep_index=dep_idx, process_graph=proc)

    payload = build_studio_payload(bf)
    node_ids = {n["id"] for n in payload["nodes"]}
    assert len(payload["nodes"]) <= 30
    assert "Dunning" not in node_ids
    assert "BOM" not in node_ids
    assert "Job Card" not in node_ids
    assert "Sales Order" in node_ids
    assert "Purchase Order" in node_ids

    assert payload["defaultPreset"] == "story_sales"
    preset_ids = {p["id"] for p in payload["presets"]}
    assert {"story_sales", "story_buying", "story_ops", "ALL"}.issubset(preset_ids)

    assert all(n.get("plainTitle") for n in payload["nodes"])
    for n in payload["nodes"]:
        for f in n.get("fields", []):
            assert f.get("label")
    for e in payload["edges"]:
        assert e.get("plainSf") and e.get("plainTf") and e.get("plainSummary")

    html = bf.to_interactive_html()
    assert 'id="app-shell" class="theme-light"' in html
    assert "DEFAULT_PRESET" in html


def test_business_flow_unused_functions_markdown_html_and_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from indexer.business_flow_html import build_studio_payload
    from mcp_server.code_index_server import extract_business_flows

    repo = tmp_path / "py_service"
    pkg = repo / "svc"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "app.py").write_text(
        """
def live_helper(v: int) -> int:
    return v + 1

def main_handler(x: int) -> int:
    if x < 0:
        raise ValueError("bad")
    return live_helper(x)

def completely_dead_helper(y: int) -> int:
    a = y * 2
    return a + 3
""",
        encoding="utf-8",
    )

    bf = extract_business_flow(repo)
    assert bf.unused_functions
    dead_syms = {u.symbol: u for u in bf.unused_functions}
    assert "completely_dead_helper" in dead_syms
    assert dead_syms["completely_dead_helper"].category == "dead_function"
    assert "live_helper" not in dead_syms

    summary = bf.to_summary_dict()
    assert summary["unused_function_count"] >= 1
    assert summary["dead_function_count"] >= 1

    md = bf.to_full_markdown()
    assert "### 7C. Unused & Dead Functions (Static Call & Hook Audit)" in md
    assert "completely_dead_helper" in md

    payload = build_studio_payload(bf)
    assert any(u["symbol"] == "completely_dead_helper" for u in payload["unusedFunctions"])

    html = bf.to_interactive_html()
    assert 'id="btn-mode-unused"' in html
    assert 'id="unused-workspace"' in html
    assert "renderUnusedWorkspace" in html
    assert "completely_dead_helper" in html

    monkeypatch.setenv("ASTRAEA_ALLOWED_ROOTS", str(tmp_path))
    mcp_res = extract_business_flows(str(repo))
    assert any(u["symbol"] == "completely_dead_helper" for u in mcp_res["unused_functions"])





