"""Tests for full business flow, Frappe lifecycle, workflow state machines, and logic rules."""

from __future__ import annotations

import json
from pathlib import Path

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
    assert any(
        r.kind == "validation_guard" and "Compliance Blocked" in r.summary
        for r in wo_rules
    )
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
        ]
    )
    assert rc == 0
    flow_txt = out_flow.read_text(encoding="utf-8")
    assert "## 3. Approval Workflows & State Machines" in flow_txt
    assert "stateDiagram-v2" in flow_txt

    # Keep mypy happy that RepoReviewReport typing matches
    assert isinstance(report, RepoReviewReport)
