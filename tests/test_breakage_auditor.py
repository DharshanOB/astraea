"""Tests for static Functional Breakages Auditor (BreakageAuditor) and UI/MCP/PR outputs."""

from __future__ import annotations

import json
from pathlib import Path

from indexer.business_flow import extract_business_flow
from indexer.business_flow_html import build_studio_payload
from mcp_server.code_index_server import extract_business_flows
from pr_bot.analyzer import analyze_repository


def _write_dt(
    app_pkg: Path,
    module: str,
    dt_name: str,
    fields: list[dict[str, object]],
    *,
    permissions: list[dict[str, object]] | None = None,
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
        "permissions": permissions
        if permissions is not None
        else [{"role": "System Manager", "read": 1, "write": 1, "create": 1, "submit": 1}],
    }
    (dt_dir / f"{slug}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_hook_js_api_lineage_workflow_rbac_and_dormant_breakages(tmp_path: Path) -> None:
    bench = tmp_path / "bench"
    erp_pkg = bench / "apps" / "erpnext" / "erpnext"
    erp_pkg.mkdir(parents=True)
    (erp_pkg / "__init__.py").write_text("", encoding="utf-8")
    (erp_pkg / "hooks.py").write_text('app_name = "erpnext"\n', encoding="utf-8")
    _write_dt(
        erp_pkg,
        "buying",
        "Supplier",
        [
            {"fieldname": "supplier_name", "fieldtype": "Data"},
            {"fieldname": "supplier_group", "fieldtype": "Link"},
            {"fieldname": "country", "fieldtype": "Link"},
        ],
        is_submittable=0,
    )
    _write_dt(
        erp_pkg,
        "buying",
        "Purchase Order",
        [
            {"fieldname": "supplier", "fieldtype": "Link", "options": "Supplier"},
            {"fieldname": "company", "fieldtype": "Data"},
            {"fieldname": "transaction_date", "fieldtype": "Date"},
        ],
        permissions=[
            {"role": "Purchase User", "read": 1, "write": 1, "create": 1, "submit": 1},
            {"role": "Auditor", "read": 1, "write": 0, "create": 0, "submit": 0},
        ],
    )

    # Third-party dependency with Custom Field using dynamic helper (should not blame custom app)
    gst_pkg = bench / "apps" / "india_compliance" / "india_compliance"
    (gst_pkg / "gst_india" / "constants").mkdir(parents=True)
    (gst_pkg / "__init__.py").write_text("", encoding="utf-8")
    (gst_pkg / "hooks.py").write_text('app_name = "india_compliance"\n', encoding="utf-8")
    (gst_pkg / "gst_india" / "constants" / "custom_fields.py").write_text(
        'CUSTOM_FIELDS = {"Purchase Order": [{"fieldname": "supplier_gstin", '
        '"fieldtype": "Data", "fetch_from": "supplier.gstin"}]}\n',
        encoding="utf-8",
    )

    app_root = bench / "apps" / "custom_erp"
    pkg = app_root / "custom_erp"
    (pkg / "api").mkdir(parents=True)
    (pkg / "handlers").mkdir(parents=True)
    (pkg / "public" / "js").mkdir(parents=True)
    (pkg / "fixtures").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "hooks.py").write_text(
        """
app_name = "custom_erp"
required_apps = ["erpnext", "india_compliance"]
doctype_js = {
    "Purchase Order": "public/js/po.js",
    "Supplier": "public/js/missing_supplier.js",
}
doc_events = {
    "Purchase Order": {
        "on_submit": "custom_erp.handlers.order.on_po_submit",
        "on_update_after_submit": "custom_erp.handlers.order.on_po_after_submit",
    }
}
override_whitelisted_methods = {
    "custom_erp.api.ops.legacy_redirect": "custom_erp.api.ops.valid_ep",
}
""",
        encoding="utf-8",
    )

    # Target custom DocType with custom mandatory field + restricted permissions
    _write_dt(
        pkg,
        "ops",
        "Gate Pass",
        [
            {"fieldname": "po_ref", "fieldtype": "Link", "options": "Purchase Order"},
            {
                "fieldname": "custom_gate_no",
                "fieldtype": "Data",
                "reqd": 1,
                "is_custom": 1,
            },
            {"fieldname": "custom_notes", "fieldtype": "Small Text", "allow_on_submit": 0},
        ],
        permissions=[
            {"role": "Gate Officer", "read": 1, "write": 1, "create": 1, "submit": 1},
            {"role": "Purchase User", "read": 1, "write": 0, "create": 0, "submit": 0},
        ],
    )
    # Dormant uninstalled CRM extension referenced by active Python handler
    (pkg / "fixtures" / "custom_field.json").write_text(
        json.dumps(
            [
                {
                    "doctype": "Custom Field",
                    "dt": "Purchase Order",
                    "fieldname": "custom_bad_fetch",
                    "fieldtype": "Data",
                    "fetch_from": "supplier.nonexistent_col",
                },
                {
                    "doctype": "Custom Field",
                    "dt": "Purchase Order",
                    "fieldname": "custom_post_lock",
                    "fieldtype": "Data",
                    "allow_on_submit": 0,
                },
                {
                    "doctype": "Custom Field",
                    "dt": "CRM Deal",
                    "fieldname": "custom_ref",
                    "fieldtype": "Data",
                },
            ]
        ),
        encoding="utf-8",
    )
    # Workflow with doc_status=0 dead-end state + RBAC permission mismatch + Cancelled doc_status=2
    (pkg / "fixtures" / "workflow.json").write_text(
        json.dumps(
            [
                {
                    "doctype": "Workflow",
                    "name": "PO Audit Flow",
                    "workflow_name": "PO Audit Flow",
                    "document_type": "Purchase Order",
                    "is_active": 1,
                    "states": [
                        {"state": "Draft", "doc_status": 0},
                        {"state": "Stuck Hold", "doc_status": 0},
                        {"state": "Approved", "doc_status": 1},
                        {"state": "Cancelled", "doc_status": 2},
                    ],
                    "transitions": [
                        {
                            "state": "Draft",
                            "action": "Hold",
                            "next_state": "Stuck Hold",
                            "allowed": "Purchase User",
                        },
                        {
                            "state": "Draft",
                            "action": "Audit Approve",
                            "next_state": "Approved",
                            "allowed": "Auditor",
                        },
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    (pkg / "api" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "api" / "ops.py").write_text(
        """
import frappe

@frappe.whitelist()
def valid_ep():
    return "ok"

def private_helper():
    return "no decorator"
""",
        encoding="utf-8",
    )
    (pkg / "handlers" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "handlers" / "order.py").write_text(
        """
import frappe

def on_po_submit(doc, method=None):
    # Creates Gate Pass without ignore_permissions or ignore_mandatory -> both should flag
    gp = frappe.new_doc("Gate Pass")
    gp.po_ref = doc.name
    gp.insert()
    # Dynamic dict expression in db.set_value should NOT false-positive
    updates = {"company": "ACME"}
    frappe.db.set_value("Purchase Order", doc.name, updates)
    # Literal missing field in db_set SHOULD flag
    doc.db_set("nonexistent_column", "123")
    # Active handler referencing dormant CRM Deal SHOULD flag
    frappe.new_doc("CRM Deal")

def on_po_after_submit(doc, method=None):
    doc.custom_post_lock = "mutated_after_submit"
""",
        encoding="utf-8",
    )
    (pkg / "public" / "js" / "po.js").write_text(
        """
frappe.ui.form.on("Purchase Order", {
    refresh(frm) {
        frappe.call({ method: "custom_erp.api.ops.legacy_redirect" });
        frappe.call({ method: "custom_erp.api.ops.missing_endpoint" });
        frappe.call({ method: "custom_erp.api.ops.private_helper" });
        // frappe.call({ method: "custom_erp.api.ops.commented_out_call" });
    }
});
""",
        encoding="utf-8",
    )

    report = extract_business_flow(app_root)
    codes = {b.code for b in report.functional_breakages}
    by_code: dict[str, list[str]] = {}
    for b in report.functional_breakages:
        by_code.setdefault(b.code, []).append(b.summary)

    assert "BROKEN_DOCTYPE_JS" in codes
    assert "BROKEN_JS_API_CALL" in codes
    assert "UNWHITELISTED_JS_API_CALL" in codes
    assert "BROKEN_FETCH_FROM" in codes
    assert "MISSING_MUTATED_FIELD" in codes
    assert "UNMAPPED_REQUIRED_TARGET_FIELD" in codes
    assert "POST_SUBMIT_LOCKED_MUTATION" in codes
    assert "WORKFLOW_DEAD_END_STATE" in codes
    assert "WORKFLOW_ROLE_LACKS_DOCPERM" in codes
    assert "CASCADE_PERMISSION_MISMATCH" in codes
    assert "ACTIVE_REF_TO_DORMANT_DOCTYPE" in codes

    # Verify false-positive suppressions explicitly
    assert not any("commented_out_call" in s for s in by_code.get("BROKEN_JS_API_CALL", ()))
    assert not any("legacy_redirect" in s for s in by_code.get("BROKEN_JS_API_CALL", ()))
    assert not any("supplier_gstin" in s for s in by_code.get("BROKEN_FETCH_FROM", ()))
    assert not any("updates" in s for s in by_code.get("MISSING_MUTATED_FIELD", ()))
    assert not any("Cancelled" in s for s in by_code.get("WORKFLOW_UNREACHABLE_STATE", ()))

    md = report.to_full_markdown()
    assert "### 1C. Detected Functional Breakages" in md
    assert "`WORKFLOW_ROLE_LACKS_DOCPERM`" in md

    payload = build_studio_payload(report)
    assert len(payload["functionalBreakages"]) >= 10
    html_out = report.to_interactive_html()
    assert "btn-mode-breakages" in html_out
    assert '"functionalBreakages"' in html_out

    mcp_res = extract_business_flows(str(app_root), bench_path=str(bench))
    assert len(mcp_res["functional_breakages"]) >= 10

    repo_rep = analyze_repository(app_root, bench_path=bench)
    finding_cats = {f.category for f in repo_rep.findings}
    assert "BROKEN_JS_API_CALL" in finding_cats
    assert "WORKFLOW_ROLE_LACKS_DOCPERM" in finding_cats


def test_absorbed_roles_and_ignore_flags_suppress_false_positives(tmp_path: Path) -> None:
    bench = tmp_path / "bench"
    app_root = bench / "apps" / "clean_erp"
    pkg = app_root / "clean_erp"
    (pkg / "handlers").mkdir(parents=True)
    (pkg / "setup").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "hooks.py").write_text(
        """
app_name = "clean_erp"
doc_events = {
    "Source Doc": {"on_submit": "clean_erp.handlers.flow.on_src_submit"}
}
""",
        encoding="utf-8",
    )
    _write_dt(
        pkg,
        "core",
        "Source Doc",
        [{"fieldname": "title", "fieldtype": "Data"}],
        permissions=[
            {"role": "Branch Lead", "read": 1, "write": 1, "create": 1, "submit": 1},
        ],
    )
    _write_dt(
        pkg,
        "core",
        "Target Doc",
        [
            {"fieldname": "src", "fieldtype": "Link", "options": "Source Doc"},
            {"fieldname": "req_flag", "fieldtype": "Data", "reqd": 1, "is_custom": 1},
        ],
        permissions=[
            {"role": "Standard Approver", "read": 1, "write": 1, "create": 1, "submit": 1},
        ],
    )
    (pkg / "setup" / "rbac.json").write_text(
        json.dumps(
            {
                "roles": {
                    "Branch Lead": {
                        "absorbs": ["Standard Approver"],
                        "doctypes": {
                            "Source Doc": [{"read": 1, "write": 1, "create": 1, "submit": 1}]
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (pkg / "handlers" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "handlers" / "flow.py").write_text(
        """
import frappe

def on_src_submit(doc, method=None):
    t = frappe.new_doc("Target Doc")
    t.src = doc.name
    t.insert(ignore_permissions=True, ignore_mandatory=True)
""",
        encoding="utf-8",
    )

    report = extract_business_flow(app_root)
    codes = {b.code for b in report.functional_breakages}
    assert "CASCADE_PERMISSION_MISMATCH" not in codes
    assert "UNMAPPED_REQUIRED_TARGET_FIELD" not in codes


def test_blocked_transition_leaves_dead_end() -> None:
    from indexer.breakage_auditor import audit_functional_breakages
    from indexer.business_flow import BusinessFlowReport, DocTypeFlowProfile

    report = BusinessFlowReport(
        is_frappe=True,
        app_names=["custom_app"],
        doctype_flows={
            "Lead": DocTypeFlowProfile(
                doctype="Lead", app="erpnext", module="CRM", is_custom_doctype=False
            ),
            "Opportunity": DocTypeFlowProfile(
                doctype="Opportunity", app="erpnext", module="CRM", is_custom_doctype=False
            ),
        },
        original_transitions=[
            {
                "from": "Lead",
                "to": "Opportunity",
                "overridden_by": "custom_app.api.lead.block_lead_to_opp",
            }
        ],
    )
    breakages = audit_functional_breakages(report)
    assert any(b.code == "BLOCKED_PROCESS_GAP" and b.doctype == "Lead" for b in breakages)


def test_non_frappe_repo_has_no_frappe_breakages(tmp_path: Path) -> None:
    repo = tmp_path / "plain"
    repo.mkdir()
    (repo / "main.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    report = extract_business_flow(repo)
    assert report.functional_breakages == []


def test_python_role_perms_selective_override_and_admin_cascade_accuracy(tmp_path: Path) -> None:
    """Verify Python Custom DocPerm, selective override recognition, and Admin/insert flags."""
    bench = tmp_path / "bench"
    erp_pkg = bench / "apps" / "erpnext" / "erpnext"
    (erp_pkg / "buying" / "doctype" / "request_for_quotation").mkdir(parents=True)
    (erp_pkg / "accounts" / "doctype" / "purchase_invoice").mkdir(parents=True)
    (erp_pkg / "stock" / "doctype" / "stock_entry").mkdir(parents=True)
    (erp_pkg / "__init__.py").write_text("", encoding="utf-8")
    (erp_pkg / "hooks.py").write_text('app_name = "erpnext"\n', encoding="utf-8")

    # Purchase Invoice lacks Purchase Manager in JSON; Sales User has write (will be revoked)
    _write_dt(
        erp_pkg,
        "accounts",
        "Purchase Invoice",
        [{"fieldname": "supplier", "fieldtype": "Data"}],
        permissions=[
            {"role": "Accounts User", "read": 1, "write": 1, "create": 1, "submit": 1},
            {"role": "Sales User", "read": 1, "write": 1, "create": 1, "submit": 1},
        ],
    )
    # Quality Inspection requester lacks Stock Entry perm -> rescued by set_user/insert
    _write_dt(
        erp_pkg,
        "stock",
        "Stock Entry",
        [{"fieldname": "purpose", "fieldtype": "Data"}],
        permissions=[{"role": "Stock User", "read": 1, "write": 1, "create": 1, "submit": 1}],
    )
    _write_dt(
        erp_pkg,
        "stock",
        "Quality Inspection",
        [{"fieldname": "item_code", "fieldtype": "Data"}],
        permissions=[{"role": "Quality Manager", "read": 1, "write": 1, "create": 1, "submit": 1}],
    )
    _write_dt(
        erp_pkg,
        "buying",
        "Request for Quotation",
        [{"fieldname": "company", "fieldtype": "Data"}],
        permissions=[{"role": "Purchase User", "read": 1, "write": 1, "create": 1, "submit": 1}],
    )
    (
        erp_pkg / "buying" / "doctype" / "request_for_quotation" / "request_for_quotation.py"
    ).write_text(
        """
class RequestforQuotation:
    def validate(self):
        self.check_suppliers()
        self.check_items()
        self.set_item_names()
        self.calc_uoms()
        self.update_email_id()
""",
        encoding="utf-8",
    )

    app_root = bench / "apps" / "custom_biz"
    pkg = app_root / "custom_biz"
    (pkg / "utils").mkdir(parents=True)
    (pkg / "overrides").mkdir(parents=True)
    (pkg / "fixtures").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "hooks.py").write_text(
        """
app_name = "custom_biz"
required_apps = ["erpnext"]
override_doctype_class = {
    "Request for Quotation": "custom_biz.overrides.rfq.CustomRFQ",
    "Purchase Invoice": "custom_biz.overrides.pi.BadPI",
}
doc_events = {
    "Quality Inspection": {"on_submit": "custom_biz.overrides.qi.on_qi_submit"},
    "Stock Entry": {"on_submit": "custom_biz.overrides.se.on_se_submit"},
}
""",
        encoding="utf-8",
    )
    # Python role grants FULL_ACCESS to Purchase Manager and revokes Sales User to NO_ACCESS
    (pkg / "utils" / "workflow_setup.py").write_text(
        """
FULL_ACCESS = {"read": 1, "write": 1, "create": 1, "submit": 1}
NO_ACCESS = {"read": 0, "write": 0, "create": 0, "submit": 0}
ROLE_PERMISSIONS_CONFIG = {
    "Purchase Invoice": [
        {"role": "Purchase Manager", **FULL_ACCESS},
        {"role": "Sales User", **NO_ACCESS},
    ],
}
""",
        encoding="utf-8",
    )
    # Purchase Invoice Approval allows Purchase Manager (valid via Python) AND Sales User (revoked!)
    (pkg / "fixtures" / "workflow.json").write_text(
        json.dumps(
            [
                {
                    "doctype": "Workflow",
                    "name": "Purchase Invoice Approval",
                    "workflow_name": "Purchase Invoice Approval",
                    "document_type": "Purchase Invoice",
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
                        },
                        {
                            "state": "Draft",
                            "action": "Sales Force Approve",
                            "next_state": "Approved",
                            "allowed": "Sales User",
                        },
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    # Selective RFQ override reproduces 4/5 base steps (and uses helper for check_suppliers)
    (pkg / "overrides" / "rfq.py").write_text(
        """
from erpnext.buying.doctype.request_for_quotation.request_for_quotation import (
    RequestforQuotation,
)

class CustomRFQ(RequestforQuotation):
    def validate(self):
        self._check_populated_suppliers()
        self.check_items_allow_blank()
        self.set_item_names()
        self.calc_uoms()
        self.update_email_id()

    def _check_populated_suppliers(self):
        self.check_suppliers()
""",
        encoding="utf-8",
    )
    # Bad Purchase Invoice override omits super() AND misses base logic -> MUST still flag!
    (pkg / "overrides" / "pi.py").write_text(
        """
class BadPI:
    def validate(self):
        self.custom_flag = True
""",
        encoding="utf-8",
    )
    # ERPNext PI controller base for BadPI test
    (erp_pkg / "accounts" / "doctype" / "purchase_invoice" / "purchase_invoice.py").write_text(
        """
class PurchaseInvoice:
    def validate(self):
        self.validate_supplier()
        self.validate_items()
        self.calculate_taxes()
""",
        encoding="utf-8",
    )
    # Quality Inspection runs under set_user("Administrator") + insert(ignore_permissions=True)
    # -> must NOT flag CASCADE_PERMISSION_MISMATCH
    (pkg / "overrides" / "qi.py").write_text(
        """
import frappe

def on_qi_submit(doc, method=None):
    orig_user = frappe.session.user
    frappe.set_user("Administrator")
    try:
        se = frappe.get_doc({"doctype": "Stock Entry", "purpose": "Material Transfer"})
        se.insert(ignore_permissions=True)
        se.submit()
    finally:
        frappe.set_user(orig_user)
""",
        encoding="utf-8",
    )
    # Stock Entry creates another Stock Entry after finally restores user -> MUST flag!
    (pkg / "overrides" / "se.py").write_text(
        """
import frappe

def on_se_submit(doc, method=None):
    pi = frappe.new_doc("Purchase Invoice")
    pi.insert()
""",
        encoding="utf-8",
    )
    # Add Stock User as workflow/requester without PI perm so unguarded Stock Entry cascade triggers
    _ = bench

    report = extract_business_flow(app_root)
    wf_rbac = [b for b in report.functional_breakages if b.code == "WORKFLOW_ROLE_LACKS_DOCPERM"]
    assert not any("Purchase Manager" in b.summary for b in wf_rbac)
    assert any("Sales User" in b.summary for b in wf_rbac)
    assert all(b.process_code == "P2P" for b in wf_rbac)

    ov_missing = [b for b in report.functional_breakages if b.code == "OVERRIDE_MISSING_SUPER"]
    assert not any("Request for Quotation" in b.summary for b in ov_missing)
    assert any("Purchase Invoice" in b.summary for b in ov_missing)

    casc = [b for b in report.functional_breakages if b.code == "CASCADE_PERMISSION_MISMATCH"]
    assert not any("Quality Inspection" in b.summary for b in casc)
    assert any("Stock Entry" in b.summary for b in casc)
