"""Tests for generic User Role Level (RBAC) extraction, evaluation, swimlane & Studio UI."""

from __future__ import annotations

import json
from pathlib import Path

from indexer.business_flow import extract_business_flow
from indexer.business_flow_html import build_studio_payload
from indexer.frappe_deps import resolve_frappe_dependencies
from indexer.frappe_process import extract_frappe_process_graph
from indexer.rbac_model import evaluate_effective_permissions, extract_rbac_model
from mcp_server.code_index_server import extract_business_flows


def _make_rbac_bench(tmp_path: Path) -> tuple[Path, Path]:
    bench = tmp_path / "bench"
    base_pkg = bench / "apps" / "base_erp" / "base_erp"
    cust_pkg = bench / "apps" / "custom_rbac" / "custom_rbac"

    for dt_name, fields, perms in (
        (
            "Quotation",
            [
                {"fieldname": "party_name", "fieldtype": "Link", "options": "Customer"},
                {"fieldname": "custom_location", "fieldtype": "Link", "options": "Branch"},
            ],
            [{"role": "Sales User", "read": 1, "write": 1, "create": 1}],
        ),
        (
            "Sales Order",
            [
                {"fieldname": "customer", "fieldtype": "Link", "options": "Customer"},
                {"fieldname": "custom_location", "fieldtype": "Link", "options": "Branch"},
                {
                    "fieldname": "margin_rate",
                    "label": "Margin %",
                    "fieldtype": "Float",
                    "permlevel": 1,
                },
            ],
            [
                {"role": "Sales User", "read": 1, "write": 1, "create": 1, "submit": 1},
                {"role": "System Manager", "permlevel": 1, "read": 1, "write": 1},
            ],
        ),
        (
            "Purchase Order",
            [
                {"fieldname": "supplier", "fieldtype": "Link", "options": "Supplier"},
                {"fieldname": "branch", "fieldtype": "Link", "options": "Branch"},
            ],
            [{"role": "Purchase User", "read": 1, "write": 1, "create": 1}],
        ),
        (
            "Sales Invoice",
            [{"fieldname": "customer", "fieldtype": "Link", "options": "Customer"}],
            [{"role": "Accounts User", "read": 1, "write": 1, "create": 1}],
        ),
        (
            "Customer",
            [{"fieldname": "customer_name", "fieldtype": "Data"}],
            [{"role": "Sales User", "read": 1}],
        ),
        (
            "Branch",
            [{"fieldname": "branch", "fieldtype": "Data"}],
            [{"role": "System Manager", "read": 1, "write": 1, "create": 1}],
        ),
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
                    "is_submittable": 1 if dt_name != "Customer" and dt_name != "Branch" else 0,
                    "fields": fields,
                    "permissions": perms,
                }
            ),
            encoding="utf-8",
        )

    (base_pkg / "__init__.py").write_text("", encoding="utf-8")
    (base_pkg / "hooks.py").write_text('app_name = "base_erp"\n', encoding="utf-8")
    (base_pkg / "flow.py").write_text(
        """
from frappe.model.mapper import get_mapped_doc

def make_so(source_name):
    return get_mapped_doc(
        "Quotation",
        source_name,
        {"Quotation": {"doctype": "Sales Order", "field_map": {"party_name": "customer"}}},
    )
""",
        encoding="utf-8",
    )

    for sub in ("utils", "custom_methods", "fixtures", "public/js"):
        (cust_pkg / sub).mkdir(parents=True)
    (cust_pkg / "__init__.py").write_text("", encoding="utf-8")
    (cust_pkg / "hooks.py").write_text(
        """
app_name = "custom_rbac"
required_apps = ["base_erp"]
doctype_js = {"Sales Order": "public/js/sales_order.js"}
doc_events = {
    "Quotation": {"validate": "custom_rbac.custom_methods.branch_security.validate_branch_write"},
    "Sales Order": {
        "validate": "custom_rbac.custom_methods.branch_security.validate_branch_write",
        "before_cancel": "custom_rbac.custom_methods.branch_security.validate_branch_access",
    },
    "Employee": {"on_update": "custom_rbac.utils.user_permissions.sync_branch_perm"},
}
""",
        encoding="utf-8",
    )
    (cust_pkg / "utils" / "__init__.py").write_text("", encoding="utf-8")
    (cust_pkg / "utils" / "roles.py").write_text(
        """
DIRECTOR = "Director"
SYSTEM_MANAGER = "System Manager"
OP_MANAGER = "Operation Manager"
BRANCH_MANAGER = "Branch Manager"
SALES_REP = "Sales Rep"
PURCHASE_BUYER = "Purchase Buyer"
FINANCE = "Finance"

DIRECTOR_ROLES = frozenset({SYSTEM_MANAGER, DIRECTOR})
ALL_BRANCH_ROLES = frozenset({*DIRECTOR_ROLES, OP_MANAGER})
BRANCH_ROLES = frozenset({BRANCH_MANAGER, SALES_REP, PURCHASE_BUYER})
LOCATION_LOCKED_DOCTYPES = {"Quotation": "custom_location", "Sales Order": "custom_location"}
HELPDESK_COMPANION = {BRANCH_MANAGER: "Helpdesk User", SALES_REP: "Helpdesk User"}
""",
        encoding="utf-8",
    )
    (cust_pkg / "custom_methods" / "__init__.py").write_text("", encoding="utf-8")
    (cust_pkg / "custom_methods" / "branch_security.py").write_text(
        """
import frappe
from custom_rbac.utils.roles import ALL_BRANCH_ROLES, BRANCH_ROLES

def has_any_role(roles, user=None):
    return bool(set(roles).intersection(frappe.get_roles(user)))

def is_branch_restricted(user=None):
    return not has_any_role(ALL_BRANCH_ROLES, user) and has_any_role(BRANCH_ROLES, user)

def validate_branch_write(doc, method=None):
    if not is_branch_restricted():
        return
    if doc.get("custom_location") != "HQ":
        frappe.throw("Other branch writes not allowed", frappe.PermissionError)

def validate_branch_access(doc, method=None):
    if not is_branch_restricted():
        return
    if doc.get("custom_location") != "HQ":
        frappe.throw("Permission denied across branches", frappe.PermissionError)
""",
        encoding="utf-8",
    )
    (cust_pkg / "utils" / "user_permissions.py").write_text(
        """
import frappe

def sync_branch_perm(doc, method=None):
    frappe.get_doc({
        "doctype": "User Permission",
        "user": doc.user_id,
        "allow": "Branch",
        "for_value": doc.branch,
        "applicable_for": "Employee",
        "is_default": 1,
    }).insert(ignore_permissions=True)
""",
        encoding="utf-8",
    )
    (cust_pkg / "utils" / "workflow_setup.py").write_text(
        """
WORKFLOW_DEFINITIONS = [
    {
        "doctype": "Sales Order",
        "workflow_name": "SO Approval",
        "requesters": ["Sales Rep", "Purchase Buyer"],
        "direct": ["Branch Manager", "Operation Manager"],
        "approvers": ["Branch Manager", "Operation Manager", "Director", "System Manager"],
    },
    {
        "doctype": "Purchase Order",
        "workflow_name": "PO Approval",
        "requesters": ["Purchase Buyer"],
        "direct": ["Operation Manager", "Director"],
        "approvers": ["Operation Manager", "Director", "System Manager"],
    },
]
""",
        encoding="utf-8",
    )
    (cust_pkg / "utils" / "rbac_matrix.json").write_text(
        json.dumps(
            {
                "version": 1,
                "report_modules": {"Sales Rep": ["Selling"], "Finance": ["Accounts"]},
                "roles": {
                    "Director": {
                        "absorbs": ["System Manager"],
                        "doctypes": {
                            "Sales Order": [
                                {"read": 1, "write": 1, "submit": 1, "cancel": 1},
                                {"permlevel": 1, "read": 1, "write": 1},
                            ],
                            "Purchase Order": [{"read": 1, "write": 1, "submit": 1, "cancel": 1}],
                        },
                    },
                    "Operation Manager": {
                        "absorbs": ["Sales Manager"],
                        "doctypes": {
                            "Sales Order": [
                                {"read": 1, "write": 1, "create": 1, "submit": 1, "cancel": 1},
                                {"permlevel": 1, "read": 1, "write": 1},
                            ],
                            "Purchase Order": [{"read": 1, "write": 1, "submit": 1}],
                        },
                    },
                    "Branch Manager": {
                        "absorbs": ["Sales User"],
                        "doctypes": {
                            "Quotation": [{"read": 1, "write": 1, "create": 1, "submit": 1}],
                            "Sales Order": [
                                {"read": 1, "write": 1, "create": 1, "submit": 1},
                                {"permlevel": 1, "read": 1},
                            ],
                        },
                    },
                    "Sales Rep": {
                        "absorbs": ["Sales User"],
                        "doctypes": {
                            "Quotation": [{"read": 1, "write": 1, "create": 1}],
                            "Sales Order": [{"read": 1, "write": 1, "create": 1}],
                            "Purchase Order": [{"read": 1}],
                            "Customer": [{"read": 1, "write": 1, "create": 1}],
                        },
                    },
                    "Purchase Buyer": {
                        "absorbs": ["Purchase User"],
                        "doctypes": {
                            "Purchase Order": [{"read": 1, "write": 1, "create": 1}],
                            "Sales Order": [{"read": 1}],
                        },
                    },
                    "Finance": {
                        "absorbs": ["Accounts User"],
                        "doctypes": {
                            "Sales Invoice": [{"read": 1, "write": 1, "create": 1, "submit": 1}],
                            "Sales Order": [{"read": 1}],
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (cust_pkg / "fixtures" / "custom_docperm.json").write_text(
        json.dumps(
            [
                {
                    "doctype": "Custom DocPerm",
                    "parent": "Sales Invoice",
                    "role": "Finance",
                    "permlevel": 0,
                    "read": 1,
                    "write": 1,
                    "print": 1,
                }
            ]
        ),
        encoding="utf-8",
    )
    (cust_pkg / "public" / "js" / "sales_order.js").write_text(
        'frappe.ui.form.on("Sales Order", { refresh(frm) { '
        'if (frappe.user.has_role("Branch Manager")) '
        'frm.set_df_property("margin_rate", "reqd", 0); } });',
        encoding="utf-8",
    )
    return bench, bench / "apps" / "custom_rbac"


def test_rbac_multi_source_extraction_and_branch_isolation(tmp_path: Path):
    bench, cust_app = _make_rbac_bench(tmp_path)
    dep_idx = resolve_frappe_dependencies(cust_app, bench_path=bench)
    proc = extract_frappe_process_graph(cust_app, dep_index=dep_idx)

    # Full untruncated workflow role preservation (> 3 approvers)
    so_wf = proc.workflows["Sales Order"]
    assert set(so_wf.approvers) == {
        "Branch Manager",
        "Operation Manager",
        "Director",
        "System Manager",
    }
    assert so_wf.requesters == ["Sales Rep", "Purchase Buyer"]

    rbac = extract_rbac_model(cust_app, dep_index=dep_idx, process_graph=proc)
    assert rbac.custom_matrix_files
    assert {"Director", "System Manager", "Operation Manager"}.issubset(set(rbac.all_branch_roles))
    assert {"Branch Manager", "Sales Rep", "Purchase Buyer"}.issubset(
        set(rbac.branch_restricted_roles)
    )
    assert {"Quotation", "Sales Order"}.issubset(set(rbac.branch_guarded_doctypes))

    # Field permlevel > 0 resolution
    so_pl = rbac.field_permlevels.get("Sales Order", [])
    assert so_pl and so_pl[0].permlevel == 1
    assert any(fn == "margin_rate" for fn, _ in so_pl[0].fields)
    assert "Branch Manager" in so_pl[0].read_roles
    assert "Operation Manager" in so_pl[0].write_roles

    # Runtime guards: User Permission + Branch Isolation + JS role check
    kinds = {g.kind for g in rbac.guards}
    assert "user_permission" in kinds
    assert "branch_isolation" in kinds
    assert "client_role_ui" in kinds


def test_additive_role_evaluation_and_branch_scope_simulation(tmp_path: Path):
    bench, cust_app = _make_rbac_bench(tmp_path)
    dep_idx = resolve_frappe_dependencies(cust_app, bench_path=bench)
    proc = extract_frappe_process_graph(cust_app, dep_index=dep_idx)
    rbac = extract_rbac_model(cust_app, dep_index=dep_idx, process_graph=proc)

    # 1) Sales Rep alone on own branch: writes SO/Quotation, only reads PO
    sales_own = evaluate_effective_permissions(rbac, ["Sales Rep"], branch_scope="own")
    assert sales_own["Sales Order"]["verdict"] == "write"
    assert sales_own["Purchase Order"]["verdict"] == "read"

    # 2) Additive union: Sales Rep + Purchase Buyer -> writes both SO & PO
    combo_own = evaluate_effective_permissions(
        rbac, ["Sales Rep", "Purchase Buyer"], branch_scope="own"
    )
    assert combo_own["Sales Order"]["verdict"] == "write"
    assert combo_own["Purchase Order"]["verdict"] == "write"

    # 3) Sales Rep switching to Other Branch -> blocked on Sales Order/Quotation writes
    sales_other = evaluate_effective_permissions(rbac, ["Sales Rep"], branch_scope="other")
    assert sales_other["Sales Order"]["verdict"] == "blocked_branch"
    assert sales_other["Sales Order"]["flags"].get("read") == 1
    assert sales_other["Quotation"]["verdict"] == "blocked_branch"

    # 4) All-Branch bypass role overrides restriction when held alongside branch role
    om_combo = evaluate_effective_permissions(
        rbac, ["Operation Manager", "Sales Rep"], branch_scope="other"
    )
    assert om_combo["Sales Order"]["verdict"] == "approve"
    assert not om_combo["Sales Order"]["otherBranchBlocked"]


def test_rbac_swimlane_markdown_studio_and_mcp_output(tmp_path: Path):
    bench, cust_app = _make_rbac_bench(tmp_path)
    dep_idx = resolve_frappe_dependencies(cust_app, bench_path=bench)
    proc = extract_frappe_process_graph(cust_app, dep_index=dep_idx)
    bf = extract_business_flow(cust_app, dep_index=dep_idx, process_graph=proc)

    assert bf.rbac_model is not None
    boards = bf.to_swimlane_boards()
    roles_board = next((b for b in boards if b.id == "roles_swimlane"), None)
    assert roles_board is not None
    assert roles_board.to_mermaid().startswith("flowchart LR")
    roles_idx = boards.index(roles_board)
    assert "<svg " in bf.to_swimlane_svg(roles_idx, theme="light")

    md = bf.to_full_markdown()
    assert "### 7B. User Role Level, Approvals & Branch Security" in md
    assert "#### Workflow Approval Authority by DocType" in md
    assert "#### Field `permlevel > 0` Access Restrictions" in md

    payload = build_studio_payload(bf)
    assert "rbac" in payload and payload["rbac"]["roles"]
    assert "Sales Rep" in payload["rbac"]["matrix"]
    html = bf.to_interactive_html()
    assert "btn-mode-roles" in html
    assert "role-lens-bar" in html
    assert "roles-workspace" in html
    assert "evalRoleAccess" in html
    assert "--bg: #F6F7F9;" in html
    assert "--primary: #0B72B5;" in html
    assert "--bg: #161616;" in html
    assert "role-dd-btn" in html
    assert "role-dd-panel" in html
    assert "role-dd-search" in html
    assert "SWIMLANE_BOARDS.forEach((b, idx) =>" in html
    assert html.index('id="btn-export-swim-svg"') < html.index('id="swimlane-tabbar"')
    assert "@media (max-width: 900px)" in html

    mcp_out = extract_business_flows(str(cust_app), bench_path=str(bench))
    assert mcp_out["rbac_summary"]["role_count"] >= 6
