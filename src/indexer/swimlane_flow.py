"""Synthesize plain-English horizontal swimlane flowcharts combining required_apps + custom."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from indexer.erp_processes import (
    ERPProcessCoverage,
    classify_erp_processes,
    get_erp_process_spec,
)

if TYPE_CHECKING:
    from indexer.business_flow import BusinessFlowReport, DocTypeFlowProfile

# Non-purple high-contrast lane palette (>=5.8:1 contrast with #082038 tab ink; zero purple/indigo)
LANE_ORDER: tuple[str, ...] = (
    "CUSTOMER",
    "SUPPORT",
    "SALES",
    "BUYING",
    "STOCKS",
    "HR",
    "FINANCE",
    "OPERATIONS",
)

LANE_SPECS: dict[str, tuple[str, str, str, str]] = {
    "CUSTOMER": ("CUSTOMER", "#FB7185", "#FFE4E6", "#881337"),
    "SUPPORT": ("SUPPORT", "#FB923C", "#FFEDD5", "#7C2D12"),
    "SALES": ("SALES", "#FACC15", "#FEF3C7", "#713F12"),
    "BUYING": ("BUYING", "#22C55E", "#DCFCE7", "#14532D"),
    "STOCKS": ("STOCKS", "#38BDF8", "#DBEAFE", "#0C4A6E"),
    "HR": ("HR & PAYROLL", "#10B981", "#D1FAE5", "#065F46"),
    "FINANCE": ("FINANCE", "#2DD4BF", "#CCFBF1", "#134E4A"),
    "OPERATIONS": ("OPERATIONS", "#22D3EE", "#CFFAFE", "#164E63"),
}

ROLE_LANE_ORDER: tuple[str, ...] = (
    "REQUESTER",
    "SUPPORT",
    "APPROVER",
    "FINANCE",
    "ADMIN",
)

ROLE_LANE_SPECS: dict[str, tuple[str, str, str, str]] = {
    "REQUESTER": ("REQUESTER", "#FACC15", "#FEF3C7", "#713F12"),
    "SUPPORT": ("SUPPORT", "#FB923C", "#FFEDD5", "#7C2D12"),
    "APPROVER": ("APPROVER", "#22C55E", "#DCFCE7", "#14532D"),
    "FINANCE": ("FINANCE", "#2DD4BF", "#CCFBF1", "#134E4A"),
    "ADMIN": ("DIRECTOR", "#38BDF8", "#DBEAFE", "#0C4A6E"),
}


def classify_doctype_lane(dt_name: str, module: str = "") -> str:
    """Assign any Frappe DocType to a horizontal actor swimlane without app hardcoding."""
    if dt_name in _PLAIN_TITLES:
        return _PLAIN_TITLES[dt_name][1]
    low = f"{dt_name} {module}".lower()
    if any(k in low for k in ("customer", "portal", "website", "buyer")):
        return "CUSTOMER"
    if any(
        k in low
        for k in ("ticket", "hd ", "issue", "support", "helpdesk", "service", "warrant", "maint")
    ):
        return "SUPPORT"
    if any(
        k in low
        for k in (
            "sale",
            "quot",
            "opportun",
            "lead",
            "crm",
            "deal",
            "enquir",
            "contract",
            "subscrip",
        )
    ):
        return "SALES"
    if any(
        k in low
        for k in (
            "purchas",
            "supplier",
            "rfq",
            "vendor",
            "bill of entry",
            "buying",
            "procure",
            "blanket order",
            "scorecard",
        )
    ):
        return "BUYING"
    if any(
        k in low
        for k in (
            "employee",
            "payroll",
            "salary",
            "attendance",
            "leave",
            "onboarding",
            "separation",
            "full and final",
            "appraisal",
            "shift",
            "wage",
            "hrms",
            "applicant",
            "job offer",
            "job opening",
        )
    ):
        return "HR"
    if any(
        k in low
        for k in (
            "stock",
            "warehous",
            "deliver",
            "receipt",
            "work order",
            "waybill",
            "material",
            "manufactur",
            "inventory",
            "quality",
            "dispatch",
            "bom",
            "pick list",
            "serial",
            "batch",
        )
    ):
        return "STOCKS"
    if any(
        k in low
        for k in (
            "invoice",
            "payment",
            "journal",
            "account",
            "bank",
            "expense",
            "gst",
            "tax",
            "complian",
            "depreciat",
            "period closing",
            "reconcil",
            "dunning",
        )
    ):
        return "FINANCE"
    return "OPERATIONS"


_PLAIN_TITLES: dict[str, tuple[str, str, str]] = {
    "Website RFQ": ("Place Quote Request", "CUSTOMER", "basket"),
    "Lead": ("Contact & Qualify Lead", "SALES", "user"),
    "CRM Deal": ("Qualify Sales Deal", "SALES", "user"),
    "Customer": ("Verify Customer Account", "CUSTOMER", "user"),
    "HD Ticket": ("Log & Assign Ticket", "SUPPORT", "headset"),
    "Issue": ("Log Support Issue", "SUPPORT", "headset"),
    "Warranty Claim": ("Review Warranty Claim", "SUPPORT", "search"),
    "Maintenance Schedule": ("Plan Service Schedule", "SUPPORT", "doc"),
    "Maintenance Visit": ("Complete Service Visit", "SUPPORT", "truck"),
    "Installation Note": ("Record Site Install", "SUPPORT", "check"),
    "HD Ticket Closure": ("Close Support Ticket", "SUPPORT", "check"),
    "Opportunity": ("Review Enquiry Items", "SALES", "search"),
    "Quotation": ("Send Price Quote", "SALES", "doc"),
    "Contract": ("Agree Customer Contract", "SALES", "doc"),
    "Subscription": ("Run Billing Plan", "SALES", "doc"),
    "Sales Order": ("Confirm Customer Order", "SALES", "box"),
    "Material Request": ("Request Needed Stock", "STOCKS", "search"),
    "Supplier": ("Verify Approved Vendor", "BUYING", "user"),
    "Supplier Scorecard": ("Score Vendor Performance", "BUYING", "search"),
    "Blanket Order": ("Agree Rate Contract", "BUYING", "doc"),
    "Request for Quotation": ("Ask Vendors for Price", "BUYING", "doc"),
    "Supplier Quotation": ("Compare Vendor Quotes", "BUYING", "search"),
    "Purchase Order": ("Place Vendor Order", "BUYING", "box"),
    "Purchase Receipt": ("Receive & Inspect Goods", "STOCKS", "truck"),
    "Delivery Note": ("Pack & Deliver Order", "STOCKS", "truck"),
    "Pick List": ("Pick Items from Bin", "STOCKS", "box"),
    "Serial and Batch Bundle": ("Assign Serials & Batches", "STOCKS", "doc"),
    "Sales Invoice": ("Send Customer Bill", "FINANCE", "card"),
    "Purchase Invoice": ("Record Vendor Bill", "FINANCE", "card"),
    "Payment Entry": ("Process the Payment", "FINANCE", "cash"),
    "Bank Transaction": ("Match Bank Statement", "FINANCE", "cash"),
    "Bank Reconciliation": ("Reconcile Bank Balance", "FINANCE", "check"),
    "Payment Reconciliation": ("Match Open Invoices", "FINANCE", "cash"),
    "Journal Entry": ("Post Accounting Entry", "FINANCE", "cash"),
    "Period Closing Voucher": ("Close Financial Period", "FINANCE", "check"),
    "Expense Claim": ("Reimburse Staff Expense", "FINANCE", "cash"),
    "Bill of Entry": ("Clear Import Customs", "BUYING", "doc"),
    "Landed Cost Voucher": ("Add Freight & Duty Cost", "FINANCE", "card"),
    "e-Waybill Log": ("Generate Road e-Waybill", "STOCKS", "truck"),
    "e-Invoice Log": ("Register GST E-Invoice", "FINANCE", "card"),
    "Production Plan": ("Schedule Factory Run", "OPERATIONS", "doc"),
    "BOM Creator": ("Design Multi-Level BOM", "OPERATIONS", "doc"),
    "Work Order": ("Build the Product", "STOCKS", "gear"),
    "BOM": ("Prepare Recipe / BOM", "OPERATIONS", "doc"),
    "Job Card": ("Track Shop-Floor Work", "OPERATIONS", "gear"),
    "Quality Inspection": ("Check Product Quality", "STOCKS", "search"),
    "Stock Entry": ("Move Warehouse Stock", "STOCKS", "box"),
    "Stock Reconciliation": ("Count & Adjust Stock", "STOCKS", "search"),
    "Warehouse": ("Manage Storage Locations", "STOCKS", "box"),
    "Order Item Cancellation Log": ("Cancel Order Items", "SALES", "cancel"),
    "Job Opening": ("Publish Job Opening", "HR", "doc"),
    "Job Applicant": ("Screen Candidate", "HR", "user"),
    "Job Offer": ("Issue Job Offer", "HR", "doc"),
    "Employee Onboarding": ("Onboard New Hire", "HR", "user"),
    "Employee": ("Maintain Staff Record", "HR", "user"),
    "Attendance": ("Verify Work Attendance", "HR", "doc"),
    "Leave Application": ("Approve Time Off", "HR", "doc"),
    "Salary Structure Assignment": ("Assign Pay Structure", "HR", "card"),
    "Additional Salary": ("Add Bonus / Wage Pay", "HR", "cash"),
    "Payroll Entry": ("Run Monthly Payroll", "HR", "cash"),
    "Salary Slip": ("Issue Payslip", "FINANCE", "cash"),
    "Full and Final Statement": ("Settle Staff Exit", "FINANCE", "check"),
    "Asset": ("Register Fixed Asset", "OPERATIONS", "box"),
    "Asset Capitalization": ("Capitalize Asset Cost", "OPERATIONS", "doc"),
    "Asset Movement": ("Transfer / Issue Asset", "STOCKS", "truck"),
    "Asset Maintenance": ("Service Scheduled Asset", "OPERATIONS", "gear"),
    "Asset Repair": ("Record Asset Repair", "OPERATIONS", "gear"),
    "Asset Depreciation Schedule": ("Post Asset Depreciation", "FINANCE", "card"),
    "Asset Value Adjustment": ("Revalue Fixed Asset", "FINANCE", "card"),
}
PLAIN_STEP_TITLES = _PLAIN_TITLES

_APP_DISPLAY: dict[str, str] = {
    "erpnext": "ERPNext",
    "frappe": "Frappe",
    "helpdesk": "Helpdesk",
    "india_compliance": "India Compliance",
    "telephony": "Telephony",
    "hrms": "HRMS",
}


@dataclass(slots=True)
class SwimlaneLane:
    """Horizontal department/actor swimlane row."""

    id: str
    label: str
    accent: str
    card_bg: str
    card_ink: str


@dataclass(slots=True)
class SwimlaneNode:
    """Single step card or decision diamond placed at `(row, col)` on the swimlane grid."""

    id: str
    label: str
    tech_label: str
    lane_id: str
    col: int
    kind: str  # "start" | "step" | "decision" | "reject" | "finish"
    icon: str
    doctype: str = ""
    sub_doctype: str = ""
    origin: str = "original"  # "original" | "extended" | "custom" | "blocked"
    origin_tag: str = ""
    app: str = ""
    custom_overlay: list[str] = field(default_factory=list)
    detail: str = ""


@dataclass(slots=True)
class SwimlaneEdge:
    """Orthogonal directed connector between two SwimlaneNodes."""

    src: str
    dst: str
    label: str = ""  # "", "YES", "NO"
    kind: str = "normal"  # "normal" | "yes" | "no"


@dataclass(slots=True)
class SwimlaneBoard:
    """Self-contained, non-overlapping swimlane flowchart board."""

    id: str
    title: str
    subtitle: str
    lanes: list[SwimlaneLane] = field(default_factory=list)
    nodes: list[SwimlaneNode] = field(default_factory=list)
    edges: list[SwimlaneEdge] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_mermaid(self) -> str:
        """Render a clean, plain-English Mermaid swimlane flowchart (`flowchart LR`)."""
        if not self.nodes or not self.lanes:
            return ""
        lines = ["flowchart LR"]
        by_lane: dict[str, list[SwimlaneNode]] = {ln.id: [] for ln in self.lanes}
        for n in self.nodes:
            by_lane.setdefault(n.lane_id, []).append(n)
        for ln in self.lanes:
            lines.append(f'    subgraph lane_{ln.id}["{ln.label}"]')
            lines.append("        direction LR")
            for n in sorted(by_lane.get(ln.id, []), key=lambda x: x.col):
                sub = f" ({n.sub_doctype})" if n.sub_doctype else ""
                tag = f" [{n.origin_tag}]" if n.origin_tag else ""
                lbl = f"{n.label}{sub}{tag}".replace('"', "'")
                shape = f'{{"{lbl}"}}' if n.kind == "decision" else f'["{lbl}"]'
                lines.append(f"        {n.id}{shape}")
            lines.append("    end")
        for e in self.edges:
            if e.label:
                lines.append(f'    {e.src} -->|"{e.label}"| {e.dst}')
            else:
                lines.append(f"    {e.src} --> {e.dst}")
        return "\n".join(lines)


def build_swimlane_boards(report: BusinessFlowReport) -> list[SwimlaneBoard]:
    """Build 1 to 6 clean, human-readable swimlane boards covering original + custom flows."""
    return SwimlaneSynthesizer(report).synthesize()


class SwimlaneSynthesizer:
    """Extract focused, plain-English swimlane boards showing required_apps + custom overlay."""

    def __init__(self, report: BusinessFlowReport) -> None:
        self.report = report
        self.dormant = {d.doctype for d in report.dormant_doctypes}
        self.active_dts = {dt for dt in report.doctype_flows if dt not in self.dormant}
        for wf in report.workflows:
            if wf.doctype and wf.doctype not in self.dormant:
                self.active_dts.add(wf.doctype)
        self.custom_app_lbl = report.app_names[0] if report.app_names else "Custom"
        self.blocked_sources: dict[str, list[str]] = {}
        for tr in report.original_transitions:
            ov = str(tr.get("overridden_by") or "")
            if ov and ("block" in ov.lower() or "disable" in ov.lower()):
                src_n = str(tr.get("from") or "")
                dst_n = str(tr.get("to") or "")
                if src_n and dst_n:
                    self.blocked_sources.setdefault(src_n, []).append(dst_n)

    def synthesize(self) -> list[SwimlaneBoard]:
        boards: list[SwimlaneBoard] = []
        if {"Sales Order", "Delivery Note"} & self.active_dts or {
            "Quotation",
            "Sales Invoice",
        } <= self.active_dts:
            b = self._build_o2c_board()
            if b.nodes:
                boards.append(b)
        if {"Purchase Order", "Purchase Invoice"} & self.active_dts and len(
            {"Material Request", "Request for Quotation", "Supplier Quotation", "Purchase Receipt"}
            & self.active_dts
        ) >= 1:
            b = self._build_p2p_board()
            if b.nodes:
                boards.append(b)
        if "india_compliance" in self.report.dependency_apps or (
            {"Bill of Entry", "e-Waybill Log", "e-Invoice Log"} & self.active_dts
        ):
            b = self._build_gst_board()
            if b.nodes:
                boards.append(b)
        seen_ids = {b.id for b in boards}
        erp_covs = (
            getattr(self.report, "erp_processes", None) or classify_erp_processes(self.report)
        )
        for cov in erp_covs:
            if not self._should_emit_erp_board(cov, seen_ids):
                continue
            eb = self._build_erp_process_board(cov)
            if eb.nodes:
                boards.append(eb)
                seen_ids.add(eb.id)
        for idx, lc in enumerate(self.report.custom_status_lifecycles[:2]):
            b = self._build_status_board(lc, idx)
            if b.nodes:
                boards.append(b)
        if self.report.cascade_flows:
            b = self._build_cascade_board(self.report.cascade_flows[0])
            if b.nodes:
                boards.append(b)
        rbac = getattr(self.report, "rbac_model", None)
        if rbac is not None and (len(rbac.roles) >= 2 or rbac.workflows or rbac.guards):
            rb = self._build_roles_board()
            if rb.nodes:
                boards.append(rb)
        if not boards:
            fallback = self._build_generic_board()
            if fallback.nodes:
                boards.append(fallback)
        return boards

    def _build_o2c_board(self) -> SwimlaneBoard:
        nodes: list[SwimlaneNode] = []
        edges: list[SwimlaneEdge] = []
        col = 0

        entry_dt = "Website RFQ" if "Website RFQ" in self.active_dts else "Customer"
        entry_orig, entry_tag, entry_app, entry_notes = self._node_origin(entry_dt)
        start_lbl = "Ask for Product Quote" if "Website RFQ" in self.active_dts else "Place Order"
        nodes.append(
            SwimlaneNode(
                id="start_order",
                label=start_lbl,
                tech_label=self._format_dt_sub(entry_dt),
                lane_id="CUSTOMER",
                col=col,
                kind="start",
                icon="basket",
                doctype=entry_dt if entry_dt in self.active_dts else "",
                sub_doctype=self._format_dt_sub(entry_dt),
                origin=entry_orig,
                origin_tag=entry_tag,
                app=entry_app,
                custom_overlay=entry_notes,
                detail="Customer requests a quote on Website RFQ, email, or WhatsApp",
            )
        )
        intake_end = "start_order"

        # Lead -> Opportunity / Quotation is blocked directly; Leads must convert to Customer first
        has_lead_block = "Lead" in self.active_dts and "Lead" in self.blocked_sources
        if has_lead_block:
            nodes.append(self._dt_node("lead", "Lead", col))
            col += 1
            blocked_targets = ", ".join(self.blocked_sources["Lead"][:2])
            nodes.append(
                SwimlaneNode(
                    id="blk_lead",
                    label="Quote Lead Directly?",
                    tech_label=f"Lead -> {blocked_targets} Blocked",
                    lane_id="SALES",
                    col=col,
                    kind="decision",
                    icon="cart_q",
                    doctype="Lead",
                    sub_doctype="Lead + CRM Note",
                    origin="blocked",
                    origin_tag="Blocked by Custom",
                    app=self.custom_app_lbl,
                    custom_overlay=[f"Direct {blocked_targets} blocked; must convert to Customer"],
                    detail=(
                        f"Custom guard blocks {blocked_targets} directly; "
                        "convert Lead to Customer first"
                    ),
                )
            )
            edges.append(SwimlaneEdge("lead", "blk_lead"))
        elif "HD Ticket" in self.active_dts:
            col += 1

        if "HD Ticket" in self.active_dts:
            hd_col = max(1, col)
            nodes.append(self._dt_node("hd", "HD Ticket", hd_col, kind="step"))
            edges.append(SwimlaneEdge(intake_end, "hd"))
            intake_end = "hd"
            col = hd_col

        if "Customer" in self.active_dts and (has_lead_block or "HD Ticket" in self.active_dts):
            col = max(col + 1, 2)
            nodes.append(self._dt_node("cust", "Customer", col, lane_override="CUSTOMER"))
            edges.append(SwimlaneEdge(intake_end, "cust"))
            if has_lead_block:
                edges.append(SwimlaneEdge("blk_lead", "cust", "NO", "no"))
            cust_anchor = "cust"
        else:
            cust_anchor = intake_end

        if "Opportunity" in self.active_dts:
            nodes.append(self._dt_node("opp", "Opportunity", col))
            edges.append(SwimlaneEdge(cust_anchor, "opp"))
            prev = "opp"
        else:
            prev = cust_anchor

        for dt_key in ("Quotation", "Sales Order"):
            if dt_key not in self.active_dts:
                continue
            col += 1
            nid = f"s_{col}"
            nodes.append(self._dt_node(nid, dt_key, col))
            edges.append(self._flow_edge(prev, nid))
            prev = nid

        has_so_wf = self._has_workflow("Sales Order") or self._has_workflow("Quotation")
        if has_so_wf or "Delivery Note" in self.active_dts:
            col += 1
            dec_stock = "dec_stock"
            nodes.append(
                SwimlaneNode(
                    id=dec_stock,
                    label="Order Approved & Rate OK?" if has_so_wf else "Order Ready to Ship?",
                    tech_label="SO Approval & Price Lock",
                    lane_id="SALES",
                    col=col,
                    kind="decision",
                    icon="cart_q",
                    doctype="Sales Order" if "Sales Order" in self.active_dts else "Quotation",
                    sub_doctype="Workflow + Price Lock",
                    origin="extended" if has_so_wf else "original",
                    origin_tag="Custom Workflow" if has_so_wf else "ERPNext Gate",
                    app=self.custom_app_lbl if has_so_wf else "erpnext",
                    custom_overlay=["Approval workflow, branch lock & Quotation rate match"]
                    if has_so_wf
                    else [],
                    detail="Checks branch approval workflow and Quotation price consistency",
                )
            )
            edges.append(SwimlaneEdge(prev, dec_stock))
            rej_dt = (
                "Order Item Cancellation Log"
                if "Order Item Cancellation Log" in self.active_dts
                else ("Sales Order" if "Sales Order" in self.active_dts else "Quotation")
            )
            rej_orig = "custom" if rej_dt == "Order Item Cancellation Log" else "extended"
            nodes.append(
                SwimlaneNode(
                    id="no_stock",
                    label="Cancel / Revise Items"
                    if rej_dt == "Order Item Cancellation Log"
                    else "Cancel / Revise Order",
                    tech_label=self._format_dt_sub(rej_dt),
                    lane_id="SALES",
                    col=col + 1,
                    kind="reject",
                    icon="cancel",
                    doctype=rej_dt,
                    sub_doctype=self._format_dt_sub(rej_dt),
                    origin=rej_orig,
                    origin_tag="Custom Only" if rej_orig == "custom" else "ERPNext + Custom",
                    app=self.custom_app_lbl,
                    custom_overlay=["Custom item cancellation & P2P cascade"],
                    detail="Rejected draft returns for edits or soft-cancels unshipped items",
                )
            )
            edges.append(SwimlaneEdge(dec_stock, "no_stock", "NO", "no"))
            prev = dec_stock

        # Actual verified order: Delivery Note -> Sales Invoice (+ POD) -> Payment Entry
        col += 1
        if "Delivery Note" in self.active_dts:
            nodes.append(self._dt_node("dn", "Delivery Note", col, lane_override="STOCKS"))
            edges.append(self._flow_edge(prev, "dn"))
            prev = "dn"

        if "Sales Invoice" in self.active_dts:
            col += 1
            nodes.append(self._dt_node("sinv", "Sales Invoice", col, lane_override="FINANCE"))
            edges.append(self._flow_edge(prev, "sinv"))
            prev = "sinv"
            has_pod = self._has_workflow_state("Sales Invoice", "pod")
            if has_pod or "Payment Entry" in self.active_dts:
                nodes.append(
                    SwimlaneNode(
                        id="dec_pay",
                        label="Dispatch Proof (POD) Attached?"
                        if has_pod
                        else "Bill & GST Valid?",
                        tech_label="POD Attached -> Completed"
                        if has_pod
                        else "Sales Invoice / GST",
                        lane_id="STOCKS" if has_pod else "FINANCE",
                        col=col if has_pod else col + 1,
                        kind="decision",
                        icon="card",
                        doctype="Sales Invoice",
                        sub_doctype="POD Workflow + GST" if has_pod else "GST + Payment",
                        origin="extended",
                        origin_tag="Custom POD Gate" if has_pod else "Custom + GST Gate",
                        app=self.custom_app_lbl,
                        custom_overlay=["Custom POD Pending -> POD Attached -> Completed workflow"],
                        detail=(
                            "Requires dispatch proof upload and GST compliance "
                            "before completion"
                        ),
                    )
                )
                edges.append(SwimlaneEdge(prev, "dec_pay"))
                if not has_pod:
                    col += 1
                prev = "dec_pay"

        col += 1
        if "Payment Entry" in self.active_dts:
            nodes.append(self._dt_node("pay_in", "Payment Entry", col, lane_override="FINANCE"))
            edges.append(self._flow_edge(prev, "pay_in"))
            prev = "pay_in"

        nodes.append(
            SwimlaneNode(
                id="finish_order",
                label="Order Complete",
                tech_label="Completed",
                lane_id="CUSTOMER",
                col=col,
                kind="finish",
                icon="check",
                doctype="Sales Invoice" if "Sales Invoice" in self.active_dts else "Sales Order",
                sub_doctype="Delivered, POD & Paid",
                origin="original",
                origin_tag="Complete",
                app="erpnext",
                detail="Customer gets goods + dispatch update PDF and payment finishes",
            )
        )
        edges.append(self._flow_edge(prev, "finish_order"))
        apps_txt = self._apps_subtitle()
        return self._finalize_board(
            "o2c_swimlane",
            "Sales Process Swimlane Flowchart",
            f"Original flow ({apps_txt}) + custom rules & sub-DocTypes",
            nodes,
            edges,
        )

    def _build_p2p_board(self) -> SwimlaneBoard:
        nodes: list[SwimlaneNode] = []
        edges: list[SwimlaneEdge] = []
        col = 0
        start_dt = "Sales Order" if "Sales Order" in self.active_dts else "Material Request"
        s_orig, s_tag, s_app, s_notes = self._node_origin(start_dt)
        nodes.append(
            SwimlaneNode(
                id="p_start",
                label="Need Stock for Order",
                tech_label=self._format_dt_sub(start_dt),
                lane_id="SALES" if start_dt == "Sales Order" else "STOCKS",
                col=col,
                kind="start",
                icon="basket",
                doctype=start_dt,
                sub_doctype=self._format_dt_sub(start_dt),
                origin=s_orig,
                origin_tag=s_tag,
                app=s_app,
                custom_overlay=s_notes,
                detail="Approved Sales Order or shortage triggers buying",
            )
        )
        prev = "p_start"
        for dt_key in (
            "Material Request",
            "Request for Quotation",
            "Supplier Quotation",
            "Purchase Order",
        ):
            if dt_key not in self.active_dts:
                continue
            col += 1
            nid = f"p_{col}"
            nodes.append(self._dt_node(nid, dt_key, col))
            edges.append(SwimlaneEdge(prev, nid))
            prev = nid

        if self._has_workflow("Purchase Order"):
            col += 1
            nodes.append(
                SwimlaneNode(
                    id="dec_po",
                    label="PO Approved?",
                    tech_label="Purchase Order Workflow",
                    lane_id="BUYING",
                    col=col,
                    kind="decision",
                    icon="cart_q",
                    doctype="Purchase Order",
                    sub_doctype="Approval Workflow",
                    origin="extended",
                    origin_tag="Custom Workflow",
                    app=self.custom_app_lbl,
                    custom_overlay=["Manager SO-rate match & branch validation"],
                    detail="Custom workflow validates SO price consistency and branch before issue",
                )
            )
            edges.append(SwimlaneEdge(prev, "dec_po"))
            nodes.append(
                SwimlaneNode(
                    id="rej_po",
                    label="Revise or Reject PO",
                    tech_label="Purchase Order",
                    lane_id="SALES" if start_dt == "Sales Order" else "STOCKS",
                    col=col,
                    kind="reject",
                    icon="cancel",
                    doctype="Purchase Order",
                    sub_doctype="Rejected / Cancelled",
                    origin="extended",
                    origin_tag="Custom Reject Path",
                    app=self.custom_app_lbl,
                    detail="Returned for rate correction or cancelled",
                )
            )
            edges.append(SwimlaneEdge("dec_po", "rej_po", "NO", "no"))
            prev = "dec_po"

        has_grn_lock = self._has_rule_keyword("Buying Settings", "pr_required", "grn")
        if "Purchase Receipt" in self.active_dts:
            col += 1
            pr_node = self._dt_node("p_pr", "Purchase Receipt", col)
            if has_grn_lock:
                pr_node.label = "Receive Goods (GRN First)"
                pr_node.origin_tag = "GRN Lock + GST"
            nodes.append(pr_node)
            edges.append(self._flow_edge(prev, "p_pr"))
            prev = "p_pr"

        p2p_tail = ["Purchase Invoice"]
        if "Bill of Entry" in self.active_dts and self._has_custom_touch("Bill of Entry"):
            p2p_tail.append("Bill of Entry")
        p2p_tail.append("Payment Entry")
        for dt_key in p2p_tail:
            if dt_key not in self.active_dts:
                continue
            col += 1
            nid = f"p_{col}"
            nodes.append(self._dt_node(nid, dt_key, col))
            edges.append(self._flow_edge(prev, nid))
            prev = nid

        return self._finalize_board(
            "p2p_swimlane",
            "Buying & Stock Replenishment Swimlane",
            "Original ERPNext buying + GRN-First lock & custom branch approvals",
            nodes,
            edges,
        )

    def _build_gst_board(self) -> SwimlaneBoard:
        nodes: list[SwimlaneNode] = [
            SwimlaneNode(
                id="g_sale",
                label="Ship or Bill Branch Order",
                tech_label=self._format_dt_sub("Delivery Note"),
                lane_id="SALES",
                col=0,
                kind="start",
                icon="truck",
                doctype="Delivery Note" if "Delivery Note" in self.active_dts else "Sales Order",
                sub_doctype=self._format_dt_sub("Delivery Note"),
                origin="extended",
                origin_tag="ERP + GST + Custom",
                app="erpnext",
                detail="Auto-aligns branch address, IGST/CGST+SGST template, and combined HSN GST%",
            ),
        ]
        edges: list[SwimlaneEdge] = []
        prev = "g_sale"
        col = 1

        if "Stock Entry" in self.active_dts and self._has_rule_keyword(
            "Stock Entry", "ewaybill", "threshold"
        ):
            nodes.append(
                SwimlaneNode(
                    id="g_se",
                    label="Inter-Branch Transfer",
                    tech_label="Stock Entry",
                    lane_id="STOCKS",
                    col=col,
                    kind="step",
                    icon="box",
                    doctype="Stock Entry",
                    sub_doctype="Stock Entry + Item",
                    origin="extended",
                    origin_tag="e-Waybill Guard",
                    app=self.custom_app_lbl,
                    custom_overlay=["Requires ewaybill when crossing branches >= GST threshold"],
                    detail="Checks branch mismatch & Statutory GST e-Waybill threshold",
                )
            )
            edges.append(SwimlaneEdge(prev, "g_se"))
            prev = "g_se"
            col += 1

        inv_dt = "Sales Invoice" if "Sales Invoice" in self.active_dts else "e-Invoice Log"
        nodes.append(self._dt_node("g_inv", inv_dt, col, lane_override="FINANCE"))
        edges.append(SwimlaneEdge(prev, "g_inv"))
        col += 1

        nodes.extend(
            [
                SwimlaneNode(
                    id="g_dec",
                    label="GST & e-Waybill Valid?",
                    tech_label="India Compliance Hook",
                    lane_id="STOCKS",
                    col=col,
                    kind="decision",
                    icon="cart_q",
                    doctype="e-Waybill Log"
                    if "e-Waybill Log" in self.active_dts
                    else "Delivery Note",
                    sub_doctype="GSTIN / e-Waybill",
                    origin="extended",
                    origin_tag="India Compliance",
                    app="india_compliance",
                    custom_overlay=["Validates transporter, GSTIN, e-Invoice IRN & e-Waybill"],
                    detail="Checks GSTIN, state code, transporter & e-Waybill threshold",
                ),
                SwimlaneNode(
                    id="g_fix",
                    label="Fix Branch GST / Address",
                    tech_label="Address & Branch",
                    lane_id="SALES",
                    col=col,
                    kind="reject",
                    icon="cancel",
                    doctype="Address" if "Address" in self.active_dts else "Customer",
                    sub_doctype="Address + Branch",
                    origin="extended",
                    origin_tag="GST + Custom",
                    app="india_compliance",
                    detail="Fix missing GSTIN, e-Waybill No., or branch location",
                ),
                SwimlaneNode(
                    id="g_ewb",
                    label="Generate e-Waybill & IRN",
                    tech_label="e-Waybill & e-Invoice Log",
                    lane_id="STOCKS",
                    col=col + 1,
                    kind="step",
                    icon="truck",
                    doctype="e-Waybill Log"
                    if "e-Waybill Log" in self.active_dts
                    else "Delivery Note",
                    sub_doctype="e-Waybill & e-Invoice",
                    origin="original",
                    origin_tag="India Compliance",
                    app="india_compliance",
                    detail="Records statutory GST e-Waybill / e-Invoice IRN",
                ),
                SwimlaneNode(
                    id="g_fin",
                    label="Complete Bill & Proof",
                    tech_label="Sales Invoice POD",
                    lane_id="FINANCE",
                    col=col + 1,
                    kind="finish",
                    icon="check",
                    doctype="Sales Invoice" if "Sales Invoice" in self.active_dts else inv_dt,
                    sub_doctype="POD Completed",
                    origin="extended",
                    origin_tag="ERP + Custom POD",
                    app=self.custom_app_lbl,
                    detail="Invoice cleared with GST compliance and Dispatch POD proof",
                ),
            ]
        )
        edges.extend(
            [
                SwimlaneEdge("g_inv", "g_dec"),
                SwimlaneEdge("g_dec", "g_fix", "NO", "no"),
                SwimlaneEdge("g_dec", "g_ewb", "YES", "yes"),
                SwimlaneEdge("g_ewb", "g_fin"),
            ]
        )
        return self._finalize_board(
            "gst_swimlane",
            "GST & Compliance Swimlane Flowchart",
            "How India Compliance connects Branch taxes, inter-branch e-Waybill & invoice POD",
            nodes,
            edges,
        )

    def _build_status_board(self, lc: Any, idx: int) -> SwimlaneBoard:
        dt = lc.doctype
        sub_lbl = self._format_dt_sub(dt)
        nodes: list[SwimlaneNode] = [
            SwimlaneNode(
                id="st_in",
                label="Customer Reaches Out",
                tech_label="Email / WhatsApp / Web",
                lane_id="CUSTOMER",
                col=0,
                kind="start",
                icon="basket",
                doctype=dt,
                sub_doctype=sub_lbl,
                origin="original",
                origin_tag="Helpdesk Original",
                app="helpdesk",
                detail="Inbound message or Website RFQ creates or reopens ticket",
            ),
            SwimlaneNode(
                id="st_open",
                label="Assign & Reply to Ticket",
                tech_label=f"{dt}: Open -> In Progress",
                lane_id="SUPPORT",
                col=1,
                kind="step",
                icon="headset",
                doctype=dt,
                sub_doctype=sub_lbl,
                origin="extended",
                origin_tag="Helpdesk + Custom Mixin",
                app="helpdesk",
                custom_overlay=["Branch filter, shared mailbox reply & Customer match"],
                detail="Agent claims ticket, links Customer, and sends reply",
            ),
            SwimlaneNode(
                id="st_req",
                label="Ask Owner to Close",
                tech_label="Close Requested",
                lane_id="SUPPORT",
                col=2,
                kind="step",
                icon="doc",
                doctype=dt,
                sub_doctype=sub_lbl,
                origin="custom",
                origin_tag="Custom Lifecycle",
                app=self.custom_app_lbl,
                custom_overlay=["Custom closure note, reason & customer-reply gate"],
                detail="Agent picks reason & closing note after replying to customer",
            ),
            SwimlaneNode(
                id="st_dec",
                label="HD Owner Approves?",
                tech_label="Closure Review",
                lane_id="SUPPORT",
                col=3,
                kind="decision",
                icon="cart_q",
                doctype=dt,
                sub_doctype="Owner Approval",
                origin="custom",
                origin_tag="Custom Gate",
                app=self.custom_app_lbl,
                detail="Helpdesk Owner / Agent Manager reviews resolution before closing",
            ),
            SwimlaneNode(
                id="st_ret",
                label="Return to Agent",
                tech_label="Back to In Progress",
                lane_id="SUPPORT",
                col=4,
                kind="reject",
                icon="cancel",
                doctype=dt,
                sub_doctype="Reopened",
                origin="custom",
                origin_tag="Custom Only",
                app=self.custom_app_lbl,
                detail="Returned to agent with feedback note",
            ),
            SwimlaneNode(
                id="st_done",
                label="Ticket Resolved",
                tech_label=f"{dt}: Closed",
                lane_id="CUSTOMER",
                col=4,
                kind="finish",
                icon="check",
                doctype=dt,
                sub_doctype=sub_lbl,
                origin="extended",
                origin_tag="Helpdesk + Custom",
                app="helpdesk",
                detail="Ticket closed cleanly (customer reply can reopen automatically)",
            ),
        ]
        edges = [
            SwimlaneEdge("st_in", "st_open"),
            SwimlaneEdge("st_open", "st_req"),
            SwimlaneEdge("st_req", "st_dec"),
            SwimlaneEdge("st_dec", "st_ret", "NO", "no"),
            SwimlaneEdge("st_dec", "st_done", "YES", "yes"),
        ]
        return self._finalize_board(
            f"status_{idx}",
            f"{lc.doctype} Swimlane Flowchart",
            "How Helpdesk tickets flow from customer intake to Helpdesk Owner closure",
            nodes,
            edges,
        )

    def _build_cascade_board(self, cf: Any) -> SwimlaneBoard:
        nodes: list[SwimlaneNode] = [
            SwimlaneNode(
                id="c_0",
                label="Pick Items to Cancel",
                tech_label=cf.trigger_doctype,
                lane_id="SALES",
                col=0,
                kind="start",
                icon="basket",
                doctype=cf.trigger_doctype,
                sub_doctype=self._format_dt_sub(cf.trigger_doctype),
                origin="custom",
                origin_tag="Custom Dialog",
                app=self.custom_app_lbl,
                detail=f"Sales Order dialog previews MR/PO impact via {cf.symbol}",
            ),
            SwimlaneNode(
                id="c_1",
                label="Check Branch & Qty",
                tech_label=cf.symbol,
                lane_id="SALES",
                col=1,
                kind="step",
                icon="search",
                doctype="Sales Order",
                sub_doctype=self._format_dt_sub("Sales Order"),
                origin="extended",
                origin_tag="ERPNext + Custom",
                app="erpnext",
                detail="Validates branch access and remaining undelivered qty",
            ),
            SwimlaneNode(
                id="c_dec",
                label="Goods Received?",
                tech_label="PR / PI Floor Check",
                lane_id="STOCKS",
                col=2,
                kind="decision",
                icon="cart_q",
                doctype="Purchase Receipt",
                sub_doctype="PR / PI Items",
                origin="extended",
                origin_tag="Custom Guard",
                app=self.custom_app_lbl,
                detail="Protects quantities already received or billed in ERPNext",
            ),
            SwimlaneNode(
                id="c_cancel_po",
                label="Reduce or Cancel PO/MR",
                tech_label="Purchase Order & MR",
                lane_id="BUYING",
                col=3,
                kind="step",
                icon="cancel",
                doctype="Purchase Order",
                sub_doctype=self._format_dt_sub("Purchase Order"),
                origin="extended",
                origin_tag="ERPNext + Custom",
                app="erpnext",
                detail="Cancels unreceived vendor PO and MR quantities",
            ),
            SwimlaneNode(
                id="c_flag",
                label="Keep Received & Flag",
                tech_label="PR / PI Flagged",
                lane_id="STOCKS",
                col=3,
                kind="reject",
                icon="truck",
                doctype="Purchase Receipt",
                sub_doctype=self._format_dt_sub("Purchase Receipt"),
                origin="extended",
                origin_tag="ERPNext + Custom",
                app="erpnext",
                detail="Flags excess received items for return/debit note",
            ),
            SwimlaneNode(
                id="c_done",
                label="Save Cancel Log",
                tech_label=cf.trigger_doctype,
                lane_id="FINANCE",
                col=4,
                kind="finish",
                icon="check",
                doctype=cf.trigger_doctype,
                sub_doctype=self._format_dt_sub(cf.trigger_doctype),
                origin="custom",
                origin_tag="Custom Only",
                app=self.custom_app_lbl,
                detail="Updates Sales Order totals and records impact audit log",
            ),
        ]
        edges = [
            SwimlaneEdge("c_0", "c_1"),
            SwimlaneEdge("c_1", "c_dec"),
            SwimlaneEdge("c_dec", "c_cancel_po", "NO", "no"),
            SwimlaneEdge("c_dec", "c_flag", "YES", "yes"),
            SwimlaneEdge("c_cancel_po", "c_done"),
            SwimlaneEdge("c_flag", "c_done"),
        ]
        return self._finalize_board(
            "cascade_0",
            "Order Cancellation Swimlane Flowchart",
            "How custom cancellation logic updates original ERPNext buying, stock & finance",
            nodes,
            edges,
        )

    def _build_roles_board(self) -> SwimlaneBoard:
        rbac = getattr(self.report, "rbac_model", None)
        if rbac is None:
            return SwimlaneBoard("roles_swimlane", "User Roles & Access Swimlane", "")

        custom_roles = [r.role for r in rbac.roles.values() if r.is_custom_role]
        all_roles = custom_roles or sorted(rbac.roles)
        req_roles = sorted(
            {r for wf in rbac.workflows.values() for r in wf.requesters}
            | set(rbac.branch_restricted_roles)
        )
        appr_roles = sorted(
            {
                r
                for wf in rbac.workflows.values()
                for r in (*wf.approvers, *wf.direct_approvers)
            }
        )
        sup_roles = [r for r in all_roles if any(k in r.lower() for k in ("helpdesk", "agent"))]
        fin_roles = [
            r for r in all_roles if any(k in r.lower() for k in ("finance", "account", "audit"))
        ]
        admin_roles = sorted(set(rbac.all_branch_roles) | {
            r for r in all_roles if "director" in r.lower() or "system manager" in r.lower()
        })

        req_lbl = ", ".join(req_roles[:3]) if req_roles else "Sales / Purchase User"
        appr_lbl = ", ".join(appr_roles[:3]) if appr_roles else "Branch / Operation Manager"
        fin_lbl = ", ".join(fin_roles[:2]) if fin_roles else "Finance / Accounts"
        admin_lbl = ", ".join(admin_roles[:3]) if admin_roles else "Director + System Manager"
        branch_guard_cnt = len(rbac.branch_guarded_doctypes)
        wf_dts = sorted(rbac.workflows)[:4]

        nodes: list[SwimlaneNode] = [
            SwimlaneNode(
                id="r_draft",
                label="Create & Save Draft",
                tech_label=req_lbl,
                lane_id="REQUESTER",
                col=0,
                kind="start",
                icon="user",
                doctype=wf_dts[0] if wf_dts else "",
                sub_doctype=f"{len(all_roles)} Role(s) Active",
                origin="extended",
                origin_tag="RBAC Matrix",
                app=self.custom_app_lbl,
                custom_overlay=[f"Requester roles: {req_lbl}"],
                detail=(
                    "Requesters raise Draft documents; "
                    "Employee branch auto-filled by User Permission"
                ),
            ),
            SwimlaneNode(
                id="dec_branch",
                label="Own Branch Match?" if branch_guard_cnt else "Has Role Perm?",
                tech_label=(
                    f"{branch_guard_cnt} Branch-Locked Docs"
                    if branch_guard_cnt
                    else "DocPerm Level 0"
                ),
                lane_id="REQUESTER",
                col=1,
                kind="decision",
                icon="cart_q",
                origin="custom" if branch_guard_cnt else "extended",
                origin_tag="Branch Guard" if branch_guard_cnt else "DocPerm Check",
                app=self.custom_app_lbl,
                custom_overlay=[
                    (
                        "Own-branch restricted: "
                        f"{', '.join(rbac.branch_restricted_roles[:4]) or 'None'}"
                    ),
                    f"All-branch bypass: {', '.join(rbac.all_branch_roles[:4]) or 'None'}",
                ],
                detail=(
                    "Other-branch reads allowed; writes/edits/cancels "
                    "blocked unless all-branch role"
                ),
            ),
            SwimlaneNode(
                id="r_blk_branch",
                label="Block Other Branch",
                tech_label="Read-Only Across Branches",
                lane_id="REQUESTER",
                col=2,
                kind="reject",
                icon="cancel",
                origin="blocked",
                origin_tag="Blocked on Other Branch",
                app=self.custom_app_lbl,
                detail=(
                    "Branch-restricted roles can view other branches "
                    "but cannot save or submit there"
                ),
            ),
            SwimlaneNode(
                id="r_appr",
                label="Review & Approve Order",
                tech_label=appr_lbl,
                lane_id="APPROVER",
                col=2,
                kind="step",
                icon="box",
                doctype=wf_dts[1] if len(wf_dts) > 1 else (wf_dts[0] if wf_dts else ""),
                sub_doctype=f"{len(rbac.workflows)} Approval Workflows",
                origin="extended",
                origin_tag="Workflow Approver",
                app=self.custom_app_lbl,
                custom_overlay=[f"Approvers: {appr_lbl}"],
                detail="Approved Lead roles approve or reject submitted Drafts and rate overrides",
            ),
            SwimlaneNode(
                id="r_fin",
                label="Post Payment & Banking",
                tech_label=fin_lbl,
                lane_id="FINANCE",
                col=3,
                kind="step",
                icon="cash",
                doctype="Payment Entry" if "Payment Entry" in self.active_dts else "",
                sub_doctype="Bank, GL & Tax Audit",
                origin="extended",
                origin_tag="Finance & GST",
                app=self.custom_app_lbl,
                custom_overlay=[f"Finance roles: {fin_lbl}"],
                detail=(
                    "Finance records payments & bank reconciliations "
                    "with required branch location"
                ),
            ),
            SwimlaneNode(
                id="r_admin",
                label="Global Override & Settings",
                tech_label=admin_lbl,
                lane_id="ADMIN",
                col=4,
                kind="finish",
                icon="gear",
                sub_doctype=f"{len(rbac.field_permlevels)} Permlevel Locks",
                origin="custom",
                origin_tag="All-Branch Bypass",
                app=self.custom_app_lbl,
                custom_overlay=[
                    f"Global roles: {admin_lbl}",
                    f"Guards enforced: {len(rbac.guards)}",
                ],
                detail=(
                    "Directors & Admins hold cross-branch authority, "
                    "PO price override & policy settings"
                ),
            ),
        ]
        edges: list[SwimlaneEdge] = [
            SwimlaneEdge("r_draft", "dec_branch"),
            SwimlaneEdge("dec_branch", "r_blk_branch", "NO", "no"),
            SwimlaneEdge("dec_branch", "r_appr", "YES", "yes"),
            SwimlaneEdge("r_appr", "r_fin"),
            SwimlaneEdge("r_fin", "r_admin"),
        ]
        if sup_roles:
            sup_lbl = ", ".join(sup_roles[:3])
            nodes.append(
                SwimlaneNode(
                    id="r_sup",
                    label="Resolve & Close Ticket",
                    tech_label=sup_lbl,
                    lane_id="SUPPORT",
                    col=1,
                    kind="step",
                    icon="headset",
                    doctype="HD Ticket" if "HD Ticket" in self.active_dts else "",
                    sub_doctype="Support Desk Switch",
                    origin="extended",
                    origin_tag="Support Roles",
                    app=self.custom_app_lbl,
                    custom_overlay=[f"Support roles: {sup_lbl}"],
                    detail="Held alongside ERP roles for Helpdesk ticketing & closure approvals",
                )
            )
            edges.append(SwimlaneEdge("r_sup", "r_appr"))

        lane_specs = [
            SwimlaneLane(
                id=lid,
                label=ROLE_LANE_SPECS[lid][0],
                accent=ROLE_LANE_SPECS[lid][1],
                card_bg=ROLE_LANE_SPECS[lid][2],
                card_ink=ROLE_LANE_SPECS[lid][3],
            )
            for lid in ROLE_LANE_ORDER
        ]
        return self._finalize_board(
            "roles_swimlane",
            "User Role Level & Access Swimlane",
            "How Job Roles request drafts, enforce branch locks, approve & unlock settings",
            nodes,
            edges,
            custom_lanes=lane_specs,
        )

    def _should_emit_erp_board(self, cov: ERPProcessCoverage, seen_ids: set[str]) -> bool:
        return (
            cov.status == "customized"
            and cov.board_id not in seen_ids
            and cov.has_distinct_scope(self.active_dts)
        )

    def _order_erp_process_dts(self, cov: ERPProcessCoverage) -> list[str]:
        spec = get_erp_process_spec(cov.code)
        backbone = list(spec.backbone) if spec else []
        supporting = list(spec.supporting) if spec else []
        spec_pool = set(backbone) | set(supporting)
        distinctive = set(spec.distinctive_doctypes) if spec else set()
        pool = (set(cov.active_doctypes) | set(cov.custom_doctypes)) & (
            self.active_dts | set(cov.custom_doctypes)
        )

        def _is_custom_dt(dt_name: str) -> bool:
            prof = self.report.doctype_flows.get(dt_name)
            return bool(prof is not None and prof.is_custom_doctype)

        # Keep board focused on process-native DocTypes + custom-app DocTypes anchored to it.
        eligible_pool = {
            dt
            for dt in pool
            if dt in spec_pool
            or _is_custom_dt(dt)
            or (cov.code == "R2D" and dt in cov.custom_doctypes)
        }
        if len(eligible_pool) < 2:
            eligible_pool = set(pool)

        ordered: list[str] = [dt for dt in backbone if dt in eligible_pool]

        after_anchor: dict[str, list[str]] = {}
        before_anchor: dict[str, list[str]] = {}
        for tr in [*self.report.custom_transitions, *self.report.original_transitions]:
            src = str(tr.get("from") or "").strip()
            dst = str(tr.get("to") or "").strip()
            if src in eligible_pool and dst in eligible_pool and src != dst:
                after_anchor.setdefault(src, []).append(dst)
                before_anchor.setdefault(dst, []).append(src)
        for mv in self.report.field_movements:
            if mv.source_doctype in eligible_pool and mv.target_doctype in eligible_pool:
                if mv.source_doctype != mv.target_doctype:
                    after_anchor.setdefault(mv.source_doctype, []).append(mv.target_doctype)
                    before_anchor.setdefault(mv.target_doctype, []).append(mv.source_doctype)

        # Prioritise custom-app DocTypes, then touched process supporting DocTypes
        candidates: list[str] = []
        for dt in cov.custom_doctypes:
            if (
                dt in eligible_pool
                and dt not in ordered
                and dt not in candidates
                and (_is_custom_dt(dt) or dt in spec_pool)
            ):
                candidates.append(dt)
        for dt in supporting:
            if (
                dt in eligible_pool
                and dt not in ordered
                and dt not in candidates
                and self._has_custom_touch(dt)
            ):
                candidates.append(dt)
        for dt in sorted(eligible_pool):
            if (
                dt not in ordered
                and dt not in candidates
                and len(ordered) + len(candidates) < 5
            ):
                candidates.append(dt)

        for cand in candidates:
            inserted = False
            for anchor in before_anchor.get(cand, ()):
                if anchor in ordered:
                    ordered.insert(ordered.index(anchor) + 1, cand)
                    inserted = True
                    break
            if not inserted:
                for anchor in after_anchor.get(cand, ()):
                    if anchor in ordered:
                        ordered.insert(ordered.index(anchor), cand)
                        inserted = True
                        break
            if not inserted:
                ordered.append(cand)
        limit = 6
        if len(ordered) > limit:
            must_keep = {
                dt
                for dt in ordered
                if _is_custom_dt(dt) or dt in distinctive
            }
            if len(must_keep) > limit:
                kept_priority: list[str] = []
                for dt in ordered:
                    if dt in distinctive and len(kept_priority) < limit:
                        kept_priority.append(dt)
                for dt in ordered:
                    if dt not in kept_priority and dt in must_keep and len(kept_priority) < limit:
                        kept_priority.append(dt)
                return kept_priority
            other_budget = limit - len(must_keep)
            kept: list[str] = []
            for dt in ordered:
                if dt in must_keep:
                    kept.append(dt)
                elif other_budget > 0:
                    kept.append(dt)
                    other_budget -= 1
            return kept
        return ordered

    def _build_erp_process_board(self, cov: ERPProcessCoverage) -> SwimlaneBoard:
        ordered = self._order_erp_process_dts(cov)
        if len(ordered) < 2 and not (
            ordered and ordered[0] in cov.custom_doctypes and self._has_workflow(ordered[0])
        ):
            return SwimlaneBoard(
                id=cov.board_id,
                title=f"{cov.short_label} Swimlane",
                subtitle="",
            )
        app_sub = self._apps_subtitle()
        subtitle = (
            f"{cov.name} across {app_sub} + {self.custom_app_lbl}"
            if self.custom_app_lbl
            else cov.description
        )
        return self._build_pipeline_board(
            cov.board_id,
            f"{cov.short_label} Swimlane",
            subtitle,
            ordered,
            id_prefix=cov.code.lower(),
            max_workflow_gates=2,
        )

    def _build_generic_board(self) -> SwimlaneBoard:
        app_lbl = self.report.app_names[0] if self.report.app_names else "Application"
        return self._build_pipeline_board(
            "generic_swimlane",
            f"{app_lbl} Process Swimlane Flowchart",
            "Step-by-step workflow across teams and approval gates",
            self._topological_chain(),
            id_prefix="g",
        )

    def _build_pipeline_board(
        self,
        bid: str,
        title: str,
        subtitle: str,
        ordered_dts: list[str],
        *,
        id_prefix: str = "g",
        max_dts: int = 7,
        max_workflow_gates: int = 4,
    ) -> SwimlaneBoard:
        nodes: list[SwimlaneNode] = []
        edges: list[SwimlaneEdge] = []
        seq = ordered_dts[:max_dts]
        if not seq:
            return SwimlaneBoard(id=bid, title=title, subtitle=subtitle)
        col = 0
        prev = ""
        gates_added = 0
        for idx, dt_name in enumerate(seq):
            kind = "start" if idx == 0 else ("finish" if idx == len(seq) - 1 else "step")
            nid = f"{id_prefix}_{idx}"
            nodes.append(self._dt_node(nid, dt_name, col, kind=kind))
            if prev:
                edges.append(self._flow_edge(prev, nid))
            prev = nid
            col += 1
            if (
                self._has_workflow(dt_name)
                and idx < len(seq) - 1
                and gates_added < max_workflow_gates
            ):
                gates_added += 1
                did = f"gd_{idx}" if id_prefix == "g" else f"{id_prefix}_dec_{idx}"
                rid = f"gr_{idx}" if id_prefix == "g" else f"{id_prefix}_rej_{idx}"
                lane = self._lane_for(dt_name)
                nodes.append(
                    SwimlaneNode(
                        id=did,
                        label=f"{dt_name} Approved?",
                        tech_label=f"{dt_name} Workflow",
                        lane_id=lane,
                        col=col,
                        kind="decision",
                        icon="cart_q",
                        doctype=dt_name,
                        sub_doctype=self._format_dt_sub(dt_name),
                        origin="extended",
                        origin_tag="Workflow Gate",
                        app=self.custom_app_lbl,
                        detail="Requires role approval to proceed",
                    )
                )
                edges.append(SwimlaneEdge(prev, did))
                alt_lane = "OPERATIONS" if lane != "OPERATIONS" else "SALES"
                nodes.append(
                    SwimlaneNode(
                        id=rid,
                        label=f"Revise {dt_name}",
                        tech_label="Rejected",
                        lane_id=alt_lane,
                        col=col,
                        kind="reject",
                        icon="cancel",
                        doctype=dt_name,
                        origin="custom",
                        origin_tag="Rejected Path",
                        app=self.custom_app_lbl,
                        detail="Returned for revision",
                    )
                )
                edges.append(SwimlaneEdge(did, rid, "NO", "no"))
                prev = did
                col += 1
        return self._finalize_board(bid, title, subtitle, nodes, edges)

    def _topological_chain(self) -> list[str]:
        seen: list[str] = []
        for tr in [*self.report.custom_transitions, *self.report.original_transitions]:
            for k in ("from", "to"):
                dt = str(tr.get(k) or "").strip()
                if dt in self.active_dts and dt not in seen:
                    seen.append(dt)
        for mv in self.report.field_movements:
            for dt in (mv.source_doctype, mv.target_doctype):
                if dt in self.active_dts and dt not in seen:
                    seen.append(dt)
        for dt in sorted(self.active_dts):
            if dt not in seen:
                seen.append(dt)
        return seen

    def _format_dt_sub(self, dt_name: str) -> str:
        children = self.report.parent_children_map.get(dt_name, [])
        if not children:
            return dt_name
        picked: list[str] = []
        for c in children:
            c_low = c.lower()
            is_primary = (
                c_low.startswith(f"{dt_name.lower()} item")
                or c_low == f"{dt_name.lower()} reference"
            )
            has_cf = any(sp.is_custom for sp in self.report.doctype_field_specs.get(c, ()))
            if is_primary or has_cf:
                picked.append(c)
        if not picked:
            picked = children[:1]
        short_subs: list[str] = []
        for s in picked[:2]:
            if s.lower().startswith(f"{dt_name.lower()} "):
                short_subs.append(s[len(dt_name) + 1 :])
            else:
                short_subs.append(s)
        return f"{dt_name} + {' & '.join(short_subs)}"

    def _node_origin(self, dt_name: str) -> tuple[str, str, str, list[str]]:
        prof: DocTypeFlowProfile | None = self.report.doctype_flows.get(dt_name)
        if prof is None:
            return "original", "Standard", "", []
        app_disp = _APP_DISPLAY.get(prof.app, prof.app.title() if prof.app else "App")
        children = self.report.parent_children_map.get(dt_name, [])
        has_custom_fields = any(
            sp.is_custom
            for target in [dt_name, *children]
            for sp in self.report.doctype_field_specs.get(target, ())
        )
        notes: list[str] = []
        if prof.workflow:
            notes.append(f"Workflow: {prof.workflow.name}")
        if prof.hook_events:
            notes.append(f"Custom hooks: {', '.join(sorted(prof.hook_events.keys())[:4])}")
        if prof.class_overrides:
            ov_names = ", ".join(o.rsplit(".", 1)[-1] for o in prof.class_overrides)
            notes.append(f"Overrides: {ov_names}")
        if prof.client_triggers:
            notes.append("Client JS scripts attached")
        if has_custom_fields:
            notes.append("Custom fields / child table extensions")
        if prof.dependency_hooks:
            notes.extend(prof.dependency_hooks[:2])

        if prof.is_custom_doctype:
            return "custom", "Custom Only", prof.app or self.custom_app_lbl, notes
        has_custom_ext = bool(
            prof.hook_events
            or prof.class_overrides
            or prof.client_triggers
            or prof.workflow
            or has_custom_fields
        )
        has_gst = any("india_compliance" in dh for dh in prof.dependency_hooks)
        if has_custom_ext and has_gst and prof.app == "erpnext":
            return "extended", "ERP + GST + Custom", prof.app, notes
        if has_custom_ext:
            short_app = "ERP" if prof.app == "erpnext" else app_disp
            return "extended", f"{short_app} + Custom", prof.app, notes
        if has_gst and prof.app == "erpnext":
            return "extended", "ERPNext + GST", prof.app, notes
        return "original", app_disp or "Original", prof.app, notes

    def _dt_node(
        self,
        nid: str,
        dt_name: str,
        col: int,
        *,
        kind: str = "step",
        lane_override: str = "",
    ) -> SwimlaneNode:
        plain, default_lane, icon = _PLAIN_TITLES.get(
            dt_name, (f"Process {dt_name}", self._lane_for(dt_name), "box")
        )
        orig, orig_tag, app_n, notes = self._node_origin(dt_name)
        sub_lbl = self._format_dt_sub(dt_name)
        detail = f"{sub_lbl} ({orig_tag})"
        if notes:
            detail += f" · {notes[0]}"
        return SwimlaneNode(
            id=nid,
            label=plain,
            tech_label=sub_lbl,
            lane_id=lane_override or default_lane,
            col=col,
            kind=kind,
            icon="check" if kind == "finish" else icon,
            doctype=dt_name,
            sub_doctype=sub_lbl,
            origin=orig,
            origin_tag=orig_tag,
            app=app_n,
            custom_overlay=notes,
            detail=detail,
        )

    def _lane_for(self, dt_name: str) -> str:
        prof = self.report.doctype_flows.get(dt_name)
        return classify_doctype_lane(dt_name, prof.module if prof else "")

    def _has_workflow(self, dt_name: str) -> bool:
        prof = self.report.doctype_flows.get(dt_name)
        if prof and prof.workflow:
            return True
        return any(w.doctype == dt_name for w in self.report.workflows)

    def _has_workflow_state(self, dt_name: str, token: str) -> bool:
        tok = token.lower()
        prof = self.report.doctype_flows.get(dt_name)
        if prof and prof.workflow:
            if any(tok in s.lower() for s in prof.workflow.states):
                return True
        for w in self.report.workflows:
            if w.doctype == dt_name and any(tok in s.lower() for s in w.states):
                return True
        return False

    def _has_rule_keyword(self, dt_name: str, *tokens: str) -> bool:
        prof = self.report.doctype_flows.get(dt_name)
        if prof is None:
            return False
        hay = " ".join(
            [
                *(f"{r.summary} {r.file_path}" for r in prof.all_rules()),
                *(h.symbol for hs in prof.hook_events.values() for h in hs),
            ]
        ).lower()
        return any(t.lower() in hay for t in tokens)

    def _has_custom_touch(self, dt_name: str) -> bool:
        prof = self.report.doctype_flows.get(dt_name)
        if prof is None:
            return False
        return bool(
            prof.is_custom_doctype
            or prof.hook_events
            or prof.class_overrides
            or prof.client_triggers
            or prof.workflow
            or any(
                mv.is_custom_app and (mv.source_doctype == dt_name or mv.target_doctype == dt_name)
                for mv in self.report.field_movements
            )
        )

    def _apps_subtitle(self) -> str:
        orig = [
            a
            for a in self.report.dependency_apps
            if a in ("erpnext", "india_compliance", "helpdesk")
        ]
        if not orig:
            orig = self.report.dependency_apps[:3]
        orig_s = " + ".join(_APP_DISPLAY.get(a, a) for a in orig) or "Standard"
        return f"{orig_s}"

    @staticmethod
    def _flow_edge(src: str, dst: str) -> SwimlaneEdge:
        is_dec = "_dec_" in src or src.startswith(("dec_", "gd_", "st_dec", "c_dec", "g_dec"))
        return SwimlaneEdge(src, dst, "YES" if is_dec else "", "yes" if is_dec else "normal")

    @staticmethod
    def _finalize_board(
        bid: str,
        title: str,
        subtitle: str,
        nodes: list[SwimlaneNode],
        edges: list[SwimlaneEdge],
        *,
        custom_lanes: list[SwimlaneLane] | None = None,
    ) -> SwimlaneBoard:
        used = {n.lane_id for n in nodes}
        if custom_lanes is not None:
            lanes = [ln for ln in custom_lanes if ln.id in used]
        else:
            lanes = [
                SwimlaneLane(
                    id=lid,
                    label=LANE_SPECS[lid][0],
                    accent=LANE_SPECS[lid][1],
                    card_bg=LANE_SPECS[lid][2],
                    card_ink=LANE_SPECS[lid][3],
                )
                for lid in LANE_ORDER
                if lid in used
            ]
        # Guarantee zero (lane_id, col) collisions by shifting any duplicate cell rightward
        occupied: set[tuple[str, int]] = set()
        for n in nodes:
            while (n.lane_id, n.col) in occupied:
                n.col += 1
            occupied.add((n.lane_id, n.col))
        return SwimlaneBoard(
            id=bid, title=title, subtitle=subtitle, lanes=lanes, nodes=nodes, edges=edges
        )
