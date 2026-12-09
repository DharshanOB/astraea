"""Canonical end-to-end ERP process registry and deterministic classifier (repo-agnostic)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Set as AbstractSet
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from indexer.business_flow import BusinessFlowReport


@dataclass(frozen=True, slots=True)
class ERPProcessSpec:
    """Generic specification for a standard end-to-end ERP business process."""

    code: str
    name: str
    short_label: str
    board_id: str
    story_id: str
    story_title: str
    story_subtitle: str
    backbone: tuple[str, ...]
    supporting: tuple[str, ...] = ()
    anchor_keywords: tuple[str, ...] = ()
    distinctive_doctypes: tuple[str, ...] = ()
    parent_code: str = ""
    priority: int = 10


@dataclass(slots=True)
class ERPProcessCoverage:
    """Detected coverage and activation status of a standard ERP process in a repository."""

    code: str
    name: str
    short_label: str
    status: str  # "customized" | "dependency_only" | "absent"
    board_id: str
    story_id: str
    custom_doctypes: list[str] = field(default_factory=list)
    active_doctypes: list[str] = field(default_factory=list)
    custom_rule_count: int = 0
    workflows: list[str] = field(default_factory=list)
    description: str = ""
    parent_code: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize for HTML Studio payload and MCP JSON responses."""
        return asdict(self)

    def has_distinct_scope(self, extra_doctypes: AbstractSet[str] = frozenset()) -> bool:
        """Return True when Q2C/S2P carry distinct custom scope beyond O2C/P2P."""
        del extra_doctypes
        custom_set = set(self.custom_doctypes)
        if self.code == "Q2C":
            return bool({"Contract", "Subscription", "CRM Deal", "Opportunity"} & custom_set)
        if self.code == "S2P":
            distinct = {"Supplier Scorecard", "Blanket Order", "Purchase Contract"} & custom_set
            return bool(distinct) or len(self.custom_doctypes) >= 2
        return True


ERP_PROCESS_SPECS: tuple[ERPProcessSpec, ...] = (
    ERPProcessSpec(
        code="O2C",
        name="Order to Cash",
        short_label="Order to Cash (O2C)",
        board_id="o2c_swimlane",
        story_id="story_sales",
        story_title="Order to Cash & Selling (O2C)",
        story_subtitle=(
            "Customer enquiry, quotation, order fulfillment, invoicing & payment receipt."
        ),
        backbone=(
            "Lead",
            "Customer",
            "Opportunity",
            "Quotation",
            "Sales Order",
            "Delivery Note",
            "Sales Invoice",
            "Payment Entry",
        ),
        supporting=("Website RFQ", "POS Invoice", "Shipment", "Packing Slip", "Dunning"),
        anchor_keywords=("sales", "quotation", "delivery", "customer"),
        distinctive_doctypes=("Sales Order", "Delivery Note", "Sales Invoice"),
        priority=1,
    ),
    ERPProcessSpec(
        code="Q2C",
        name="Quote to Cash",
        short_label="Quote to Cash (Q2C)",
        board_id="q2c_swimlane",
        story_id="story_q2c",
        story_title="Quote to Cash & Contracts (Q2C)",
        story_subtitle=(
            "Deal pricing, quotation, contracts/subscriptions, recurring billing & cash."
        ),
        backbone=(
            "CRM Deal",
            "Lead",
            "Opportunity",
            "Quotation",
            "Contract",
            "Subscription",
            "Sales Order",
            "Sales Invoice",
            "Payment Entry",
        ),
        supporting=("Subscription Plan", "Pricing Rule", "Promotional Scheme", "Payment Request"),
        anchor_keywords=("contract", "subscription", "crm deal", "retainer"),
        distinctive_doctypes=("Contract", "Subscription", "CRM Deal"),
        parent_code="O2C",
        priority=2,
    ),
    ERPProcessSpec(
        code="P2P",
        name="Procure to Pay",
        short_label="Procure to Pay (P2P)",
        board_id="p2p_swimlane",
        story_id="story_buying",
        story_title="Procure to Pay & Receiving (P2P)",
        story_subtitle="Material requisitions, vendor quotes, PO approvals, GRN & supplier bills.",
        backbone=(
            "Material Request",
            "Request for Quotation",
            "Supplier Quotation",
            "Purchase Order",
            "Purchase Receipt",
            "Purchase Invoice",
            "Payment Entry",
        ),
        supporting=("Supplier", "Bill of Entry", "Landed Cost Voucher", "Buying Settings"),
        anchor_keywords=("purchase", "supplier", "rfq", "procure"),
        distinctive_doctypes=(
            "Request for Quotation",
            "Supplier Quotation",
            "Purchase Order",
            "Purchase Receipt",
            "Purchase Invoice",
        ),
        priority=3,
    ),
    ERPProcessSpec(
        code="S2P",
        name="Source to Pay",
        short_label="Source to Pay (S2P)",
        board_id="s2p_swimlane",
        story_id="story_s2p",
        story_title="Source to Pay & Vendor Intake (S2P)",
        story_subtitle=(
            "Supplier qualification, scorecards, RFQ bidding, contracts & PO settlement."
        ),
        backbone=(
            "Supplier",
            "Supplier Scorecard",
            "Supplier Scorecard Period",
            "Blanket Order",
            "Request for Quotation",
            "Supplier Quotation",
            "Purchase Order",
            "Purchase Invoice",
            "Payment Entry",
        ),
        supporting=("Material Request", "Landed Cost Voucher", "Subcontracting Order"),
        anchor_keywords=("scorecard", "blanket order", "sourcing", "brand vendor", "empanel"),
        distinctive_doctypes=("Supplier Scorecard", "Blanket Order", "Supplier Scorecard Period"),
        parent_code="P2P",
        priority=4,
    ),
    ERPProcessSpec(
        code="M2M",
        name="Plan to Manufacture",
        short_label="Plan to Manufacture (M2M / P2M)",
        board_id="m2m_swimlane",
        story_id="story_m2m",
        story_title="Plan to Manufacture (M2M / P2M)",
        story_subtitle="Production forecasts, BOMs, work orders, job cards & shop-floor stock.",
        backbone=(
            "Sales Forecast",
            "Master Production Schedule",
            "Production Plan",
            "BOM Creator",
            "BOM",
            "Work Order",
            "Job Card",
            "Stock Entry",
            "Quality Inspection",
        ),
        supporting=(
            "Operation",
            "Workstation",
            "Plant Floor",
            "Subcontracting Order",
            "Subcontracting Inward Order",
            "Subcontracting Receipt",
        ),
        anchor_keywords=("bom", "work order", "job card", "manufactur", "plant floor"),
        distinctive_doctypes=("BOM", "BOM Creator", "Work Order", "Production Plan", "Job Card"),
        priority=5,
    ),
    ERPProcessSpec(
        code="H2R",
        name="Hire to Retire",
        short_label="Hire to Retire (H2R)",
        board_id="h2r_swimlane",
        story_id="story_h2r",
        story_title="Hire to Retire & Payroll (H2R)",
        story_subtitle="Recruitment, employee records, attendance, wage/salary runs & separation.",
        backbone=(
            "Job Opening",
            "Job Applicant",
            "Job Offer",
            "Employee Onboarding",
            "Employee",
            "Attendance",
            "Leave Application",
            "Salary Structure Assignment",
            "Additional Salary",
            "Payroll Entry",
            "Salary Slip",
            "Full and Final Statement",
        ),
        supporting=(
            "Shift Assignment",
            "Appraisal",
            "Appraisal Cycle",
            "Expense Claim",
            "Employee Separation",
            "Employee Benefit Ledger",
            "Timesheet",
        ),
        anchor_keywords=("salary", "payroll", "employee", "attendance", "leave", "wage", "hrms"),
        distinctive_doctypes=(
            "Payroll Entry",
            "Additional Salary",
            "Salary Slip",
            "Full and Final Statement",
            "Employee",
            "Expense Claim",
        ),
        priority=6,
    ),
    ERPProcessSpec(
        code="I2C",
        name="Issue to Cash",
        short_label="Issue / Service to Cash (I2C)",
        board_id="i2c_swimlane",
        story_id="story_i2c",
        story_title="Issue & Service to Cash (I2C / S2C)",
        story_subtitle="Ticket intake, triage, maintenance visits, warranties & service billing.",
        backbone=(
            "Issue",
            "HD Ticket",
            "Warranty Claim",
            "Maintenance Schedule",
            "Maintenance Visit",
            "Installation Note",
            "Timesheet",
            "Sales Invoice",
            "Payment Entry",
        ),
        supporting=("ToDo", "Communication", "Quotation", "Service Level Agreement"),
        anchor_keywords=("hd ticket", "ticket", "warranty", "maintenance", "helpdesk", "service"),
        distinctive_doctypes=(
            "HD Ticket",
            "Issue",
            "Warranty Claim",
            "Maintenance Schedule",
            "Maintenance Visit",
        ),
        priority=7,
    ),
    ERPProcessSpec(
        code="R2R",
        name="Record to Report",
        short_label="Record to Report (R2R)",
        board_id="r2r_swimlane",
        story_id="story_r2r",
        story_title="Record to Report & Accounting (R2R)",
        story_subtitle="Sub-ledger journals, bank reconciliation, FX revaluation & period closing.",
        backbone=(
            "Sales Invoice",
            "Purchase Invoice",
            "Payment Entry",
            "Journal Entry",
            "Bank Transaction",
            "Bank Reconciliation",
            "Payment Reconciliation",
            "Period Closing Voucher",
        ),
        supporting=(
            "Account",
            "Bank Account",
            "Cost Center",
            "Exchange Rate Revaluation",
            "Process Period Closing Voucher",
            "Payment Order",
            "Invoice Discounting",
        ),
        anchor_keywords=("journal", "bank transaction", "reconcil", "period closing", "ledger"),
        distinctive_doctypes=(
            "Journal Entry",
            "Bank Transaction",
            "Payment Reconciliation",
            "Period Closing Voucher",
        ),
        priority=8,
    ),
    ERPProcessSpec(
        code="A2R",
        name="Acquire to Retire",
        short_label="Acquire to Retire (A2R)",
        board_id="a2r_swimlane",
        story_id="story_a2r",
        story_title="Acquire to Retire & Fixed Assets (A2R)",
        story_subtitle="Asset capitalization, transfers, repairs, depreciation & disposal entries.",
        backbone=(
            "Purchase Order",
            "Purchase Receipt",
            "Asset Capitalization",
            "Asset",
            "Asset Movement",
            "Asset Maintenance",
            "Asset Repair",
            "Asset Depreciation Schedule",
            "Asset Value Adjustment",
            "Journal Entry",
        ),
        supporting=("Asset Maintenance Log", "Depreciation Schedule", "Sales Invoice"),
        anchor_keywords=("asset", "depreciat", "capitaliz"),
        distinctive_doctypes=(
            "Asset",
            "Asset Capitalization",
            "Asset Movement",
            "Asset Maintenance",
            "Asset Repair",
            "Asset Value Adjustment",
            "Asset Depreciation Schedule",
        ),
        priority=9,
    ),
    ERPProcessSpec(
        code="P2I",
        name="Plan to Inventory",
        short_label="Plan to Inventory (P2I)",
        board_id="p2i_swimlane",
        story_id="story_p2i",
        story_title="Plan to Inventory & Warehouse (P2I)",
        story_subtitle=(
            "Material planning, pick lists, warehouse transfers, serial/batch & stock count."
        ),
        backbone=(
            "Material Request",
            "Warehouse",
            "Pick List",
            "Stock Entry",
            "Serial and Batch Bundle",
            "Stock Reconciliation",
            "Quality Inspection",
        ),
        supporting=(
            "Stock Reservation Entry",
            "Stock Closing Entry",
            "Serial No",
            "Batch",
            "Packing Slip",
            "Shipment",
        ),
        anchor_keywords=("stock entry", "stock reconciliation", "warehouse", "pick list", "serial"),
        distinctive_doctypes=(
            "Stock Entry",
            "Stock Reconciliation",
            "Pick List",
            "Serial and Batch Bundle",
            "Warehouse",
        ),
        priority=10,
    ),
    ERPProcessSpec(
        code="R2D",
        name="Return to Dispose",
        short_label="Return / Cancellation (R2D)",
        board_id="r2d_swimlane",
        story_id="story_r2d",
        story_title="Returns, Cancellations & Credit Notes (R2D)",
        story_subtitle=(
            "Customer/vendor returns, item cancellation requests, QA inspection & reversals."
        ),
        backbone=(
            "Sales Order",
            "Delivery Note",
            "Sales Invoice",
            "Purchase Receipt",
            "Purchase Invoice",
            "Quality Inspection",
            "Stock Entry",
            "Journal Entry",
        ),
        supporting=("Warranty Claim", "Payment Entry"),
        anchor_keywords=("cancel", "return", "credit note", "debit note", "is_return", "scrap"),
        distinctive_doctypes=(),
        priority=11,
    ),
)

_SPEC_BY_CODE: dict[str, ERPProcessSpec] = {s.code: s for s in ERP_PROCESS_SPECS}


def get_erp_process_spec(code: str) -> ERPProcessSpec | None:
    """Return the canonical spec for a process code such as ``M2M`` or ``H2R``."""
    return _SPEC_BY_CODE.get(code.upper())


def classify_erp_processes(report: BusinessFlowReport) -> list[ERPProcessCoverage]:
    """Detect all active, customized, and dependency-only ERP processes in a report."""
    dormant = {d.doctype for d in report.dormant_doctypes}
    all_known_dts = _collect_known_doctypes(report) - dormant
    custom_dts = _collect_custom_doctypes(report, dormant)
    custom_adj = _build_custom_adjacency(report, dormant)
    domain_hits_by_dt = _collect_domain_keyword_hits(report)

    out: list[ERPProcessCoverage] = []
    for spec in sorted(ERP_PROCESS_SPECS, key=lambda s: s.priority):
        out.append(
            _evaluate_process_spec(
                spec=spec,
                report=report,
                all_known_dts=all_known_dts,
                custom_dts=custom_dts,
                custom_adj=custom_adj,
                domain_hits_by_dt=domain_hits_by_dt,
            )
        )
    return out


def _evaluate_process_spec(
    *,
    spec: ERPProcessSpec,
    report: BusinessFlowReport,
    all_known_dts: set[str],
    custom_dts: set[str],
    custom_adj: dict[str, set[str]],
    domain_hits_by_dt: dict[str, str],
) -> ERPProcessCoverage:
    spec_pool = set(spec.backbone) | set(spec.supporting)
    distinctive = set(spec.distinctive_doctypes)

    # Only pull 1-hop neighbors that belong to this process pool or are custom-app DocTypes.
    anchor_pool = distinctive or set(spec.backbone)
    linked_custom: set[str] = set()
    for base_dt in anchor_pool:
        for nb in custom_adj.get(base_dt, ()):
            if nb in custom_dts:
                nb_prof = report.doctype_flows.get(nb)
                if nb in spec_pool or (nb_prof is not None and nb_prof.is_custom_doctype):
                    linked_custom.add(nb)

    keyword_custom = {
        dt
        for dt in custom_dts
        if (
            (prof := report.doctype_flows.get(dt)) is not None
            and (
                prof.is_custom_doctype
                or prof.hook_events
                or prof.workflow
                or prof.client_triggers
            )
            and any(kw in domain_hits_by_dt.get(dt, "") for kw in spec.anchor_keywords)
        )
    }
    def _match_rank(dt_name: str) -> tuple[int, str]:
        prof = report.doctype_flows.get(dt_name)
        is_c = bool(prof and prof.is_custom_doctype)
        if dt_name in distinctive:
            return (0, dt_name)
        if is_c:
            return (1, dt_name)
        if dt_name in spec_pool:
            return (2, dt_name)
        return (3, dt_name)

    if spec.code == "R2D":
        # Returns/cancellations often live via hooks/rules inside standard Delivery/Order DocTypes.
        r2d_rule_dts = {
            dt
            for dt in custom_dts
            if any(
                kw in domain_hits_by_dt.get(dt, "")
                for kw in ("cancel", "is_return", "credit note", "debit note", "rma")
            )
        }
        custom_matches = sorted(keyword_custom | r2d_rule_dts, key=_match_rank)
    else:
        direct_custom = {
            dt for dt in (distinctive or spec_pool) if dt in custom_dts
        }
        # Shared invoice/payment DocTypes only count if a process-distinctive DocType or custom
        # keyword DocType anchors them to this specific process.
        if direct_custom or keyword_custom or linked_custom:
            custom_matches = sorted(
                direct_custom
                | keyword_custom
                | linked_custom
                | {dt for dt in spec_pool if dt in custom_dts and dt in distinctive},
                key=_match_rank,
            )
        else:
            custom_matches = []

    present_backbone = [dt for dt in spec.backbone if dt in all_known_dts]
    present_supporting = [dt for dt in spec.supporting if dt in all_known_dts]
    combined_active = list(
        dict.fromkeys([*custom_matches, *present_backbone, *present_supporting[:4]])
    )

    if custom_matches:
        status = "customized"
    elif len([dt for dt in (distinctive or spec.backbone) if dt in all_known_dts]) >= 2:
        status = "dependency_only"
    elif present_backbone and spec.code in ("O2C", "P2P") and len(present_backbone) >= 2:
        status = "dependency_only"
    else:
        status = "absent"

    rule_cnt = sum(
        len(report.doctype_flows[dt].all_rules())
        for dt in custom_matches
        if dt in report.doctype_flows
    )
    wf_names = sorted(
        {
            wf.name
            for wf in report.workflows
            if wf.doctype in set(combined_active)
        }
    )
    return ERPProcessCoverage(
        code=spec.code,
        name=spec.name,
        short_label=spec.short_label,
        status=status,
        board_id=spec.board_id,
        story_id=spec.story_id,
        custom_doctypes=custom_matches,
        active_doctypes=combined_active,
        custom_rule_count=rule_cnt,
        workflows=wf_names,
        description=spec.story_subtitle,
        parent_code=spec.parent_code,
    )


def _collect_known_doctypes(report: BusinessFlowReport) -> set[str]:
    known: set[str] = set(report.doctype_flows.keys())
    if report.schema_graph is not None:
        for dt_name in report.schema_graph.entities:
            if dt_name:
                known.add(dt_name)
    for wf in report.workflows:
        if wf.doctype:
            known.add(wf.doctype)
    for tr in (*report.custom_transitions, *report.original_transitions):
        for k in ("from", "to"):
            val = str(tr.get(k) or "").strip()
            if val:
                known.add(val)
    for mv in report.field_movements:
        if mv.source_doctype:
            known.add(mv.source_doctype)
        if mv.target_doctype:
            known.add(mv.target_doctype)
    return known


def _collect_custom_doctypes(report: BusinessFlowReport, dormant: set[str]) -> set[str]:
    custom: set[str] = set()
    for dt_name, prof in report.doctype_flows.items():
        if dt_name in dormant:
            continue
        if (
            prof.is_custom_doctype
            or prof.hook_events
            or prof.class_overrides
            or prof.client_triggers
            or prof.workflow is not None
        ):
            custom.add(dt_name)
    for wf in report.workflows:
        if wf.doctype and wf.doctype not in dormant:
            custom.add(wf.doctype)
    for tr in report.custom_transitions:
        if not tr.get("is_custom_app"):
            continue
        for k in ("from", "to"):
            val = str(tr.get(k) or "").strip()
            if val and val not in dormant and val not in report.child_owner_map:
                custom.add(val)
    for mv in report.field_movements:
        if not mv.is_custom_app:
            continue
        for val in (mv.source_doctype, mv.target_doctype):
            parent = report.child_owner_map.get(val, val)
            if parent and parent not in dormant:
                custom.add(parent)
    return custom


def _build_custom_adjacency(
    report: BusinessFlowReport, dormant: set[str]
) -> dict[str, set[str]]:
    adj: dict[str, set[str]] = defaultdict(set)
    for tr in report.custom_transitions:
        if not tr.get("is_custom_app"):
            continue
        src = report.child_owner_map.get(
            str(tr.get("from") or "").strip(), str(tr.get("from") or "").strip()
        )
        dst = report.child_owner_map.get(
            str(tr.get("to") or "").strip(), str(tr.get("to") or "").strip()
        )
        if src and dst and src != dst and src not in dormant and dst not in dormant:
            adj[src].add(dst)
            adj[dst].add(src)
    for mv in report.field_movements:
        if not mv.is_custom_app:
            continue
        src = report.child_owner_map.get(mv.source_doctype, mv.source_doctype)
        dst = report.child_owner_map.get(mv.target_doctype, mv.target_doctype)
        if src and dst and src != dst and src not in dormant and dst not in dormant:
            adj[src].add(dst)
            adj[dst].add(src)
    return adj


def _collect_domain_keyword_hits(report: BusinessFlowReport) -> dict[str, str]:
    hits: dict[str, str] = {}
    for dt_name, prof in report.doctype_flows.items():
        chunks = [
            dt_name,
            prof.module,
            *(r.summary for r in prof.all_rules()),
            *(r.file_path for r in prof.all_rules()),
            *(h.symbol for hs in prof.hook_events.values() for h in hs),
            *(f"{b}" for ct in prof.client_triggers for b in ct.custom_buttons),
        ]
        hits[dt_name] = " ".join(chunks).lower()
    return hits
