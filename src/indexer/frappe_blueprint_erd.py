"""Master Architecture and Domain-Split Mermaid ERD renderer for Frappe and generic schemas."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from indexer.frappe_state_audit import DormantDocTypeInfo
    from indexer.schema_erd import SchemaEntity, SchemaGraph

_META_NOISE_ENTITIES: frozenset[str] = frozenset(
    {
        "DocType",
        "Custom Field",
        "Property Setter",
        "DocPerm",
        "Custom DocPerm",
        "Workflow",
        "Workflow State",
        "Workflow Action Master",
        "Desktop Layout",
        "Sidebar",
        "Workspace",
        "Dashboard",
        "Dashboard Chart Link",
        "Number Card Link",
        "Print Format",
    }
)

_MASTER_SKIP_GLUE: frozenset[str] = frozenset(
    {"Company", "Currency", "Price List", "UOM", "Country", "Territory"}
)

_DOMAIN_TITLES: tuple[str, ...] = (
    "Settings, Branch/Location Governance & Master Data",
    "Support, Intake & Lead Pipeline",
    "Selling Pipeline & Order Cancellation",
    "Sourcing, Buying, Stock & Finance",
)


def classify_entity_domain(dt_name: str, module: str = "", *, erp_mode: bool = True) -> str:
    """Classify a DocType into a coherent functional ERD domain or preserve module names."""
    low = f"{dt_name}".lower()
    if any(
        k in low
        for k in (
            "supplier quotation",
            "request for quotation",
            "purchase ",
            "transport charges",
            "payment entry",
            "journal entry",
            "bank transaction",
            "stock ",
            "landed cost",
            "expense claim",
            "quality inspection",
            "work order",
            "job card",
            "bom",
        )
    ) or (("material request" in low or low == "supplier") and "opp" not in low):
        return _DOMAIN_TITLES[0] if low == "supplier" else _DOMAIN_TITLES[3]
    if any(
        k in low
        for k in (
            "opportunity",
            "material request opp",
            "quotation",
            "sales order",
            "delivery note",
            "sales invoice",
            "order item cancellation",
            "cancellation log",
            "cancellation impact",
            "pos ",
        )
    ):
        return _DOMAIN_TITLES[2]
    if any(
        k in low
        for k in (
            "hd ",
            "helpdesk",
            "ticket",
            "website rfq",
            "enquiry",
            "lead",
            "crm ",
            "customer reminder",
            "communication",
            "event",
            "todo",
            "comment",
        )
    ):
        return _DOMAIN_TITLES[1]
    if any(
        k in low
        for k in (
            "settings",
            "branch",
            "location",
            "warehouse",
            "cost center",
            "registered address",
            "address",
            "brand",
            "item website",
            "item group",
            "item tax",
            "employee",
            "company",
            "customer",
            "supplier",
            "contact",
            "user",
            "account",
            "has role",
        )
    ) or low in {"item", "uom", "territory"}:
        return _DOMAIN_TITLES[0]
    if not erp_mode and module and module not in {"External", "Customizations", "Core"}:
        return module
    return module or _DOMAIN_TITLES[0]


class FrappeDomainSchemaRenderer:
    """Partition SchemaGraph into a clean Master Architecture ERD and Domain-Split ERDs."""

    def __init__(
        self,
        schema_graph: SchemaGraph | None,
        *,
        dormant_infos: list[DormantDocTypeInfo] | None = None,
    ) -> None:
        self.schema_graph = schema_graph
        self.dormant_infos = dormant_infos or []
        self.dormant_names = {d.doctype for d in self.dormant_infos}

    def render_master_erd(self, *, max_entities: int = 58) -> str:
        """Render high-level attribute-free Master Architecture ERD across active entities."""
        graph = self.schema_graph
        if graph is None or not graph.entities:
            return ""
        candidates = [
            name
            for name, ent in graph.entities.items()
            if name not in self.dormant_names
            and name not in _META_NOISE_ENTITIES
            and name not in _MASTER_SKIP_GLUE
            and not (ent.is_external and not ent.has_custom_fields)
        ]
        if not candidates:
            candidates = [n for n in graph.entities if n not in self.dormant_names]
        # Prefer core non-item entities in the Master ERD when entity count exceeds ceiling,
        # while still preserving specialized child tables (e.g. MRI Items, Impact rows).
        if len(candidates) > max_entities:
            non_std_items = [
                n
                for n in candidates
                if not (
                    graph.entities[n].is_child_table
                    and n.endswith(" Item")
                    and not graph.entities[n].has_custom_fields
                )
            ]
            if len(non_std_items) >= 10:
                candidates = non_std_items

        deg = graph._degree_map()
        ranked = sorted(
            candidates,
            key=lambda n: (
                0 if not graph.entities[n].is_external else 1,
                0 if graph.entities[n].has_custom_fields else 1,
                -deg.get(n, 0),
                n.lower(),
            ),
        )[:max_entities]
        return graph.to_master_architecture_mermaid(entity_names=ranked)

    def render_domain_erds(
        self, *, max_fields_per_entity: int = 24
    ) -> list[tuple[str, str, list[str]]]:
        """Partition active entities into balanced attribute-level ERDs by domain."""
        if self.schema_graph is None or not self.schema_graph.entities:
            return []

        active_names = [
            name
            for name, ent in self.schema_graph.entities.items()
            if name not in self.dormant_names
            and name not in _META_NOISE_ENTITIES
            and not (ent.is_external and not ent.has_custom_fields)
        ]
        if not active_names:
            return []

        erp_hits = sum(
            1
            for n in active_names
            if any(
                k in n.lower()
                for k in ("sales ", "purchase ", "quotation", "opportunity", "branch")
            )
        )
        erp_mode = erp_hits >= 3

        by_domain: dict[str, list[str]] = defaultdict(list)
        for name in sorted(active_names):
            ent: SchemaEntity = self.schema_graph.entities[name]
            dom = classify_entity_domain(name, ent.module, erp_mode=erp_mode)
            by_domain[dom].append(name)

        # Merge small singleton fallback domains into Settings/Master Data when using ERP taxonomy
        ordered_domains: list[str] = (
            [d for d in _DOMAIN_TITLES if d in by_domain] if erp_mode else []
        )
        for dom in sorted(by_domain):
            if dom not in ordered_domains:
                if erp_mode and len(by_domain[dom]) <= 2 and _DOMAIN_TITLES[0] in by_domain:
                    by_domain[_DOMAIN_TITLES[0]].extend(by_domain[dom])
                else:
                    ordered_domains.append(dom)

        blocks: list[tuple[str, str, list[str]]] = []
        for dom in ordered_domains:
            ents = sorted(set(by_domain[dom]))
            if not ents:
                continue
            mmd = self.schema_graph.render_entities_erd(
                ents, max_fields_per_entity=max_fields_per_entity
            )
            if mmd:
                blocks.append((dom, mmd, ents))
        return blocks

    def render_dormant_erd(self, *, max_fields_per_entity: int = 18) -> str:
        """Render dedicated erDiagram for legacy, retired, or uninstalled-app DocTypes."""
        if self.schema_graph is None or not self.dormant_infos:
            return ""
        names = [d.doctype for d in self.dormant_infos if d.doctype in self.schema_graph.entities]
        if not names:
            return ""
        return self.schema_graph.render_entities_erd(
            sorted(set(names)), max_fields_per_entity=max_fields_per_entity
        )
