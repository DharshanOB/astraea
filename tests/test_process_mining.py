"""Unit and integration tests for generic and Frappe static process mining."""

from __future__ import annotations

import json
from pathlib import Path

from indexer.frappe_deps import resolve_frappe_dependencies
from indexer.frappe_process import extract_frappe_process_graph
from indexer.process_mining import (
    ProcessGraph,
    ProcessNode,
    ProcessTransition,
    diff_process_graphs,
    transition_fingerprint,
)


def test_process_graph_cycles_and_diff_order_independent() -> None:
    """Discover both seeded ERPNext cycles and emergent custom flows, and diff cleanly."""
    base = ProcessGraph(custom_app_names=["fuel"], dependency_app_names=["erpnext"])
    for nid, custom in (
        ("Purchase Order", False),
        ("Purchase Receipt", False),
        ("Stock Entry", False),
        ("Tanker Register", True),
        ("Job Card Wage Claim", True),
    ):
        base.add_node(ProcessNode(node_id=nid, label=nid, doctype=nid, is_custom=custom))

    # Add standard edge BEFORE custom edge to ensure discovery is order-independent.
    fp1 = transition_fingerprint("Purchase Order", "Purchase Receipt", "Mapper", "m1")
    base.add_transition(
        ProcessTransition(
            fingerprint=fp1,
            from_node="Purchase Order",
            to_node="Purchase Receipt",
            kind="Mapper",
            method="m1",
            is_custom_app=False,
        )
    )
    base.add_transition(
        ProcessTransition(
            fingerprint=transition_fingerprint("Tanker Register", "Stock Entry", "HandBuilt", "c1"),
            from_node="Tanker Register",
            to_node="Stock Entry",
            kind="HandBuilt",
            method="fuel.make_se",
            is_custom_app=True,
        )
    )
    cycles = base.discover_cycles()
    cycle_ids = {c.cycle_id for c in cycles}
    assert "P2P" in cycle_ids
    custom_cyc = next(c for c in cycles if c.is_emergent)
    assert {"Tanker Register", "Stock Entry"}.issubset(set(custom_cyc.member_nodes))

    head = ProcessGraph(custom_app_names=["fuel"], dependency_app_names=["erpnext"])
    for _nid, n in base.nodes.items():
        head.add_node(n)
    for t in base.transitions:
        head.add_transition(t)
    head.add_transition(
        ProcessTransition(
            fingerprint=transition_fingerprint(
                "Stock Entry", "Job Card Wage Claim", "HookTrigger", "fuel.make_wage"
            ),
            from_node="Stock Entry",
            to_node="Job Card Wage Claim",
            kind="HookTrigger",
            method="fuel.make_wage",
            is_custom_app=True,
        )
    )
    head.discover_cycles()

    diff = diff_process_graphs(base, head)
    assert diff.has_changes
    assert len(diff.added_transitions) == 1
    assert diff.added_transitions[0].to_node == "Job Card Wage Claim"
    assert custom_cyc.cycle_id in diff.affected_cycles

    mermaid = head.to_mermaid()
    assert "flowchart LR" in mermaid
    assert "Tanker Register" in mermaid


def test_extract_frappe_process_graph_all_channels(tmp_path: Path) -> None:
    """Extract mappers, handbuilt docs, hooks, dashboards, custom fields, and workflows."""
    # Sibling ERPNext dependency
    erp = tmp_path / "erpnext"
    se_dir = erp / "erpnext" / "stock" / "doctype" / "stock_entry"
    se_dir.mkdir(parents=True)
    (erp / "erpnext" / "hooks.py").write_text('app_name = "erpnext"\n', encoding="utf-8")
    (se_dir / "stock_entry.json").write_text(
        json.dumps(
            {
                "doctype": "DocType",
                "name": "Stock Entry",
                "module": "Stock",
                "is_submittable": 1,
                "fields": [{"fieldname": "company", "fieldtype": "Link", "options": "Company"}],
                "permissions": [{"role": "Stock Manager", "read": 1, "write": 1, "submit": 1}],
            }
        ),
        encoding="utf-8",
    )
    (se_dir / "stock_entry.py").write_text(
        "class StockEntry:\n    def validate(self):\n        pass\n", encoding="utf-8"
    )

    # Custom app
    app = tmp_path / "petrol"
    dt_dir = app / "petrol" / "logistics" / "doctype" / "tanker_log"
    setup_dir = app / "petrol" / "setup"
    dt_dir.mkdir(parents=True)
    setup_dir.mkdir(parents=True)
    (app / "petrol" / "hooks.py").write_text(
        'app_name = "petrol"\n'
        'required_apps = ["erpnext"]\n'
        'doc_events = {"Stock Entry": {"on_submit": "petrol.events.on_se_submit"}}\n',
        encoding="utf-8",
    )
    (dt_dir / "tanker_log.json").write_text(
        json.dumps(
            {
                "doctype": "DocType",
                "name": "Tanker Log",
                "module": "Logistics",
                "is_submittable": 1,
                "fields": [
                    {"fieldname": "stock_entry", "fieldtype": "Link", "options": "Stock Entry"},
                    {"fieldname": "amended_from", "fieldtype": "Link", "options": "Tanker Log"},
                ],
                "permissions": [{"role": "Fleet Manager", "read": 1, "write": 1}],
            }
        ),
        encoding="utf-8",
    )
    (dt_dir / "tanker_log.py").write_text(
        "class TankerLog:\n"
        "    def on_submit(self):\n"
        "        se = frappe.new_doc('Stock Entry')\n"
        "        se.insert()\n\n"
        "@frappe.whitelist()\n"
        "def map_to_stock_entry(source_name):\n"
        "    return get_mapped_doc(\n"
        "        'Tanker Log',\n"
        "        source_name,\n"
        "        {\n"
        "            'Tanker Log': {\n"
        "                'doctype': 'Stock Entry',\n"
        "                'validation': {'docstatus': ['=', 1]},\n"
        "            }\n"
        "        },\n"
        "    )\n",
        encoding="utf-8",
    )
    (app / "petrol" / "events.py").write_text(
        "def on_se_submit(doc, method=None):\n"
        "    frappe.get_doc({'doctype': 'Tanker Log', 'stock_entry': doc.name}).insert()\n",
        encoding="utf-8",
    )
    (setup_dir / "custom_fields.py").write_text(
        "CUSTOM_FIELDS = {\n"
        "    'Stock Entry': [\n"
        "        {'fieldname': 'tanker_log', 'fieldtype': 'Link', 'options': 'Tanker Log'}\n"
        "    ]\n"
        "}\n",
        encoding="utf-8",
    )
    (setup_dir / "workflows.py").write_text(
        "DOCUMENT_SPEC = {'document_type': 'Tanker Log'}\n"
        "SPEC_TRANSITIONS = [\n"
        "    {'state': 'Draft', 'action': 'Approve', 'next_state': 'Approved', "
        "'allowed': 'Fleet Manager', 'condition': 'doc.qty > 0'},\n"
        "    {'state': 'Approved', 'action': 'Return', 'next_state': 'Draft', "
        "'allowed': 'Fleet Manager'},\n"
        "]\n"
        "STATES = [{'state': 'Draft'}, {'state': 'Approved'}]\n",
        encoding="utf-8",
    )

    dep_index = resolve_frappe_dependencies(app, cache_dir=tmp_path / "cache")
    assert "tanker_log" in dep_index.doctypes["Stock Entry"].link_fields

    graph = extract_frappe_process_graph(app, dep_index=dep_index)
    edge_kinds = {(t.from_node, t.to_node, t.kind) for t in graph.transitions}
    assert ("Tanker Log", "Stock Entry", "HandBuilt") in edge_kinds
    assert ("Tanker Log", "Stock Entry", "Mapper") in edge_kinds
    assert ("Stock Entry", "Tanker Log", "HookTrigger") in edge_kinds
    assert ("Tanker Log", "Tanker Log", "Amend") in edge_kinds
    assert ("Tanker Log", "Tanker Log", "Rework") in edge_kinds

    mapper = next(t for t in graph.transitions if t.kind == "Mapper")
    assert mapper.requires_submitted is True

    tl_node = graph.nodes["Tanker Log"]
    assert tl_node.workflow is not None
    assert tl_node.workflow.transitions[0].machine_checkable is True
    assert tl_node.workflow.transitions[0].parsed_field == "qty"
    assert any(c.is_emergent for c in graph.cycles)
