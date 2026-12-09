"""Multi-source schema extractor and Mermaid erDiagram generator.

Extracts entities, typed fields (PK/FK/UK, required, Custom Field tags), and
cardinalities from:
- Frappe DocTypes + Custom Fields (including cross-app Link/Table/Dynamic Link)
- SQL DDL (``CREATE TABLE`` / ``PRIMARY KEY`` / ``FOREIGN KEY`` / ``REFERENCES``)
- Python ORMs (SQLAlchemy, SQLModel, Django ``models.Model``)
- JS/TS schemas (Prisma ``schema.prisma`` and TypeORM ``@Entity``)
"""

from __future__ import annotations

import ast
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from indexer.asset_filter import is_minified_or_built_asset
from indexer.frappe_deps import DependencyAppIndex, resolve_frappe_dependencies
from indexer.permission_auditor import _is_test_path

_MAX_SCHEMA_FILE_BYTES = 512 * 1024

_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "dist",
        "build",
        "target",
        "venv",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "vendor",
        ".tox",
    }
)

_FRAPPE_LAYOUT_FIELDTYPES: frozenset[str] = frozenset(
    {
        "Section Break",
        "Column Break",
        "Tab Break",
        "HTML",
        "HTML Editor",
        "Fold",
        "Heading",
        "Button",
        "Image",
    }
)

_FRAPPE_FIELD_TYPES: dict[str, str] = {
    "Data": "string",
    "Small Text": "text",
    "Text": "text",
    "Long Text": "longtext",
    "Text Editor": "longtext",
    "Markdown Editor": "longtext",
    "Code": "text",
    "Int": "int",
    "Float": "float",
    "Currency": "currency",
    "Percent": "float",
    "Check": "bool",
    "Date": "date",
    "Datetime": "datetime",
    "Time": "time",
    "Duration": "duration",
    "Select": "enum",
    "Link": "string",
    "Dynamic Link": "string",
    "Table": "table",
    "Table MultiSelect": "table",
    "Attach": "string",
    "Attach Image": "string",
    "JSON": "json",
    "Password": "string",
    "Read Only": "string",
    "Color": "string",
    "Barcode": "string",
    "Geolocation": "json",
    "Rating": "float",
    "Phone": "string",
    "Autocomplete": "string",
}

_ORM_BASE_NAMES: frozenset[str] = frozenset(
    {"Base", "DeclarativeBase", "SQLModel", "Model"}
)

_CREATE_TABLE_RE = re.compile(
    r"CREATE\s+(?:TEMP(?:ORARY)?\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    r"(?:[`\"\[]?([A-Za-z0-9_]+)[`\"\]]?\.)?[`\"\[]?([A-Za-z0-9_]+)[`\"\]]?\s*\(",
    re.IGNORECASE,
)

_PRISMA_MODEL_RE = re.compile(
    r"^\s*model\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{(.*?)^\s*\}",
    re.MULTILINE | re.DOTALL,
)

_PRISMA_SCALARS: frozenset[str] = frozenset(
    {
        "String",
        "Boolean",
        "Int",
        "BigInt",
        "Float",
        "Decimal",
        "DateTime",
        "Json",
        "Bytes",
    }
)


def _mermaid_id(raw: str) -> str:
    """Convert any table/DocType name into a safe Mermaid entity identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw.strip()).strip("_")
    if not cleaned:
        return "Entity"
    if cleaned[0].isdigit():
        return f"E_{cleaned}"
    return cleaned


def _mermaid_attr_name(raw: str) -> str:
    """Convert a column/field name into a safe Mermaid attribute identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw.strip()).strip("_")
    if not cleaned:
        return "field"
    if cleaned[0].isdigit():
        return f"f_{cleaned}"
    return cleaned


def _mermaid_type(raw: str) -> str:
    """Normalize a type label into a single Mermaid-safe identifier token."""
    base = raw.strip().split("(", 1)[0].split("[", 1)[0].strip()
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", base).strip("_").lower()
    return cleaned or "string"


def _mermaid_comment(raw: str) -> str:
    """Escape double quotes and newlines inside Mermaid quoted labels."""
    return raw.replace('"', "'").replace("\n", " ").replace("\r", " ").strip()


def _dotted_base_name(node: ast.expr) -> str:
    """Return dotted attribute name for AST base-class or call expression."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_base_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Call):
        return _dotted_base_name(node.func)
    if isinstance(node, ast.Subscript):
        return _dotted_base_name(node.value)
    return ""


def _const_str(node: ast.expr | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _const_bool(node: ast.expr | None) -> bool | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    return None


@dataclass(slots=True)
class SchemaField:
    """Single column or field on a schema entity."""

    name: str
    field_type: str = "string"
    is_pk: bool = False
    is_fk: bool = False
    is_uk: bool = False
    required: bool = False
    is_custom: bool = False
    comment: str = ""
    target: str = ""

    def to_mermaid_line(self) -> str:
        """Render a Mermaid erDiagram attribute line."""
        mtype = _mermaid_type(self.field_type)
        mname = _mermaid_attr_name(self.name)
        key_tag = "PK" if self.is_pk else ("FK" if self.is_fk else ("UK" if self.is_uk else ""))
        notes: list[str] = []
        if self.is_custom:
            notes.append("[Custom]")
        if self.required and not self.is_pk:
            notes.append("reqd")
        if self.comment:
            notes.append(self.comment)
        parts = [f"        {mtype} {mname}"]
        if key_tag:
            parts.append(key_tag)
        if notes:
            parts.append(f'"{_mermaid_comment(" ".join(notes))}"')
        return " ".join(parts)


@dataclass(slots=True)
class SchemaRelation:
    """Directed relationship edge between two schema entities."""

    source: str
    target: str
    cardinality: str = "}o--||"
    label: str = ""
    rel_kind: str = "fk"
    is_cross_app: bool = False

    def dedup_key(self) -> tuple[str, str, str, str]:
        return (self.source, self.target, self.cardinality, self.label)


@dataclass(slots=True)
class SchemaEntity:
    """Table, DocType, or ORM model in the extracted schema graph."""

    name: str
    source_kind: str = "doctype"
    module: str = ""
    app: str = ""
    source_file: str = ""
    is_external: bool = False
    is_child_table: bool = False
    is_single: bool = False
    is_submittable: bool = False
    has_custom_fields: bool = False
    fields: list[SchemaField] = field(default_factory=list)

    def add_field(self, new_field: SchemaField) -> None:
        """Insert or upgrade a field on this entity without creating duplicates."""
        for existing in self.fields:
            if existing.name == new_field.name:
                existing.is_pk = existing.is_pk or new_field.is_pk
                existing.is_fk = existing.is_fk or new_field.is_fk
                existing.is_uk = existing.is_uk or new_field.is_uk
                existing.required = existing.required or new_field.required
                existing.is_custom = existing.is_custom or new_field.is_custom
                if new_field.target and not existing.target:
                    existing.target = new_field.target
                if new_field.comment and not existing.comment:
                    existing.comment = new_field.comment
                return
        self.fields.append(new_field)


@dataclass
class SchemaGraph:
    """Normalized multi-source schema graph capable of rendering Mermaid erDiagrams."""

    entities: dict[str, SchemaEntity] = field(default_factory=dict)
    relations: list[SchemaRelation] = field(default_factory=list)
    sources_detected: list[str] = field(default_factory=list)
    _seen_relations: set[tuple[str, str, str, str]] = field(
        default_factory=set, init=False, repr=False
    )

    def add_source(self, source_name: str) -> None:
        if source_name and source_name not in self.sources_detected:
            self.sources_detected.append(source_name)

    def ensure_entity(
        self,
        name: str,
        *,
        source_kind: str = "doctype",
        module: str = "",
        app: str = "",
        source_file: str = "",
        is_external: bool = False,
        is_child_table: bool = False,
        is_single: bool = False,
        is_submittable: bool = False,
    ) -> SchemaEntity:
        existing = self.entities.get(name)
        if existing is not None:
            if not is_external and existing.is_external:
                existing.is_external = False
                existing.source_kind = source_kind
            if module and not existing.module:
                existing.module = module
            if app and not existing.app:
                existing.app = app
            if source_file and not existing.source_file:
                existing.source_file = source_file
            existing.is_child_table = existing.is_child_table or is_child_table
            existing.is_single = existing.is_single or is_single
            existing.is_submittable = existing.is_submittable or is_submittable
            return existing
        ent = SchemaEntity(
            name=name,
            source_kind=source_kind,
            module=module,
            app=app,
            source_file=source_file,
            is_external=is_external,
            is_child_table=is_child_table,
            is_single=is_single,
            is_submittable=is_submittable,
        )
        self.entities[name] = ent
        return ent

    def add_relation(self, rel: SchemaRelation) -> None:
        key = rel.dedup_key()
        if key not in self._seen_relations:
            self._seen_relations.add(key)
            self.relations.append(rel)

    def _resolve_focus_names(
        self, focus_entities: set[str] | None, *, include_1hop: bool = True
    ) -> list[str]:
        if not self.entities:
            return []
        if focus_entities:
            lowered = {f.lower(): f for f in focus_entities}
            selected: set[str] = {
                name
                for name in self.entities
                if name in focus_entities or name.lower() in lowered
            }
            if include_1hop and selected:
                neighbors: set[str] = set()
                for rel in self.relations:
                    if rel.source in selected and rel.target in self.entities:
                        neighbors.add(rel.target)
                    if rel.target in selected and rel.source in self.entities:
                        neighbors.add(rel.source)
                selected.update(neighbors)
            if selected:
                return sorted(
                    selected,
                    key=lambda n: (
                        self.entities[n].is_external,
                        n.lower(),
                    ),
                )
        return sorted(
            self.entities.keys(),
            key=lambda n: (
                self.entities[n].is_external,
                self.entities[n].module.lower(),
                n.lower(),
            ),
        )

    def _degree_map(self) -> dict[str, int]:
        deg: dict[str, int] = {name: 0 for name in self.entities}
        for rel in self.relations:
            if rel.source in deg:
                deg[rel.source] += 1
            if rel.target in deg:
                deg[rel.target] += 1
        return deg

    def _select_capped_entities(
        self, candidates: list[str], *, max_entities: int
    ) -> list[str]:
        if len(candidates) <= max_entities:
            return candidates
        deg = self._degree_map()
        ranked = sorted(
            candidates,
            key=lambda n: (
                0 if not self.entities[n].is_external else 1,
                0 if self.entities[n].has_custom_fields else 1,
                -deg.get(n, 0),
                n.lower(),
            ),
        )
        return sorted(ranked[:max_entities], key=str.lower)

    def _render_diagram(
        self,
        entity_names: list[str],
        *,
        max_fields_per_entity: int = 12,
    ) -> str:
        if not entity_names:
            return ""
        included = set(entity_names)
        lines: list[str] = ["erDiagram"]
        for name in entity_names:
            ent = self.entities[name]
            mid = _mermaid_id(name)
            lines.append(f"    {mid} {{")
            prioritized = sorted(
                ent.fields,
                key=lambda f: (
                    0
                    if f.is_pk
                    else (
                        1
                        if f.is_uk
                        else (
                            2
                            if (f.is_custom and f.is_fk)
                            else (
                                3
                                if f.is_custom
                                else (
                                    4
                                    if (f.is_fk and f.required)
                                    else (5 if f.required else (6 if f.is_fk else 7))
                                )
                            )
                        )
                    ),
                    f.name.lower(),
                ),
            )
            shown = prioritized[:max_fields_per_entity]
            if not shown:
                lines.append('        string name PK "identifier"')
            else:
                for fld in shown:
                    lines.append(fld.to_mermaid_line())
                omitted = len(ent.fields) - len(shown)
                if omitted > 0:
                    lines.append(f'        string _more_fields "and {omitted} more fields"')
            lines.append("    }")

        for rel in self.relations:
            if rel.source in included and rel.target in included:
                src_id = _mermaid_id(rel.source)
                dst_id = _mermaid_id(rel.target)
                lbl = _mermaid_comment(rel.label or rel.rel_kind)
                lines.append(f'    {src_id} {rel.cardinality} {dst_id} : "{lbl}"')
        return "\n".join(lines)

    def to_mermaid(
        self,
        *,
        focus_entities: set[str] | None = None,
        include_1hop: bool = True,
        max_entities: int = 60,
        max_fields_per_entity: int = 12,
    ) -> str:
        """Render a single Mermaid ``erDiagram`` block, capped cleanly for readability."""
        candidates = self._resolve_focus_names(focus_entities, include_1hop=include_1hop)
        if not candidates:
            return ""
        selected = self._select_capped_entities(candidates, max_entities=max_entities)
        return self._render_diagram(selected, max_fields_per_entity=max_fields_per_entity)

    def render_entities_erd(
        self,
        entity_names: list[str],
        *,
        max_fields_per_entity: int = 24,
    ) -> str:
        """Render an attribute-level Mermaid ``erDiagram`` for an explicit entity subset."""
        valid = [name for name in entity_names if name in self.entities]
        return self._render_diagram(valid, max_fields_per_entity=max_fields_per_entity)

    def to_master_architecture_mermaid(
        self,
        entity_names: list[str] | None = None,
        *,
        max_entities: int = 55,
    ) -> str:
        """Render an attribute-free high-level Mermaid ``erDiagram`` showing cross-entity links."""
        if not self.entities:
            return ""
        if entity_names is not None:
            included = {name for name in entity_names if name in self.entities}
        else:
            candidates = self._resolve_focus_names(None, include_1hop=False)
            included = set(self._select_capped_entities(candidates, max_entities=max_entities))
        if not included:
            return ""

        lines: list[str] = ["erDiagram"]
        seen_pairs: set[tuple[str, str, str, str]] = set()
        skip_labels = {"amended_from", "old_parent", "return_against", "represents_company"}
        for rel in sorted(
            self.relations,
            key=lambda r: (r.source.lower(), r.target.lower(), r.label.lower()),
        ):
            if rel.source not in included or rel.target not in included:
                continue
            if rel.label in skip_labels:
                continue
            src_id = _mermaid_id(rel.source)
            dst_id = _mermaid_id(rel.target)
            lbl = _mermaid_comment(rel.label or rel.rel_kind)
            key = (src_id, rel.cardinality, dst_id, lbl)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            lines.append(f'    {src_id} {rel.cardinality} {dst_id} : "{lbl}"')

        if len(lines) == 1:
            for name in sorted(included):
                lines.append(f"    {_mermaid_id(name)} {{\n    }}")
        return "\n".join(lines)

    def to_module_mermaids(
        self,
        *,
        max_entities_per_diagram: int = 45,
        max_fields_per_entity: int = 12,
    ) -> dict[str, str]:
        """Partition schema into per-module Mermaid diagrams (preserving 1-hop targets)."""
        if not self.entities:
            return {}
        by_module: dict[str, set[str]] = {}
        for name, ent in self.entities.items():
            if ent.is_external:
                continue
            mod_label = ent.module or ent.app or "Core"
            by_module.setdefault(mod_label, set()).add(name)

        if not by_module:
            # All entities are external/ungrouped
            by_module["Core"] = set(self.entities.keys())

        diagrams: dict[str, str] = {}
        for mod_name in sorted(by_module):
            seeds = set(by_module[mod_name])
            expanded = set(seeds)
            for rel in self.relations:
                if rel.source in seeds and rel.target in self.entities:
                    expanded.add(rel.target)
                elif rel.target in seeds and rel.source in self.entities:
                    expanded.add(rel.source)
            ordered = self._select_capped_entities(
                sorted(expanded), max_entities=max_entities_per_diagram
            )
            rendered = self._render_diagram(
                ordered, max_fields_per_entity=max_fields_per_entity
            )
            if rendered:
                diagrams[mod_name] = rendered
        return diagrams

    def to_full_mmd(
        self,
        *,
        focus_entities: set[str] | None = None,
        max_fields_per_entity: int = 14,
    ) -> str:
        """Render complete ``.mmd`` file text (overview plus per-module diagrams when large)."""
        if not self.entities:
            return ""
        parts: list[str] = [
            f"%% Full-Stack Schema ERD ({len(self.entities)} entities, "
            f"{len(self.relations)} relationships; sources: "
            f"{', '.join(self.sources_detected) or 'none'})"
        ]
        overview = self.to_mermaid(
            focus_entities=focus_entities,
            max_entities=60,
            max_fields_per_entity=max_fields_per_entity,
        )
        if overview:
            parts.append(overview)
        if len(self.entities) > 60:
            for mod_name, diag in self.to_module_mermaids(
                max_fields_per_entity=max_fields_per_entity
            ).items():
                parts.append(f"\n%% === Module: {mod_name} ===\n{diag}")
        return "\n".join(parts).strip() + "\n"

    def to_summary_dict(self) -> dict[str, Any]:
        """Return compact structured metadata suitable for JSON reports and telemetry."""
        custom_entities = [n for n, e in self.entities.items() if e.has_custom_fields]
        local_count = sum(1 for e in self.entities.values() if not e.is_external)
        modules = sorted(
            {
                e.module or e.app or "Core"
                for e in self.entities.values()
                if not e.is_external
            }
        )
        return {
            "entity_count": len(self.entities),
            "local_entity_count": local_count,
            "external_entity_count": len(self.entities) - local_count,
            "relation_count": len(self.relations),
            "sources_detected": list(self.sources_detected),
            "modules": modules,
            "custom_field_entities": sorted(custom_entities),
        }

    def to_prompt_summary(
        self,
        *,
        focus_entities: set[str] | None = None,
        max_chars: int = 8000,
    ) -> str:
        """Format compact text + Mermaid schema context for LLM review prompts."""
        if not self.entities:
            return ""
        summary = self.to_summary_dict()
        header = (
            f"- Sources: {', '.join(summary['sources_detected'])}\n"
            f"- Entities: {summary['entity_count']} total "
            f"({summary['local_entity_count']} local, "
            f"{summary['external_entity_count']} cross-app/external), "
            f"{summary['relation_count']} relationships"
        )
        if summary["custom_field_entities"]:
            header += (
                f"\n- Entities extended via Custom Fields: "
                f"{', '.join(summary['custom_field_entities'][:20])}"
            )
        mermaid = self.to_mermaid(
            focus_entities=focus_entities,
            include_1hop=True,
            max_entities=40,
            max_fields_per_entity=10,
        )
        body = f"{header}\n\n```mermaid\n{mermaid}\n```" if mermaid else header
        if len(body) <= max_chars:
            return body
        return body[: max(0, max_chars - 32)].rstrip() + "\n... [schema truncated]"


def _collect_frappe_schema(
    repo_root: Path,
    graph: SchemaGraph,
    dep_index: DependencyAppIndex | None,
) -> None:
    """Populate graph from Frappe DocTypes, Custom Fields, and dependency apps."""
    if dep_index is None:
        try:
            dep_index = resolve_frappe_dependencies(repo_root, fetch_deps=False)
        except Exception:
            dep_index = None

    local_apps: set[str] = set()
    if dep_index is not None:
        for app_info in dep_index.apps:
            if app_info.is_custom:
                local_apps.add(app_info.name)
                continue
            try:
                if Path(app_info.root).resolve().is_relative_to(repo_root.resolve()):
                    local_apps.add(app_info.name)
            except OSError:
                continue

    if dep_index is not None and dep_index.doctypes:
        active_doctypes = [
            dt
            for dt in dep_index.doctypes.values()
            if not local_apps
            or dt.app in local_apps
            or any(fld.is_custom_field for fld in dt.fields)
        ]
        if not active_doctypes:
            active_doctypes = list(dep_index.doctypes.values())

        active_names = {dt.name for dt in active_doctypes}
        referenced_targets: set[str] = set()
        for dt in active_doctypes:
            has_custom = any(fld.is_custom_field for fld in dt.fields)
            in_local = not local_apps or dt.app in local_apps
            is_ext = bool(local_apps and not in_local and not has_custom)
            ent = graph.ensure_entity(
                dt.name,
                source_kind="doctype",
                module=dt.module or dt.app or ("Customizations" if has_custom else "Core"),
                app=dt.app,
                source_file=dt.json_path,
                is_external=is_ext,
                is_child_table=dt.istable,
                is_single=dt.issingle,
                is_submittable=dt.is_submittable,
            )
            pk_note = "Child Table" if dt.istable else ("Single DocType" if dt.issingle else "")
            ent.add_field(
                SchemaField(name="name", field_type="string", is_pk=True, comment=pk_note)
            )
            if dt.istable:
                ent.add_field(
                    SchemaField(
                        name="parent",
                        field_type="string",
                        is_fk=True,
                        comment="Child parent",
                    )
                )

            for f in dt.fields:
                if f.fieldtype in _FRAPPE_LAYOUT_FIELDTYPES:
                    continue
                is_fk = f.fieldtype in {"Link", "Dynamic Link", "Table", "Table MultiSelect"}
                target = ""
                if f.fieldtype in {"Link", "Table", "Table MultiSelect"} and f.options:
                    target = f.options.strip()
                # For extended standard DocTypes cloned via dep_index, avoid dumping
                # dozens of unrelated standard ERP columns when custom/FK fields matter most.
                if (
                    not in_local
                    and has_custom
                    and not f.is_custom_field
                    and not f.reqd
                    and not f.unique
                    and f.fieldtype not in {"Table", "Table MultiSelect"}
                    and not (is_fk and target in active_names)
                ):
                    continue

                mapped_type = _FRAPPE_FIELD_TYPES.get(f.fieldtype, f.fieldtype.lower())
                notes: list[str] = []
                if target:
                    notes.append(f"{f.fieldtype} -> {target}")
                elif f.fieldtype == "Dynamic Link" and f.options:
                    notes.append(f"Dynamic Link via {f.options}")
                if f.fetch_from:
                    notes.append(f"fetch_from {f.fetch_from}")
                elif f.fieldtype == "Select" and f.options:
                    opts = [o.strip() for o in f.options.splitlines() if o.strip()]
                    if opts:
                        joined = " | ".join(opts[:6])
                        if len(opts) > 6:
                            joined += " | ..."
                        notes.append(joined[:52])

                if f.is_custom_field:
                    ent.has_custom_fields = True
                ent.add_field(
                    SchemaField(
                        name=f.fieldname,
                        field_type=mapped_type,
                        is_fk=is_fk,
                        is_uk=f.unique,
                        required=f.reqd,
                        is_custom=f.is_custom_field,
                        comment=", ".join(notes),
                        target=target,
                    )
                )

                if target:
                    referenced_targets.add(target)
                    target_dt = dep_index.doctypes.get(target)
                    target_is_ext = (
                        target_dt is None
                        or (
                            bool(local_apps)
                            and target_dt.app not in local_apps
                            and not any(tf.is_custom_field for tf in target_dt.fields)
                        )
                    )
                    if f.fieldtype in {"Table", "Table MultiSelect"}:
                        cardinality = "||--o{"
                        rel_kind = "child_table"
                    else:
                        cardinality = "}o--||" if f.reqd else "}o..o|"
                        rel_kind = "link"
                    graph.add_relation(
                        SchemaRelation(
                            source=dt.name,
                            target=target,
                            cardinality=cardinality,
                            label=f.fieldname,
                            rel_kind=rel_kind,
                            is_cross_app=target_is_ext,
                        )
                    )

        # Materialize referenced targets (either full metadata from dep_index or stub)
        for target_name in sorted(referenced_targets):
            if target_name in graph.entities:
                continue
            target_dt = dep_index.doctypes.get(target_name)
            if target_dt is not None:
                t_ent = graph.ensure_entity(
                    target_dt.name,
                    source_kind="doctype",
                    module=target_dt.module or target_dt.app,
                    app=target_dt.app,
                    source_file=target_dt.json_path,
                    is_external=bool(local_apps and target_dt.app not in local_apps),
                    is_child_table=target_dt.istable,
                    is_single=target_dt.issingle,
                    is_submittable=target_dt.is_submittable,
                )
                t_ent.add_field(SchemaField(name="name", field_type="string", is_pk=True))
                for tf in target_dt.fields:
                    if tf.fieldtype in _FRAPPE_LAYOUT_FIELDTYPES:
                        continue
                    if tf.reqd or tf.is_custom_field or tf.fieldtype == "Link":
                        if tf.is_custom_field:
                            t_ent.has_custom_fields = True
                        t_ent.add_field(
                            SchemaField(
                                name=tf.fieldname,
                                field_type=_FRAPPE_FIELD_TYPES.get(tf.fieldtype, "string"),
                                is_fk=tf.fieldtype in {"Link", "Table", "Table MultiSelect"},
                                required=tf.reqd,
                                is_custom=tf.is_custom_field,
                                comment=f"Link -> {tf.options}" if tf.options else "",
                            )
                        )
            else:
                stub = graph.ensure_entity(
                    target_name,
                    source_kind="doctype",
                    module="External",
                    is_external=True,
                )
                stub.add_field(SchemaField(name="name", field_type="string", is_pk=True))
        graph.add_source("frappe")
    else:
        _scan_standalone_doctype_jsons(repo_root, graph)

    _merge_local_custom_field_fixtures(repo_root, graph)


def _scan_standalone_doctype_jsons(repo_root: Path, graph: SchemaGraph) -> None:
    """Fallback scan for DocType JSON files when ``hooks.py`` is absent (e.g., fixtures)."""
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
        base = Path(dirpath)
        for fname in sorted(filenames):
            if not fname.endswith(".json"):
                continue
            fpath = base / fname
            try:
                if fpath.stat().st_size > _MAX_SCHEMA_FILE_BYTES:
                    continue
                raw = json.loads(fpath.read_text(encoding="utf-8", errors="ignore"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(raw, dict) or raw.get("doctype") != "DocType" or not raw.get("name"):
                continue
            dt_name = str(raw["name"]).strip()
            mod_name = str(raw.get("module") or "Core").strip()
            ent = graph.ensure_entity(
                dt_name,
                source_kind="doctype",
                module=mod_name,
                source_file=fpath.relative_to(repo_root).as_posix(),
                is_child_table=bool(raw.get("istable")),
                is_single=bool(raw.get("issingle")),
                is_submittable=bool(raw.get("is_submittable")),
            )
            ent.add_field(SchemaField(name="name", field_type="string", is_pk=True))
            fields_list = raw.get("fields")
            if isinstance(fields_list, list):
                for fld in fields_list:
                    if not isinstance(fld, dict):
                        continue
                    fname_f = str(fld.get("fieldname") or "").strip()
                    ftype = str(fld.get("fieldtype") or "Data").strip()
                    options = str(fld.get("options") or "").strip()
                    if not fname_f or ftype in _FRAPPE_LAYOUT_FIELDTYPES:
                        continue
                    is_fk = ftype in {"Link", "Dynamic Link", "Table", "Table MultiSelect"}
                    reqd = bool(fld.get("reqd"))
                    link_target = (
                        options if ftype in {"Link", "Table", "Table MultiSelect"} else ""
                    )
                    ent.add_field(
                        SchemaField(
                            name=fname_f,
                            field_type=_FRAPPE_FIELD_TYPES.get(ftype, "string"),
                            is_fk=is_fk,
                            required=reqd,
                            comment=f"{ftype} -> {options}" if options and is_fk else "",
                            target=link_target,
                        )
                    )
                    if link_target:
                        target_ent = graph.ensure_entity(
                            options,
                            source_kind="doctype",
                            module="External",
                            is_external=options not in graph.entities,
                        )
                        target_ent.add_field(
                            SchemaField(name="name", field_type="string", is_pk=True)
                        )
                        card = "||--o{" if ftype in {"Table", "Table MultiSelect"} else (
                            "}o--||" if reqd else "}o..o|"
                        )
                        graph.add_relation(
                            SchemaRelation(
                                source=dt_name,
                                target=options,
                                cardinality=card,
                                label=fname_f,
                                rel_kind="child_table" if card == "||--o{" else "link",
                            )
                        )
            graph.add_source("frappe")


def _merge_local_custom_field_fixtures(repo_root: Path, graph: SchemaGraph) -> None:
    """Scan local Custom Field JSON fixtures/custom folders for DocTypes extended locally."""
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
        base = Path(dirpath)
        in_custom_dir = base.name == "custom"
        for fname in sorted(filenames):
            if not fname.endswith(".json"):
                continue
            if not in_custom_dir and "custom_field" not in fname.lower():
                continue
            fpath = base / fname
            try:
                if fpath.stat().st_size > _MAX_SCHEMA_FILE_BYTES:
                    continue
                payload = json.loads(fpath.read_text(encoding="utf-8", errors="ignore"))
            except (OSError, json.JSONDecodeError):
                continue

            records: list[dict[str, Any]] = []
            if isinstance(payload, list):
                records = [r for r in payload if isinstance(r, dict)]
            elif isinstance(payload, dict):
                if isinstance(payload.get("custom_fields"), list):
                    records = [r for r in payload["custom_fields"] if isinstance(r, dict)]
                elif payload.get("doctype") == "Custom Field" or "dt" in payload:
                    records = [payload]

            for rec in records:
                if rec.get("doctype") not in (None, "Custom Field"):
                    continue
                dt_name = str(rec.get("dt") or "").strip()
                fname_field = str(rec.get("fieldname") or "").strip()
                ftype = str(rec.get("fieldtype") or "Data").strip()
                options = str(rec.get("options") or "").strip()
                if not dt_name or not fname_field or ftype in _FRAPPE_LAYOUT_FIELDTYPES:
                    continue
                ent = graph.ensure_entity(
                    dt_name,
                    source_kind="doctype",
                    module="Customizations",
                    source_file=fpath.relative_to(repo_root).as_posix(),
                    is_external=dt_name not in graph.entities,
                )
                ent.add_field(SchemaField(name="name", field_type="string", is_pk=True))
                ent.has_custom_fields = True
                is_fk = ftype in {"Link", "Dynamic Link", "Table", "Table MultiSelect"}
                comment = f"{ftype} -> {options}" if options and is_fk else ""
                reqd = bool(rec.get("reqd"))
                ent.add_field(
                    SchemaField(
                        name=fname_field,
                        field_type=_FRAPPE_FIELD_TYPES.get(ftype, "string"),
                        is_fk=is_fk,
                        required=reqd,
                        is_custom=True,
                        comment=comment,
                        target=options if ftype in {"Link", "Table", "Table MultiSelect"} else "",
                    )
                )
                if ftype in {"Link", "Table", "Table MultiSelect"} and options:
                    target_ent = graph.ensure_entity(
                        options,
                        source_kind="doctype",
                        module="External",
                        is_external=options not in graph.entities,
                    )
                    target_ent.add_field(SchemaField(name="name", field_type="string", is_pk=True))
                    card = "||--o{" if ftype in {"Table", "Table MultiSelect"} else (
                        "}o--||" if reqd else "}o..o|"
                    )
                    graph.add_relation(
                        SchemaRelation(
                            source=dt_name,
                            target=options,
                            cardinality=card,
                            label=f"[Custom] {fname_field}",
                            rel_kind="custom_link",
                            is_cross_app=True,
                        )
                    )
                graph.add_source("frappe")


def _split_top_level_sql(body: str) -> list[str]:
    """Split SQL CREATE TABLE body by top-level commas (ignoring parentheses/quotes)."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_quote: str | None = None
    for ch in body:
        if in_quote:
            buf.append(ch)
            if ch == in_quote:
                in_quote = None
            continue
        if ch in {"'", '"'}:
            in_quote = ch
            buf.append(ch)
        elif ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf.clear()
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _extract_balanced_parens(text: str, open_idx: int) -> tuple[str, int]:
    """Extract content inside balanced parentheses starting at open_idx."""
    depth = 0
    in_quote: str | None = None
    start = open_idx + 1
    for i in range(open_idx, len(text)):
        ch = text[i]
        if in_quote:
            if ch == in_quote:
                in_quote = None
            continue
        if ch in {"'", '"'}:
            in_quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
    return text[start:], len(text)


def _parse_sql_file(text: str, rel_path: str, graph: SchemaGraph) -> None:
    """Extract SQL CREATE TABLE definitions, constraints, and FOREIGN KEY edges."""
    pos = 0
    found_any = False
    while True:
        match = _CREATE_TABLE_RE.search(text, pos)
        if match is None:
            break
        schema_name = match.group(1) or "SQL"
        table_name = match.group(2)
        body, end_idx = _extract_balanced_parens(text, match.end() - 1)
        pos = end_idx
        found_any = True

        ent = graph.ensure_entity(
            table_name,
            source_kind="sql",
            module=schema_name,
            source_file=rel_path,
        )
        for clause in _split_top_level_sql(body):
            clean = clause.strip()
            if not clean:
                continue
            upper = clean.upper()
            fk_match = re.match(
                r"(?:CONSTRAINT\s+\S+\s+)?FOREIGN\s+KEY\s*\(([^)]+)\)\s*"
                r"REFERENCES\s+(?:[`\"\[]?[A-Za-z0-9_]+[`\"\]]?\.)?"
                r"[`\"\[]?([A-Za-z0-9_]+)[`\"\]]?",
                clean,
                re.IGNORECASE,
            )
            if fk_match:
                cols = [c.strip(" `\"[]") for c in fk_match.group(1).split(",")]
                target_tbl = fk_match.group(2)
                t_ent = graph.ensure_entity(
                    target_tbl,
                    source_kind="sql",
                    module=schema_name,
                    is_external=target_tbl not in graph.entities,
                )
                t_ent.add_field(SchemaField(name="id", field_type="int", is_pk=True))
                for col in cols:
                    ent.add_field(
                        SchemaField(
                            name=col,
                            field_type="int",
                            is_fk=True,
                            comment=f"FK -> {target_tbl}",
                            target=target_tbl,
                        )
                    )
                    graph.add_relation(
                        SchemaRelation(
                            source=table_name,
                            target=target_tbl,
                            cardinality="}o--||",
                            label=col,
                            rel_kind="fk",
                        )
                    )
                continue

            pk_match = re.match(
                r"(?:CONSTRAINT\s+\S+\s+)?PRIMARY\s+KEY\s*\(([^)]+)\)",
                clean,
                re.IGNORECASE,
            )
            if pk_match:
                for col in [c.strip(" `\"[]") for c in pk_match.group(1).split(",")]:
                    ent.add_field(SchemaField(name=col, field_type="string", is_pk=True))
                continue

            uk_match = re.match(
                r"(?:CONSTRAINT\s+\S+\s+)?UNIQUE\s*(?:KEY|INDEX)?\s*(?:\S+\s*)?\(([^)]+)\)",
                clean,
                re.IGNORECASE,
            )
            if uk_match:
                for col in [c.strip(" `\"[]") for c in uk_match.group(1).split(",")]:
                    ent.add_field(SchemaField(name=col, field_type="string", is_uk=True))
                continue

            if upper.startswith(("CONSTRAINT ", "CHECK ", "INDEX ", "KEY ", "UNIQUE ")):
                continue

            col_match = re.match(
                r"^[`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?\s+"
                r"([A-Za-z0-9_]+(?:\s*\([^)]*\))?)(.*)$",
                clean,
                re.IGNORECASE | re.DOTALL,
            )
            if not col_match:
                continue
            col_name, col_type, rest = col_match.group(1), col_match.group(2), col_match.group(3)
            rest_upper = rest.upper()
            is_pk = "PRIMARY KEY" in rest_upper
            is_uk = "UNIQUE" in rest_upper and not is_pk
            reqd = "NOT NULL" in rest_upper or is_pk
            ref_match = re.search(
                r"REFERENCES\s+(?:[`\"\[]?[A-Za-z0-9_]+[`\"\]]?\.)?"
                r"[`\"\[]?([A-Za-z0-9_]+)[`\"\]]?",
                rest,
                re.IGNORECASE,
            )
            target_tbl = ref_match.group(1) if ref_match else ""
            is_fk = bool(target_tbl)
            ent.add_field(
                SchemaField(
                    name=col_name,
                    field_type=col_type,
                    is_pk=is_pk,
                    is_fk=is_fk,
                    is_uk=is_uk,
                    required=reqd,
                    comment=f"FK -> {target_tbl}" if target_tbl else "",
                    target=target_tbl,
                )
            )
            if target_tbl:
                t_ent = graph.ensure_entity(
                    target_tbl,
                    source_kind="sql",
                    module=schema_name,
                    is_external=target_tbl not in graph.entities,
                )
                t_ent.add_field(SchemaField(name="id", field_type="int", is_pk=True))
                graph.add_relation(
                    SchemaRelation(
                        source=table_name,
                        target=target_tbl,
                        cardinality="}o--||" if reqd else "}o..o|",
                        label=col_name,
                        rel_kind="fk",
                    )
                )
    if found_any:
        graph.add_source("sql")


def _extract_python_orm_class(
    cls: ast.ClassDef, rel_path: str, graph: SchemaGraph
) -> None:
    """Extract SQLAlchemy, SQLModel, or Django model schema from an AST ClassDef."""
    base_names = [_dotted_base_name(b) for b in cls.bases]
    has_tablename = False
    table_name = cls.name
    for stmt in cls.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "__tablename__":
                    val = _const_str(stmt.value)
                    if val:
                        table_name = val
                        has_tablename = True

    is_django = any(
        b == "models.Model" or b.endswith(".Model") and "django" in rel_path.lower()
        for b in base_names
    ) or any(b in {"models.Model", "AbstractUser", "AbstractBaseUser"} for b in base_names)
    is_sqlalchemy = has_tablename or any(
        b.split(".")[-1] in _ORM_BASE_NAMES or b in {"db.Model", "SQLModel", "DeclarativeBase"}
        for b in base_names
    )
    if not is_django and not is_sqlalchemy:
        return

    kind = "django" if is_django and not is_sqlalchemy else "sqlalchemy"
    ent = graph.ensure_entity(
        table_name,
        source_kind=kind,
        module=Path(rel_path).parent.name or kind.title(),
        source_file=rel_path,
    )

    for stmt in cls.body:
        fname: str | None = None
        ann_type = ""
        call_node: ast.Call | None = None
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            fname = stmt.target.id
            ann_type = ast.unparse(stmt.annotation) if stmt.annotation else ""
            if isinstance(stmt.value, ast.Call):
                call_node = stmt.value
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            if isinstance(stmt.targets[0], ast.Name):
                fname = stmt.targets[0].id
                if isinstance(stmt.value, ast.Call):
                    call_node = stmt.value

        if not fname or fname.startswith("_") or call_node is None:
            continue

        callee = _dotted_base_name(call_node.func)
        short_callee = callee.split(".")[-1]
        kw = {k.arg: k.value for k in call_node.keywords if k.arg}

        if short_callee in {"Column", "mapped_column", "Field"}:
            ftype = ann_type or "string"
            if call_node.args and short_callee == "Column":
                arg0 = _dotted_base_name(call_node.args[0])
                if arg0 and arg0 != "ForeignKey":
                    ftype = arg0.split(".")[-1]
            is_pk = bool(_const_bool(kw.get("primary_key")))
            is_uk = bool(_const_bool(kw.get("unique")))
            nullable = _const_bool(kw.get("nullable"))
            reqd = is_pk or (nullable is False)

            fk_target = ""
            if "foreign_key" in kw:
                fk_str = _const_str(kw["foreign_key"])
                if fk_str:
                    fk_target = fk_str.split(".")[0]
            for arg in call_node.args:
                if isinstance(arg, ast.Call) and _dotted_base_name(arg.func).endswith("ForeignKey"):
                    if arg.args:
                        fk_str = _const_str(arg.args[0])
                        if fk_str:
                            fk_target = fk_str.split(".")[0]

            ent.add_field(
                SchemaField(
                    name=fname,
                    field_type=ftype,
                    is_pk=is_pk,
                    is_fk=bool(fk_target),
                    is_uk=is_uk,
                    required=reqd,
                    comment=f"FK -> {fk_target}" if fk_target else "",
                    target=fk_target,
                )
            )
            if fk_target:
                graph.ensure_entity(
                    fk_target,
                    source_kind=kind,
                    module=ent.module,
                    is_external=fk_target not in graph.entities,
                )
                graph.add_relation(
                    SchemaRelation(
                        source=table_name,
                        target=fk_target,
                        cardinality="}o--||" if reqd else "}o..o|",
                        label=fname,
                        rel_kind="fk",
                    )
                )
        elif short_callee == "relationship":
            rel_target = _const_str(call_node.args[0]) if call_node.args else None
            if not rel_target and ann_type:
                m_rel = re.search(r"Mapped\[(?:list\[)?([A-Za-z_][A-Za-z0-9_]*)", ann_type)
                if m_rel:
                    rel_target = m_rel.group(1)
            if rel_target:
                is_many = "list[" in ann_type.lower() or "List[" in ann_type
                graph.ensure_entity(
                    rel_target,
                    source_kind=kind,
                    module=ent.module,
                    is_external=rel_target not in graph.entities,
                )
                graph.add_relation(
                    SchemaRelation(
                        source=table_name,
                        target=rel_target,
                        cardinality="||--o{" if is_many else "}o--||",
                        label=fname,
                        rel_kind="orm_rel",
                    )
                )
        elif callee.startswith("models.") or short_callee in {
            "CharField",
            "TextField",
            "IntegerField",
            "BigIntegerField",
            "FloatField",
            "DecimalField",
            "BooleanField",
            "DateField",
            "DateTimeField",
            "UUIDField",
            "EmailField",
            "SlugField",
            "JSONField",
            "ForeignKey",
            "OneToOneField",
            "ManyToManyField",
        }:
            is_pk = bool(_const_bool(kw.get("primary_key")))
            is_uk = bool(_const_bool(kw.get("unique")))
            null_val = _const_bool(kw.get("null"))
            reqd = is_pk or (null_val is False)
            target_model = ""
            if short_callee in {"ForeignKey", "OneToOneField", "ManyToManyField"}:
                if call_node.args:
                    t_str = _const_str(call_node.args[0])
                    if t_str:
                        target_model = t_str.split(".")[-1]
                    else:
                        t_name = _dotted_base_name(call_node.args[0])
                        if t_name:
                            target_model = t_name.split(".")[-1]
                elif "to" in kw:
                    target_model = _const_str(kw["to"]) or _dotted_base_name(kw["to"])
                if target_model == "self":
                    target_model = table_name

            ent.add_field(
                SchemaField(
                    name=fname,
                    field_type=short_callee.removesuffix("Field").lower() or "string",
                    is_pk=is_pk,
                    is_fk=bool(target_model),
                    is_uk=is_uk,
                    required=reqd,
                    comment=f"{short_callee} -> {target_model}" if target_model else "",
                    target=target_model,
                )
            )
            if target_model:
                graph.ensure_entity(
                    target_model,
                    source_kind="django",
                    module=ent.module,
                    is_external=target_model not in graph.entities,
                )
                if short_callee == "OneToOneField":
                    card = "||--||"
                elif short_callee == "ManyToManyField":
                    card = "}o--o{"
                else:
                    card = "}o..o|" if null_val else "}o--||"
                graph.add_relation(
                    SchemaRelation(
                        source=table_name,
                        target=target_model,
                        cardinality=card,
                        label=fname,
                        rel_kind="orm_fk",
                    )
                )

    if ent.fields or any(r.source == table_name for r in graph.relations):
        graph.add_source(kind)


def _parse_python_file(text: str, rel_path: str, graph: SchemaGraph) -> None:
    if not any(
        marker in text
        for marker in (
            "__tablename__",
            "mapped_column",
            "Column(",
            "models.Model",
            "SQLModel",
            "DeclarativeBase",
        )
    ):
        return
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            _extract_python_orm_class(node, rel_path, graph)


def _parse_prisma_file(text: str, rel_path: str, graph: SchemaGraph) -> None:
    """Parse ``model`` blocks and ``@relation`` directives from ``schema.prisma``."""
    found = False
    model_names = {m.group(1) for m in _PRISMA_MODEL_RE.finditer(text)}
    for m in _PRISMA_MODEL_RE.finditer(text):
        model_name = m.group(1)
        body = m.group(2)
        found = True
        ent = graph.ensure_entity(
            model_name,
            source_kind="prisma",
            module="Prisma",
            source_file=rel_path,
        )
        for line in body.splitlines():
            stripped = line.split("//", 1)[0].strip()
            if not stripped or stripped.startswith("@@"):
                continue
            tokens = stripped.split()
            if len(tokens) < 2:
                continue
            fname, raw_type = tokens[0], tokens[1]
            rest = " ".join(tokens[2:])
            base_type = raw_type.rstrip("?[]")
            is_list = raw_type.endswith("[]")
            is_opt = raw_type.endswith("?")
            is_pk = "@id" in rest
            is_uk = "@unique" in rest
            rel_fields_match = re.search(r"@relation\([^)]*fields:\s*\[([^\]]+)\]", rest)
            if base_type in model_names or rel_fields_match:
                if rel_fields_match:
                    fk_cols = [c.strip() for c in rel_fields_match.group(1).split(",")]
                    for fk_col in fk_cols:
                        ent.add_field(
                            SchemaField(
                                name=fk_col,
                                field_type="string",
                                is_fk=True,
                                required=not is_opt,
                                comment=f"FK -> {base_type}",
                                target=base_type,
                            )
                        )
                graph.ensure_entity(
                    base_type,
                    source_kind="prisma",
                    module="Prisma",
                    is_external=base_type not in graph.entities,
                )
                if is_list:
                    graph.add_relation(
                        SchemaRelation(
                            source=model_name,
                            target=base_type,
                            cardinality="||--o{",
                            label=fname,
                            rel_kind="prisma_rel",
                        )
                    )
                else:
                    graph.add_relation(
                        SchemaRelation(
                            source=model_name,
                            target=base_type,
                            cardinality="}o..o|" if is_opt else "}o--||",
                            label=fname,
                            rel_kind="prisma_rel",
                        )
                    )
            elif base_type in _PRISMA_SCALARS or base_type[0].islower():
                ent.add_field(
                    SchemaField(
                        name=fname,
                        field_type=base_type,
                        is_pk=is_pk,
                        is_uk=is_uk,
                        required=not is_opt,
                    )
                )
    if found:
        graph.add_source("prisma")


def _parse_typeorm_file(text: str, rel_path: str, graph: SchemaGraph) -> None:
    """Extract TypeORM ``@Entity()`` classes and relation decorators."""
    if "@Entity" not in text:
        return
    entity_re = re.compile(
        r"@Entity\(([^)]*)\)\s*(?:export\s+)?class\s+([A-Za-z_][A-Za-z0-9_]*)[^{]*\{",
        re.DOTALL,
    )
    found = False
    for m in entity_re.finditer(text):
        arg = m.group(1).strip(" '\"\t\n")
        cls_name = arg if arg and not arg.startswith("{") else m.group(2)
        brace_open = m.end() - 1
        depth = 0
        end_pos = len(text)
        for i in range(brace_open, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    end_pos = i
                    break
        body = text[brace_open + 1 : end_pos]
        found = True
        ent = graph.ensure_entity(
            cls_name,
            source_kind="typeorm",
            module=Path(rel_path).parent.name or "TypeORM",
            source_file=rel_path,
        )
        for pk_m in re.finditer(
            r"@Primary(?:Generated)?Column\([^)]*\)\s*(?:public\s+|readonly\s+)?"
            r"([A-Za-z_][A-Za-z0-9_]*)\s*[!?]?\s*:\s*([A-Za-z0-9_<>|\s]+)",
            body,
        ):
            ent.add_field(
                SchemaField(name=pk_m.group(1), field_type=pk_m.group(2).strip(), is_pk=True)
            )
        for col_m in re.finditer(
            r"@Column\([^)]*\)\s*(?:public\s+|readonly\s+)?"
            r"([A-Za-z_][A-Za-z0-9_]*)\s*([!?]?)\s*:\s*([A-Za-z0-9_<>|\s]+)",
            body,
        ):
            ent.add_field(
                SchemaField(
                    name=col_m.group(1),
                    field_type=col_m.group(3).strip(),
                    required=col_m.group(2) != "?",
                )
            )
        for rel_m in re.finditer(
            r"@(ManyToOne|OneToMany|OneToOne|ManyToMany)\(\s*\(\)\s*=>\s*"
            r"([A-Za-z_][A-Za-z0-9_]*)[^)]*\)\s*"
            r"(?:@JoinColumn\([^)]*\)\s*)?([A-Za-z_][A-Za-z0-9_]*)",
            body,
            re.DOTALL,
        ):
            dec, target_cls, prop_name = rel_m.group(1), rel_m.group(2), rel_m.group(3)
            ent.add_field(
                SchemaField(
                    name=prop_name,
                    field_type=target_cls,
                    is_fk=dec in {"ManyToOne", "OneToOne"},
                    comment=f"{dec} -> {target_cls}",
                    target=target_cls,
                )
            )
            graph.ensure_entity(
                target_cls,
                source_kind="typeorm",
                module=ent.module,
                is_external=target_cls not in graph.entities,
            )
            card_map = {
                "OneToMany": "||--o{",
                "ManyToOne": "}o--||",
                "OneToOne": "||--||",
                "ManyToMany": "}o--o{",
            }
            graph.add_relation(
                SchemaRelation(
                    source=cls_name,
                    target=target_cls,
                    cardinality=card_map.get(dec, "}o--||"),
                    label=prop_name,
                    rel_kind="typeorm_rel",
                )
            )
    if found:
        graph.add_source("typeorm")


def extract_schema_graph(
    repo_root: str | Path,
    *,
    dep_index: DependencyAppIndex | None = None,
) -> SchemaGraph:
    """Scan ``repo_root`` across Frappe, SQL, Python ORM, Prisma, and TypeORM sources."""
    root = Path(repo_root).resolve()
    graph = SchemaGraph()
    if not root.exists():
        return graph

    _collect_frappe_schema(root, graph, dep_index)

    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d not in _IGNORED_DIRS
        )
        base = Path(dirpath)
        for fname in sorted(filenames):
            if not fname.endswith((".sql", ".py", ".prisma", ".ts", ".js")):
                continue
            fpath = base / fname
            try:
                if not fpath.is_file() or fpath.stat().st_size > _MAX_SCHEMA_FILE_BYTES:
                    continue
                rel = fpath.relative_to(root).as_posix()
            except (OSError, ValueError):
                continue
            if _is_test_path(rel) or is_minified_or_built_asset(fpath, rel):
                continue
            try:
                text = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if fname.endswith(".sql"):
                _parse_sql_file(text, rel, graph)
            elif fname.endswith(".py"):
                _parse_python_file(text, rel, graph)
            elif fname == "schema.prisma" or fname.endswith(".prisma"):
                _parse_prisma_file(text, rel, graph)
            elif fname.endswith((".ts", ".js")):
                _parse_typeorm_file(text, rel, graph)

    return graph
