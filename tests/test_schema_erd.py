"""Tests for multi-source schema ERD generation, asset filtering, deps, and token ceilings."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from indexer.asset_filter import is_minified_or_built_asset
from indexer.frappe_deps import STANDARD_APP_REPOS, HookBindings, _collect_declared_required_apps
from indexer.schema_erd import extract_schema_graph
from mcp_server.code_index_server import extract_schema_erd
from pr_bot.analyzer import RepoReviewReport, ReviewFinding, analyze_repository
from pr_bot.cli import main as cli_main
from pr_bot.gemini_reviewer import generate_vertex_gemini_review
from pr_bot.prompts import MODEL_SAFE_INPUT_TOKENS, build_review_prompt


def test_asset_filter_flags_built_and_minified_js(tmp_path: Path) -> None:
    built = tmp_path / "app" / "public" / "crm_frontend" / "assets" / "index-AbCd12.js"
    built.parent.mkdir(parents=True)
    built.write_text("export const x = 1;\n", encoding="utf-8")
    assert is_minified_or_built_asset(built, "app/public/crm_frontend/assets/index-AbCd12.js")

    minified = tmp_path / "lib" / "chart.min.js"
    minified.parent.mkdir(parents=True)
    minified.write_text("var a=1;", encoding="utf-8")
    assert is_minified_or_built_asset(minified, "lib/chart.min.js")

    huge_bundle = tmp_path / "custom" / "bundle.js"
    huge_bundle.parent.mkdir(parents=True)
    huge_bundle.write_text("var a=1;" + ("b()" * 4000), encoding="utf-8")
    assert is_minified_or_built_asset(huge_bundle, "custom/bundle.js")

    normal_js = tmp_path / "app" / "public" / "js" / "invoice.js"
    normal_js.parent.mkdir(parents=True)
    normal_js.write_text(
        "frappe.ui.form.on('Sales Invoice', {\n    refresh(frm) {\n        // clean\n    }\n});\n",
        encoding="utf-8",
    )
    assert not is_minified_or_built_asset(normal_js, "app/public/js/invoice.js")


def test_collect_declared_required_apps_merges_pyproject_with_hooks(tmp_path: Path) -> None:
    assert "india_compliance" in STANDARD_APP_REPOS
    (tmp_path / "pyproject.toml").write_text(
        """
[project]
name = "custom_erp"
dependencies = ["erpnext>=15.0.0", "helpdesk~=1.0"]

[tool.bench.frappe-dependencies]
frappe = ">=15.0.0"
india-compliance = ">=15.0.0"
""",
        encoding="utf-8",
    )
    hooks = HookBindings(app="custom_erp", required_apps=["india_compliance"])
    reqs = _collect_declared_required_apps(tmp_path, hooks)
    assert "india_compliance" in reqs
    assert "frappe" in reqs
    assert "erpnext" in reqs
    assert "helpdesk" in reqs


def test_frappe_doctype_and_custom_field_erd(tmp_path: Path) -> None:
    dt_dir = tmp_path / "my_app" / "fleet" / "doctype" / "fuel_entry"
    dt_dir.mkdir(parents=True)
    (tmp_path / "my_app" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "my_app" / "hooks.py").write_text('app_name = "my_app"\n', encoding="utf-8")
    (dt_dir / "fuel_entry.json").write_text(
        json.dumps(
            {
                "doctype": "DocType",
                "name": "Fuel Entry",
                "module": "Fleet",
                "fields": [
                    {"fieldname": "vehicle", "fieldtype": "Link", "options": "Vehicle", "reqd": 1},
                    {"fieldname": "party", "fieldtype": "Dynamic Link", "options": "party_type"},
                    {
                        "fieldname": "items",
                        "fieldtype": "Table",
                        "options": "Fuel Entry Item",
                    },
                    {"fieldname": "sb_1", "fieldtype": "Section Break"},
                ],
            }
        ),
        encoding="utf-8",
    )
    child_dir = tmp_path / "my_app" / "fleet" / "doctype" / "fuel_entry_item"
    child_dir.mkdir(parents=True)
    (child_dir / "fuel_entry_item.json").write_text(
        json.dumps(
            {
                "doctype": "DocType",
                "name": "Fuel Entry Item",
                "module": "Fleet",
                "istable": 1,
                "fields": [{"fieldname": "qty", "fieldtype": "Float", "reqd": 1}],
            }
        ),
        encoding="utf-8",
    )
    custom_dir = tmp_path / "my_app" / "custom"
    custom_dir.mkdir(parents=True)
    (custom_dir / "sales_invoice.json").write_text(
        json.dumps(
            [
                {
                    "doctype": "Custom Field",
                    "dt": "Sales Invoice",
                    "fieldname": "custom_fuel_entry",
                    "fieldtype": "Link",
                    "options": "Fuel Entry",
                    "reqd": 0,
                }
            ]
        ),
        encoding="utf-8",
    )

    graph = extract_schema_graph(tmp_path)
    mermaid = graph.to_mermaid()
    assert "erDiagram" in mermaid
    assert "Fuel_Entry" in mermaid
    assert "Fuel_Entry_Item" in mermaid
    assert "Sales_Invoice" in mermaid
    assert "[Custom]" in mermaid
    assert "Fuel_Entry ||--o{ Fuel_Entry_Item" in mermaid
    assert "Fuel_Entry }o--|| Vehicle" in mermaid
    assert "Sales_Invoice }o..o| Fuel_Entry" in mermaid
    assert "sb_1" not in mermaid


def test_polyglot_sql_orm_prisma_typeorm_erd(tmp_path: Path) -> None:
    (tmp_path / "schema.sql").write_text(
        """
CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    email VARCHAR(255) UNIQUE NOT NULL
);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    total NUMERIC NOT NULL
);
""",
        encoding="utf-8",
    )
    (tmp_path / "models.py").write_text(
        """
from sqlalchemy import Column, ForeignKey, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

class Base(DeclarativeBase):
    pass

class Invoice(Base):
    __tablename__ = "invoices"
    id: Mapped[int] = mapped_column(primary_key=True)
    order_id = Column(Integer, ForeignKey("orders.id"), nullable=False)
""",
        encoding="utf-8",
    )
    (tmp_path / "schema.prisma").write_text(
        """
model Account {
  id Int @id
  sessions Session[]
}
model Session {
  id Int @id
  accountId Int
  account Account @relation(fields: [accountId], references: [id])
}
""",
        encoding="utf-8",
    )
    (tmp_path / "user.entity.ts").write_text(
        """
@Entity('users')
export class UserEntity {
  @PrimaryGeneratedColumn()
  id: number;

  @ManyToOne(() => Organization)
  org: Organization;
}
""",
        encoding="utf-8",
    )

    graph = extract_schema_graph(tmp_path)
    summary = graph.to_summary_dict()
    assert {"sql", "sqlalchemy", "prisma", "typeorm"}.issubset(set(summary["sources_detected"]))
    mermaid = graph.to_mermaid()
    assert 'orders }o--|| customers : "customer_id"' in mermaid
    assert 'invoices }o--|| orders : "order_id"' in mermaid
    assert 'Account ||--o{ Session : "sessions"' in mermaid
    assert 'users }o--|| Organization : "org"' in mermaid


def test_large_schema_splits_by_module_and_mcp_tool(tmp_path: Path) -> None:
    for mod_idx, mod_name in enumerate(("Billing", "Inventory", "Fleet")):
        for idx in range(25):
            dt_name = f"{mod_name} Doc {idx}"
            dt_dir = tmp_path / "app" / mod_name.lower() / "doctype" / f"doc_{mod_idx}_{idx}"
            dt_dir.mkdir(parents=True)
            (dt_dir / f"doc_{mod_idx}_{idx}.json").write_text(
                json.dumps(
                    {
                        "doctype": "DocType",
                        "name": dt_name,
                        "module": mod_name,
                        "fields": [{"fieldname": "title", "fieldtype": "Data", "reqd": 1}],
                    }
                ),
                encoding="utf-8",
            )

    graph = extract_schema_graph(tmp_path)
    assert len(graph.entities) == 75
    full_mmd = graph.to_full_mmd()
    assert "%% === Module: Billing ===" in full_mmd
    assert "%% === Module: Inventory ===" in full_mmd
    assert "%% === Module: Fleet ===" in full_mmd

    res = extract_schema_erd(repo_path=str(tmp_path), focus_entities=["Billing Doc 0"])
    assert res["summary"]["entity_count"] == 75
    assert "Billing_Doc_0" in res["mermaid"]
    assert set(res["module_mermaids"].keys()) == {"Billing", "Inventory", "Fleet"}


def test_prompt_auto_compacts_at_model_safe_ceiling() -> None:
    huge_finding_msg = "x" * 120_000
    findings = [
        ReviewFinding(
            severity="HIGH",
            category="SECURITY",
            file_path=f"pkg/mod_{i}.py",
            line=10,
            symbol_name=f"fn_{i}",
            message=huge_finding_msg,
        )
        for i in range(40)
    ]
    report = RepoReviewReport(
        repo_path=".",
        indexed_units=0,
        degraded_units=0,
        findings=findings,
        schema_prompt_summary="- Sources: frappe\n\n```mermaid\nerDiagram\n```",
    )
    prompt = build_review_prompt(report, max_prompt_tokens=None)
    assert len(prompt) <= MODEL_SAFE_INPUT_TOKENS * 4 + 4096


def test_gemini_progressive_retry_on_context_limit_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeInvalidArgError(Exception):
        code = 400

    seen_budgets: list[int | None] = []

    def fake_build_prompt(
        report: object,
        diff_text: str = "",
        *,
        max_prompt_tokens: int | None = None,
        max_diff_chars: int | None = None,
    ) -> str:
        seen_budgets.append(max_prompt_tokens)
        return "prompt"

    class FakeModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **kwargs: object) -> object:
            self.calls += 1
            if self.calls < 3:
                raise FakeInvalidArgError(
                    "400 INVALID_ARGUMENT: The input token count (1192024) "
                    "exceeds the maximum number of tokens allowed (1048576)."
                )
            return types.SimpleNamespace(text="## Detailed Review\nOK")

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            self.models = FakeModels()

    fake_google = types.ModuleType("google")
    fake_genai = types.ModuleType("google.genai")
    fake_types = types.ModuleType("google.genai.types")
    fake_types.GenerateContentConfig = lambda **kw: kw  # type: ignore[attr-defined]
    fake_types.HttpRetryOptions = lambda **kw: kw  # type: ignore[attr-defined]
    fake_types.HttpOptions = lambda **kw: kw  # type: ignore[attr-defined]
    fake_types.ThinkingConfig = lambda **kw: kw  # type: ignore[attr-defined]
    fake_genai.Client = FakeClient  # type: ignore[attr-defined]
    fake_genai.types = fake_types  # type: ignore[attr-defined]
    fake_google.genai = fake_genai  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)
    monkeypatch.setattr("pr_bot.gemini_reviewer.build_review_prompt", fake_build_prompt)

    report = RepoReviewReport(repo_path=".", indexed_units=0, degraded_units=0)
    text = generate_vertex_gemini_review(
        report,
        project="proj-test",
        location="global",
        model="gemini-3.5-flash-lite",
        max_prompt_tokens=None,
    )
    assert "OK" in text
    assert seen_budgets == [None, 500_000, 200_000]


def test_cli_out_erd_and_test_exclusion_from_repo_report(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "core.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    complex_branches = "\n".join(f"    if x == {i}:\n        return {i}" for i in range(20))
    (tmp_path / "tests" / "test_big.py").write_text(
        f"def test_giant_fn(x):\n{complex_branches}\n    return -1\n",
        encoding="utf-8",
    )
    (tmp_path / "schema.sql").write_text(
        "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);\n",
        encoding="utf-8",
    )

    report = analyze_repository(tmp_path)
    assert all(not h["file_path"].startswith("tests/") for h in report.hotspots)
    assert "erDiagram" in report.schema_erd

    out_md = tmp_path / "out.md"
    out_erd = tmp_path / "schema.mmd"
    rc = cli_main(
        [
            "--mode",
            "repo",
            "--repo",
            str(tmp_path),
            "--out-md",
            str(out_md),
            "--out-erd",
            str(out_erd),
        ]
    )
    assert rc == 0
    assert "erDiagram" in out_erd.read_text(encoding="utf-8")
    assert "### Schema & Entity-Relationship Diagram (ERD)" in out_md.read_text(encoding="utf-8")
