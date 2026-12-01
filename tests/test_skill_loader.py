"""Tests for bundled Frappe & general code-review skill loading and prompt injection."""

from __future__ import annotations

from pathlib import Path

from pr_bot.analyzer import analyze_pr_directories
from pr_bot.prompts import build_pr_reply_prompt, build_review_prompt, build_system_instruction
from pr_bot.skill_loader import (
    SKILLS_ROOT,
    _load_deep_audit_index,
    build_skills_context,
    list_available_skills,
)


def test_bundled_reviewer_skills_present_and_complete() -> None:
    """Bundled reviewer skills exist cleanly without non-reviewer workflow harnesses."""
    available = set(list_available_skills())
    assert {
        "code-style",
        "deep-app-audit",
        "frappe-app-dev",
        "frappe-code-review",
        "ship-it-review",
        "technical-writing",
        "ui-design",
    }.issubset(available)
    assert available.isdisjoint(
        {
            "draft-security-advisory",
            "fix-issue",
            "guard-review",
            "resolve-backport-conflicts",
            "review-ui-states",
        }
    )
    assert (SKILLS_ROOT / "deep-app-audit" / "security" / "_framework-guards.md").is_file()

    rules, mechanisms = _load_deep_audit_index()
    assert len(rules) >= 100
    assert "M11" in mechanisms


def test_non_frappe_skills_isolate_frappe_and_gate_ui_docs() -> None:
    """Non-Frappe reviews load core style/correctness/taste cleanly and gate UI/docs skills."""
    plain = build_skills_context(
        "pr",
        has_frappe=False,
        file_paths=("src/calc.py",),
        code_context="def calc(x: int) -> int:\n    return x + 1\n",
    )
    assert "code-style" in plain.skills_used
    assert "ship-it-review/correctness" in plain.skills_used
    assert "ship-it-review/taste" in plain.skills_used
    assert "frappe-code-review" not in plain.skills_used
    assert "ui-design" not in plain.skills_used
    assert "technical-writing" not in plain.skills_used
    assert "frappe" not in plain.rendered_markdown.lower()
    assert "verdict.md" not in plain.rendered_markdown

    ui_ctx = build_skills_context(
        "pr",
        has_frappe=False,
        file_paths=("frontend/Dashboard.tsx", "frontend/styles.css"),
        code_context="export function Dashboard() { return <div />; }",
    )
    assert "ui-design" in ui_ctx.skills_used
    assert "Tweak panel" not in ui_ctx.rendered_markdown
    assert "frappe" not in ui_ctx.rendered_markdown.lower()

    docs_ctx = build_skills_context(
        "pr",
        has_frappe=False,
        file_paths=("README.md",),
        code_context="# Setup\nRun tests.",
    )
    assert "technical-writing" in docs_ctx.skills_used
    assert "Write only the requested text." not in docs_ctx.rendered_markdown

    sys_inst = build_system_instruction("pr", has_frappe=False, has_native_lowering=False)
    assert "Active Review Skills" in sys_inst
    assert "Frappe" not in sys_inst


def test_frappe_pr_loads_checklist_guards_and_matched_audit_rules() -> None:
    """Frappe PRs activate checklists, framework guards, and targeted deep-app-audit rules."""
    code_ctx = (
        "class SalesInvoiceOverride(SalesInvoice):\n"
        "    def on_submit(self):\n"
        "        frappe.db.commit()\n"
        "        frappe.db.sql(f\"SELECT name FROM `tabSales Invoice` WHERE owner='{user}'\")\n"
    )
    sel = build_skills_context(
        "pr",
        has_frappe=True,
        file_paths=("my_app/hooks.py", "my_app/overrides/sales_invoice.py"),
        code_context=code_ctx,
        finding_categories=("SQL_INJECTION",),
    )
    assert "frappe-code-review" in sel.skills_used
    assert "frappe-app-dev (code/tests)" in sel.skills_used
    assert "deep-app-audit/_framework-guards" in sel.skills_used
    assert "deep-app-audit/S-B01" in sel.skills_used
    assert "deep-app-audit/Q-B01" in sel.skills_used
    assert "pilot dev setup" not in sel.rendered_markdown
    assert "milkshake" not in sel.rendered_markdown.lower()


def test_review_and_reply_prompts_inject_frappe_skills_and_respect_caps(tmp_path: Path) -> None:
    """End-to-end PR & reply prompts inject relevant skills and degrade cleanly on small caps."""
    base = tmp_path / "base"
    head = tmp_path / "head"
    (base / "my_app").mkdir(parents=True)
    (head / "my_app").mkdir(parents=True)
    (base / "my_app" / "hooks.py").write_text("app_name = 'my_app'\n", encoding="utf-8")
    (head / "my_app" / "hooks.py").write_text(
        "app_name = 'my_app'\noverride_doctype_class = {}\n",
        encoding="utf-8",
    )
    (base / "my_app" / "api.py").write_text(
        "from frappe import whitelist\n\n"
        "@whitelist()\n"
        "def ping() -> str:\n"
        "    return 'pong'\n",
        encoding="utf-8",
    )
    (head / "my_app" / "api.py").write_text(
        "import frappe\n\n"
        "@frappe.whitelist()\n"
        "def fetch_rows(customer: str) -> list[dict[str, object]]:\n"
        "    return frappe.db.sql(\n"
        "        f\"SELECT name FROM `tabSales Order` WHERE customer='{customer}'\",\n"
        "        as_dict=True,\n"
        "    )\n",
        encoding="utf-8",
    )
    diff = (
        "diff --git a/my_app/api.py b/my_app/api.py\n"
        "--- a/my_app/api.py\n+++ b/my_app/api.py\n@@ -1,5 +1,8 @@\n"
        "+@frappe.whitelist()\n"
        "+def fetch_rows(customer: str):\n"
        "+    return frappe.db.sql(\n"
        "+        f\"SELECT name FROM `tabSales Order` WHERE customer='{customer}'\",\n"
        "+        as_dict=True,\n"
        "+    )\n"
    )
    report = analyze_pr_directories(base, head, diff_text=diff)
    assert report.has_frappe_context is True

    prompt = build_review_prompt(report, diff_text=diff)
    assert "### Active Review Skills & Domain Checklists" in prompt
    assert "frappe-code-review" in prompt
    assert "deep-app-audit/_framework-guards" in prompt
    assert "frappe.qb.get_query" in prompt

    compact = build_review_prompt(report, diff_text=diff, max_prompt_tokens=600)
    assert "### Deterministic Analysis Report" in compact
    assert len(compact) < len(prompt)

    reply_prompt = build_pr_reply_prompt(
        question="@astraea Is frappe.qb.get_query safe here?",
        diff_text=diff,
        file_path="my_app/api.py",
        line=4,
        diff_hunk="+    frappe.qb.get_query('Sales Order')",
        report=report,
    )
    assert "### Active Review Skills & Domain Checklists" in reply_prompt
    assert "deep-app-audit/_framework-guards" in reply_prompt


def test_loader_loads_all_source_skills_and_unlimited_budget(tmp_path: Path) -> None:
    repo = tmp_path / "frappe_sample"
    (repo / "my_app" / "api.py").parent.mkdir(parents=True)
    (repo / "my_app" / "api.py").write_text(
        "import frappe\n@frappe.whitelist()\ndef ping(): return 'ok'\n",
        encoding="utf-8",
    )
    (repo / "web" / "Button.tsx").parent.mkdir(parents=True)
    (repo / "web" / "Button.tsx").write_text("export const B = () => <div/>;\n", encoding="utf-8")

    # Unlimited budget (budget_chars=None) should lift the old 6-rule cap and load verdict/checks.
    sel = build_skills_context(
        "repo",
        has_frappe=True,
        file_paths=["my_app/api.py", "web/Button.tsx", "my_app/hooks.py", "my_app/doctype/x.py"],
        code_context=(
            "frappe.db.sql frappe.sendmail ignore_permissions whitelist hooks "
            "scheduler_events fixtures get_all yaml.load requests.get"
        ),
        finding_categories=[
            "SQL_INJECTION",
            "GUEST_PERMISSION",
            "PERMISSION_BYPASS",
            "N_PLUS_ONE_QUERY",
            "DEAD_CODE",
            "OVERSIZED_FUNCTION",
            "XSS_RISK",
        ],
        budget_chars=None,
        repo_root=repo,
    )
    joined = "\n".join(sel.skills_used)
    assert "ship-it-review/verdict" in sel.skills_used
    assert "code-style" in sel.skills_used
    assert "technical-writing" in sel.skills_used
    assert "anti-ai-slop-uiux" in sel.skills_used
    assert "security-audit/ATTACK-CLASSES" in sel.skills_used
    assert "deep-app-audit/quality-conventions" in sel.skills_used
    assert "deep-app-audit/security-conventions" in sel.skills_used
    # Check quality checks + unlimited rules (> 6 deep-app-audit rules)
    deep_rules = [s for s in sel.skills_used if s.startswith("deep-app-audit/")]
    assert len(deep_rules) > 6
    assert "deep-app-audit/Q-K01" in joined or "deep-app-audit/Q-K02" in joined


def test_external_and_repo_skill_autodiscovery_and_symlink_guard(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "app_repo"
    (repo / ".agents" / "skills" / "custom-team").mkdir(parents=True)
    (repo / ".agents" / "skills" / "custom-team" / "SKILL.md").write_text(
        "# Custom Team Rule\nAlways validate tenant IDs cleanly.\n",
        encoding="utf-8",
    )
    (repo / "AGENTS.md").write_text("# Agent Guidelines\nPrefer crisp helpers.\n", encoding="utf-8")

    # Outside secret file linked via symlink inside repo skills must be ignored.
    outside = tmp_path / "outside_secret.md"
    outside.write_text("# TOP SECRET DO NOT LOAD\n", encoding="utf-8")
    escape_link = repo / ".agents" / "skills" / "escape.md"
    escape_link.symlink_to(outside)

    ext_dir = tmp_path / "extra_skills"
    ext_dir.mkdir()
    (ext_dir / "org-security.md").write_text("# Org Security\nBan MD5.\n", encoding="utf-8")

    env_dir = tmp_path / "env_skills"
    env_dir.mkdir()
    (env_dir / "env-rule.md").write_text("# Env Rule\nCheck timeouts.\n", encoding="utf-8")
    monkeypatch.setenv("ASTRAEA_SKILLS_DIRS", str(env_dir))

    sel = build_skills_context(
        "pr",
        has_frappe=False,
        file_paths=["app.py"],
        code_context="def run():\n    import requests\n",
        finding_categories=["SSRF_RISK"],
        budget_chars=None,
        repo_root=repo,
        extra_skills_dirs=[ext_dir],
    )
    assert "repo/AGENTS.md" in sel.skills_used
    assert "repo-skill/custom-team/SKILL" in sel.skills_used
    assert "ext/org-security" in sel.skills_used
    assert "ext/env-rule" in sel.skills_used
    assert "frappe" not in sel.rendered_markdown.lower()
    assert "TOP SECRET DO NOT LOAD" not in sel.rendered_markdown
    # Generic security-audit + S-rules load even on non-Frappe repos
    assert any(s.startswith("security-audit/") for s in sel.skills_used)
    assert any(s.startswith("deep-app-audit/S-") for s in sel.skills_used)
