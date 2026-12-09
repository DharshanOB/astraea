"""Tests for dead code, coding standards, OWASP security sinks, and skills integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from indexer.frappe_deps import DependencyAppIndex, DocTypeMeta
from indexer.permission_auditor import audit_repository_permissions_and_security
from mcp_server.code_index_server import CodeIndexPipeline, audit_permissions
from pr_bot.analyzer import analyze_pr_directories, analyze_repository


def _run_repo_audit(
    tmp_path: Path,
    files: dict[str, str],
    *,
    is_frappe: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    for rel, content in files.items():
        fpath = tmp_path / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")

    pipe = CodeIndexPipeline()
    pipe.index_workspace(tmp_path)
    dep_index = (
        DependencyAppIndex(
            target_app="my_app",
            doctypes={"Customer": DocTypeMeta(name="Customer", app="my_app")},
        )
        if is_frappe
        else None
    )
    res = audit_repository_permissions_and_security(
        tmp_path,
        pipe.store.units.values(),
        pipe.cpg,
        pipe.symbol_to_unit,
        dep_index=dep_index,
    )
    return res.findings, res.witness_paths


def test_dead_code_audit_catches_real_dead_code_without_false_positives(tmp_path: Path) -> None:
    findings, _ = _run_repo_audit(
        tmp_path,
        {
            "pkg/__init__.py": "from .exported import public_api\n",
            "pkg/exported.py": (
                '__all__ = ["public_api"]\n\n'
                "def public_api(x: int) -> int:\n"
                "    return x + 1\n"
            ),
            "pkg/module.py": (
                "from __future__ import annotations\n"
                "import json\n"
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING:\n"
                "    from pathlib import Path\n\n"
                "def live_fn(n: int) -> int:\n"
                "    _ignored = 99\n"
                "    unused_local = 123\n"
                "    if False:\n"
                "        return -1\n"
                "    return n * 2\n"
                "    unreachable_after = 5\n\n"
                "def _private_orphan() -> int:\n"
                "    a = 1\n"
                "    return a\n\n"
                "def unreferenced_top() -> int:\n"
                "    b = 2\n"
                "    return b\n\n"
                "class Controller:\n"
                "    def before_update_after_submit(self) -> int:\n"
                "        c = 3\n"
                "        return c\n"
            ),
            "pkg/caller.py": (
                "from pkg.module import live_fn\n\n"
                "def entry() -> int:\n"
                "    return live_fn(3)\n"
            ),
            "pkg/native.c": (
                "int exported_abi(int x) { return x + 1; }\n\n"
                "static int dead_static_helper(int x) {\n"
                "    return x + 2;\n"
                "}\n"
            ),
            "pkg/web.js": (
                "export function activeHandler() { return 1; }\n\n"
                "function deadJsHelper() {\n"
                "    return 42;\n"
                "}\n"
            ),
        },
    )
    dead = [f for f in findings if f["category"] == "DEAD_CODE"]
    msgs = "\n".join(f"{f['file_path']}:{f['symbol_name']}:{f['message']}" for f in dead)

    assert "Unused import `json`" in msgs
    assert "Unused import `from typing import TYPE_CHECKING`" not in msgs
    assert "from pathlib import Path" not in msgs
    assert "from .exported import public_api" not in msgs
    assert "public_api" not in msgs
    assert "Local variable `unused_local` is assigned" in msgs
    assert "_ignored" not in msgs
    assert "after terminating statement" in msgs
    assert "Dead conditional branch (`if False:`)" in msgs
    assert "_private_orphan" in msgs
    assert "unreferenced_top" in msgs
    assert "before_update_after_submit" not in msgs
    assert "dead_static_helper" in msgs
    assert "exported_abi" not in msgs
    assert "deadJsHelper" in msgs
    assert "activeHandler" not in msgs


def test_coding_standards_audit_detects_antipatterns(tmp_path: Path) -> None:
    filler = "\n".join(f"    v_{i} = {i}" for i in range(80))
    big_file_lines = "\n".join(f"CONST_{i} = {i}" for i in range(660))
    findings, _ = _run_repo_audit(
        tmp_path,
        {
            "app/service.py": (
                "def huge_func(a, b, c, d, e, f, g, items=[]):\n"
                "    print('debug trace')\n"
                "    assert a > 0\n"
                f"{filler}\n"
                "    for i in range(3):\n"
                "        cb = lambda: i\n"
                "        frappe.get_doc('User', i)\n"
                "        if a:\n"
                "            if b:\n"
                "                if c:\n"
                "                    if d:\n"
                "                        cb()\n"
                "    try:\n"
                "        return 1\n"
                "    except Exception:\n"
                "        pass\n\n"
                "def elif_flat(x: int) -> int:\n"
                "    if x == 1:\n"
                "        return 1\n"
                "    elif x == 2:\n"
                "        return 2\n"
                "    elif x == 3:\n"
                "        return 3\n"
                "    elif x == 4:\n"
                "        return 4\n"
                "    elif x == 5:\n"
                "        return 5\n"
                "    return 0\n"
            ),
            "app/huge_module.py": big_file_lines + "\n",
            "app/hooks.py": "\n".join(f'k_{i} = "{i}"' for i in range(90)) + "\n",
            "tests/test_ignored.py": (
                "def test_ok():\n"
                "    assert 1 == 1\n"
                "    print('ok')\n"
            ),
        },
    )
    cats_by_sym = {(f["category"], f["symbol_name"]) for f in findings}
    all_cats = {f["category"] for f in findings}

    assert ("OVERSIZED_FUNCTION", "huge_func") in cats_by_sym
    assert all(f["file_path"] != "app/hooks.py" for f in findings)
    assert ("OVERSIZED_FILE", "huge_module.py") in cats_by_sym
    assert ("TOO_MANY_ARGS", "huge_func") in cats_by_sym
    assert ("MUTABLE_DEFAULT", "huge_func") in cats_by_sym
    assert ("DEEP_NESTING", "huge_func") in cats_by_sym
    assert ("DEEP_NESTING", "elif_flat") not in cats_by_sym
    assert ("BROAD_EXCEPT", "huge_func") in cats_by_sym
    assert ("LOOP_CLOSURE_CAPTURE", "huge_func") in cats_by_sym
    assert ("ASSERT_IN_PROD", "huge_func") in cats_by_sym
    assert ("DEBUG_LEFTOVER", "huge_func") in cats_by_sym
    assert ("N_PLUS_ONE_QUERY", "huge_func") in cats_by_sym
    assert all(f["file_path"] != "tests/test_ignored.py" for f in findings)
    assert "OVERSIZED_FILE" in all_cats


def test_extended_security_sinks_and_cpg_witness_path(tmp_path: Path) -> None:
    findings, witness_paths = _run_repo_audit(
        tmp_path,
        {
            "app/api.py": (
                "import hashlib\n"
                "import os\n"
                "import pickle\n"
                "import random\n"
                "import tarfile\n"
                "import frappe\n"
                "import jinja2\n"
                "import requests\n"
                "import yaml\n\n"
                'API_SECRET_KEY = "sk_live_prod_123456789"\n'
                'DEFAULT_PASS = "changeme"\n\n'
                "@frappe.whitelist(allow_guest=True)\n"
                "def guest_entry(payload, cursor, user_name, url, filename):\n"
                "    doc = frappe.get_doc('Customer', 'C-1')\n"
                "    doc.update(frappe.form_dict)\n"
                "    rows = frappe.get_all('Customer', fields=['*'])\n"
                "    cursor.execute(f'SELECT * FROM users WHERE name = {user_name}')\n"
                "    requests.get(url, verify=False)\n"
                "    return _deserialize_helper(payload), rows\n\n"
                "def _deserialize_helper(raw):\n"
                "    data = yaml.load(raw)\n"
                "    safe_data = yaml.load(raw, Loader=yaml.SafeLoader)\n"
                "    os.system('echo ' + str(safe_data))\n"
                "    return pickle.loads(data)\n\n"
                "@frappe.whitelist()\n"
                "def download_file(filename, archive_path, tmpl):\n"
                "    tarfile.open(archive_path).extractall('/tmp/out')\n"
                "    jinja2.Template(tmpl).render()\n"
                "    with open(filename, 'r') as fh:\n"
                "        return fh.read()\n\n"
                "def generate_token(pw):\n"
                "    h = hashlib.md5(pw.encode()).hexdigest()\n"
                "    return h + random.choice('abcd')\n"
            ),
            "app/templates/page.html": "<div>{{ user_bio | safe }}</div>\n",
        },
        is_frappe=True,
    )
    cats = {f["category"] for f in findings}
    assert {
        "HARDCODED_SECRET",
        "UNSAFE_DESERIALIZATION",
        "SECURITY_RISK",
        "SQL_INJECTION",
        "SSRF_RISK",
        "TLS_DISABLED",
        "WEAK_CRYPTO",
        "PATH_TRAVERSAL",
        "XSS_RISK",
        "MASS_ASSIGNMENT",
        "OVER_FETCHING",
    }.issubset(cats)

    # Ensure placeholder DEFAULT_PASS is ignored and safe yaml.load wasn't blamed on SafeLoader
    msgs = "\n".join(f["message"] for f in findings)
    assert "DEFAULT_PASS" not in msgs
    assert "API_SECRET_KEY" in msgs
    assert "user_bio | safe" in msgs or "| safe" in msgs

    # Verify witness path traces from guest_entry -> _deserialize_helper -> deser:pickle.loads
    witness_sinks = {s for w in witness_paths for s in w.get("sinks", [])}
    assert any("pickle.loads" in s or "yaml.load" in s for s in witness_sinks)


def test_pr_scoping_and_skills_integration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = tmp_path / "base"
    head = tmp_path / "head"
    for root in (base, head):
        (root / "src").mkdir(parents=True)
        (root / "src" / "clean.py").write_text(
            "def used_helper(x: int) -> int:\n"
            "    return x + 1\n\n"
            "def main_entry(x: int) -> int:\n"
            "    return used_helper(x)\n",
            encoding="utf-8",
        )
    # Untouched pre-existing issue in base and head
    for root in (base, head):
        (root / "src" / "legacy.py").write_text(
            "def legacy_fn() -> int:\n"
            "    try:\n"
            "        return 1\n"
            "    except Exception:\n"
            "        pass\n"
            "    return 0\n",
            encoding="utf-8",
        )

    # Head adds a new file with dead code + coding standard + security issue + repo skill
    (head / ".agents" / "skills" / "review").mkdir(parents=True)
    (head / ".agents" / "skills" / "review" / "SKILL.md").write_text(
        "# Local Team Standard\nAlways avoid eval and pickle.\n",
        encoding="utf-8",
    )
    (head / "src" / "new_feature.py").write_text(
        "import os\n\n"
        "def new_feature(items=[]):\n"
        "    unused = 1\n"
        "    return len(items)\n",
        encoding="utf-8",
    )
    diff = (
        "diff --git a/src/new_feature.py b/src/new_feature.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/src/new_feature.py\n"
        "@@ -0,0 +1,5 @@\n"
        "+import os\n"
        "+\n"
        "+def new_feature(items=[]):\n"
        "+    unused = 1\n"
        "+    return len(items)\n"
    )
    pr_report = analyze_pr_directories(base, head, diff_text=diff)
    pr_files = {f.file_path for f in pr_report.findings}
    assert "src/new_feature.py" in pr_files
    assert "src/legacy.py" not in pr_files
    assert "repo-skill/review/SKILL" in pr_report.active_skills
    assert "Active Review Skills" in pr_report.to_markdown()

    custom_skills = tmp_path / "custom_skills"
    custom_skills.mkdir()
    (custom_skills / "custom-rule.md").write_text("# Rule\nCheck auth.\n", encoding="utf-8")

    repo_report = analyze_repository(head, skills_dirs=[custom_skills])
    assert "ext/custom-rule" in repo_report.active_skills
    assert any(f.file_path == "src/legacy.py" for f in repo_report.findings)
    assert "Active Review Skills" in repo_report.to_markdown()

    monkeypatch.setenv("ASTRAEA_ALLOWED_ROOTS", f"{head}:{custom_skills}")
    mcp_res = audit_permissions(str(head), skills_dirs=[str(custom_skills)])
    assert "active_skills" in mcp_res
    assert "ext/custom-rule" in mcp_res["active_skills"]

    outside_dir = tmp_path / "forbidden_skills"
    outside_dir.mkdir()
    with pytest.raises(ValueError, match="outside ASTRAEA_ALLOWED_ROOTS"):
        audit_permissions(str(head), skills_dirs=[str(outside_dir)])


def test_scan_unused_functions_precision_and_false_positive_guards(tmp_path: Path) -> None:
    from indexer.dead_code_analyzer import scan_unused_functions
    from indexer.frappe_deps import resolve_frappe_dependencies

    repo = tmp_path / "app_repo"
    pkg = repo / "demo_app"
    (pkg / "utils").mkdir(parents=True)
    (pkg / "public" / "js").mkdir(parents=True)
    (pkg / "tests").mkdir(parents=True)

    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "hooks.py").write_text(
        """
app_name = "demo_app"
before_tests = "demo_app.install.before_tests"
doc_events = {
    "Sales Order": {
        # "on_submit": "demo_app.utils.ops.commented_hook_fn",
        "validate": "demo_app.utils.ops.active_hook_fn",
    }
}
""",
        encoding="utf-8",
    )
    (pkg / "install.py").write_text(
        "def before_tests():\n    setup_seed_once()\n    return 1\n\n"
        "def setup_seed_once():\n    return 2\n",
        encoding="utf-8",
    )
    (pkg / "utils" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "utils" / "ops.py").write_text(
        """
import frappe
from external_framework import BaseExternalDashboard

class CustomDash(BaseExternalDashboard):
    def _get_conditions(self):
        return []

def active_hook_fn(doc, method=None):
    return _internal_runner(doc)

def _internal_runner(doc):
    return build_tuple_sources()

def _private_dead():
    x = 1
    return x + 2

def commented_hook_fn(doc, method=None):
    doc.flag = True

def build_tuple_sources():
    return SOURCES

SOURCES = (source_finder,)
RULES = {"key": lambda: build_via_lambda()}

def source_finder():
    return 10

def build_via_lambda():
    return 20

def only_tested_fn():
    return 30

@frappe.whitelist()
def live_rpc():
    return {"ok": True}

@frappe.whitelist()
def orphan_rpc():
    return {"unused": True}
""",
        encoding="utf-8",
    )
    (pkg / "utils" / "alias_src.py").write_text(
        "def shared_worker(x):\n    return x + 1\n",
        encoding="utf-8",
    )
    (pkg / "utils" / "alias_dead.py").write_text(
        "def shared_worker(x):\n    return x + 2\n",
        encoding="utf-8",
    )
    (pkg / "utils" / "caller.py").write_text(
        "from demo_app.utils.alias_src import shared_worker as _sw\n\n"
        "def entry(n):\n"
        "    return _sw(n)\n",
        encoding="utf-8",
    )
    (pkg / "utils" / "caller2.py").write_text(
        "from demo_app.utils.caller import entry\n\n"
        "def main():\n"
        "    return entry(1)\n",
        encoding="utf-8",
    )
    (pkg / "public" / "js" / "form.js").write_text(
        """
function same_file_helper(v) {
    return String(v || "").trim();
}
function dead_client_helper(v) {
    return String(v || "");
}
frappe.ui.form.on("Sales Order", {
    refresh(frm) {
        console.log(same_file_helper("x"));
        frappe.call({ method: "demo_app.utils.ops.live_rpc" });
    }
});
""",
        encoding="utf-8",
    )
    (pkg / "tests" / "test_ops.py").write_text(
        "from demo_app.utils.ops import only_tested_fn\n\n"
        "def test_it():\n"
        "    assert only_tested_fn() == 30\n",
        encoding="utf-8",
    )

    dep_idx = resolve_frappe_dependencies(repo, fetch_deps=False)
    findings = scan_unused_functions(repo, dep_index=dep_idx)
    by_sym_file = {(f.file_path, f.symbol): f for f in findings}
    syms = {f.symbol for f in findings}

    # False-positive guards must NOT be flagged
    assert "before_tests" not in syms
    assert "setup_seed_once" not in syms
    assert "active_hook_fn" not in syms
    assert "_internal_runner" not in syms
    assert "_get_conditions" not in syms  # external subclass private override
    assert "source_finder" not in syms  # module tuple Load ref
    assert "build_via_lambda" not in syms  # module lambda Load ref
    assert "same_file_helper" not in syms  # JS helper called inside same file
    assert "live_rpc" not in syms  # @whitelist called in JS
    assert "main" not in syms  # standard CLI/entrypoint name
    assert ("demo_app/utils/alias_src.py", "shared_worker") not in by_sym_file

    # Genuine unused/dead items MUST be detected with exact classifications
    assert ("demo_app/utils/alias_dead.py", "shared_worker") in by_sym_file
    assert by_sym_file[("demo_app/utils/ops.py", "_private_dead")].category == "dead_private"
    hook_dead = by_sym_file[("demo_app/utils/ops.py", "commented_hook_fn")]
    assert hook_dead.category == "dead_function"
    assert hook_dead.commented_hook is True
    assert by_sym_file[("demo_app/utils/ops.py", "only_tested_fn")].category == "test_only"
    assert by_sym_file[("demo_app/utils/ops.py", "orphan_rpc")].category == "unreferenced_api"
    assert by_sym_file[("demo_app/public/js/form.js", "dead_client_helper")].category == "dead_js"
