"""Extended static OWASP & multi-language security sink scanner."""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path
from typing import Any

from indexer.asset_filter import is_minified_or_built_asset
from indexer.models import ASTChunkNode

_UNSAFE_DESERIAL_CALLS: frozenset[str] = frozenset(
    {
        "pickle.load",
        "pickle.loads",
        "_pickle.loads",
        "cPickle.load",
        "cPickle.loads",
        "marshal.load",
        "marshal.loads",
        "shelve.open",
        "jsonpickle.decode",
    }
)
_CMD_INJECT_CALLS: frozenset[str] = frozenset(
    {
        "os.system",
        "os.popen",
        "os.spawnl",
        "os.spawnlp",
        "os.spawnle",
        "os.spawnv",
        "os.spawnvp",
        "os.spawnve",
        "pty.spawn",
    }
)
_HTTP_CLIENT_CALLS: frozenset[str] = frozenset(
    {
        "requests.get",
        "requests.post",
        "requests.put",
        "requests.patch",
        "requests.delete",
        "requests.head",
        "requests.request",
        "httpx.get",
        "httpx.post",
        "httpx.put",
        "httpx.patch",
        "httpx.delete",
        "urllib.request.urlopen",
        "urlopen",
        "frappe.integrations.utils.make_post_request",
        "frappe.integrations.utils.make_get_request",
    }
)
_EXTRACTALL_CALLS: frozenset[str] = frozenset(
    {"tarfile.extractall", "extractall", "shutil.unpack_archive"}
)
_SQL_VERB_RE = re.compile(r"\b(?:SELECT|INSERT|UPDATE|DELETE|DROP|ALTER|REPLACE)\b", re.I)
_SECRET_LITERAL_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("OpenAI/Stripe key", re.compile(r"\bsk_(?:live|test)_[A-Za-z0-9]{16,}\b")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("Private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |)?PRIVATE KEY-----")),
)
_SECRET_VAR_RE = re.compile(
    r"(?:^|_)(?:password|passwd|secret_key|api_secret|private_key|auth_token|bearer_token)$",
    re.I,
)
_PLACEHOLDER_RE = re.compile(
    r"(?:example|dummy|placeholder|changeme|your[-_]|test|fake|sample|xxx|<|>|env)", re.I
)
_SECURITY_FN_TOKEN_RE = re.compile(
    r"(?:token|secret|password|passwd|auth|csrf|nonce|otp|session|salt|api_key)", re.I
)
_SKIP_TEMPLATE_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "venv", "node_modules", "__pycache__", "dist", "build", "tests", "test"}
)


def inspect_extended_security_chunk(
    *,
    tree: ast.AST,
    chunk: ASTChunkNode,
    rel_file: str,
    sym: str,
    base_offset: int,
    is_whitelisted: bool,
    param_names: set[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Scan a parsed Python AST chunk for OWASP/security sinks beyond core Frappe rules."""
    findings: list[dict[str, Any]] = []
    sinks: list[str] = []
    has_path_guard = _has_path_containment_guard(tree)
    src_text = chunk.source_text

    # 1. High-confidence hardcoded secret patterns & secret literal assignments
    for label, pat in _SECRET_LITERAL_RES:
        m = pat.search(src_text)
        if m:
            line_no = chunk.line_start + src_text[: m.start()].count("\n")
            sinks.append(f"hardcoded:{label}")
            findings.append(
                _mk_finding(
                    "HIGH",
                    "HARDCODED_SECRET",
                    rel_file,
                    line_no,
                    sym,
                    f"Hardcoded {label} literal detected in source code.",
                )
            )
            break

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            _check_secret_assignment(node, base_offset, rel_file, sym, findings)
        elif isinstance(node, ast.Call):
            line_no = base_offset + getattr(node, "lineno", 1)
            cname = _dotted_name(node.func)
            _check_call_security(
                call=node,
                cname=cname,
                line_no=line_no,
                rel_file=rel_file,
                sym=sym,
                is_whitelisted=is_whitelisted,
                param_names=param_names,
                has_path_guard=has_path_guard,
                findings=findings,
                sinks=sinks,
            )
    return findings, sinks


def scan_template_xss_risks(repo_root: Path) -> list[dict[str, Any]]:
    """Scan HTML/Jinja templates for unescaped `| safe` sinks."""
    return scan_repo_file_security(repo_root)


def scan_repo_file_security(
    repo_root: Path,
    *,
    is_test_path_fn: Any = None,
) -> list[dict[str, Any]]:
    """Scan module-level secrets, HTML/Jinja `| safe`, and JS secret/DOM-XSS sinks."""
    findings: list[dict[str, Any]] = []
    safe_re = re.compile(r"\{\{[^}]*\|\s*safe\s*\}\}")
    resolved_root = repo_root.resolve()
    tmpl_exts = (".html", ".j2", ".jinja", ".jinja2")
    js_exts = (".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx")

    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_TEMPLATE_DIRS]
        for fname in filenames:
            if not fname.endswith((*tmpl_exts, ".py", *js_exts)):
                continue
            fpath = Path(dirpath) / fname
            try:
                resolved = fpath.resolve()
                if not resolved.is_relative_to(resolved_root):
                    continue
                rel = str(resolved.relative_to(resolved_root))
                if is_test_path_fn is not None and is_test_path_fn(rel):
                    continue
                if is_minified_or_built_asset(resolved, rel):
                    continue
                text = resolved.read_text(encoding="utf-8", errors="ignore")
            except (OSError, ValueError):
                continue

            if fname.endswith(tmpl_exts):
                for idx, line in enumerate(text.splitlines(), 1):
                    if safe_re.search(line):
                        findings.append(
                            _mk_finding(
                                "MEDIUM",
                                "XSS_RISK",
                                rel,
                                idx,
                                fname,
                                "Template marks interpolated expression `| safe`, "
                                "bypassing HTML auto-escaping.",
                            )
                        )
            elif fname.endswith(".py"):
                _scan_python_module_secrets(text, rel, fname, findings)
            elif fname.endswith(js_exts):
                _scan_js_file_security(text, rel, fname, findings)
    return findings


def _scan_python_module_secrets(
    text: str, rel: str, fname: str, findings: list[dict[str, Any]]
) -> None:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return
    top_stmts: list[ast.stmt] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            for c_stmt in stmt.body:
                if not isinstance(c_stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    top_stmts.append(c_stmt)
        elif not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_stmts.append(stmt)

    seen_lines: set[int] = set()
    for stmt in top_stmts:
        if isinstance(stmt, ast.Assign):
            before = len(findings)
            _check_secret_assignment(stmt, 0, rel, "<module>", findings)
            if len(findings) > before:
                seen_lines.add(findings[-1]["line"])
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            fake = ast.Assign(targets=[stmt.target], value=stmt.value, lineno=stmt.lineno)
            before = len(findings)
            _check_secret_assignment(fake, 0, rel, "<module>", findings)
            if len(findings) > before:
                seen_lines.add(findings[-1]["line"])

    # Also match known API key formats inside module-level literals not caught by var name.
    fn_ranges = [
        (n.lineno, getattr(n, "end_lineno", n.lineno) or n.lineno)
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    for label, pat in _SECRET_LITERAL_RES:
        for m in pat.finditer(text):
            line_no = 1 + text[: m.start()].count("\n")
            if line_no in seen_lines or any(a <= line_no <= b for a, b in fn_ranges):
                continue
            seen_lines.add(line_no)
            findings.append(
                _mk_finding(
                    "HIGH",
                    "HARDCODED_SECRET",
                    rel,
                    line_no,
                    fname,
                    f"Hardcoded {label} literal detected at module scope.",
                )
            )


def _scan_js_file_security(
    text: str, rel: str, fname: str, findings: list[dict[str, Any]]
) -> None:
    for idx, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("//") or stripped.startswith("/*"):
            continue
        for label, pat in _SECRET_LITERAL_RES:
            if pat.search(line):
                findings.append(
                    _mk_finding(
                        "HIGH",
                        "HARDCODED_SECRET",
                        rel,
                        idx,
                        fname,
                        f"Hardcoded {label} literal detected in JS/TS file.",
                    )
                )
                break
        if "dangerouslySetInnerHTML" in line:
            findings.append(
                _mk_finding(
                    "MEDIUM",
                    "XSS_RISK",
                    rel,
                    idx,
                    fname,
                    "`dangerouslySetInnerHTML` bypasses React auto-escaping; sanitize input.",
                )
            )


def _check_secret_assignment(
    node: ast.Assign,
    base_offset: int,
    rel_file: str,
    sym: str,
    findings: list[dict[str, Any]],
) -> None:
    if not (
        isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        and len(node.value.value.strip()) >= 10
    ):
        return
    val = node.value.value.strip()
    if _PLACEHOLDER_RE.search(val) or " " in val:
        return
    for target in node.targets:
        tname = (
            target.id
            if isinstance(target, ast.Name)
            else target.attr
            if isinstance(target, ast.Attribute)
            else ""
        )
        if tname and _SECRET_VAR_RE.search(tname):
            findings.append(
                _mk_finding(
                    "HIGH",
                    "HARDCODED_SECRET",
                    rel_file,
                    base_offset + getattr(node, "lineno", 1),
                    sym,
                    f"Hardcoded credential/secret assigned to `{tname}`.",
                )
            )
            return


def _check_call_security(
    *,
    call: ast.Call,
    cname: str,
    line_no: int,
    rel_file: str,
    sym: str,
    is_whitelisted: bool,
    param_names: set[str],
    has_path_guard: bool,
    findings: list[dict[str, Any]],
    sinks: list[str],
) -> None:
    short = cname.rsplit(".", 1)[-1]
    if cname in _UNSAFE_DESERIAL_CALLS or (
        cname == "yaml.load" and not _has_safe_yaml_loader(call)
    ):
        sinks.append(f"deser:{cname}")
        findings.append(
            _mk_finding(
                "HIGH",
                "UNSAFE_DESERIALIZATION",
                rel_file,
                line_no,
                sym,
                f"Unsafe deserialization `{cname}()` executes arbitrary Python objects "
                "on untrusted data.",
            )
        )
        return

    if cname in _CMD_INJECT_CALLS:
        sinks.append(f"cmd:{cname}")
        findings.append(
            _mk_finding(
                "HIGH",
                "SECURITY_RISK",
                rel_file,
                line_no,
                sym,
                f"OS shell command execution via `{cname}()`; "
                "prefer `subprocess.run([...], shell=False)`.",
            )
        )
        return

    if short in ("execute", "executemany") and call.args and not cname.startswith("frappe.db"):
        if _is_dynamic_sql_expr(call.args[0]):
            sinks.append("sql:cursor.execute")
            findings.append(
                _mk_finding(
                    "HIGH",
                    "SQL_INJECTION",
                    rel_file,
                    line_no,
                    sym,
                    f"Dynamic SQL string constructed for `{cname}()`; use parameterized bindings.",
                )
            )

    if cname in _HTTP_CLIENT_CALLS:
        if _kw_is_false(call, "verify"):
            sinks.append("tls:verify=False")
            findings.append(
                _mk_finding(
                    "MEDIUM",
                    "TLS_DISABLED",
                    rel_file,
                    line_no,
                    sym,
                    f"TLS certificate verification disabled (`verify=False`) in `{cname}()`.",
                )
            )
        url_arg = _pos_or_kw(call, 0, "url")
        if url_arg is not None and _is_unpinned_url(url_arg):
            sinks.append(f"ssrf:{cname}")
            findings.append(
                _mk_finding(
                    "HIGH" if is_whitelisted else "MEDIUM",
                    "SSRF_RISK",
                    rel_file,
                    line_no,
                    sym,
                    f"Unvalidated dynamic URL passed to `{cname}()`; "
                    "enforce host allowlist against SSRF.",
                )
            )

    if cname in ("hashlib.md5", "hashlib.sha1") and not _kw_is_false(call, "usedforsecurity"):
        findings.append(
            _mk_finding(
                "MEDIUM",
                "WEAK_CRYPTO",
                rel_file,
                line_no,
                sym,
                f"Weak hash `{cname}()` used without `usedforsecurity=False`.",
            )
        )
    elif (
        cname in ("random.choice", "random.randint", "random.randrange", "random.random")
        and _SECURITY_FN_TOKEN_RE.search(sym)
    ):
        findings.append(
            _mk_finding(
                "MEDIUM",
                "WEAK_CRYPTO",
                rel_file,
                line_no,
                sym,
                f"Non-cryptographic `{cname}()` inside `{sym}`; use the `secrets` module.",
            )
        )

    if cname in _EXTRACTALL_CALLS or (
        isinstance(call.func, ast.Attribute) and call.func.attr == "extractall"
    ):
        if _get_kw(call, "filter") is None:
            sinks.append("path:extractall")
            findings.append(
                _mk_finding(
                    "HIGH",
                    "PATH_TRAVERSAL",
                    rel_file,
                    line_no,
                    sym,
                    "Archive `.extractall()` without safe `filter='data'` "
                    "or member-path check (Zip Slip).",
                )
            )
    elif (
        is_whitelisted or "upload" in sym.lower() or "download" in sym.lower()
    ) and not has_path_guard:
        if cname == "open" and call.args and _references_param(call.args[0], param_names):
            sinks.append("path:open")
            findings.append(
                _mk_finding(
                    "HIGH",
                    "PATH_TRAVERSAL",
                    rel_file,
                    line_no,
                    sym,
                    "File `open()` uses caller-controlled path without "
                    "`resolve().is_relative_to()` guard.",
                )
            )

    if cname in (
        "jinja2.Template",
        "Template",
        "markupsafe.Markup",
        "Markup",
        "frappe.utils.Markup",
    ):
        if call.args and not isinstance(call.args[0], ast.Constant):
            sinks.append(f"xss:{cname}")
            findings.append(
                _mk_finding(
                    "HIGH",
                    "XSS_RISK",
                    rel_file,
                    line_no,
                    sym,
                    f"Dynamic string passed to `{cname}()` risks SSTI or unescaped XSS.",
                )
            )

    if short == "update" and call.args and "form_dict" in _dotted_expr_text(call.args[0]):
        sinks.append("mass_assign:form_dict")
        findings.append(
            _mk_finding(
                "HIGH",
                "MASS_ASSIGNMENT",
                rel_file,
                line_no,
                sym,
                "Bulk `.update(frappe.form_dict)` permits mass-assignment "
                "of protected document fields.",
            )
        )

    if is_whitelisted and cname in ("frappe.get_all", "frappe.db.get_all"):
        fields_arg = _pos_or_kw(call, 2, "fields")
        if _is_wildcard_fields(fields_arg):
            sinks.append("overfetch:fields=*")
            findings.append(
                _mk_finding(
                    "MEDIUM",
                    "OVER_FETCHING",
                    rel_file,
                    line_no,
                    sym,
                    f"`{cname}(..., fields=['*'])` inside whitelisted endpoint "
                    "risks sensitive/PII exposure.",
                )
            )


def _mk_finding(
    severity: str, category: str, rel_file: str, line: int, symbol: str, message: str
) -> dict[str, Any]:
    return {
        "severity": severity,
        "category": category,
        "file_path": rel_file,
        "line": max(1, line),
        "symbol_name": symbol,
        "message": message,
    }


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _dotted_expr_text(node: ast.AST) -> str:
    return _dotted_name(node)


def _get_kw(call: ast.Call, name: str) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _pos_or_kw(call: ast.Call, pos: int, name: str) -> ast.AST | None:
    kw_val = _get_kw(call, name)
    if kw_val is not None:
        return kw_val
    return call.args[pos] if len(call.args) > pos else None


def _kw_is_false(call: ast.Call, name: str) -> bool:
    v = _get_kw(call, name)
    return isinstance(v, ast.Constant) and v.value is False


def _has_safe_yaml_loader(call: ast.Call) -> bool:
    loader = _get_kw(call, "Loader") or (call.args[1] if len(call.args) > 1 else None)
    if loader is None:
        return False
    return _dotted_name(loader).rsplit(".", 1)[-1] in ("SafeLoader", "CSafeLoader", "BaseLoader")


def _is_dynamic_sql_expr(expr: ast.AST) -> bool:
    if isinstance(expr, ast.JoinedStr):
        text = "".join(
            v.value for v in expr.values if isinstance(v, ast.Constant) and isinstance(v.value, str)
        )
        return bool(_SQL_VERB_RE.search(text))
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Mod)):
        left_s = (
            expr.left.value
            if isinstance(expr.left, ast.Constant) and isinstance(expr.left.value, str)
            else ""
        )
        return bool(_SQL_VERB_RE.search(left_s))
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "format"
    ):
        recv = expr.func.value
        if isinstance(recv, ast.Constant) and isinstance(recv.value, str):
            return bool(_SQL_VERB_RE.search(recv.value))
    return False


def _is_unpinned_url(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Constant):
        return False
    if isinstance(expr, ast.JoinedStr) and expr.values:
        first = expr.values[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            if first.value.startswith(("http://", "https://")) and "://" in first.value:
                host_part = first.value.split("://", 1)[1]
                if host_part and not host_part.startswith("{"):
                    return False
    return True


def _has_path_containment_guard(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            dn = _dotted_name(node.func)
            if dn.endswith(("is_relative_to", "commonpath", "safe_join")):
                return True
    return False


def _references_param(expr: ast.AST, params: set[str]) -> bool:
    if not params:
        return False
    return any(isinstance(n, ast.Name) and n.id in params for n in ast.walk(expr))


def _is_wildcard_fields(expr: ast.AST | None) -> bool:
    if expr is None:
        return False
    if isinstance(expr, ast.Constant) and expr.value == "*":
        return True
    if isinstance(expr, (ast.List, ast.Tuple)):
        return any(isinstance(e, ast.Constant) and e.value == "*" for e in expr.elts)
    return False
