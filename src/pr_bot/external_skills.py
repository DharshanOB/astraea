"""Discovery and selection for bundled security-audit and repo/external skills."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from pathlib import Path

_MAX_SKILL_FILE_BYTES = 256 * 1024
_REPO_SKILL_ROOTS: tuple[str, ...] = (
    ".agents/skills",
    ".gemini/skills",
    ".claude/skills",
    "skills",
)
_REPO_INSTRUCTION_FILES: tuple[str, ...] = (
    "AGENTS.md",
    "CLAUDE.md",
    ".github/copilot-instructions.md",
)

_NATIVE_EXTS: frozenset[str] = frozenset({".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".rs", ".s"})
_WEB_UI_EXTS: frozenset[str] = frozenset(
    {".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".vue", ".svelte", ".html", ".css", ".scss"}
)
_DEPLOY_PATHS: tuple[str, ...] = ("dockerfile", ".github/", "k8s", "helm", "terraform", ".tf")
_SUPPLY_PATHS: tuple[str, ...] = (
    "pyproject.toml",
    "requirements",
    "package.json",
    "package-lock.json",
    "cargo.toml",
    "poetry.lock",
)
_AI_TOKENS: tuple[str, ...] = (
    "genai",
    "gemini",
    "openai",
    "anthropic",
    "langchain",
    "system_instruction",
    "mcp.tool",
    "prompt",
)
_SECURITY_SIGNAL_MAP: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "WEB-PROTOCOL-AND-AUTH",
        ("WEB-PROTOCOL-AND-AUTH.md",),
        (
            "whitelist",
            "jwt",
            "oauth",
            "csrf",
            "session",
            "cookie",
            "ssrf",
            "tls",
            "requests.",
            "httpx.",
            "urlopen",
            "route",
            "auth",
        ),
    ),
    (
        "DATA-ISOLATION-AND-LIFECYCLE",
        ("DATA-ISOLATION-AND-LIFECYCLE.md",),
        (
            "sql",
            "cursor.execute",
            "get_all",
            "ignore_permissions",
            "pickle",
            "yaml.load",
            "mass_assignment",
            "over_fetching",
            "export",
            "backup",
        ),
    ),
    (
        "RESOURCE-EXHAUSTION-AND-AVAILABILITY",
        ("RESOURCE-EXHAUSTION-AND-AVAILABILITY.md",),
        ("n_plus_one", "extractall", "while true", "unbounded", "pagination", "dos"),
    ),
    (
        "PROTOCOLS-RPC-AND-MESSAGING",
        ("PROTOCOLS-RPC-AND-MESSAGING.md",),
        ("webhook", "graphql", "grpc", "protobuf", "websocket", "hmac"),
    ),
    (
        "DESKTOP-MOBILE-AND-LOCAL-IPC",
        ("DESKTOP-MOBILE-AND-LOCAL-IPC.md",),
        ("electron", "webview", "ipc", "unix", "dbus", "subprocess"),
    ),
)
_HIGH_RISK_SEC_CATS: frozenset[str] = frozenset(
    {
        "GUEST_PERMISSION",
        "GUEST_PRIVILEGE_ESCALATION",
        "PERMISSION_BYPASS",
        "SQL_INJECTION",
        "UNSAFE_DESERIALIZATION",
        "SSRF_RISK",
        "TLS_DISABLED",
        "PATH_TRAVERSAL",
        "XSS_RISK",
        "MASS_ASSIGNMENT",
        "HARDCODED_SECRET",
        "OVER_FETCHING",
        "WEAK_CRYPTO",
        "SECURITY_RISK",
    }
)


def select_security_audit_modules(
    *,
    skills_root: Path,
    mode: str,
    file_paths: tuple[str, ...],
    code_context: str,
    finding_categories: tuple[str, ...],
    allow_frappe: bool,
    clean_fn: Callable[[str, bool], str],
    compact_fn: Callable[[str, int], str],
    bounded: bool,
) -> list[tuple[str, str]]:
    """Select relevant modules from bundled `security-audit/` for any language/stack."""
    sec_dir = skills_root / "security-audit"
    if not sec_dir.is_dir():
        return []

    paths_low = tuple(p.lower() for p in file_paths)
    haystack = f"{code_context}\n{' '.join(finding_categories)}".lower()
    cats_upper = {str(c).upper() for c in finding_categories}
    is_docs_only = bool(paths_low) and all(p.endswith((".md", ".mdx", ".rst")) for p in paths_low)
    if is_docs_only and not (cats_upper & _HIGH_RISK_SEC_CATS):
        return []

    chosen_files: list[tuple[str, str]] = [("ATTACK-CLASSES", "ATTACK-CLASSES.md")]
    seen_names: set[str] = {"ATTACK-CLASSES.md"}

    def _add(label: str, filename: str) -> None:
        if filename not in seen_names:
            seen_names.add(filename)
            chosen_files.append((label, filename))

    if any(p.endswith(tuple(_NATIVE_EXTS)) for p in paths_low) or "unsafe" in haystack:
        _add("MEMORY-SAFETY-AND-BINARY", "MEMORY-SAFETY-AND-BINARY.md")
    if any(p.endswith(tuple(_WEB_UI_EXTS)) for p in paths_low) or "xss" in haystack:
        _add("CLIENT-SIDE", "CLIENT-SIDE.md")
    if any(tok in p for p in paths_low for tok in _DEPLOY_PATHS):
        _add("CLOUD-AND-DEPLOYMENT", "CLOUD-AND-DEPLOYMENT.md")
    if any(tok in p for p in paths_low for tok in _SUPPLY_PATHS):
        _add("SUPPLY-CHAIN-AND-RELEASE", "SUPPLY-CHAIN-AND-RELEASE.md")
    if any(tok in haystack for tok in _AI_TOKENS):
        _add("AI-AND-LLM", "AI-AND-LLM.md")

    for label, filenames, triggers in _SECURITY_SIGNAL_MAP:
        if any(t in haystack for t in triggers):
            for fname in filenames:
                _add(label, fname)

    if mode == "repo" or (cats_upper & _HIGH_RISK_SEC_CATS):
        _add("WEB-PROTOCOL-AND-AUTH", "WEB-PROTOCOL-AND-AUTH.md")
        _add("DATA-ISOLATION-AND-LIFECYCLE", "DATA-ISOLATION-AND-LIFECYCLE.md")
        if not bounded:
            _add("VALIDATION-AND-REPORTING", "VALIDATION-AND-REPORTING.md")

    blocks: list[tuple[str, str]] = []
    max_items = len(chosen_files) if not bounded else (2 if mode == "reply" else 4)
    for label, fname in chosen_files[:max_items]:
        fpath = sec_dir / fname
        raw = _safe_read_markdown(fpath, root_guard=sec_dir)
        if not raw:
            continue
        cleaned = clean_fn(raw, allow_frappe)
        cleaned = _strip_harness_lines(cleaned)
        if not cleaned:
            continue
        if bounded:
            cleaned = compact_fn(cleaned, 3_500)
        blocks.append((f"security-audit/{label}", cleaned))
    return blocks


def discover_external_skills(
    *,
    repo_root: Path | None,
    extra_skills_dirs: Iterable[str | Path],
    allow_frappe: bool,
    clean_fn: Callable[[str, bool], str],
    compact_fn: Callable[[str, int], str],
    bounded: bool,
) -> list[tuple[str, str]]:
    """Safely load repo-local skills/conventions and user `--skills-dir` directories."""
    blocks: list[tuple[str, str]] = []
    seen_real_paths: set[Path] = set()

    if repo_root is not None:
        root_res = repo_root.expanduser().resolve()
        if root_res.is_dir():
            for inst_rel in _REPO_INSTRUCTION_FILES:
                cand = root_res / inst_rel
                content = _safe_read_markdown(cand, root_guard=root_res)
                if content:
                    real_p = cand.resolve()
                    seen_real_paths.add(real_p)
                    cleaned = clean_fn(content, allow_frappe)
                    if cleaned:
                        text = compact_fn(cleaned, 4_000) if bounded else cleaned
                        blocks.append((f"repo/{inst_rel}", text))

            for rel_skills in _REPO_SKILL_ROOTS:
                s_dir = root_res / rel_skills
                _collect_dir_skills(
                    s_dir,
                    guard_root=root_res,
                    prefix="repo-skill",
                    allow_frappe=allow_frappe,
                    clean_fn=clean_fn,
                    compact_fn=compact_fn,
                    bounded=bounded,
                    seen_real_paths=seen_real_paths,
                    out=blocks,
                )

    env_dirs = [
        p.strip()
        for p in os.environ.get("ASTRAEA_SKILLS_DIRS", "").split(os.pathsep)
        if p.strip()
    ]
    all_extra = [*extra_skills_dirs, *env_dirs]
    for raw_dir in all_extra:
        p = Path(raw_dir).expanduser()
        if not p.exists():
            continue
        p_res = p.resolve()
        if p_res.is_file() and p_res.suffix.lower() == ".md":
            content = _safe_read_markdown(p_res, root_guard=p_res.parent)
            if content and p_res not in seen_real_paths:
                seen_real_paths.add(p_res)
                cleaned = clean_fn(content, allow_frappe)
                if cleaned:
                    blocks.append(
                        (f"ext/{p_res.stem}", compact_fn(cleaned, 4_000) if bounded else cleaned)
                    )
        elif p_res.is_dir():
            _collect_dir_skills(
                p_res,
                guard_root=p_res,
                prefix="ext",
                allow_frappe=allow_frappe,
                clean_fn=clean_fn,
                compact_fn=compact_fn,
                bounded=bounded,
                seen_real_paths=seen_real_paths,
                out=blocks,
            )
    return blocks


def _collect_dir_skills(
    base_dir: Path,
    *,
    guard_root: Path,
    prefix: str,
    allow_frappe: bool,
    clean_fn: Callable[[str, bool], str],
    compact_fn: Callable[[str, int], str],
    bounded: bool,
    seen_real_paths: set[Path],
    out: list[tuple[str, str]],
) -> None:
    try:
        resolved_dir = base_dir.resolve()
        if not resolved_dir.is_dir() or not resolved_dir.is_relative_to(guard_root):
            return
    except OSError:
        return

    md_files: list[Path] = []
    for fpath in sorted(resolved_dir.rglob("*.md")):
        if fpath.name.startswith("_") or fpath.name.lower() == "readme.md":
            continue
        # Skip system agent workflow wrappers inside workspace `./skills/system/`
        if "skills/system/" in str(fpath).replace("\\", "/"):
            continue
        md_files.append(fpath)

    for fpath in md_files:
        content = _safe_read_markdown(fpath, root_guard=guard_root)
        if not content:
            continue
        try:
            real_p = fpath.resolve()
        except OSError:
            continue
        if real_p in seen_real_paths:
            continue
        seen_real_paths.add(real_p)
        cleaned = clean_fn(content, allow_frappe)
        if not cleaned:
            continue
        rel = str(real_p.relative_to(resolved_dir)).removesuffix(".md")
        text = compact_fn(cleaned, 3_500) if bounded else cleaned
        out.append((f"{prefix}/{rel}", text))


def _safe_read_markdown(path: Path, *, root_guard: Path) -> str:
    """Read Markdown only if inside `root_guard` (rejecting symlink escapes) and <= 256KB."""
    try:
        resolved = path.resolve()
        if not resolved.is_file() or not resolved.is_relative_to(root_guard.resolve()):
            return ""
        if resolved.stat().st_size > _MAX_SKILL_FILE_BYTES:
            return ""
        return resolved.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _strip_harness_lines(markdown: str) -> str:
    """Strip subagent orchestration tags & local-script harness boilerplate."""
    lines: list[str] = []
    for line in markdown.splitlines():
        low = line.lower()
        if "validate-findings.cjs" in low or "validate-coverage-ledger.cjs" in low:
            continue
        cleaned = line.replace("(subagent_type: `general`)", "").replace(
            "(subagent_type: `research`)", ""
        )
        lines.append(cleaned.rstrip())
    return "\n".join(lines).strip()
