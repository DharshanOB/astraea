"""Loader and context-aware selector for bundled review skills."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pr_bot.external_skills import discover_external_skills, select_security_audit_modules

SKILLS_ROOT = Path(__file__).resolve().parent / "skills"

_UI_EXTENSIONS: frozenset[str] = frozenset(
    {".css", ".scss", ".sass", ".less", ".html", ".htm", ".jsx", ".tsx", ".vue", ".svelte"}
)
_DOC_EXTENSIONS: frozenset[str] = frozenset({".md", ".mdx", ".rst"})

_STOP_SIGNALS: frozenset[str] = frozenset(
    {
        "none",
        "true",
        "false",
        "str",
        "int",
        "bool",
        "dict",
        "list",
        "json",
        "name",
        "doctype",
        "doc",
        "self",
        "line",
        "file",
        "path",
        "code",
        "data",
        "user",
        "read",
        "write",
        "role",
        "roles",
        "value",
        "values",
        "args",
        "kwargs",
        "return",
        "note",
        "find",
        "confirm",
        "bad",
        "good",
        "http",
        "https",
        "type",
        "method",
        "methods",
        "field",
        "fields",
        "filters",
        "select",
        "create",
        "submit",
        "cancel",
        "delete",
        "default",
        "app",
        "apps",
        "bench",
        "frappe",
        "frappe.db",
        "frappe.utils",
        "frappe.local",
        "frappe.flags",
        "hooks.py",
    }
)

_CATEGORY_TO_RULE_IDS: dict[str, tuple[str, ...]] = {
    "GUEST_PERMISSION": ("S-A04", "S-A01", "S-A12"),
    "GUEST_PRIVILEGE_ESCALATION": ("S-A04", "S-A08", "S-A01"),
    "PERMISSION_BYPASS": ("S-A01", "S-A05", "S-A06", "S-A14", "Q-A28"),
    "PERMISSION_HOOK": ("S-A06", "Q-A28"),
    "SQL_INJECTION": ("S-B01", "S-B02", "S-B03"),
    "SECURITY_RISK": ("S-B07", "S-B08", "S-B09", "S-B10", "S-E01", "S-F01"),
    "OVERRIDE_MISSING_SUPER": ("Q-K01", "Q-A02", "Q-A03"),
    "BROKEN_HOOK_PATH": ("Q-A14", "Q-K02"),
    "HOOK_SIGNATURE_MISMATCH": ("Q-A25", "Q-K02"),
    "UNSAFE_DESERIALIZATION": ("S-B07", "S-E01"),
    "SSRF_RISK": ("S-F01", "S-F02", "S-F03"),
    "TLS_DISABLED": ("S-F01", "S-G04"),
    "WEAK_CRYPTO": ("S-G03", "S-G04"),
    "HARDCODED_SECRET": ("S-G01", "S-G02"),
    "PATH_TRAVERSAL": ("S-E01", "S-E02", "S-E04"),
    "XSS_RISK": ("S-C01", "S-C02", "S-C03", "S-C05"),
    "MASS_ASSIGNMENT": ("S-H01", "S-H02"),
    "OVER_FETCHING": ("S-I01", "S-I02", "S-I03", "S-I04"),
    "N_PLUS_ONE_QUERY": ("S-K01", "Q-B06"),
    "BROAD_EXCEPT": ("Q-B02",),
    "DEAD_CODE": ("Q-A18", "Q-B01"),
}

_PATH_SIGNAL_BOOSTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("hooks.py", ("Q-A14", "Q-A24", "Q-A25", "Q-K01", "Q-K02")),
    ("overrides", ("Q-K01", "Q-K02", "Q-A02", "Q-A03", "Q-B01")),
    ("/report/", ("S-A13", "S-B01", "S-I01", "S-I03")),
    ("patches", ("Q-B11", "Q-B12", "Q-B13")),
    ("doctype/", ("S-A05", "Q-A17", "Q-A19", "S-P02")),
    ("install", ("Q-A08", "Q-A10", "Q-A13", "Q-A31", "Q-A39")),
    ("pyproject.toml", ("Q-A11", "Q-A12", "Q-A13", "S-L01", "S-P04")),
    ("requirements", ("Q-A12", "S-L01", "S-P04")),
    ("package.json", ("S-L02", "S-P04")),
    (".github/", ("S-P05",)),
)


@dataclass(frozen=True)
class AuditRule:
    """Parsed audit rule or security scope from bundled deep-app-audit skills."""

    rule_id: str
    track: str
    area: str
    title: str
    mechanism: str | None
    find_signals: tuple[str, ...]
    body_signals: tuple[str, ...]
    topic_tokens: tuple[str, ...]
    body: str


@dataclass(frozen=True)
class SkillSelection:
    """Rendered domain skills selected for the active review context."""

    skills_used: tuple[str, ...]
    rendered_markdown: str


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Split optional YAML-like frontmatter from a Markdown skill document."""
    normalized = text.replace("\r\n", "\n")
    match = re.match(r"\A---\s*\n(.*?)\n---\s*\n?", normalized, flags=re.DOTALL)
    if not match:
        return {}, normalized.strip()
    meta: dict[str, str] = {}
    for raw_line in match.group(1).splitlines():
        if ":" not in raw_line:
            continue
        key, val = raw_line.split(":", 1)
        cleaned_key = key.strip()
        if cleaned_key and not raw_line.startswith(" "):
            meta[cleaned_key] = val.strip().strip("'\"")
    return meta, normalized[match.end() :].strip()


def _extract_sections(markdown: str, headings: tuple[str, ...]) -> str:
    """Keep only `## <Heading>` sections whose titles match `headings`."""
    wanted = {h.lower() for h in headings}
    lines = markdown.splitlines()
    out: list[str] = []
    capture = False
    for line in lines:
        if line.startswith("## "):
            heading = line[3:].strip().lower()
            capture = any(heading == w or heading.startswith(f"{w} ") for w in wanted)
            if capture:
                out.append(line)
            continue
        if capture:
            out.append(line)
    return "\n".join(out).strip()


def _strip_sections(markdown: str, drop_headings: tuple[str, ...]) -> str:
    """Remove `## <Heading>` sections whose titles match `drop_headings`."""
    dropped = {h.lower() for h in drop_headings}
    out: list[str] = []
    skipping = False
    for line in markdown.splitlines():
        if line.startswith("## "):
            heading = line[3:].strip().lower()
            skipping = any(heading == d or heading.startswith(f"{d} ") for d in dropped)
            if skipping:
                continue
        if not skipping:
            out.append(line)
    return "\n".join(out).strip()


def _read_skill_file(relative_path: str) -> str:
    """Read a Markdown skill file relative to `SKILLS_ROOT`, returning empty if missing."""
    target = SKILLS_ROOT / relative_path
    if not target.is_file():
        return ""
    return target.read_text(encoding="utf-8")


def _clean_review_lens(markdown: str, *, allow_frappe: bool) -> str:
    """Strip frontmatter, live-bench harness sections, output directives, and footers."""
    _, body = parse_frontmatter(markdown)
    cleaned_lines: list[str] = []
    skip_section = False
    for line in body.splitlines():
        stripped = line.strip()
        if re.match(r"^##\s+Live test site\b", stripped, re.IGNORECASE):
            skip_section = True
            continue
        if skip_section:
            if stripped.startswith("## "):
                skip_section = False
            else:
                continue
        if "Report findings in the format in [verdict.md]" in stripped:
            line = re.sub(
                r"\s*Report findings in the format in \[verdict\.md\]\([^)]*\)\.\s*",
                " ",
                line,
            ).rstrip()
        if stripped.startswith("Credits:") or stripped.startswith("The fixer puts them in"):
            continue
        if (
            stripped
            == "Write only the requested text. No preamble, no summary, no closing remarks."
        ):
            continue
        if re.match(r"^#\s*my_app/\S+", stripped):
            continue
        if "verdict.md" in stripped or "Step 8 posts them in order" in stripped:
            continue
        if not allow_frappe and "frappe" in stripped.lower():
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def _expand_find_alternations(text: str) -> list[str]:
    """Expand simple regex `(a|b)` alternations inside `## Find` lines into literal tokens."""
    expanded: list[str] = []
    pattern = re.compile(r"([a-zA-Z_][a-zA-Z0-9_\\.]*)\(([a-zA-Z0-9_|]+)\)")
    for prefix, opts in pattern.findall(text):
        clean_prefix = prefix.replace("\\.", ".")
        for opt in opts.split("|"):
            if opt:
                expanded.append(f"{clean_prefix}{opt}".lower())
    for dotted in re.findall(r"\b(?:frappe|doc|self)\.[a-z_]+(?:\.[a-z_]+)?", text.lower()):
        if dotted not in _STOP_SIGNALS:
            expanded.append(dotted)
    return expanded


def _collect_backtick_tokens(text: str) -> list[str]:
    """Collect clean backticked API/attribute identifiers from Markdown text."""
    hits: list[str] = []
    seen: set[str] = set()
    for token in re.findall(r"`([^`\n]{3,64})`", text):
        cand = token.strip()
        lower = cand.lower()
        if (
            any(ch in cand for ch in ("<", ">", "{", "}", "$", "*", "|", "["))
            or lower.startswith(("rg ", "bench ", "source:", "git "))
            or lower in _STOP_SIGNALS
        ):
            continue
        norm = lower.rstrip("()")
        if ("." in cand or "_" in cand or "(" in cand or "=" in cand) and (
            norm not in _STOP_SIGNALS and norm not in seen
        ):
            seen.add(norm)
            hits.append(norm)
    return hits


def _extract_rule_signals(
    title: str, area: str, body: str
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Extract primary Find/Scope API tokens, secondary tokens, and topic tokens."""
    find_section = _extract_sections(body, ("Find", "Bad", "Confirm"))
    find_candidates = [
        *_expand_find_alternations(find_section),
        *_collect_backtick_tokens(_extract_sections(body, ("Find",))),
    ]
    find_hits: list[str] = []
    seen_find: set[str] = set()
    for tok in find_candidates:
        norm = tok.strip()
        if norm and norm not in _STOP_SIGNALS and norm not in seen_find:
            seen_find.add(norm)
            find_hits.append(norm)

    body_hits = [
        tok
        for tok in _collect_backtick_tokens(body)
        if tok not in seen_find and "/" not in tok
    ]

    topic_hits: list[str] = []
    seen_topic: set[str] = set()
    raw_words = re.findall(r"[a-zA-Z][a-zA-Z0-9_]{3,}", f"{area} {title}")
    for word in raw_words:
        lower = word.lower()
        if lower in _STOP_SIGNALS or lower in seen_topic:
            continue
        seen_topic.add(lower)
        topic_hits.append(lower)
    return tuple(find_hits[:24]), tuple(body_hits[:16]), tuple(topic_hits[:12])


@lru_cache(maxsize=1)
def _load_deep_audit_index() -> tuple[tuple[AuditRule, ...], dict[str, str]]:
    """Parse and cache all deep-app-audit quality rules, security scopes, and mechanisms."""
    audit_root = SKILLS_ROOT / "deep-app-audit"
    if not audit_root.is_dir():
        return (), {}

    rules: list[AuditRule] = []
    scan_dirs: tuple[tuple[str, Path], ...] = (
        ("quality", audit_root / "quality" / "A-customization"),
        ("quality", audit_root / "quality" / "B-correctness"),
        ("quality", audit_root / "quality" / "checks"),
        ("security", audit_root / "security"),
    )
    for track, base_dir in scan_dirs:
        if not base_dir.is_dir():
            continue
        for md_path in sorted(base_dir.rglob("*.md")):
            if md_path.name.startswith("_"):
                continue
            meta, body = parse_frontmatter(md_path.read_text(encoding="utf-8"))
            raw_id = meta.get("id") or md_path.stem.split("-", 1)[0]
            prefix = "S" if track == "security" else "Q"
            rule_id = f"{prefix}-{raw_id}"
            title = ""
            for line in body.splitlines():
                if line.startswith("# "):
                    title = line[2:].strip()
                    break
            area = meta.get("area") or md_path.parent.name
            mechanism = meta.get("mechanism")
            find_signals, body_signals, topic_tokens = _extract_rule_signals(title, area, body)
            rules.append(
                AuditRule(
                    rule_id=rule_id,
                    track=track,
                    area=area,
                    title=title or rule_id,
                    mechanism=mechanism,
                    find_signals=find_signals,
                    body_signals=body_signals,
                    topic_tokens=topic_tokens,
                    body=body,
                )
            )

    mechanisms: dict[str, str] = {}
    mech_dir = audit_root / "quality" / "mechanisms"
    if mech_dir.is_dir():
        for mech_path in sorted(mech_dir.glob("*.md")):
            meta, body = parse_frontmatter(mech_path.read_text(encoding="utf-8"))
            mech_id = meta.get("id") or mech_path.stem.split("-", 1)[0]
            if mech_id:
                mechanisms[mech_id] = body
    for conv_key, rel_conv in (
        ("quality_conventions", audit_root / "quality" / "_conventions.md"),
        ("security_conventions", audit_root / "security" / "_conventions.md"),
    ):
        if rel_conv.is_file():
            mechanisms[conv_key] = rel_conv.read_text(encoding="utf-8")
    return tuple(rules), mechanisms


def _compact_markdown(body: str, max_chars: int) -> str:
    """Trim Markdown cleanly on line boundaries when bounded by a character limit."""
    if len(body) <= max_chars:
        return body
    if max_chars <= 80:
        return body[:max_chars]
    clipped = body[: max_chars - 24]
    if "\n" in clipped:
        clipped = clipped.rsplit("\n", 1)[0]
    return f"{clipped.rstrip()}\n...[skill trimmed to fit budget]"


def _score_audit_rule(
    rule: AuditRule,
    haystack_lower: str,
    paths_lower: tuple[str, ...],
    categories_upper: set[str],
) -> int:
    """Score relevance of a deep-app-audit rule against inspected files, code, and findings."""
    score = 0
    for cat in categories_upper:
        if rule.rule_id in _CATEGORY_TO_RULE_IDS.get(cat, ()):
            score += 8

    for needle, boosted_ids in _PATH_SIGNAL_BOOSTS:
        if rule.rule_id in boosted_ids and any(needle in fp for fp in paths_lower):
            if needle == "hooks.py" and rule.rule_id in ("Q-K01", "Q-K02"):
                score += 6
            else:
                score += 2 if needle == "hooks.py" else 5

    find_matches = 0
    for sig in rule.find_signals:
        if sig in haystack_lower:
            score += 6
            find_matches += 1
            if find_matches >= 3:
                break

    body_matches = 0
    for sig in rule.body_signals:
        if sig in haystack_lower:
            score += 3
            body_matches += 1
            if body_matches >= 2:
                break

    topic_matches = sum(1 for tok in rule.topic_tokens if tok in haystack_lower)
    score += min(3, topic_matches)
    return score


def _select_audit_rules(
    *,
    file_paths: Iterable[str],
    code_context: str,
    finding_categories: Iterable[str],
    max_rules: int | None,
    allow_frappe: bool = True,
    tracks: frozenset[str] = frozenset({"quality", "security"}),
) -> list[AuditRule]:
    """Return ranked deep-app-audit rules matching the inspected codebase context."""
    rules, _ = _load_deep_audit_index()
    if not rules or (max_rules is not None and max_rules <= 0):
        return []
    haystack_lower = code_context.lower()
    paths_lower = tuple(p.lower() for p in file_paths)
    categories_upper = {str(c).upper() for c in finding_categories}

    scored: list[tuple[int, str, AuditRule]] = []
    for rule in rules:
        if rule.track not in tracks:
            continue
        if not allow_frappe and any(
            tok in rule.title.lower()
            for tok in ("frappe", "doctype", "whitelist", "hook", "patch", "install", "erpnext")
        ):
            continue
        pts = _score_audit_rule(rule, haystack_lower, paths_lower, categories_upper)
        if pts >= 6:
            scored.append((pts, rule.rule_id, rule))
    scored.sort(key=lambda item: (-item[0], item[1]))
    selected = [rule for _, _, rule in scored]
    return selected[:max_rules] if max_rules is not None else selected


def _has_extension_match(file_paths: Iterable[str], extensions: frozenset[str]) -> bool:
    """Return True if any path matches `extensions` or is a well-known README/changelog."""
    for raw_path in file_paths:
        lower_name = Path(raw_path).name.lower()
        if extensions is _DOC_EXTENSIONS and (
            lower_name.startswith("readme") or lower_name.startswith("changelog")
        ):
            return True
        if Path(raw_path).suffix.lower() in extensions:
            return True
    return False


def list_available_skills() -> tuple[str, ...]:
    """Return sorted names of top-level bundled reviewer skill directories."""
    if not SKILLS_ROOT.is_dir():
        return ()
    return tuple(
        entry.name for entry in sorted(SKILLS_ROOT.iterdir()) if entry.is_dir()
    )


def _assemble_skill_blocks(
    *,
    mode: str,
    has_frappe: bool,
    file_paths: tuple[str, ...],
    code_context: str,
    finding_categories: Iterable[str],
    budget_chars: int | None,
    repo_root: Path | None = None,
    extra_skills_dirs: Iterable[str | Path] = (),
) -> list[tuple[str, str]]:
    """Collect prioritized `(skill_label, markdown_content)` blocks for the current review."""
    blocks: list[tuple[str, str]] = []
    bounded = budget_chars is not None
    cats_tuple = tuple(str(c) for c in finding_categories)

    code_style = _clean_review_lens(
        _read_skill_file("code-style/SKILL.md"), allow_frappe=has_frappe
    )
    if code_style:
        blocks.append(("code-style", code_style))

    correctness = _clean_review_lens(
        _read_skill_file("ship-it-review/correctness.md"), allow_frappe=has_frappe
    )
    if correctness:
        blocks.append(("ship-it-review/correctness", correctness))

    if mode != "reply":
        taste = _clean_review_lens(
            _read_skill_file("ship-it-review/taste.md"), allow_frappe=has_frappe
        )
        if taste:
            blocks.append(("ship-it-review/taste", taste))
        verdict_raw = _read_skill_file("ship-it-review/verdict.md")
        verdict_sections = _extract_sections(verdict_raw, ("Finding",))
        verdict_clean = _clean_review_lens(verdict_sections, allow_frappe=has_frappe)
        if verdict_clean:
            blocks.append(("ship-it-review/verdict", verdict_clean))

    if _has_extension_match(file_paths, _UI_EXTENSIONS):
        ui_raw = _read_skill_file("ui-design/SKILL.md")
        ui_clean = _strip_sections(
            _clean_review_lens(ui_raw, allow_frappe=has_frappe),
            ("Tweak panel",),
        )
        if ui_clean:
            blocks.append(("ui-design", ui_clean))
        slop_raw = _read_skill_file("anti-ai-slop-uiux/SKILL.md")
        slop_clean = _clean_review_lens(slop_raw, allow_frappe=has_frappe)
        if slop_clean:
            slop_md = _compact_markdown(slop_clean, 4_500) if bounded else slop_clean
            blocks.append(("anti-ai-slop-uiux", slop_md))
        slop_code = _clean_review_lens(
            _read_skill_file("anti-ai-slop-uiux/references/slop-code-patterns.md"),
            allow_frappe=has_frappe,
        )
        if slop_code:
            blocks.append(("anti-ai-slop-uiux/slop-code-patterns", slop_code))

    if mode == "repo" or _has_extension_match(file_paths, _DOC_EXTENSIONS):
        tech_raw = _read_skill_file("technical-writing/SKILL.md")
        tech_clean = _clean_review_lens(tech_raw, allow_frappe=has_frappe)
        if tech_clean:
            framed = (
                "### Documentation Prose Checklist (technical-writing)\n"
                "_Apply strictly when evaluating changed Markdown/documentation prose, "
                "never to code identifiers._\n\n"
                f"{tech_clean}"
            )
            blocks.append(("technical-writing", framed))

    # Attach repo-local conventions/skills and operator --skills-dir overrides early in context.
    blocks.extend(
        discover_external_skills(
            repo_root=repo_root,
            extra_skills_dirs=extra_skills_dirs,
            allow_frappe=has_frappe,
            clean_fn=lambda text, allow: _clean_review_lens(text, allow_frappe=allow),
            compact_fn=_compact_markdown,
            bounded=bounded,
        )
    )

    # Multi-language source security guides (`security-audit/*`) apply across all repositories.
    blocks.extend(
        select_security_audit_modules(
            skills_root=SKILLS_ROOT,
            mode=mode,
            file_paths=file_paths,
            code_context=code_context,
            finding_categories=cats_tuple,
            allow_frappe=has_frappe,
            clean_fn=lambda text, allow: _clean_review_lens(text, allow_frappe=allow),
            compact_fn=_compact_markdown,
            bounded=bounded,
        )
    )

    _, mechanisms = _load_deep_audit_index()
    if has_frappe:
        frappe_review = _clean_review_lens(
            _read_skill_file("frappe-code-review/SKILL.md"), allow_frappe=True
        )
        if frappe_review:
            blocks.append(("frappe-code-review", frappe_review))

        app_dev_raw = _read_skill_file("frappe-app-dev/SKILL.md")
        _, app_dev_body = parse_frontmatter(app_dev_raw)
        app_dev_rules = _extract_sections(app_dev_body, ("Code", "Tests"))
        if app_dev_rules:
            blocks.append(("frappe-app-dev (code/tests)", app_dev_rules))

        guards_raw = _read_skill_file("deep-app-audit/security/_framework-guards.md")
        if guards_raw:
            guards_clean = _clean_review_lens(guards_raw, allow_frappe=True)
            blocks.append(("deep-app-audit/_framework-guards", guards_clean))

        if not bounded:
            for conv_key, label in (
                ("security_conventions", "deep-app-audit/security-conventions"),
                ("quality_conventions", "deep-app-audit/quality-conventions"),
            ):
                if conv_body := mechanisms.get(conv_key):
                    blocks.append((label, _clean_review_lens(conv_body, allow_frappe=True)))

        if budget_chars is None:
            max_rules: int | None = None
        elif mode == "reply":
            max_rules = 2
        elif budget_chars >= 20_000:
            max_rules = 8
        else:
            max_rules = 4

        matched_rules = _select_audit_rules(
            file_paths=file_paths,
            code_context=code_context,
            finding_categories=cats_tuple,
            max_rules=max_rules,
            allow_frappe=True,
            tracks=frozenset({"quality", "security"}),
        )
        attached_mechanisms: set[str] = set()
        for rule in matched_rules:
            cleaned_rule = _clean_review_lens(rule.body, allow_frappe=True)
            rule_md = _compact_markdown(cleaned_rule, max_chars=3_000) if bounded else cleaned_rule
            blocks.append((f"deep-app-audit/{rule.rule_id}", rule_md))
            if (
                mode != "reply"
                and rule.mechanism
                and rule.mechanism not in attached_mechanisms
                and (
                    budget_chars is None
                    or (len(attached_mechanisms) < 2 and budget_chars >= 24_000)
                )
            ):
                mech_body = mechanisms.get(rule.mechanism, "")
                if mech_body:
                    attached_mechanisms.add(rule.mechanism)
                    mech_clean = _clean_review_lens(mech_body, allow_frappe=True)
                    blocks.append(
                        (
                            f"deep-app-audit/{rule.mechanism}",
                            _compact_markdown(mech_clean, max_chars=2_200)
                            if bounded
                            else mech_clean,
                        )
                    )
    else:
        # Run language-agnostic security scopes (`S-*`) even on non-Frappe repositories.
        sec_cap: int | None = None if budget_chars is None else (2 if mode == "reply" else 4)
        matched_sec = _select_audit_rules(
            file_paths=file_paths,
            code_context=code_context,
            finding_categories=cats_tuple,
            max_rules=sec_cap,
            allow_frappe=False,
            tracks=frozenset({"security"}),
        )
        for rule in matched_sec:
            cleaned_rule = _clean_review_lens(rule.body, allow_frappe=False)
            if cleaned_rule:
                blocks.append(
                    (
                        f"deep-app-audit/{rule.rule_id}",
                        _compact_markdown(cleaned_rule, max_chars=3_000)
                        if bounded
                        else cleaned_rule,
                    )
                )

    return blocks


def build_skills_context(
    mode: str,
    *,
    has_frappe: bool,
    file_paths: Iterable[str] = (),
    code_context: str = "",
    finding_categories: Iterable[str] = (),
    budget_chars: int | None = None,
    repo_root: Path | None = None,
    extra_skills_dirs: Iterable[str | Path] = (),
) -> SkillSelection:
    """Build domain-matched skill instructions wrapped safely under `budget_chars`."""
    if budget_chars is not None and budget_chars < 600:
        return SkillSelection(skills_used=(), rendered_markdown="")

    norm_paths = tuple(str(p) for p in file_paths if str(p).strip())
    blocks = _assemble_skill_blocks(
        mode=mode,
        has_frappe=has_frappe,
        file_paths=norm_paths,
        code_context=code_context,
        finding_categories=finding_categories,
        budget_chars=budget_chars,
        repo_root=repo_root,
        extra_skills_dirs=extra_skills_dirs,
    )
    if not blocks:
        return SkillSelection(skills_used=(), rendered_markdown="")

    header = "### Active Review Skills & Domain Checklists\n\n"
    sep = "\n\n---\n\n"
    chosen_names: list[str] = []
    chosen_bodies: list[str] = []
    used_chars = len(header) + 120

    for label, content in blocks:
        candidate = f"#### Skill: `{label}`\n\n{content}"
        extra = (len(sep) if chosen_bodies else 0) + len(candidate)
        if budget_chars is not None and used_chars + extra > budget_chars:
            remaining = budget_chars - used_chars - (len(sep) if chosen_bodies else 0)
            if not chosen_bodies and remaining >= 320:
                chosen_names.append(label)
                chosen_bodies.append(_compact_markdown(candidate, remaining))
            break
        chosen_names.append(label)
        chosen_bodies.append(candidate)
        used_chars += extra

    if not chosen_bodies:
        return SkillSelection(skills_used=(), rendered_markdown="")

    summary_line = f"_Applied skills: {', '.join(f'`{name}`' for name in chosen_names)}_"
    rendered = f"{header}{summary_line}\n\n{sep.join(chosen_bodies)}"
    return SkillSelection(skills_used=tuple(chosen_names), rendered_markdown=rendered)
