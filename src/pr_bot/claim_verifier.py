"""AI inline-comment extraction/validation and post-LLM claim verification gate."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from pr_bot.prompts import INLINE_COMMENTS_END, INLINE_COMMENTS_START, _sanitize_md_inline

if TYPE_CHECKING:
    from pr_bot.analyzer import PRReviewReport, RepoReviewReport

_FILE_LINE_CITE_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])"
    r"([A-Za-z0-9_./-]+\.(?:py|js|ts|tsx|c|cc|cpp|cxx|h|hpp|rs|json|yml|yaml|toml|md|sh)):(\d+)\b"
)
_CALL_CITE_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)\(\)`")
_STDLIB_OR_FRAMEWORK_CALLS: frozenset[str] = frozenset(
    {
        "print",
        "len",
        "int",
        "str",
        "float",
        "bool",
        "dict",
        "list",
        "set",
        "tuple",
        "isinstance",
        "issubclass",
        "getattr",
        "setattr",
        "hasattr",
        "read_text",
        "write_text",
        "encode",
        "decode",
        "strip",
        "split",
        "join",
        "append",
        "extend",
        "format",
        "get",
        "items",
        "keys",
        "values",
        "loads",
        "dumps",
        "parse",
        "run",
        "execute",
        "commit",
        "rollback",
        "model_dump",
        "to_markdown",
        "get_doc",
        "new_doc",
        "delete_doc",
        "get_all",
        "get_list",
        "get_value",
        "set_value",
        "whitelist",
        "throw",
        "only_for",
        "has_permission",
        "check_permission",
        "compare_digest",
        "cint",
        "flt",
        "escape_html",
        "strip_html",
    }
)
_NFC_CLAIM_RE = re.compile(
    r"\b(?:nfc\s+verified|no\s+behavioral\s+change|semantically\s+equivalent|identical\s+ir)\b",
    re.IGNORECASE,
)
_SAFETY_CLAIM_RE = re.compile(
    r"\b(?:no\s+(?:security|permission)\s+(?:issues?|vulnerabilit(?:y|ies)|risks?)|"
    r"no\s+guest\s+permissions?|safe\s+for\s+guest|properly\s+(?:protected|authorized|guarded))\b",
    re.IGNORECASE,
)
_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:not|never|no\s+longer|cannot|can\s+not|neither|nor|without|fails?\s+to|"
    r"avoid\s+(?:claiming|assuming)?|false|unverified|incorrectly|wrongly)\b|n['’]t\b",
    re.IGNORECASE,
)
_REMEDIATION_CUE_RE = re.compile(
    r"\b(?:add|adding|create|creating|introduce|introducing|implement|implementing|"
    r"define|defining|extract|extracting|suggest(?:ed|ing)?|recommend(?:ed|ing)?|"
    r"consider|replace\s+with|instead\s+of|wrap\s+with|helper|e\.g\.|such\s+as)\b",
    re.IGNORECASE,
)
_INLINE_BLOCK_RE = re.compile(
    re.escape(INLINE_COMMENTS_START)
    + r"\s*(?:```[A-Za-z0-9_-]*\s*)?(.*?)(?:\s*```\s*)?"
    + re.escape(INLINE_COMMENTS_END),
    re.DOTALL,
)


def _normalize_cited_path(raw_path: str) -> str:
    cleaned = raw_path.strip().replace("\\", "/")
    for prefix in ("./", "a/", "b/"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return cleaned


def _match_cited_file(cited_file: str, known_files: dict[str, int]) -> str | None:
    """Resolve a cited relative path against indexed files (exact match or unique suffix)."""
    norm = _normalize_cited_path(cited_file)
    if norm in known_files:
        return norm
    suffix_matches = [k for k in known_files if k.endswith(f"/{norm}")]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    return None


def _is_negated_match(line: str, start_idx: int) -> bool:
    """Return True if the local clause immediately before `start_idx` negates the match."""
    window = line[max(0, start_idx - 64) : start_idx]
    clause = re.split(r"[.;:!?]", window)[-1]
    return _NEGATION_PREFIX_RE.search(clause) is not None


def _is_remediation_suggestion(line: str, start_idx: int) -> bool:
    """Return True when a symbol mention is framed as a proposed new helper or fix."""
    window = line[max(0, start_idx - 64) : start_idx]
    clause = re.split(r"[.;!?]", window)[-1]
    return _REMEDIATION_CUE_RE.search(clause) is not None


def extract_ai_inline_comments(
    review_text: str,
    report: PRReviewReport,
) -> tuple[str, list[dict[str, Any]]]:
    """Extract and diff-validate optional AI inline comments embedded in review_text."""
    match = _INLINE_BLOCK_RE.search(review_text)
    if match is None:
        return review_text, []

    cleaned = (review_text[: match.start()] + review_text[match.end() :]).strip()
    raw_json = match.group(1).strip()
    if not raw_json:
        return cleaned, []

    try:
        parsed = json.loads(raw_json)
    except ValueError:
        return cleaned, []
    if not isinstance(parsed, list):
        return cleaned, []

    changed_hunks = getattr(report, "changed_hunks", {}) or {}
    known_files = getattr(report, "indexed_file_lines", {}) or {}
    validated: list[dict[str, Any]] = []

    for item in parsed:
        if not isinstance(item, dict):
            continue
        raw_path = str(item.get("path", "")).strip()
        body = str(item.get("body", "")).strip()
        raw_line = item.get("line")
        if not raw_path or not body or not isinstance(raw_line, int) or isinstance(raw_line, bool):
            continue

        norm_path = _normalize_cited_path(raw_path)
        resolved_path = norm_path
        if changed_hunks:
            if norm_path not in changed_hunks:
                suffix = [p for p in changed_hunks if p.endswith(f"/{norm_path}")]
                if len(suffix) != 1:
                    continue
                resolved_path = suffix[0]
            hunks = changed_hunks[resolved_path]
            if not any(h_start <= raw_line <= h_end for h_start, h_end in hunks):
                continue
        elif known_files:
            matched = _match_cited_file(norm_path, known_files)
            if matched is None:
                continue
            resolved_path = matched

        max_l = known_files.get(resolved_path)
        if raw_line < 1 or (max_l is not None and raw_line > max_l):
            continue

        side = "LEFT" if str(item.get("side", "RIGHT")).upper() == "LEFT" else "RIGHT"
        validated.append(
            {
                "path": resolved_path,
                "line": raw_line,
                "side": side,
                "body": body,
            }
        )

    return cleaned, validated


def verify_review_claims(
    review_text: str,
    report: PRReviewReport | RepoReviewReport,
) -> tuple[str, list[dict[str, str]]]:
    """Post-LLM false-claim gate verifying file/line citations and safety/NFC claims."""
    if not review_text.strip():
        return review_text, []

    known_files: dict[str, int] = dict(getattr(report, "indexed_file_lines", {}) or {})
    known_symbols: set[str] = set(getattr(report, "indexed_symbols", set()) or set())

    for fn in getattr(report, "changed_functions", []) or []:
        if fn.file_path:
            known_files[fn.file_path] = max(known_files.get(fn.file_path, 1), fn.line_end)
        if fn.symbol_name:
            known_symbols.add(fn.symbol_name)
    for src_item in getattr(report, "modified_sources", []) or []:
        rf = str(src_item.get("file_path", ""))
        if rf:
            known_files[rf] = max(known_files.get(rf, 1), int(src_item.get("line_end", 1)))
        sym = str(src_item.get("symbol_name", ""))
        if sym:
            known_symbols.add(sym)
    for f in getattr(report, "findings", []) or []:
        if f.file_path:
            known_files[f.file_path] = max(known_files.get(f.file_path, 1), f.line)
        if f.symbol_name:
            known_symbols.add(f.symbol_name)
    for item in getattr(report, "permission_inventory", []) or []:
        rf = str(item.get("file_path", ""))
        if rf:
            known_files[rf] = max(known_files.get(rf, 1), int(item.get("line", 1)))
        sym = str(item.get("symbol_name", ""))
        if sym:
            known_symbols.add(sym)

    non_nfc_syms = {
        fn.symbol_name
        for fn in (getattr(report, "changed_functions", []) or [])
        if not fn.nfc_verified and fn.symbol_name
    }
    nfc_syms = {
        fn.symbol_name
        for fn in (getattr(report, "changed_functions", []) or [])
        if fn.nfc_verified and fn.symbol_name
    }
    high_risk_cats = {
        "GUEST_PERMISSION",
        "GUEST_PRIVILEGE_ESCALATION",
        "FALSE_SECURITY_CLAIM",
        "PERMISSION_BYPASS",
        "SQL_INJECTION",
        "PRIVILEGE_ESCALATION",
        "SECURITY_RISK",
    }
    has_security_risks = bool(getattr(report, "witness_paths", [])) or any(
        f.severity in ("HIGH", "MEDIUM") and f.category in high_risk_cats
        for f in (getattr(report, "findings", []) or [])
    )

    claims: list[dict[str, str]] = []
    out_lines: list[str] = []
    in_fence = False

    for line in review_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            out_lines.append(line)
            continue
        if in_fence:
            out_lines.append(line)
            continue

        line_reasons: list[str] = []
        cited_pairs = _FILE_LINE_CITE_RE.findall(line) if known_files else []
        if cited_pairs:
            for cited_file, line_str in cited_pairs:
                line_num = int(line_str)
                matched = _match_cited_file(cited_file, known_files)
                if matched is None:
                    reason = f"Referenced file `{cited_file}:{line_num}` does not exist in index."
                    claims.append(
                        {
                            "type": "MISSING_FILE",
                            "target": f"{cited_file}:{line_num}",
                            "reason": reason,
                        }
                    )
                    line_reasons.append(f"`{cited_file}` not in repo")
                else:
                    max_l = known_files[matched]
                    if line_num < 1 or line_num > max_l:
                        reason = (
                            f"Cited line `{cited_file}:{line_num}` exceeds file length ({max_l})."
                        )
                        claims.append(
                            {
                                "type": "OUT_OF_RANGE_LINE",
                                "target": f"{cited_file}:{line_num}",
                                "reason": reason,
                            }
                        )
                        line_reasons.append(f"line {line_num} > {max_l} in `{cited_file}`")

        if known_symbols:
            for call_match in _CALL_CITE_RE.finditer(line):
                cited_sym = call_match.group(1)
                if (
                    "_" in cited_sym
                    and cited_sym not in known_symbols
                    and cited_sym not in _STDLIB_OR_FRAMEWORK_CALLS
                    and not _is_remediation_suggestion(line, call_match.start())
                ):
                    reason = f"Cited function `{cited_sym}()` does not exist in indexed symbols."
                    claims.append(
                        {"type": "UNKNOWN_SYMBOL", "target": cited_sym, "reason": reason}
                    )
                    line_reasons.append(f"`{cited_sym}()` not indexed")

        nfc_match = _NFC_CLAIM_RE.search(line)
        if nfc_match and non_nfc_syms and not _is_negated_match(line, nfc_match.start()):
            mentioned_non_nfc = [
                s for s in non_nfc_syms if re.search(rf"\b{re.escape(s)}\b", line)
            ]
            if mentioned_non_nfc or not nfc_syms:
                tgt = ", ".join(sorted(mentioned_non_nfc or non_nfc_syms)[:3])
                reason = f"Claims NFC/no behavioral change while `{tgt}` has IR/lowering drift."
                claims.append({"type": "NFC_CONTRADICTION", "target": tgt, "reason": reason})
                line_reasons.append(f"contradicts non-NFC `{tgt}`")

        safety_match = _SAFETY_CLAIM_RE.search(line)
        if (
            safety_match
            and has_security_risks
            and not _is_negated_match(line, safety_match.start())
        ):
            reason = (
                "Claims no security/guest issues despite deterministic HIGH/witness findings."
            )
            claims.append({"type": "SAFETY_CONTRADICTION", "target": "security", "reason": reason})
            line_reasons.append("contradicts deterministic security/witness findings")

        if line_reasons:
            note = "; ".join(dict.fromkeys(line_reasons))
            out_lines.append(f"{line} **[UNVERIFIED CLAIM: {note}]**")
        else:
            out_lines.append(line)

    if not claims:
        return review_text, []

    summary_lines = [
        "",
        "### Claim Verification Gate",
        "",
        "| Claim Type | Target | Reason |",
        "| :--- | :--- | :--- |",
    ]
    for c in claims[:15]:
        summary_lines.append(
            f"| `{_sanitize_md_inline(c['type'])}` | `{_sanitize_md_inline(c['target'])}` | "
            f"{_sanitize_md_inline(c['reason'])} |"
        )
    return "\n".join(out_lines + summary_lines), claims
