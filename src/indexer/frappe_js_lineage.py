"""Client-side Frappe JS extractor for multi-form overrides, queries, and field carries."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from indexer.field_lineage import FieldMovement, FieldPropertyOverride
    from indexer.frappe_deps import DependencyAppIndex

_JS_FORM_ON_RE = re.compile(r"""frappe\.ui\.form\.on\(\s*['"]([^'"]+)['"]\s*,\s*\{""")
_JS_CONST_ARR_RE = re.compile(
    r"""(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\[([^\]]+)\]""",
    re.DOTALL,
)
_JS_STR_RE = re.compile(r"""['"]([A-Za-z_][A-Za-z0-9_]*)['"]""")
_JS_NEW_DOC_HEAD_RE = re.compile(r"""frappe\.new_doc\(\s*['"]([^'"]+)['"]\s*,\s*\{""")
_JS_KV_FRM_DOC_RE = re.compile(
    r"""['"]?([A-Za-z_][A-Za-z0-9_]*)['"]?\s*:\s*frm\.doc\.([A-Za-z_][A-Za-z0-9_]*)"""
)
_JS_CHILD_LIST_KV_RE = re.compile(
    r"""['"]?([A-Za-z_][A-Za-z0-9_]*)['"]?\s*:\s*\[\s*\{([^}]*)\}""",
    re.DOTALL,
)
_JS_SET_DF_RE = re.compile(
    r"""\bfrm\.set_df_property\(\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"]\s*,\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"]\s*,\s*([^)\n]+)\)"""
)
_JS_FOREACH_DF_RE = re.compile(
    r"""\b([A-Za-z_][A-Za-z0-9_]*)\.forEach\(\s*\(?([A-Za-z_][A-Za-z0-9_]*)\)?\s*=>\s*frm\.set_df_property\(\s*\2\s*,\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"]\s*,\s*([^)\n]+)\)"""
)
_JS_SET_QUERY_RE = re.compile(
    r"""\bfrm\.set_query\(\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"](?:\s*,\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"])?"""
)
_JS_DB_GET_HEAD_RE = re.compile(
    r"""frappe\.db\.get_(?:doc|value|single_value)\(\s*['"]([^'"]+)['"]"""
)
_JS_CB_PARAM_RE = re.compile(
    r"""(?:then\(\s*\(?([A-Za-z_][A-Za-z0-9_]*)\)?\s*=>|,\s*(?:async\s+)?(?:function\s*\(\s*|\(?\s*)([A-Za-z_][A-Za-z0-9_]*)\s*\)?\s*(?:=>|\{))"""
)
_JS_SET_VAL_RE = re.compile(
    r"""\bfrm\.set_value\(\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"]\s*,\s*([A-Za-z_][A-Za-z0-9_.]*)\)"""
)
_JS_MODEL_SET_VAL_RE = re.compile(
    r"""frappe\.model\.set_value\([^,]+,[^,]+,\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"]\s*,\s*([A-Za-z_][A-Za-z0-9_.]*)\)"""
)
_JS_ROW_ASSIGN_RE = re.compile(
    r"""\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_.]*)\s*;"""
)


class FrappeJsLineageExtractor:
    """Parse JS files with per-block `frappe.ui.form.on` scoping and callback correlation."""

    def __init__(
        self,
        *,
        dep_index: DependencyAppIndex,
        field_type_fn: Any,
        base_prop_fn: Any,
        add_move_fn: Any,
    ) -> None:
        self.dep_index = dep_index
        self._field_type_label = field_type_fn
        self._base_prop_value = base_prop_fn
        self._add_move = add_move_fn

    def extract_file(
        self,
        *,
        text: str,
        rel: str,
        mapped_dts: list[str],
        movements: list[FieldMovement],
        overrides: list[FieldPropertyOverride],
    ) -> None:
        """Extract all field movements and property overrides from one Frappe JS file."""
        from indexer.field_lineage import FieldPropertyOverride

        spans = _find_form_spans(text)
        file_fallback_dt = _pick_file_fallback_dt(spans, mapped_dts)
        if not spans and not file_fallback_dt:
            return

        self._extract_new_doc_carries(
            text=text,
            rel=rel,
            spans=spans,
            fallback_dt=file_fallback_dt,
            movements=movements,
        )
        self._extract_db_get_carries(
            text=text,
            rel=rel,
            spans=spans,
            fallback_dt=file_fallback_dt,
            movements=movements,
        )
        self._extract_df_property_overrides(
            text=text,
            rel=rel,
            spans=spans,
            fallback_dt=file_fallback_dt,
            override_cls=FieldPropertyOverride,
            overrides=overrides,
        )
        self._extract_query_overrides(
            text=text,
            rel=rel,
            spans=spans,
            fallback_dt=file_fallback_dt,
            override_cls=FieldPropertyOverride,
            overrides=overrides,
        )

    def _extract_new_doc_carries(
        self,
        *,
        text: str,
        rel: str,
        spans: list[tuple[int, int, str]],
        fallback_dt: str,
        movements: list[FieldMovement],
    ) -> None:
        for m in _JS_NEW_DOC_HEAD_RE.finditer(text):
            dst_dt = m.group(1).strip()
            owner_dt = _owner_at(m.start(), spans, fallback_dt)
            if not (owner_dt and dst_dt):
                continue
            body_start = m.end() - 1
            body = _balanced_slice(text, body_start, "{", "}")
            base_line = text[: m.start()].count("\n") + 1
            trigger = f"doctype_js['{owner_dt}']"
            dst_meta = self.dep_index.get_doctype(dst_dt)

            excluded_ranges: list[tuple[int, int]] = []
            for cm in _JS_CHILD_LIST_KV_RE.finditer(body):
                table_field = cm.group(1)
                child_body = cm.group(2)
                child_dt = dst_meta.child_tables.get(table_field, "") if dst_meta else ""
                resolved_dst = child_dt or dst_dt
                excluded_ranges.append((cm.start(), cm.end()))
                for kv in _JS_KV_FRM_DOC_RE.finditer(child_body):
                    line = base_line + body[: cm.start() + kv.start()].count("\n")
                    self._add_move(
                        movements,
                        src_dt=owner_dt,
                        sf=kv.group(2),
                        dst_dt=resolved_dst,
                        tf=kv.group(1),
                        mechanism="js_new_doc",
                        trigger=trigger,
                        rel=rel,
                        line=line,
                    )

            for kv in _JS_KV_FRM_DOC_RE.finditer(body):
                if any(s <= kv.start() < e for s, e in excluded_ranges):
                    continue
                line = base_line + body[: kv.start()].count("\n")
                self._add_move(
                    movements,
                    src_dt=owner_dt,
                    sf=kv.group(2),
                    dst_dt=dst_dt,
                    tf=kv.group(1),
                    mechanism="js_new_doc",
                    trigger=trigger,
                    rel=rel,
                    line=line,
                )

    def _extract_db_get_carries(
        self,
        *,
        text: str,
        rel: str,
        spans: list[tuple[int, int, str]],
        fallback_dt: str,
        movements: list[FieldMovement],
    ) -> None:
        matches = list(_JS_DB_GET_HEAD_RE.finditer(text))
        for idx, gm in enumerate(matches):
            src_dt = gm.group(1).strip()
            owner_dt = _owner_at(gm.start(), spans, fallback_dt)
            if not (src_dt and owner_dt) or src_dt == owner_dt:
                continue
            paren_pos = gm.start() + gm.group(0).index("(")
            call_slice = _balanced_slice(text, paren_pos, "(", ")")
            next_get = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            win_start = gm.start()
            win_end = min(next_get, gm.start() + len(call_slice) + 700)
            window = text[win_start:win_end]
            trigger = f"doctype_js['{owner_dt}']"

            cb_vars = {
                g
                for cm in _JS_CB_PARAM_RE.finditer(window)
                for g in cm.groups()
                if g and g not in ("frm", "cdt", "cdn")
            }

            for sm in _JS_SET_VAL_RE.finditer(window):
                tf, rhs = sm.group(1).strip(), sm.group(2).strip()
                if "." not in rhs or rhs.startswith(("frm.", "frappe.")):
                    continue
                sf = rhs.rsplit(".", 1)[-1]
                line = text[: win_start + sm.start()].count("\n") + 1
                self._add_move(
                    movements,
                    src_dt=src_dt,
                    sf=sf,
                    dst_dt=owner_dt,
                    tf=tf,
                    mechanism="js_set_value",
                    trigger=trigger,
                    rel=rel,
                    line=line,
                )

            for sm in _JS_MODEL_SET_VAL_RE.finditer(window):
                tf, rhs = sm.group(1).strip(), sm.group(2).strip()
                if "." not in rhs or rhs.startswith(("frm.", "frappe.")):
                    continue
                sf = rhs.rsplit(".", 1)[-1]
                line = text[: win_start + sm.start()].count("\n") + 1
                self._add_move(
                    movements,
                    src_dt=src_dt,
                    sf=sf,
                    dst_dt=owner_dt,
                    tf=tf,
                    mechanism="js_set_value",
                    trigger=trigger,
                    rel=rel,
                    line=line,
                )

            if cb_vars:
                for rm in _JS_ROW_ASSIGN_RE.finditer(window):
                    lhs_obj, tf, rhs_obj, rhs_tail = rm.groups()
                    if lhs_obj == rhs_obj or rhs_obj not in cb_vars:
                        continue
                    sf = rhs_tail.rsplit(".", 1)[-1]
                    line = text[: win_start + rm.start()].count("\n") + 1
                    self._add_move(
                        movements,
                        src_dt=src_dt,
                        sf=sf,
                        dst_dt=owner_dt,
                        tf=tf,
                        mechanism="js_set_value",
                        trigger=trigger,
                        rel=rel,
                        line=line,
                    )

    def _extract_df_property_overrides(
        self,
        *,
        text: str,
        rel: str,
        spans: list[tuple[int, int, str]],
        fallback_dt: str,
        override_cls: Any,
        overrides: list[FieldPropertyOverride],
    ) -> None:
        const_arrays: dict[str, list[str]] = {}
        for cm in _JS_CONST_ARR_RE.finditer(text):
            const_arrays[cm.group(1)] = _JS_STR_RE.findall(cm.group(2))

        for m in _JS_SET_DF_RE.finditer(text):
            owner_dt = _owner_at(m.start(), spans, fallback_dt)
            if not owner_dt:
                continue
            fn, prop, raw_val = m.group(1), m.group(2), m.group(3).strip()[:64]
            line = text[: m.start()].count("\n") + 1
            overrides.append(
                override_cls(
                    doctype=owner_dt,
                    fieldname=fn,
                    property_name=prop,
                    base_value=self._base_prop_value(owner_dt, fn, prop),
                    override_value=raw_val,
                    source_kind="JS set_df_property",
                    hook_or_trigger=f"doctype_js['{owner_dt}']",
                    file_path=rel,
                    line=line,
                )
            )

        for fm in _JS_FOREACH_DF_RE.finditer(text):
            arr_name, prop, raw_val = fm.group(1), fm.group(3), fm.group(4).strip()[:64]
            owner_dt = _owner_at(fm.start(), spans, fallback_dt)
            fields = const_arrays.get(arr_name, [])
            if not (owner_dt and fields):
                continue
            line = text[: fm.start()].count("\n") + 1
            for fn in fields:
                overrides.append(
                    override_cls(
                        doctype=owner_dt,
                        fieldname=fn,
                        property_name=prop,
                        base_value=self._base_prop_value(owner_dt, fn, prop),
                        override_value=raw_val,
                        source_kind="JS set_df_property",
                        hook_or_trigger=f"doctype_js['{owner_dt}']",
                        file_path=rel,
                        line=line,
                    )
                )

    def _extract_query_overrides(
        self,
        *,
        text: str,
        rel: str,
        spans: list[tuple[int, int, str]],
        fallback_dt: str,
        override_cls: Any,
        overrides: list[FieldPropertyOverride],
    ) -> None:
        for m in _JS_SET_QUERY_RE.finditer(text):
            owner_dt = _owner_at(m.start(), spans, fallback_dt)
            if not owner_dt:
                continue
            fn = m.group(1)
            child_tbl = (m.group(2) or "").strip()
            target_dt = owner_dt
            if child_tbl:
                meta = self.dep_index.get_doctype(owner_dt)
                child_dt = meta.child_tables.get(child_tbl, "") if meta else ""
                if child_dt:
                    target_dt = child_dt
                else:
                    fn = f"{child_tbl}.{fn}"
            line = text[: m.start()].count("\n") + 1
            overrides.append(
                override_cls(
                    doctype=target_dt,
                    fieldname=fn,
                    property_name="query_filter",
                    base_value=self._field_type_label(target_dt, fn),
                    override_value="Dynamic JS Link Filter",
                    source_kind="JS set_query",
                    hook_or_trigger=f"doctype_js['{owner_dt}']",
                    file_path=rel,
                    line=line,
                )
            )


def _find_form_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    for m in _JS_FORM_ON_RE.finditer(text):
        dt = m.group(1).strip()
        if not dt or dt == "*":
            continue
        open_idx = m.end() - 1
        body = _balanced_slice(text, open_idx, "{", "}")
        spans.append((m.start(), open_idx + len(body), dt))
    return spans


def _pick_file_fallback_dt(spans: list[tuple[int, int, str]], mapped_dts: list[str]) -> str:
    non_star_mapped = [d for d in mapped_dts if d and d != "*"]
    if len(non_star_mapped) == 1:
        return non_star_mapped[0]
    unique_span_dts = list(dict.fromkeys(dt for _, _, dt in spans))
    if len(unique_span_dts) == 1:
        return unique_span_dts[0]
    for dt in non_star_mapped:
        if dt in unique_span_dts:
            return dt
    return unique_span_dts[0] if unique_span_dts else ""


def _owner_at(pos: int, spans: list[tuple[int, int, str]], fallback_dt: str) -> str:
    best_dt = ""
    best_len = 10**9
    for start, end, dt in spans:
        if start <= pos <= end and (end - start) < best_len:
            best_dt = dt
            best_len = end - start
    return best_dt or fallback_dt


def _balanced_slice(text: str, open_idx: int, open_ch: str, close_ch: str) -> str:
    if open_idx < 0 or open_idx >= len(text) or text[open_idx] != open_ch:
        return ""
    depth = 0
    in_str: str | None = None
    escaped = False
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ("'", '"', "`"):
            in_str = ch
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[open_idx : idx + 1]
    return text[open_idx:]
