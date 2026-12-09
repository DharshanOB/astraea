"""Pure vector SVG renderer for SwimlaneBoard matching clean executive swimlane style."""

from __future__ import annotations

import html
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from indexer.swimlane_flow import SwimlaneBoard, SwimlaneNode

_HEADER_H = 72
_TAB_W = 58
_PAD_LEFT = 54
_PAD_RIGHT = 52
_CARD_W = 196
_CARD_H = 74
_DIAMOND_W = 176
_DIAMOND_H = 108

_SVG_ICONS: dict[str, str] = {
    "basket": (
        '<path d="M5 10h14l-1.6 8H6.6L5 10zm3.5-4L6.5 10m9-4l2 4M9.5 13v3m5-3v3" '
        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        'stroke-linejoin="round" fill="none"/>'
    ),
    "box": (
        '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3zm0 9l8-4.5M12 12v9M12 12L4 7.5" '
        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        'stroke-linejoin="round" fill="none"/>'
    ),
    "search": (
        '<circle cx="10.5" cy="10.5" r="5.5" stroke="currentColor" '
        'stroke-width="1.9" fill="none"/>'
        '<path d="M15 15l4.5 4.5" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round"/>'
    ),
    "cart_q": (
        '<path d="M6 7h12l-1.5 6.5H8L6 5H4" stroke="currentColor" stroke-width="1.7" '
        'stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
        '<circle cx="9" cy="17" r="1.2" fill="currentColor"/>'
        '<circle cx="15.5" cy="17" r="1.2" fill="currentColor"/>'
    ),
    "card": (
        '<rect x="3.5" y="6" width="17" height="12" rx="2" stroke="currentColor" '
        'stroke-width="1.8" fill="none"/>'
        '<path d="M3.5 10h17M7 14.5h4" stroke="currentColor" stroke-width="1.8" '
        'stroke-linecap="round"/>'
    ),
    "cash": (
        '<rect x="3.5" y="6.5" width="17" height="11" rx="2" stroke="currentColor" '
        'stroke-width="1.8" fill="none"/>'
        '<circle cx="12" cy="12" r="2.5" stroke="currentColor" '
        'stroke-width="1.7" fill="none"/>'
    ),
    "truck": (
        '<path d="M3 7h11v8H3V7zm11 3h3.5l2.5 3v2h-6v-5z" stroke="currentColor" '
        'stroke-width="1.8" stroke-linejoin="round" fill="none"/>'
        '<circle cx="7" cy="16.5" r="1.8" stroke="currentColor" '
        'stroke-width="1.7" fill="none"/>'
        '<circle cx="17" cy="16.5" r="1.8" stroke="currentColor" '
        'stroke-width="1.7" fill="none"/>'
    ),
    "check": (
        '<circle cx="12" cy="12" r="8.5" fill="currentColor"/>'
        '<path d="M8.5 12.3l2.3 2.4 4.8-5" stroke="#FFFFFF" stroke-width="2.1" '
        'stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
    ),
    "cancel": (
        '<circle cx="12" cy="12" r="8.5" stroke="currentColor" '
        'stroke-width="1.9" fill="none"/>'
        '<path d="M9.2 9.2l5.6 5.6m0-5.6l-5.6 5.6" stroke="currentColor" '
        'stroke-width="1.9" stroke-linecap="round"/>'
    ),
    "headset": (
        '<path d="M5 13v-1a7 7 0 0114 0v1m-14 0a2 2 0 002 2h1v-4H7a2 2 0 00-2 2z'
        'm14 0a2 2 0 01-2 2h-1v-4h1a2 2 0 012 2z" '
        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        'stroke-linejoin="round" fill="none"/>'
    ),
    "doc": (
        '<path d="M6 3.5h8l4 4V20.5H6V3.5z" stroke="currentColor" stroke-width="1.8" '
        'stroke-linejoin="round" fill="none"/>'
        '<path d="M14 3.5v4h4M9 12h6M9 15.5h4.5" stroke="currentColor" '
        'stroke-width="1.7" stroke-linecap="round"/>'
    ),
    "user": (
        '<circle cx="12" cy="8.5" r="3.3" stroke="currentColor" '
        'stroke-width="1.8" fill="none"/>'
        '<path d="M5.5 19c.6-3.2 3.2-5 6.5-5s5.9 1.8 6.5 5" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" fill="none"/>'
    ),
    "gear": (
        '<circle cx="12" cy="12" r="3.2" stroke="currentColor" '
        'stroke-width="1.8" fill="none"/>'
        '<path d="M12 4v2.2M12 17.8V20M4 12h2.2M17.8 12H20M6.3 6.3l1.6 1.6'
        'M16.1 16.1l1.6 1.6M17.7 6.3l-1.6 1.6M7.9 16.1l-1.6 1.6" '
        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>'
    ),
}


def render_swimlane_svg(
    board: SwimlaneBoard,
    *,
    theme: str = "light",
    technical_labels: bool = False,
    compact: bool = False,
) -> str:
    """Render a standalone, crisp vector SVG swimlane diagram with orthogonal routing."""
    if not board.nodes or not board.lanes:
        return ""
    is_navy = theme == "navy"
    lane_h = 142 if compact else 160
    col_w = 248 if compact else 270
    canvas_bg = "#082038" if is_navy else "#F8FAFC"
    lane_even = "#1A3653" if is_navy else "#FFFFFF"
    lane_odd = "#203F5E" if is_navy else "#F1F5F9"
    lane_sep = "#082038" if is_navy else "#CBD5E1"
    title_fg = "#FFFFFF" if is_navy else "#0F172A"
    sub_fg = "#CBD5E1" if is_navy else "#475569"
    wire_col = "#FFFFFF" if is_navy else "#1E293B"

    max_col = max(n.col for n in board.nodes)
    lane_idx = {ln.id: idx for idx, ln in enumerate(board.lanes)}
    occupied = {(lane_idx.get(n.lane_id, 0), n.col) for n in board.nodes}
    inner_w = _TAB_W + _PAD_LEFT + (max_col + 1) * col_w + _PAD_RIGHT
    total_w = max(960, inner_w + 56)
    board_x = 28
    board_y = _HEADER_H
    board_w = total_w - 56
    board_h = len(board.lanes) * lane_h
    total_h = board_y + board_h + 32

    def _center(node: SwimlaneNode) -> tuple[float, float]:
        r = lane_idx.get(node.lane_id, 0)
        cx = board_x + _TAB_W + _PAD_LEFT + node.col * col_w + col_w * 0.42
        cy = board_y + r * lane_h + lane_h * 0.5
        return cx, cy

    node_map = {n.id: n for n in board.nodes}
    lane_map = {ln.id: ln for ln in board.lanes}
    font_stack = "ui-sans-serif, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif"
    lx_base = total_w - 392
    legend_svg = (
        f'<g transform="translate({lx_base},22)">'
        '<rect x="0" y="0" width="14" height="14" rx="3" fill="#DBEAFE" '
        'stroke="#38BDF8" stroke-width="2"/>'
        f'<text x="20" y="11" fill="{sub_fg}" font-size="11" font-weight="600">Original App</text>'
        '<rect x="108" y="0" width="14" height="14" rx="3" fill="#FEF3C7" '
        'stroke="#FACC15" stroke-width="2.5"/>'
        '<circle cx="115" cy="7" r="2.5" fill="#0B2545"/>'
        f'<text x="128" y="11" fill="{sub_fg}" font-size="11" '
        'font-weight="600">+ Custom Overlay</text>'
        '<rect x="242" y="0" width="14" height="14" rx="3" fill="#DCFCE7" '
        'stroke="#22C55E" stroke-width="2" stroke-dasharray="3,2"/>'
        f'<text x="262" y="11" fill="{sub_fg}" font-size="11" font-weight="600">Custom Only</text>'
        "</g>"
    )
    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w} {total_h}" '
        f'width="{total_w}" height="{total_h}" role="img" '
        f'aria-label="{html.escape(board.title)}" style="font-family: {font_stack};">',
        "<defs>",
        f'<marker id="sw-arr-{html.escape(board.id)}" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M1 1.5L8.5 5L1 8.5Z" fill="{wire_col}"/></marker>',
        "</defs>",
        f'<rect width="{total_w}" height="{total_h}" fill="{canvas_bg}"/>',
        f'<text x="{board_x + 8}" y="38" fill="{title_fg}" font-size="22" font-weight="700" '
        f'letter-spacing="-0.01em">{html.escape(board.title)}</text>',
        f'<text x="{board_x + 8}" y="57" fill="{sub_fg}" font-size="12" font-weight="500">'
        f"{html.escape(board.subtitle)}</text>",
        legend_svg,
    ]

    # 1) Horizontal Swimlane Bands + Left Colored Vertical Tabs
    for idx, ln in enumerate(board.lanes):
        ly = board_y + idx * lane_h
        band_fill = lane_even if idx % 2 == 0 else lane_odd
        out.append(
            f'<rect x="{board_x + _TAB_W}" y="{ly}" width="{board_w - _TAB_W}" '
            f'height="{lane_h - 3}" fill="{band_fill}" stroke="{lane_sep}" stroke-width="1"/>'
        )
        out.append(
            f'<rect x="{board_x}" y="{ly}" width="{_TAB_W}" height="{lane_h - 3}" '
            f'rx="8" fill="{ln.accent}"/>'
        )
        out.append(
            f'<rect x="{board_x + _TAB_W - 8}" y="{ly}" width="8" height="{lane_h - 3}" '
            f'fill="{ln.accent}"/>'
        )
        tx = board_x + _TAB_W * 0.5 + 5
        ty = ly + (lane_h - 3) * 0.5
        out.append(
            f'<text x="{tx}" y="{ty}" fill="#082038" font-size="14" font-weight="800" '
            f'letter-spacing="0.08em" text-anchor="middle" transform="rotate(-90 {tx} {ty})">'
            f"{html.escape(ln.label)}</text>"
        )

    # 2) Obstacle-Aware Orthogonal Connector Wires + YES/NO Pills
    marker_url = f"url(#sw-arr-{html.escape(board.id)})"
    pills_svg: list[str] = []
    used_ports: set[tuple[str, str]] = set()
    for edge in board.edges:
        s_node = node_map.get(edge.src)
        t_node = node_map.get(edge.dst)
        if not s_node or not t_node:
            continue
        pts, pill_xy = _route_orthogonal(
            s_node, t_node, _center, lane_idx, occupied, used_ports
        )
        d_str = _rounded_polyline_path(pts, radius=8.0)
        out.append(
            f'<path d="{d_str}" fill="none" stroke="{wire_col}" stroke-width="2.2" '
            f'stroke-linecap="round" stroke-linejoin="round" marker-end="{marker_url}"/>'
        )
        if edge.label and pill_xy is not None:
            px, py = pill_xy
            pw = max(46, len(edge.label) * 8 + 20)
            pills_svg.append(
                f'<g transform="translate({px:.1f},{py:.1f})">'
                f'<rect x="{-pw / 2:.1f}" y="-12" width="{pw:.1f}" height="24" rx="12" '
                f'fill="#FFFFFF" stroke="{lane_sep}" stroke-width="1.2"/>'
                f'<text x="0" y="4" fill="#0F172A" font-size="11" font-weight="800" '
                f'text-anchor="middle" letter-spacing="0.04em">'
                f"{html.escape(edge.label)}</text></g>"
            )
    out.extend(pills_svg)

    # 3) Step Cards & Decision Diamonds
    for node in board.nodes:
        cx, cy = _center(node)
        ln = lane_map[node.lane_id]
        disp = node.tech_label if (technical_labels and node.tech_label) else node.label
        sub = node.label if technical_labels else (node.sub_doctype or node.doctype)
        out.append(_render_node_svg(node, cx, cy, ln.accent, ln.card_bg, disp, sub))

    out.append("</svg>")
    return "\n".join(out)


def _half_extents(node: SwimlaneNode) -> tuple[float, float]:
    if node.kind == "decision":
        return _DIAMOND_W * 0.5, _DIAMOND_H * 0.5
    return _CARD_W * 0.5, _CARD_H * 0.5


def _range_inclusive(a: int, b: int) -> range:
    return range(min(a, b), max(a, b) + 1)


def _route_orthogonal(
    s: SwimlaneNode,
    t: SwimlaneNode,
    center_fn: Callable[[SwimlaneNode], tuple[float, float]],
    lane_idx: dict[str, int],
    occupied: set[tuple[int, int]],
    used_ports: set[tuple[str, str]],
) -> tuple[list[tuple[float, float]], tuple[float, float] | None]:
    sx, sy = center_fn(s)
    tx, ty = center_fn(t)
    shw, shh = _half_extents(s)
    thw, thh = _half_extents(t)
    rs, cs = lane_idx.get(s.lane_id, 0), s.col
    rt, ct = lane_idx.get(t.lane_id, 0), t.col

    if rs == rt:
        dir_x = 1.0 if tx >= sx else -1.0
        used_ports.add((s.id, "R" if dir_x > 0 else "L"))
        used_ports.add((t.id, "L" if dir_x > 0 else "R"))
        p0 = (sx + dir_x * shw, sy)
        p1 = (tx - dir_x * (thw + 4), ty)
        return [p0, p1], ((p0[0] + p1[0]) * 0.5, sy)

    if cs == ct:
        dir_y = 1.0 if ty >= sy else -1.0
        used_ports.add((s.id, "B" if dir_y > 0 else "T"))
        used_ports.add((t.id, "T" if dir_y > 0 else "B"))
        p0 = (sx, sy + dir_y * shh)
        p1 = (tx, ty - dir_y * (thh + 4))
        return [p0, p1], (sx, (p0[1] + p1[1]) * 0.5)

    dir_x = 1.0 if tx > sx else -1.0
    dir_y = 1.0 if ty > sy else -1.0
    v_port = "B" if dir_y > 0 else "T"
    h_port = "R" if dir_x > 0 else "L"
    t_h_in = "L" if dir_x > 0 else "R"
    t_v_in = "T" if dir_y > 0 else "B"

    v_cells = {(r, cs) for r in _range_inclusive(rs, rt)} | {
        (rt, c) for c in _range_inclusive(cs, ct)
    }
    v_cells -= {(rs, cs), (rt, ct)}
    v_clear = (
        not (v_cells & occupied)
        and (s.id, v_port) not in used_ports
        and (t.id, t_h_in) not in used_ports
    )

    h_cells = {(rs, c) for c in _range_inclusive(cs, ct)} | {
        (r, ct) for r in _range_inclusive(rs, rt)
    }
    h_cells -= {(rs, cs), (rt, ct)}
    h_clear = (
        not (h_cells & occupied)
        and (s.id, h_port) not in used_ports
        and (t.id, t_v_in) not in used_ports
    )

    prefer_v = s.kind == "decision" or t.kind == "decision"
    use_v_first = (v_clear or not h_clear) if prefer_v else (not h_clear and v_clear)
    if use_v_first:
        used_ports.add((s.id, v_port))
        used_ports.add((t.id, t_h_in))
        p0 = (sx, sy + dir_y * shh)
        p_turn = (sx, ty)
        p1 = (tx - dir_x * (thw + 4), ty)
        pill_y = p0[1] + dir_y * min(42.0, abs(p_turn[1] - p0[1]) * 0.5)
        return [p0, p_turn, p1], (sx, pill_y)

    used_ports.add((s.id, h_port))
    used_ports.add((t.id, t_v_in))
    p0 = (sx + dir_x * shw, sy)
    p_turn = (tx, sy)
    p1 = (tx, ty - dir_y * (thh + 4))
    return [p0, p_turn, p1], ((p0[0] + p_turn[0]) * 0.5, sy)


def _rounded_polyline_path(pts: list[tuple[float, float]], radius: float = 8.0) -> str:
    if len(pts) < 2:
        return ""
    if len(pts) == 2:
        return f"M {pts[0][0]:.1f} {pts[0][1]:.1f} L {pts[1][0]:.1f} {pts[1][1]:.1f}"
    cmds = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"]
    for i in range(1, len(pts) - 1):
        x0, y0 = pts[i - 1]
        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]
        dx1, dy1 = x1 - x0, y1 - y0
        dx2, dy2 = x2 - x1, y2 - y1
        len1 = max(1.0, (dx1 * dx1 + dy1 * dy1) ** 0.5)
        len2 = max(1.0, (dx2 * dx2 + dy2 * dy2) ** 0.5)
        r = min(radius, len1 * 0.45, len2 * 0.45)
        bx, by = x1 - (dx1 / len1) * r, y1 - (dy1 / len1) * r
        ax, ay = x1 + (dx2 / len2) * r, y1 + (dy2 / len2) * r
        cmds.append(f"L {bx:.1f} {by:.1f} Q {x1:.1f} {y1:.1f} {ax:.1f} {ay:.1f}")
    cmds.append(f"L {pts[-1][0]:.1f} {pts[-1][1]:.1f}")
    return " ".join(cmds)


def _wrap_two_lines(text: str, max_chars: int = 16) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        if len(cur) + 1 + len(w) <= max_chars:
            cur = f"{cur} {w}"
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    if len(lines) > 2:
        return [lines[0], " ".join(lines[1:])[: max_chars + 2].rstrip() + "…"]
    return lines


def _render_node_svg(
    node: SwimlaneNode,
    cx: float,
    cy: float,
    accent: str,
    card_bg: str,
    title: str,
    sub: str,
) -> str:
    ink = "#0B2545"
    icon_markup = _SVG_ICONS.get(node.icon, _SVG_ICONS["box"])
    attr_dt = f' data-doctype="{html.escape(node.doctype)}"' if node.doctype else ""
    attr_id = f'data-swim-node="{html.escape(node.id)}"{attr_dt}'
    origin = getattr(node, "origin", "original") or "original"
    origin_tag = getattr(node, "origin_tag", "") or ""
    dash_attr = ' stroke-dasharray="6,3"' if origin == "custom" else ""
    stroke_col = "#E11D48" if origin == "blocked" else accent
    fill_col = "#FFE4E6" if origin == "blocked" else card_bg

    if node.kind == "decision":
        hw, hh = _DIAMOND_W * 0.5, _DIAMOND_H * 0.5
        pts = (
            f"{cx:.1f},{cy - hh:.1f} {cx + hw:.1f},{cy:.1f} "
            f"{cx:.1f},{cy + hh:.1f} {cx - hw:.1f},{cy:.1f}"
        )
        lines = _wrap_two_lines(title, 15)
        ty0 = cy + (3 if len(lines) == 1 else -3)
        txt_svg = "".join(
            f'<text x="{cx:.1f}" y="{ty0 + i * 14:.1f}" fill="{ink}" font-size="11.5" '
            f'font-weight="700" text-anchor="middle">{html.escape(line)}</text>'
            for i, line in enumerate(lines)
        )
        tag_svg = ""
        if origin_tag and origin in ("custom", "blocked", "extended"):
            short_t = origin_tag[:18]
            t_col = "#9F1239" if origin == "blocked" else "#0F172A"
            tag_svg = (
                f'<text x="{cx:.1f}" y="{ty0 + len(lines) * 14 + 3:.1f}" fill="{t_col}" '
                f'font-size="8.5" font-weight="700" text-anchor="middle">'
                f"{html.escape(short_t)}</text>"
            )
        return (
            f'<g class="swim-node is-decision" {attr_id} style="cursor:pointer;">'
            f'<polygon points="{pts}" fill="{fill_col}" stroke="{stroke_col}" '
            f'stroke-width="2.6"{dash_attr}/>'
            f'<g transform="translate({cx - 11:.1f},{cy - 35:.1f}) scale(0.92)" '
            f'style="color:{ink};">{icon_markup}</g>'
            f"{txt_svg}{tag_svg}</g>"
        )

    rx = "3" if node.kind in ("start", "finish") else "13"
    x0, y0 = cx - _CARD_W * 0.5, cy - _CARD_H * 0.5
    lines = _wrap_two_lines(title, 16)
    ty0 = cy - (5 if len(lines) == 2 else -1) - (6 if sub else 0)
    txt_svg = "".join(
        f'<text x="{x0 + 52:.1f}" y="{ty0 + i * 14:.1f}" fill="{ink}" font-size="12" '
        f'font-weight="700">{html.escape(line)}</text>'
        for i, line in enumerate(lines)
    )
    sub_svg = ""
    if sub and sub != title:
        short_sub = sub[:24] + ("…" if len(sub) > 24 else "")
        sub_y = ty0 + len(lines) * 14 + 1
        sub_svg = (
            f'<text x="{x0 + 52:.1f}" y="{sub_y:.1f}" fill="#334155" font-size="9.5" '
            f'font-weight="600">{html.escape(short_sub)}</text>'
        )
    tag_svg = ""
    if origin_tag and node.kind not in ("finish",):
        pill_bg = (
            "#DCFCE7"
            if origin == "custom"
            else ("#FFFFFF" if origin == "extended" else "#F1F5F9")
        )
        pill_ink = (
            "#14532D"
            if origin == "custom"
            else ("#0C4A6E" if origin == "extended" else "#334155")
        )
        short_o = origin_tag[:26]
        pw = max(48, len(short_o) * 4.7 + 14)
        px = x0 + _CARD_W - pw - 6
        py = y0 + _CARD_H - 13
        tag_svg = (
            f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="15" rx="7.5" '
            f'fill="{pill_bg}" stroke="{stroke_col}" stroke-width="1"/>'
            f'<text x="{px + pw * 0.5:.1f}" y="{py + 10.5:.1f}" fill="{pill_ink}" '
            f'font-size="8" font-weight="800" text-anchor="middle">{html.escape(short_o)}</text>'
        )
    return (
        f'<g class="swim-node is-card" {attr_id} style="cursor:pointer;">'
        f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{_CARD_W}" height="{_CARD_H}" rx="{rx}" '
        f'fill="{fill_col}" stroke="{stroke_col}" stroke-width="2.6"{dash_attr}/>'
        f'<g transform="translate({x0 + 11:.1f},{cy - 16.5:.1f}) scale(1.36)" '
        f'style="color:{ink};">{icon_markup}</g>'
        f"{txt_svg}{sub_svg}{tag_svg}</g>"
    )
