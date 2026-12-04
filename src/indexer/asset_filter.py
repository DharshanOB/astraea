"""Shared detection for built, compiled, and minified frontend assets."""

from __future__ import annotations

import re
from pathlib import Path

_MINIFIED_SUFFIXES: tuple[str, ...] = (
    ".min.js",
    ".min.mjs",
    ".min.cjs",
    ".min.css",
    ".bundle.js",
    ".chunk.js",
    ".d.ts",
    ".js.map",
    ".css.map",
)

# Matches compiled Vite/Rollup/webpack bundles under `<static>/.../assets/...`.
_BUILT_ASSET_DIR_RE = re.compile(
    r"(?:^|/)(?:public|static|dist|build)/(?:[^/]+/)*assets/", re.IGNORECASE
)
_HASHED_BUNDLE_NAME_RE = re.compile(r"-[A-Za-z0-9_-]{8,}\.(?:js|mjs|css)$")


def is_minified_or_built_asset(path: Path, rel_path: str | None = None) -> bool:
    """Return True for compiled/minified frontend bundles that pollute source indexing."""
    name_low = path.name.lower()
    if name_low.endswith(_MINIFIED_SUFFIXES):
        return True

    rel_norm = (rel_path if rel_path is not None else str(path)).replace("\\", "/").lstrip("./")
    if _BUILT_ASSET_DIR_RE.search(rel_norm):
        return True
    if "/assets/" in f"/{rel_norm}" and _HASHED_BUNDLE_NAME_RE.search(path.name):
        return True

    if not name_low.endswith((".js", ".mjs", ".cjs", ".css")):
        return False

    try:
        size = path.stat().st_size
        if size <= 8_192:
            return False
        with path.open("rb") as fh:
            sample = fh.read(4_096).decode("utf-8", errors="ignore")
    except OSError:
        return False

    if not sample:
        return False
    lines = sample.splitlines()
    if len(lines) <= 3:
        return True
    return (len(sample) / len(lines)) > 400.0
