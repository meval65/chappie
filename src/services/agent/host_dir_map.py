from __future__ import annotations

import os
import time
import logging
from typing import List, Optional, Tuple

from src.config_parts.paths import AI_WORKSPACE_DIR

logger = logging.getLogger(__name__)

_DEFAULT_SCAN_ROOTS: List[str] = [
    AI_WORKSPACE_DIR,
]

_SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".venv", "venv",
    ".cache", ".tmp", "temp", "tmp",
}

_MAX_DEPTH = 4
_MAX_ENTRIES = 100
_SCAN_TIMEOUT_SEC = 8.0 


def _should_skip(name: str) -> bool:
    return name.lower() in _SKIP_DIRS or name.startswith(".")


def get_cached_map(roots: Optional[List[str]] = None) -> str:
    scan_roots = [r for r in (roots or _DEFAULT_SCAN_ROOTS) if os.path.isdir(r)]
    if not scan_roots:
        return ""

    lines: List[str] = []
    deadline = time.monotonic() + _SCAN_TIMEOUT_SEC
    stack: List[Tuple[str, int, str, bool]] = []

    for root in scan_roots:
        lines.append(f"{os.path.basename(root)}/")
        try:
            entries = sorted(
                os.scandir(root),
                key=lambda e: (not e.is_dir(follow_symlinks=False), e.name.lower())
            )
        except Exception:
            continue

        for entry in reversed(entries):
            stack.append((entry.path, 1, entry.name, entry.is_dir(follow_symlinks=False)))

        while stack:
            if len(lines) >= _MAX_ENTRIES or time.monotonic() > deadline:
                break

            path, depth, name, is_dir = stack.pop()
            if _should_skip(name):
                continue

            indent = "  " * depth
            if is_dir:
                lines.append(f"{indent}{name}/")
                if depth < _MAX_DEPTH:
                    try:
                        sub_entries = sorted(
                            os.scandir(path),
                            key=lambda e: (not e.is_dir(follow_symlinks=False), e.name.lower())
                        )
                        for entry in reversed(sub_entries):
                            stack.append((entry.path, depth + 1, entry.name, entry.is_dir(follow_symlinks=False)))
                    except Exception:
                        pass
            else:
                lines.append(f"{indent}{name}")

    if len(lines) >= _MAX_ENTRIES:
        lines.append("  ... (batas entri tercapai)")
    elif time.monotonic() > deadline:
        lines.append("  ... (scan timeout)")

    if not lines:
        return ""

    return "[Workspace Directory Map]\n" + "\n".join(lines)
