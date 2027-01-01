"""Screenshot evidence for consult runs."""
from __future__ import annotations

import hashlib
from pathlib import Path

from ..private_fs import atomic_write_bytes


def save_png(tab, path: Path | str) -> dict:
    """Capture the tab viewport to ``path``; return size/sha256 for the run manifest."""
    p = Path(path)
    data = tab.screenshot_png()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("screenshot is not a PNG")
    atomic_write_bytes(p, data, mkdir=True)
    return {"path": str(p), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
