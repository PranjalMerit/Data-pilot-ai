"""Automated TTL-based cleanup for temporary uploaded dataset directories."""

import os
import shutil
import stat
import time
from pathlib import Path
from typing import List


def _force_remove_readonly(func, path, _exc_info) -> None:
    """Handle read-only raw dataset files during directory removal."""
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    func(path)


def cleanup_expired_uploads(upload_root: Path, ttl_hours: float = 24.0) -> List[str]:
    """Delete per-job upload directories older than `ttl_hours` and return removed paths."""
    root = Path(upload_root)
    if not root.exists():
        return []

    cutoff = time.time() - (ttl_hours * 3600.0)
    removed: List[str] = []

    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        if entry.stat().st_mtime < cutoff:
            shutil.rmtree(entry, onerror=_force_remove_readonly)
            removed.append(str(entry))

    return removed
