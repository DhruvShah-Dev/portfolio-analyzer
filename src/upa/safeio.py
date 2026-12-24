"""Integrity-checked model files.

joblib/pickle files can run arbitrary code when loaded, so a tampered or swapped model file would be code
execution on this machine. Every file we write gets a SHA-256 sidecar; every load re-checks it and refuses on mismatch.
Files with no sidecar (made before this check existed) are trusted once and stamped, with a warning.
"""
from __future__ import annotations

import hashlib
import hmac
import warnings
from pathlib import Path

import joblib


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _side(path: Path) -> Path:
    return path.with_name(path.name + ".sha256")


def stamp(path) -> str:
    path = Path(path)
    d = _digest(path)
    _side(path).write_text(d)
    return d


def dump(obj, path, **kw) -> None:
    path = Path(path)
    joblib.dump(obj, path, **kw)
    stamp(path)


def verify(path) -> None:
    path = Path(path)
    side = _side(path)
    if not side.exists():
        warnings.warn(f"{path.name} has no checksum; trusting it once and stamping it.")
        stamp(path)
        return
    if not hmac.compare_digest(side.read_text().strip(), _digest(path)):
        raise RuntimeError(f"{path.name} does not match its checksum. Refusing to load it. "
                           f"If you changed it on purpose, delete {side.name} and retrain.")


def load(path, **kw):
    verify(path)
    return joblib.load(path, **kw)
