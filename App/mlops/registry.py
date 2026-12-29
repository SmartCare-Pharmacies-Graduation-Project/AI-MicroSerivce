"""
Model registry — the answer to "which exact model files is this build running?".

`models/registry.yaml` lists every model the service loads, with a version, a
pinned SHA-256 for file-based models and a pinned revision for models pulled
from the Hugging Face Hub. This module reads that manifest and can:

* verify the files on disk against their pinned hashes (CI gate, boot check);
* describe the running models (GET /api/v1/models, Prometheus build info).

Why it matters here: the intent classifier is a scikit-learn *pickle* and the
YOLO/DDI weights are PyTorch checkpoints. Loading a pickle executes code, so a
tampered or silently-swapped file is a real risk; a pinned hash turns "trust
the file" into "trust the commit that pinned the hash".

Statuses returned by `verify()`:
    ok         file present, hash matches
    mismatch   file present, hash differs from the pinned value        (FAIL)
    missing    file absent                                   (FAIL if required)
    unpinned   file present but the manifest has no hash yet           (warn)
    remote     Hub model — nothing on disk to hash; revision is reported
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CHUNK = 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


class ModelIntegrityError(RuntimeError):
    """A required model file is missing or does not match its pinned hash."""


@dataclass
class ModelEntry:
    name: str
    kind: str
    version: str = "unversioned"
    description: str = ""
    path: Optional[str] = None
    sha256: Optional[str] = None
    source: Optional[str] = None
    revision: Optional[str] = None
    required: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VerifyResult:
    name: str
    status: str
    required: bool
    expected: Optional[str] = None
    actual: Optional[str] = None
    detail: str = ""

    @property
    def ok(self) -> bool:
        if self.status in ("ok", "remote", "unpinned"):
            return True
        return self.status == "missing" and not self.required

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name, "status": self.status, "required": self.required,
            "ok": self.ok, "detail": self.detail,
        }


class ModelRegistry:
    def __init__(self, entries: List[ModelEntry], root: Path = PROJECT_ROOT):
        self.root = Path(root)
        self.entries: Dict[str, ModelEntry] = {e.name: e for e in entries}

    # ── loading ──────────────────────────────────────────────────────────────
    @classmethod
    def from_file(cls, path: Path | str, root: Path | str = PROJECT_ROOT) -> "ModelRegistry":
        path = Path(path)
        if not path.is_absolute():
            path = Path(root) / path
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

        entries = []
        for name, spec in (raw.get("models") or {}).items():
            spec = dict(spec or {})
            known = {k: spec.pop(k) for k in list(spec) if k in ModelEntry.__dataclass_fields__}
            # YAML turns an unquoted all-digit hash into an int (dropping leading
            # zeros), which would silently disable the check. Always treat as text.
            if known.get("sha256") is not None:
                known["sha256"] = str(known["sha256"]).zfill(64) if isinstance(known["sha256"], int) else str(known["sha256"])
            if known.get("revision") is not None:
                known["revision"] = str(known["revision"])
            entries.append(ModelEntry(name=name, metadata=spec, **known))
        return cls(entries, Path(root))

    # ── verification ─────────────────────────────────────────────────────────
    def verify(self, name: str) -> VerifyResult:
        entry = self.entries[name]
        if not entry.path:
            return VerifyResult(
                name, "remote", entry.required,
                detail=f"{entry.source}@{entry.revision or 'main'}"
                + ("" if entry.revision and entry.revision != "main" else " (revision not pinned)"),
            )

        file_path = self.root / entry.path
        if not file_path.is_file():
            return VerifyResult(name, "missing", entry.required, entry.sha256, None, f"{entry.path} not found")

        actual = sha256_file(file_path)
        if not entry.sha256:
            return VerifyResult(name, "unpinned", entry.required, None, actual,
                                f"no sha256 pinned; current file hashes to {actual}")
        if actual.lower() != entry.sha256.lower():
            return VerifyResult(name, "mismatch", entry.required, entry.sha256, actual,
                                f"{entry.path} hash differs from the pinned value")
        return VerifyResult(name, "ok", entry.required, entry.sha256, actual)

    def verify_all(self) -> List[VerifyResult]:
        return [self.verify(n) for n in self.entries]

    def verify_or_raise(self, name: str) -> VerifyResult:
        result = self.verify(name)
        if result.status == "mismatch" or (result.status == "missing" and result.required):
            raise ModelIntegrityError(f"Model '{name}': {result.detail}")
        return result

    # ── reporting ────────────────────────────────────────────────────────────
    def describe(self, verify: bool = False) -> List[Dict[str, Any]]:
        out = []
        for name, e in self.entries.items():
            row: Dict[str, Any] = {
                "name": name, "kind": e.kind, "version": e.version,
                "description": e.description, "required": e.required,
                "source": e.source, "revision": e.revision, "path": e.path,
                "sha256": e.sha256, "metadata": e.metadata,
            }
            if verify:
                row["integrity"] = self.verify(name).as_dict()
            out.append(row)
        return out


_default: Optional[ModelRegistry] = None


def get_registry(path: Optional[str] = None) -> ModelRegistry:
    """Process-wide registry for the configured manifest path."""
    global _default
    if path is not None:
        return ModelRegistry.from_file(path)
    if _default is None:
        from App.config.base import BaseConfig

        _default = ModelRegistry.from_file(BaseConfig.MODEL_REGISTRY_PATH)
    return _default
