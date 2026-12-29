"""
API-key authentication shared by the REST and gRPC front doors.

Keys come from ``API_KEYS`` (comma-separated). Each entry is one of

    <key>                      anonymous label derived from the key
    <name>:<key>               named client  (name = letters/digits/._-)
    sha256:<hexdigest>         key stored hashed
    <name>:sha256:<hexdigest>  named client, key stored hashed

Generate a key and its hash with::

    python -c "import secrets,hashlib; k=secrets.token_urlsafe(32); print(k, hashlib.sha256(k.encode()).hexdigest())"

Comparison is constant-time against every configured key (no early exit), and
only SHA-256 digests are kept in memory.
"""
from __future__ import annotations

import hashlib
import hmac
import re
from typing import Dict, Iterable, Mapping, Optional

_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _digest(key: str) -> bytes:
    return hashlib.sha256(key.encode("utf-8")).digest()


class ApiKeyAuthenticator:
    def __init__(self, entries: Iterable[str]):
        # client name -> sha256 digest of its key
        self._clients: Dict[str, bytes] = {}
        for entry in entries:
            entry = entry.strip()
            if not entry:
                continue
            name, secret = self._split(entry)
            if secret.lower().startswith("sha256:"):
                hex_digest = secret[7:]
                if not _HEX64_RE.match(hex_digest):
                    raise ValueError("API_KEYS: 'sha256:' entries need a 64-char hex digest")
                digest = bytes.fromhex(hex_digest)
            else:
                digest = _digest(secret)
            name = name or f"key-{digest.hex()[:8]}"
            self._clients[name] = digest

    @staticmethod
    def _split(entry: str) -> tuple[Optional[str], str]:
        if entry.lower().startswith("sha256:"):
            return None, entry
        head, sep, tail = entry.partition(":")
        if sep and tail and _NAME_RE.match(head):
            return head, tail
        return None, entry

    @property
    def configured(self) -> bool:
        return bool(self._clients)

    def authenticate(self, presented: Optional[str]) -> Optional[str]:
        """Return the client name for a valid key, else None."""
        if not presented:
            return None
        presented_digest = _digest(presented)
        matched: Optional[str] = None
        for name, digest in self._clients.items():  # no early exit on purpose
            if hmac.compare_digest(presented_digest, digest):
                matched = name
        return matched


def extract_api_key(headers: Mapping[str, str]) -> Optional[str]:
    """Pull a key from `X-API-Key` or `Authorization: Bearer <key>` (case-insensitive)."""
    lowered = {k.lower(): v for k, v in headers.items()}
    key = lowered.get("x-api-key")
    if key:
        return key.strip()
    auth = lowered.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    return None
