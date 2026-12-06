"""Small TTL cache with optional JSON-file persistence."""

import copy
import hashlib
import json
import threading
import time
from pathlib import Path


def _normalize(value):
    if isinstance(value, str):
        return " ".join(value.casefold().split())
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    if isinstance(value, dict):
        return {
            key: _normalize(val)
            for key, val in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    return value


class Cache:
    def __init__(
        self,
        ttl_seconds: int = 3600,
        max_entries: int = 500,
        path: str | Path | None = None,
    ):
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {}
        self._load()

    @staticmethod
    def make_key(endpoint: str, payload) -> str:
        canonical = json.dumps(
            _normalize(payload),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(f"{endpoint}|{canonical}".encode("utf-8")).hexdigest()
        return digest

    def get(self, key: str):
        with self._lock:
            entry = self._data.get(key)
            if not entry:
                return None
            if entry.get("expires_at", 0) <= time.time():
                self._data.pop(key, None)
                self._save()
                return None
            return copy.deepcopy(entry.get("value"))

    def set(self, key: str, value) -> None:
        with self._lock:
            self._data[key] = {
                "value": copy.deepcopy(value),
                "expires_at": time.time() + self.ttl_seconds,
            }
            if len(self._data) > self.max_entries:
                overflow = len(self._data) - self.max_entries
                oldest = sorted(
                    self._data,
                    key=lambda item: self._data[item].get("expires_at", 0),
                )
                for expired_key in oldest[:overflow]:
                    self._data.pop(expired_key, None)
            self._save()

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._save()

    def stats(self) -> dict:
        with self._lock:
            now = time.time()
            live = [
                entry
                for entry in self._data.values()
                if entry.get("expires_at", 0) > now
            ]
            return {
                "entries": len(live),
                "max_entries": self.max_entries,
                "ttl_seconds": self.ttl_seconds,
            }

    def _load(self) -> None:
        if not self.path or not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        now = time.time()
        self._data = {
            key: entry
            for key, entry in raw.items()
            if isinstance(entry, dict) and entry.get("expires_at", 0) > now
        }

    def _save(self) -> None:
        if not self.path:
            return
        try:
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(
                json.dumps(self._data, ensure_ascii=False),
                encoding="utf-8",
            )
            tmp.replace(self.path)
        except OSError:
            pass
