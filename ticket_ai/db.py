
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

COLLECTIONS = ("developers", "projects", "tickets", "assignments", "analyses", "benchmarks")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JsonDatabase:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._data: dict[str, Any] = self._empty()
        if self.path.exists():
            self.load()

    # ------------------------------------------------------------------ io
    @staticmethod
    def _empty() -> dict[str, Any]:
        data: dict[str, Any] = {
            "meta": {
                "schema_version": 1,
                "created_at": utc_now(),
                "description": "Ticket database for the concurrent pipeline",
            }
        }
        data.update({name: [] for name in COLLECTIONS})
        return data

    def load(self) -> None:
        with self._lock:
            with open(self.path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            for name in COLLECTIONS:          # tolerate older / partial files
                loaded.setdefault(name, [])
            loaded.setdefault("meta", {})
            self._data = loaded

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._data["meta"]["updated_at"] = utc_now()
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self._data, fh, indent=2, ensure_ascii=False)
            os.replace(tmp, self.path)

    # ---------------------------------------------------------------- reads
    def all(self, collection: str) -> list[dict]:
        self._check(collection)
        with self._lock:
            return list(self._data[collection])

    def get(self, collection: str, doc_id: Any, key: str = "id") -> dict | None:
        self._check(collection)
        with self._lock:
            for doc in self._data[collection]:
                if doc.get(key) == doc_id:
                    return doc
        return None

    def count(self, collection: str) -> int:
        self._check(collection)
        with self._lock:
            return len(self._data[collection])

    # --------------------------------------------------------------- writes
    def replace(self, collection: str, docs: Iterable[dict]) -> None:
        self._check(collection)
        with self._lock:
            self._data[collection] = list(docs)

    def upsert_many(self, collection: str, docs: Iterable[dict], key: str = "id") -> int:
        """Insert new documents or overwrite the ones with the same ``key``."""
        self._check(collection)
        with self._lock:
            index = {doc[key]: doc for doc in self._data[collection]}
            n = 0
            for doc in docs:
                index[doc[key]] = doc
                n += 1
            self._data[collection] = list(index.values())
            return n

    def update(self, collection: str, doc_id: Any, fn, key: str = "id") -> dict | None:
        """Apply ``fn(doc)`` to one document while holding the database lock.

        The read-modify-write is atomic with respect to other threads, which makes
        counters (workload, finished tickets...) safe to increment concurrently.
        """
        self._check(collection)
        with self._lock:
            for doc in self._data[collection]:
                if doc.get(key) == doc_id:
                    fn(doc)
                    return doc
        return None

    def clone(self) -> "JsonDatabase":
        """Independent in-memory copy (used to compare modes on identical data)."""
        import copy
        other = JsonDatabase.__new__(JsonDatabase)
        other.path = self.path
        other._lock = threading.RLock()
        with self._lock:
            other._data = copy.deepcopy(self._data)
        return other

    def append(self, collection: str, doc: dict) -> None:
        self._check(collection)
        with self._lock:
            self._data[collection].append(doc)

    # -------------------------------------------------------------- helpers
    def summary(self) -> dict[str, int]:
        with self._lock:
            return {name: len(self._data[name]) for name in COLLECTIONS}

    @staticmethod
    def _check(collection: str) -> None:
        if collection not in COLLECTIONS:
            raise KeyError(f"Unknown collection '{collection}'. Valid: {COLLECTIONS}")
