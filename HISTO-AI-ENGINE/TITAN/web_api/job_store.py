"""
Job Store — in-memory state for pipeline jobs.
Replace with Redis or SQLite for production.
"""
import threading
from typing import Any, Dict, Optional


class JobStore:
    """Thread-safe in-memory job store."""

    def __init__(self):
        self._store: Dict[str, Dict] = {}
        self._lock  = threading.Lock()

    def set(self, job_id: str, data: Dict[str, Any]) -> None:
        with self._lock:
            existing = self._store.get(job_id, {})
            existing.update(data)
            self._store[job_id] = existing

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._store.get(job_id)

    def delete(self, job_id: str) -> None:
        with self._lock:
            self._store.pop(job_id, None)

    def all(self) -> Dict[str, Dict]:
        with self._lock:
            return dict(self._store)
