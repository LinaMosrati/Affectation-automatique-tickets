
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .assigner import AssignmentEngine


def _chunks(items: list, size: int) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)]


class AssignmentService:
    def __init__(self, threads: int = 8, batch_size: int = 10):
        self.threads = threads
        self.batch_size = batch_size

    def assign(self, engine: AssignmentEngine, tickets: list[dict]) -> list[dict]:
        chunks = _chunks(tickets, self.batch_size)
        with ThreadPoolExecutor(max_workers=self.threads, thread_name_prefix="assign") as ex:
            out = [r for batch in ex.map(engine.assign_batch, chunks) for r in batch]
        return sorted(out, key=lambda r: r["ticket_id"])