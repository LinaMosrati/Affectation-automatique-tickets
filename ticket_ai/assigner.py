from __future__ import annotations

import threading
import uuid

import numpy as np

from . import config
from .analysis import analyze_batch
from .db import JsonDatabase, utc_now
from .history import success_rate


def _normalise(v: np.ndarray) -> np.ndarray:
    top = v.max()
    return v / top if top > 0 else v


class AssignmentEngine:
    def __init__(
        self,
        db: JsonDatabase,
        bundle,
        weights: tuple[float, float, float] | None = None,
    ):
        self.db = db
        self.bundle = bundle
        self.weights = weights or (config.W_TEXT, config.W_HISTORY, config.W_AVAILABILITY)
        self._lock = threading.Lock()  # protects the check-then-act of commit()

    # ---------------------------------------------------------- scoring + commit
    def assign_batch(self, tickets: list[dict], bundle=None) -> list[dict]:
        """Score a batch, then commit each ticket. Safe to call from many threads."""
        bundle = bundle or self.bundle
        scored = analyze_batch(tickets, bundle=bundle, with_scores=True)
        return [self.commit(t, s) for t, s in zip(tickets, scored)]

    def commit(self, ticket: dict, scored: dict) -> dict:
        """Choose the developer and update the shared state (inside the lock)."""
        with self._lock:
            return self._commit(ticket, scored)

    def _commit(self, ticket: dict, scored: dict) -> dict:
        w_text, w_hist, w_avail = self.weights
        devs = {d["id"]: d for d in self.db.all("developers")}
        ids = scored["_dev_ids"]
        rf = _normalise(np.array(scored["_rf"]))
        track = np.array([
            devs[i]["history"].get("success_rate", 0.5) if i in devs else 0.5
            for i in ids
        ])
        hist = _normalise(np.array(scored["_affinity"]) * (0.5 + 0.5 * track))

        ranked = []
        for k, dev_id in enumerate(ids):
            d = devs.get(dev_id)
            if d is None or not d["available"] or d["workload"] >= d["capacity"]:
                continue  # on leave or full
            free = 1.0 - d["workload"] / d["capacity"]
            score = w_text * rf[k] + w_hist * hist[k] + w_avail * free
            ranked.append((
                score,
                d["workload"],
                dev_id,
                {
                    "text": round(float(rf[k]), 3),
                    "history": round(float(hist[k]), 3),
                    "availability": round(free, 3),
                },
            ))
        ranked.sort(key=lambda r: (-r[0], r[1], r[2]))  # best score, then least loaded

        now = utc_now()
        record = {
            "id": uuid.uuid4().hex[:10],
            "ticket_id": ticket["id"],
            "assigned_at": now,
            "source": "auto",
            "model_version": scored["model_version"],
            "on_time": None,
        }
        if not ranked:
            record.update(
                developer_id=None,
                status="unassigned_no_capacity",
                score=None,
                components=None,
                alternatives=[],
            )
            assigned = None
        else:
            score, _, assigned, comps = ranked[0]
            record.update(
                developer_id=assigned,
                status="assigned",
                score=round(float(score), 4),
                components=comps,
                alternatives=[
                    {"developer_id": r[2], "score": round(float(r[0]), 4)}
                    for r in ranked[1:3]
                ],
            )

            def book(d: dict) -> None:  # atomic increments
                d["workload"] += 1
                d["history"]["total_assigned"] += 1
                d["history"]["last_assigned_at"] = now

            self.db.update("developers", assigned, book)

        stored = dict(ticket, assigned_to=assigned, status="New")
        self.db.append("tickets", stored)
        self.db.append("assignments", record)
        self.db.append("analyses", {k: v for k, v in scored.items() if not k.startswith("_")})
        return dict(record, worker=scored["worker"])

    # ----------------------------------------------------------------- feedback
    def resolve(self, ticket_id: int, on_time: bool = True) -> bool:
        """A developer finishes a ticket: free the slot and update the track record."""
        with self._lock:
            ticket = self.db.get("tickets", ticket_id)
            if (
                not ticket
                or not ticket.get("assigned_to")
                or ticket["status"] in ("Resolved", "Closed")
            ):
                return False

            def close(t: dict) -> None:
                t["status"], t["on_time"] = "Resolved", on_time

            def book(d: dict) -> None:
                h = d["history"]
                d["workload"] -= 1
                h["finished"] += 1
                h["on_time"] += 1 if on_time else 0
                h["success_rate"] = success_rate(h["finished"], h["on_time"])

            self.db.update("tickets", ticket_id, close)
            self.db.update("developers", ticket["assigned_to"], book)
            self.db.update(
                "assignments",
                ticket_id,
                lambda a: a.update(status="resolved", on_time=on_time),
                key="ticket_id",
            )
            return True