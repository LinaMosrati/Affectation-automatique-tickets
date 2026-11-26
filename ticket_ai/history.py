
from __future__ import annotations

OPEN_STATUSES = ("New", "In Progress")
FINISHED_STATUSES = ("Resolved", "Closed")


def success_rate(finished: int, on_time: int) -> float:
    """On-time rate with Laplace smoothing (a newcomer starts at 0.5, not 0 or 1)."""
    return round((on_time + 1) / (finished + 2), 3)


def recompute_history(developers: list[dict], tickets: list[dict]) -> None:
    """(Re)build ``workload`` and ``history`` of every developer from the tickets."""
    stats = {d["id"]: {"total": 0, "finished": 0, "on_time": 0, "open": 0, "last": None}
             for d in developers}
    for t in tickets:
        s = stats.get(t.get("assigned_to"))
        if s is None:
            continue
        s["total"] += 1
        if t["status"] in OPEN_STATUSES:
            s["open"] += 1
        elif t["status"] in FINISHED_STATUSES:
            s["finished"] += 1
            s["on_time"] += 1 if t.get("on_time") else 0
        if s["last"] is None or t["created_on"] > s["last"]:
            s["last"] = t["created_on"]
    for d in developers:
        s = stats[d["id"]]
        d["workload"] = s["open"]
        d["history"] = {
            "total_assigned": s["total"],
            "finished": s["finished"],
            "on_time": s["on_time"],
            "success_rate": success_rate(s["finished"], s["on_time"]),
            "last_assigned_at": s["last"],
        }


def capacity_violations(db) -> list[str]:
    """Developers whose open workload exceeds their capacity."""
    return [f"{d['id']}: workload {d['workload']} > capacity {d['capacity']}"
            for d in db.all("developers") if d["workload"] > d["capacity"]]


def consistency_violations(db) -> list[str]:
    """Stored workload counter must equal the number of open tickets of the developer."""
    open_count: dict[str, int] = {}
    for t in db.all("tickets"):
        if t.get("assigned_to") and t["status"] in OPEN_STATUSES:
            open_count[t["assigned_to"]] = open_count.get(t["assigned_to"], 0) + 1
    out = capacity_violations(db)
    for d in db.all("developers"):
        if d["workload"] != open_count.get(d["id"], 0):
            out.append(f"{d['id']}: counter {d['workload']} != open tickets "
                       f"{open_count.get(d['id'], 0)}")
    return out
