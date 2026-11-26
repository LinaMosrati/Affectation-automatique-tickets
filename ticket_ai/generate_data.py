
from __future__ import annotations

import random
from datetime import datetime, timedelta

from .history import FINISHED_STATUSES, recompute_history
from .text_utils import DOMAINS, make_description, make_subject

PRIORITIES = ["Low", "Normal", "High", "Urgent"]
STATUSES = ["New", "In Progress", "Resolved", "Closed"]

FIRST_NAMES = ["Amine", "Sarra", "Yassine", "Lina", "Mehdi", "Ines", "Walid", "Nour",
               "Karim", "Rim", "Hatem", "Salma"]
LAST_NAMES = ["Ben Ali", "Trabelsi", "Gharbi", "Jlassi", "Mansour", "Cherif",
              "Saidi", "Khelifi", "Mejri", "Dridi", "Hamdi", "Zouari"]

CAPACITIES = [20, 22, 24, 21, 23, 20, 22, 24, 21, 23, 20, 22]


def make_developers() -> list[dict]:
    """Two developers per domain -> 12 developers."""
    devs = []
    domains = list(DOMAINS)
    for i in range(12):
        domain = domains[i % len(domains)]
        devs.append({
            "id": f"dev-{i + 1:02d}",
            "name": f"{FIRST_NAMES[i]} {LAST_NAMES[i]}",
            "email": f"{FIRST_NAMES[i].lower()}@example.com",
            "skills": [domain],
            "role": "Developer",
            "capacity": CAPACITIES[i],       # max simultaneous open tickets
            "available": i != 5,             # dev-06 is "on leave" (demo of availability)
            "workload": 0,                   # filled by recompute_history()
            "history": {},                   # filled by recompute_history()
        })
    return devs


def make_projects() -> list[dict]:
    names = ["Ticket AI Core", "Customer Portal", "Mobile Banking", "Data Platform"]
    return [{"id": i + 1, "name": n, "identifier": n.lower().replace(" ", "-")}
            for i, n in enumerate(names)]


# --------------------------------------------------------------- tickets ---
def generate_tickets(n: int, seed: int = 42, start_id: int = 1,
                     developers: list[dict] | None = None) -> list[dict]:
    """Generate ``n`` tickets with ids ``start_id .. start_id + n - 1``."""
    rng = random.Random(seed)
    developers = developers or make_developers()
    by_domain: dict[str, list[str]] = {}
    for d in developers:
        by_domain.setdefault(d["skills"][0], []).append(d["id"])
    domains = list(DOMAINS)
    base = datetime(2025, 1, 6, 9, 0, 0)

    tickets = []
    for k in range(n):
        domain = rng.choice(domains)
        info = DOMAINS[domain]
        experts = by_domain.get(domain) or [d["id"] for d in developers]

        n_sentences = rng.randint(2, 5)
        subject = make_subject(rng, domain)
        description = "" if rng.random() < 0.05 else make_description(rng, domain, n_sentences)

        hours = info["base_hours"] + 0.6 * n_sentences + rng.gauss(0, 2)
        hours = max(0.5, round(hours * 2) / 2)

        # 80 % of the time the "right" developer is assigned
        if rng.random() < 0.8:
            assignee = rng.choice(experts)
        else:
            assignee = rng.choice(developers)["id"]

        # historical tickets are mostly finished; ~8 % are still open
        status = rng.choices(STATUSES, weights=[0.03, 0.05, 0.47, 0.45])[0]
        # success = finished on time; much more likely for a developer of the right domain
        on_time = None
        if status in FINISHED_STATUSES and assignee is not None:
            on_time = rng.random() < (0.9 if assignee in experts else 0.6)

        created = base + timedelta(minutes=rng.randint(0, 60 * 24 * 300))
        tickets.append({
            "id": start_id + k,
            "project_id": rng.randint(1, 4),
            "tracker": info["tracker"] if rng.random() < 0.7 else rng.choice(["Bug", "Feature", "Support"]),
            "subject": subject,
            "description": description,
            "priority": None if rng.random() < 0.08 else rng.choice(PRIORITIES),
            "status": status,
            "on_time": on_time,
            "estimated_hours": None if rng.random() < 0.12 else hours,
            "assigned_to": None if rng.random() < 0.10 else assignee,
            "created_on": created.isoformat(timespec="seconds"),
        })
    return tickets


def generate_incoming(n: int, seed: int = 2026, start_id: int = 100_000) -> list[dict]:
    """New tickets exactly as they are when just created: unassigned, no estimate."""
    tickets = generate_tickets(n, seed=seed, start_id=start_id)
    now = datetime(2026, 11, 22, 9, 0, 0)
    for i, t in enumerate(tickets):
        t.update(status="New", assigned_to=None, estimated_hours=None, on_time=None,
                 created_on=(now + timedelta(seconds=i)).isoformat(timespec="seconds"))
    return tickets


def seed_assignments(tickets: list[dict]) -> list[dict]:
    """The historical assignments (who got which ticket and how it ended)."""
    out = []
    for t in tickets:
        if not t["assigned_to"]:
            continue
        done = t["status"] in FINISHED_STATUSES
        out.append({
            "id": f"hist-{t['id']}", "ticket_id": t["id"], "developer_id": t["assigned_to"],
            "assigned_at": t["created_on"], "source": "history",
            "status": "resolved" if done else "assigned",
            "on_time": t["on_time"] if done else None,
        })
    return out


def build_database(db, n_tickets: int = 1500, seed: int = 42) -> None:
    """Fill ``db`` (a JsonDatabase) with developers, projects, tickets and history."""
    devs = make_developers()
    tickets = generate_tickets(n_tickets, seed=seed, developers=devs)
    recompute_history(devs, tickets)
    db.replace("developers", devs)
    db.replace("projects", make_projects())
    db.replace("tickets", tickets)
    db.replace("assignments", seed_assignments(tickets))
    db.replace("analyses", [])
    db.replace("benchmarks", [])
    db.save()