
from __future__ import annotations

import random


DOMAINS: dict[str, dict] = {
    "db": {
        "tracker": "Bug",
        "base_hours": 6.0,
        "topics": [
            "database query optimization and slow index",
            "sql migration script and schema rollback",
            "connection pooling timeout under heavy load",
            "deadlock between two transactions on the orders table",
            "replication lag on the postgres read replica",
        ],
    },
    "frontend": {
        "tracker": "Bug",
        "base_hours": 4.0,
        "topics": [
            "react dashboard rendering glitch on resize",
            "css grid layout broken in mobile safari",
            "form validation state reset after submit error",
            "modal dialog focus trap not working with keyboard",
            "javascript bundle size too large on landing page",
        ],
    },
    "backend": {
        "tracker": "Bug",
        "base_hours": 5.0,
        "topics": [
            "rest api authentication token refresh bug",
            "rate limiter middleware returning wrong status",
            "background worker retry queue dead letter",
            "pagination endpoint returning duplicate records",
            "json serializer failing on nested objects",
        ],
    },
    "devops": {
        "tracker": "Support",
        "base_hours": 5.5,
        "topics": [
            "docker container memory limit crash loop",
            "ci cd pipeline failing on artifact upload",
            "nginx reverse proxy upstream timeout config",
            "kubernetes pod stuck in pending state",
            "terraform state lock after interrupted deploy",
        ],
    },
    "mobile": {
        "tracker": "Feature",
        "base_hours": 5.0,
        "topics": [
            "login screen keyboard overlap on android",
            "push notification token expired silently",
            "offline cache sync conflict on reconnect",
            "ios app crash on launch after update",
            "biometric prompt not shown on older phones",
        ],
    },
    "qa": {
        "tracker": "Support",
        "base_hours": 3.5,
        "topics": [
            "flaky end to end test failing on checkout",
            "regression suite missing edge cases for refunds",
            "test environment data not reset between runs",
            "selenium selector broken after ui change",
            "load test report showing inconsistent latency",
        ],
    },
}

ACTIONS: list[str] = ["Fix", "Investigate", "Resolve", "Patch", "Debug"]

SUBJECT_PATTERNS: list[str] = [
    "{action} {topic}",
    "{action} {topic} in production",
    "{action} {topic} for customer account",
    "Urgent: {action} {topic}",
]

DETAIL_PATTERNS: list[str] = [
    "Users report {topic}",
    "The team noticed {topic} after the last release",
    "Steps to reproduce: {topic} happens every time",
    "Please {action} {topic} before the next sprint",
    "Seen in staging as well: {topic}",
    "Customer support escalated {topic}",
]


def _cap(text: str) -> str:
    return text[0].upper() + text[1:]


def make_subject(rng: random.Random, domain: str) -> str:
    topic = rng.choice(DOMAINS[domain]["topics"])
    pattern = rng.choice(SUBJECT_PATTERNS)
    action = rng.choice(ACTIONS)
   
    return _cap(pattern.format(action=action.lower(), topic=topic))


def make_description(rng: random.Random, domain: str, n_sentences: int) -> str:
    sentences = []
    for _ in range(n_sentences):
        s = rng.choice(DETAIL_PATTERNS).format(
            topic=rng.choice(DOMAINS[domain]["topics"]),
            action=rng.choice(ACTIONS).lower(),
        )
        sentences.append(_cap(s))
    return ". ".join(sentences) + "."


def synthesize_ticket_text(rng: random.Random, domain: str | None = None) -> tuple[str, str]:
   
    domain = domain or rng.choice(list(DOMAINS))
    text = f"{make_subject(rng, domain)} {make_description(rng, domain, rng.randint(2, 4))}"
    return text, domain