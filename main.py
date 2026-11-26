"""Concurrent ticket auto-assignment - command line interface.

    python main.py init       # create data/db.json (developers, tickets, history)
    python main.py train      # train the models -> models/bundle.joblib
    python main.py assign     # assign a burst of new tickets (thread pool)
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter

from ticket_ai import config
from ticket_ai.assigner import AssignmentEngine
from ticket_ai.db import JsonDatabase
from ticket_ai.generate_data import build_database, generate_incoming
from ticket_ai.history import consistency_violations
from ticket_ai.models import load_bundle, save_bundle, train_models
from ticket_ai.service import AssignmentService


# ------------------------------------------------------------------ helpers
def _fail(message: str) -> None:
    print(message, file=sys.stderr)
    sys.exit(1)


def _open_db() -> JsonDatabase:
    if not config.DB_PATH.exists():
        _fail(f"Database not found at {config.DB_PATH}. Run `python main.py init` first.")
    return JsonDatabase(config.DB_PATH)


def _check_bundle() -> str:
    if not config.BUNDLE_PATH.exists():
        _fail(f"No model at {config.BUNDLE_PATH}. Run `python main.py train` first.")
    return str(config.BUNDLE_PATH)


def _make_incoming(db: JsonDatabase, n: int, seed: int, start_id: int | None) -> list[dict]:
    """New unassigned tickets (simulated)."""
    if start_id is None:
        start_id = max([t["id"] for t in db.all("tickets")] + [99_999]) + 1
    return generate_incoming(n, seed=seed, start_id=start_id)


# ----------------------------------------------------------------- commands
def cmd_init(args: argparse.Namespace) -> None:
    db = JsonDatabase(config.DB_PATH)
    build_database(db, n_tickets=args.tickets, seed=args.seed)
    print(f"Initialised {config.DB_PATH}: {db.summary()}")
    print("Next step: python main.py train")


def cmd_train(args: argparse.Namespace) -> None:
    db = _open_db()
    t0 = time.perf_counter()
    bundle = train_models(db.all("tickets"), seed=args.seed)
    save_bundle(bundle, config.BUNDLE_PATH)
    print(f"Trained {bundle.version} on {db.count('tickets')} tickets, "
          f"{len(bundle.dev_ids)} developers, in {time.perf_counter() - t0:.2f}s")
    print(f"Saved to {config.BUNDLE_PATH}")


def _short(text: str, n: int = 70) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def _print_results(results: list[dict], elapsed: float, db: JsonDatabase,
                   tickets: dict[int, dict], before: dict[str, int], show: int) -> None:
    devs = {d["id"]: d for d in db.all("developers")}

    # 1) detail of the first `show` decisions
    print(f"\n=== Détail des {min(show, len(results))} premières décisions ===")
    for r in results[:show]:
        t = tickets[r["ticket_id"]]
        print(f"\nTicket #{r['ticket_id']}  \"{_short(t['subject'])}\"")
        if r["developer_id"] is None:
            print(f"   -> NON AFFECTÉ [{r['status']}] : tous les développeurs sont en congé ou pleins")
            continue
        d = devs[r["developer_id"]]
        c = r["components"]
        alts = ", ".join(f"{a['developer_id']} ({a['score']:.3f})" for a in r["alternatives"]) or "aucune"
        print(f"   -> {r['developer_id']} ({d['skills'][0]})  score={r['score']:.3f}  [{r['status']}]")
        print(f"      texte={c['text']:.2f}  historique={c['history']:.2f}  disponibilité={c['availability']:.2f}"
              f"   (0,5 / 0,3 / 0,2)")
        print(f"      alternatives : {alts}")
        print(f"      calculé par  : {r['worker']}   modèle {r['model_version']}")
    if len(results) > show:
        print(f"\n... ({len(results) - show} autres décisions, voir --show)")

    # 2) summary
    status = Counter(r["status"] for r in results)
    per_dev = Counter(r["developer_id"] for r in results if r["developer_id"])
    per_worker = Counter(r["worker"] for r in results)
    print(f"\n=== Résumé : {len(results)} tickets en {elapsed:.3f}s  {dict(status)} ===")

    print("\nCharge par développeur (tickets ouverts / capacité) :")
    print(f"  {'dev':<7} {'domaine':<9} {'affectés':>8}   charge avant -> après")
    for dev_id, d in sorted(devs.items()):
        note = "   (en congé)" if not d["available"] else ("   (plein)" if d["workload"] >= d["capacity"] else "")
        print(f"  {dev_id:<7} {d['skills'][0]:<9} {per_dev.get(dev_id, 0):>8}   "
              f"{before[dev_id]:>2} -> {d['workload']:>2} / {d['capacity']}{note}")

    print("\nParallélisme (tickets traités par thread) :")
    for worker, n in sorted(per_worker.items()):
        print(f"  {worker:<22} {n}")

    print("\nConsistency violations:", consistency_violations(db) or "none")


def cmd_assign(args: argparse.Namespace) -> None:
    db = _open_db()
    bundle = load_bundle(_check_bundle())
    incoming = _make_incoming(db, args.count, args.seed, args.start_id)
    tickets = {t["id"]: t for t in incoming}
    before = {d["id"]: d["workload"] for d in db.all("developers")}

    engine = AssignmentEngine(db, bundle)
    svc = AssignmentService(threads=args.threads, batch_size=args.batch_size)
    t0 = time.perf_counter()
    results = svc.assign(engine, incoming)
    elapsed = time.perf_counter() - t0
    db.save()
    _print_results(results, elapsed, db, tickets, before, args.show)


# ------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Concurrent ticket auto-assignment")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="create the synthetic database")
    p.add_argument("--tickets", type=int, default=1500)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("train", help="train the models and save the bundle")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("assign", help="assign a burst of new tickets")
    p.add_argument("--count", type=int, default=200, help="number of new tickets")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--start-id", type=int, default=None)
    p.add_argument("--show", type=int, default=5, help="number of detailed decisions to print")
    p.set_defaults(func=cmd_assign)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()