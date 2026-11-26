
from __future__ import annotations

import os
import threading

import numpy as np

from .models import ModelBundle, load_bundle, ticket_text

_BUNDLE: ModelBundle | None = None

def init_worker(bundle_path: str, client=None) -> None:
    """Initializer of every worker process."""
    global _BUNDLE
    try:  # no hidden BLAS/OpenMP threads inside a worker
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except ImportError:  # pragma: no cover
        pass
    _BUNDLE = load_bundle(bundle_path)
    

def set_bundle(bundle: ModelBundle) -> None:
    global _BUNDLE
    _BUNDLE = bundle


def get_bundle() -> ModelBundle:
    if _BUNDLE is None:
        raise RuntimeError("Models not loaded: call init_worker() or set_bundle() first")
    return _BUNDLE





def score_batch(tickets: list[dict]) -> list[dict]:
    """Same as ``analyze_batch`` + the raw per-developer scores (used for assignment).
    Module-level so it can be sent to a process pool."""
    return analyze_batch(tickets, with_scores=True)


def analyze_batch(
    tickets: list[dict],
    bundle: ModelBundle | None = None,
    with_scores: bool = False,
) -> list[dict]:
    
    if not tickets:
        return []
    bundle = bundle or get_bundle()
    texts = [ticket_text(t) for t in tickets]

    X = bundle.assign_model.named_steps["tfidf"].transform(texts)  # transform once
    proba = bundle.assign_model.named_steps["rf"].predict_proba(X)
    classes = bundle.assign_model.classes_
    affinity = None
    if with_scores:
        if bundle.dev_profiles is None:
            raise RuntimeError(
                "This model has no developer profiles: retrain it (python main.py train)"
            )
        affinity = (X @ bundle.dev_profiles.T).toarray()

    results = []
    for k, (t, p) in enumerate(zip(tickets, proba)):
        best = int(np.argmax(p))
        results.append({
            "ticket_id": t["id"],
            "suggested_assignee": str(classes[best]),
            "assignee_confidence": round(float(p[best]), 3),
            "model_version": bundle.version,
            # which worker did the job (demonstrates the parallelism):
            "worker": f"pid{os.getpid()}/{threading.current_thread().name}",
        })
        if with_scores:
            results[-1]["_rf"] = [float(x) for x in p]
            results[-1]["_affinity"] = [float(x) for x in affinity[k]]
            results[-1]["_dev_ids"] = list(bundle.dev_ids)
    return results