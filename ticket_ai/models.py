
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import normalize


@dataclass(frozen=True)
class ModelBundle:
    assign_model: Pipeline            # steps: "tfidf" -> "rf"
    dev_ids: list[str]                # same order as assign_model.classes_
    dev_profiles: sparse.csr_matrix   # (n_devs, n_features), one L2-normalised row per dev
    version: str


def ticket_text(ticket: dict[str, Any]) -> str:
    return f"{ticket.get('subject') or ''} {ticket.get('description') or ''}".strip()


def _build_profiles(X: sparse.csr_matrix, targets: list[str], dev_ids: list[str]) -> sparse.csr_matrix:
    """Normalised TF-IDF centroid of the tickets each developer worked on."""
    index = {dev_id: i for i, dev_id in enumerate(dev_ids)}
    rows = np.array([index[t] for t in targets])
    n = len(targets)
    members = sparse.csr_matrix((np.ones(n), (rows, np.arange(n))), shape=(len(dev_ids), n))
    return sparse.csr_matrix(normalize(members @ X))   # sum of rows, then L2 -> same as mean + L2


def train_models(tickets: list[dict[str, Any]], seed: int = 42, n_estimators: int = 120) -> ModelBundle:
    """Train on every ticket that already has an assignee."""
    assigned = [t for t in tickets if t.get("assigned_to")]
    if not assigned:
        raise ValueError("No assigned ticket to learn from")
    texts = [ticket_text(t) for t in assigned]
    targets = [str(t["assigned_to"]) for t in assigned]

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("rf", RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=-1)),
    ])
    pipe.fit(texts, targets)
    pipe.named_steps["rf"].n_jobs = 1   # inference runs inside threads/workers: no nested parallelism

    dev_ids = [str(c) for c in pipe.classes_]
    X = pipe.named_steps["tfidf"].transform(texts)
    profiles = _build_profiles(X, targets, dev_ids)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    version = f"rf-{stamp}-{uuid.uuid4().hex[:6]}"
    return ModelBundle(assign_model=pipe, dev_ids=dev_ids, dev_profiles=profiles, version=version)


def save_bundle(bundle: ModelBundle, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)


def load_bundle(path: str | Path) -> ModelBundle:
    return joblib.load(path)