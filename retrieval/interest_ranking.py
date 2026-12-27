"""Fuse the strict ranker's results with semantic and optional cold-start rankings."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
from qdrant_client import models
from qdrant_client.hybrid.fusion import reciprocal_rank_fusion

from config import EMBEDDING_MODEL_REVISION, REPOSITORY_EMBEDDING_DIM
from retrieval.config import TOTAL_CANDIDATE_POOL

if TYPE_CHECKING:
    from retrieval.v2_retriever import RankedRepository


# Active PreferencesScreen choices with their paired onboardingTaxonomy v1
# skill labels. New or unrecognized interests retain ordinary rank fusion.
_ONBOARDING_INTERESTS = {
    "frontend": "Web / Frontend Frameworks",
    "backend": "Backend / APIs",
    "machine learning": "Data Engineering & AI/ML Pipelines",
    "cloud": "DevOps, Infrastructure & Security",
    "database": "Databases & Storage",
    "mobile": "Mobile & Cross-Platform Applications",
    "system": "Systems & Embedded Programming",
}


def precompute_interest_vectors() -> dict[str, np.ndarray]:
    """Encode the public taxonomy once during inference warmup, never on a feed request."""
    from embedding.runtime import shared_embedding_model
    from scripts.user_onboarding import synthesize_user_context

    model = shared_embedding_model()
    if model.query_embedding_revision != EMBEDDING_MODEL_REVISION:
        raise ValueError("Interest encoder revision does not match the serving revision")
    contexts = [
        synthesize_user_context({"skills": [skill], "interests": [term]})
        for term, skill in _ONBOARDING_INTERESTS.items()
    ]
    vectors = np.asarray(model.encode(
        contexts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False,
    ))
    if (
        vectors.shape != (len(_ONBOARDING_INTERESTS), REPOSITORY_EMBEDDING_DIM)
        or not np.isfinite(vectors).all()
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    ):
        raise ValueError("Invalid interest embeddings during inference warmup")
    vectors.setflags(write=False)
    return dict(zip(_ONBOARDING_INTERESTS, vectors, strict=True))


def _interest_orders(
    ranked: list[RankedRepository],
    profile: dict[str, Any],
    vectors: dict[str, list[float] | None],
    interest_vectors: dict[str, np.ndarray],
) -> list[list[RankedRepository]]:
    # Onboarding topics also include skills and stack. Use only the interest field,
    # without arbitrarily choosing a pair when a viewer supplied more than two.
    terms = profile.get("interests")
    if not isinstance(terms, list) or len(terms) != 2 or terms[0] == terms[1]:
        return []
    if any(not isinstance(term, str) or term not in interest_vectors for term in terms):
        return []
    if len(ranked) > TOTAL_CANDIDATE_POOL or any(vectors.get(row.repo_id) is None for row in ranked):
        return []

    # The heavy ranker has already consumed this validated Qdrant cosine pool.
    matrix = np.asarray([vectors[row.repo_id] for row in ranked])
    scores = matrix @ np.stack([interest_vectors[term] for term in sorted(terms)]).T
    if not np.isfinite(scores).all() or np.any(np.ptp(scores, axis=0) == 0):
        return []
    return [[ranked[i] for i in np.argsort(-column, kind="stable")] for column in scores.T]


def fuse_relevance(
    ranked: list[RankedRepository],
    *,
    profile: dict[str, Any] | None = None,
    vectors: dict[str, list[float] | None] | None = None,
    interest_vectors: dict[str, np.ndarray] | None = None,
) -> list[RankedRepository]:
    """Combine positions after heavy scoring without changing the candidate set."""
    semantic = [item for item in ranked if "semantic" in item.retrieval_scores]
    if len(semantic) < 2:
        return ranked
    semantic.sort(key=lambda item: -item.retrieval_scores["semantic"])
    if semantic[0].retrieval_scores["semantic"] == semantic[-1].retrieval_scores["semantic"]:
        return ranked

    channels = [semantic, ranked]
    if profile and vectors and interest_vectors:
        channels.extend(_interest_orders(ranked, profile, vectors, interest_vectors))
    # The client mutates point scores. Keep original heavy scores for diagnostics.
    fused = reciprocal_rank_fusion(
        [[models.ScoredPoint(id=row.repo_id, version=0, score=row.score) for row in channel]
         for channel in channels],
        limit=len(ranked), ranking_constant_k=1, weights=[4.0, 1.0] + [2.0] * (len(channels) - 2),
    )
    by_id = {row.repo_id: row for row in ranked}
    result = []
    for point in fused:
        item = by_id[str(point.id)]
        result.append(replace(
            item, score=point.score,
            retrieval_scores={**item.retrieval_scores, "heavy": item.score},
        ))
    return result
