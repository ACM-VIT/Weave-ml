from __future__ import annotations

from ingestion.lifecycle import POLICY_VERSION, lifecycle_excluded

import hashlib
import json
import logging
import math
import os
import random
import re
import threading
import time
import uuid
from collections.abc import Mapping
from concurrent.futures import Future
from contextlib import nullcontext
from copy import copy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models
from retrieval.interest_ranking import precompute_interest_vectors, fuse_relevance

from config import (
    EMBEDDING_MODEL_REVISION,
    QDRANT_API_KEY,
    QDRANT_COLLECTION_NAME,
    QDRANT_DISTANCE,
    QDRANT_PAYLOAD_INDEX_SCHEMA,
    QDRANT_URL,
    QDRANT_VECTOR_NAME,
    REPOSITORY_EMBEDDING_DIM,
    REPOSITORY_EMBEDDING_MODEL,
    REPOSITORY_EMBEDDING_VERSION,
    REPOSITORY_FEATURE_SPEC_VERSION,
    embedding_model_names,
)
from embedding.vector_contract import (
    REPOSITORY_DISCOVERY_CHANNELS,
    REPOSITORY_COLLECTION_CONTRACT,
    REPOSITORY_SERVING_ELIGIBILITY_FIELD,
    REPOSITORY_SERVING_ELIGIBILITY_VERSION,
    USER_PROFILE_COLLECTION_CONTRACT,
    user_point_id,
    validate_embedding_vector,
    validate_diversity_metadata,
)
from inference.feed_assembly import FeedAssemblySystem, DiversityUnavailableError
from inference.diversity import DiversityPolicy
from inference.feature_spec import FEATURE_ORDER
from inference.scoring_runtime import CaptureOptions, CapturedScoring, scoring_context_for, score_with_capture
from inference.ranker_service import RankerService
from inference.runtime import RecommendationDeadlineExceeded, recommendation_timeout_seconds
from retrieval.candidate_vectors import InlineCandidateSnapshots
from retrieval.config import DISCOVERY_LIMIT, TOTAL_CANDIDATE_POOL
from retrieval.discovery_cache import DiscoveryRevision, PoolLease, SharedDiscoveryCache
from retrieval.metrics import record_candidate_read
from retrieval.runtime import RetrievalWork, run_retrieval_io, validate_retrieval_runtime
from retrieval.social_candidates import (
    SocialCandidate, SocialPolicy, lookup_social_ids, select_social_candidates,
)
from utils.observability import span_scope
from utils.deadline import (
    CooperativeDeadlineExceeded, RequestDeadline, check_deadline, current_deadline,
    deadline_scope, qdrant_timeout,
)
from scripts.user_onboarding import TARGET_VECTOR_NAME, USER_PROFILES_COLLECTION

logger = logging.getLogger("pipeline.v2_retrieval")

_COUNTER_LIMIT = (2**63) - 1
_MINIMUM_QDRANT_SERVER_VERSION = (1, 18, 0)
_MAX_RETRIEVAL_ROUNDS = 3
_CANDIDATE_READ_MULTIPLIER = 6
_FALLBACK_MESSAGES = {
    "HEAVY_UNAVAILABLE": "heavy ranker is unavailable",
    "USER_VECTOR_UNAVAILABLE": "user profile vector is unavailable",
    "NO_ELIGIBLE_CANDIDATES": "no eligible candidates were retrieved",
    "INVALID_HEAVY_OUTPUT": "heavy ranker returned an incomplete or invalid candidate set",
    "HEAVY_SCORING_FAILED": "heavy ranker scoring failed",
    "CANDIDATE_VECTORS_UNAVAILABLE": "retained candidate vectors are unavailable",
}


class _DiversityShadowDeadline(RequestDeadline):
    """Optional CPU work has its own expiry and still observes parent cancellation."""

    def __init__(self, seconds: float, parent: RequestDeadline | None):
        self.parent = parent
        super().__init__(seconds, clock=parent.clock if parent is not None else time.monotonic)

    def remaining(self) -> float:
        if self.parent is not None:
            self.parent.remaining()
        return super().remaining()

_DISCOVERY_SOURCES = {
    "trend": "trending",
    "activity": "active",
    "popularity": "popular",
    "freshness": "fresh",
}

SOCIAL_BOOST_FRACTION = 0.05
SOCIAL_BOOST_MIN = 0.005
SOCIAL_BOOST_MAX = 0.03
SOCIAL_BOOSTED_BATCH_FRACTION = 0.25

# Keep the recommendation hot path independent of the potentially larger
# feedback ledger stored on the same user point. These are the only profile
# fields retrieval/ranking consumes.
_USER_RETRIEVAL_PAYLOAD_FIELDS = [
    "skills",
    "tech_stack",
    "interests",
    "topics",
    "embedding_dim",
    "embedding_model",
    "embedding_model_revision",
    "model_policy_sha256",
]

_REPOSITORY_RETRIEVAL_PAYLOAD_FIELDS = [
    "repo_id",
    "lifecycle_archived", "lifecycle_disabled",
    REPOSITORY_SERVING_ELIGIBILITY_FIELD,
    "content_version",
    "content_job_id",
    "content_hash",
    "source_hash",
    "feature_version",
    "feature_job_id",
    "embedding_model",
    "embedding_model_revision",
    "embedding_version",
    "embedding_dim",
    "model_version",
    "feature_spec_version",
    "doc_quality",
    "code_health",
    "readme_length",
    "star_count",
    "fork_count",
    "open_issues_count",
    "pushed_days_ago",
    "activity_score",
    "trend_velocity",
    "delta_7d",
    "primary_language",
    "github_id", "owner_github_id", "is_fork", "fork_parent_github_id", "fork_family_github_id",
    "lineage_source", "lineage_observed_at",
    "created_at",
]
_HEAVY_RANKER_PAYLOAD_FIELDS = ["languages", "topics", "tags", "category"]


class RetrievalDependencyError(RuntimeError):
    """Raised when no bounded retrieval channel can reach Qdrant."""


class MissingUserProfileError(RetrievalDependencyError):
    """A successful lookup confirmed that the requested profile does not exist."""


@dataclass(frozen=True, slots=True)
class RankedRepository:
    repo_id: str
    score: float
    source: str
    retrieval_scores: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RecommendationBatch:
    items: list[RankedRepository]
    model_version: str
    embedding_version: str
    ranker_applied: bool
    fallback_reason: str | None = None
    embedding_versions: tuple[str, ...] = ()
    served_ranker: str = "hybrid"
    heavy_ranker_selected: bool = False
    fallback_code: str | None = None
    retrieval_mode: str = "personalized"
    captured_scoring: CapturedScoring | None = field(default=None, repr=False, compare=False)
    model_context: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class _EligibleRepositoryPoint:
    point: Any
    repo_id: str
    payload: dict[str, Any]
    vector: list[float] | None
    embedding_version: str


@dataclass(slots=True)
class _CandidateReadBudget:
    remaining: int
    deadline: float

    def reserve(self, requested: int) -> int:
        check_deadline()
        if time.monotonic() >= self.deadline:
            return 0
        count = min(requested, self.remaining)
        self.remaining -= count
        return count


def _read_point_ids(points: list) -> set[str | int]:
    """Exclude rejected point identities too, without trusting payload IDs."""
    ids: set[str | int] = set()
    for point in points:
        value = getattr(point, "id", None)
        if type(value) is int and 0 <= value < 2**64:
            ids.add(value)
        else:
            try:
                ids.add(str(uuid.UUID(str(value))))
            except ValueError:
                continue
    return ids


@dataclass(slots=True)
class _DiscoveryPlan:
    futures: list[tuple[str, Future]] = field(default_factory=list)
    lease: PoolLease | None = None
    revision: DiscoveryRevision | None = None
    budget: _CandidateReadBudget | None = None
    read_ids: set[str | int] = field(default_factory=set)


class QdrantV2Retriever:
    """V2 candidate retrieval plus fail-safe heavy-ranker serving."""

    _candidate_ids: frozenset[str] | None = None

    def for_candidates(self, ids: tuple[str, ...]) -> QdrantV2Retriever:
        # Keep the connection pool, ranker and synchronized metrics shared.
        # Never share a viewer's SQL window through the discovery cache.
        scoped = copy(self)
        scoped._candidate_ids = frozenset(ids)
        scoped._discovery_revision_provider = None
        return scoped

    def __init__(
        self,
        *,
        client: QdrantClient | None = None,
        repository_collection: str = QDRANT_COLLECTION_NAME,
        user_collection: str = USER_PROFILES_COLLECTION,
        max_candidates: int = TOTAL_CANDIDATE_POOL,
        assembler: FeedAssemblySystem | None = None,
        ranker: RankerService | None = None,
        heavy_ranker_enabled: bool | None = None,
        heavy_ranker_required: bool | None = None,
        heavy_ranker_traffic_percent: float | None = None,
        compatible_embedding_versions: set[str] | None = None,
        minimum_eligible_repositories: int | None = None,
        allow_unqualified_ranker: bool | None = None,
        discovery_revision_provider: Callable[[], DiscoveryRevision | None] | None = None,
        discovery_cache: SharedDiscoveryCache | None = None,
        social_policy: SocialPolicy | None = None,
        candidate_vector_mode: str | None = None,
    ) -> None:
        self.lifecycle_policy = os.getenv("V2_REPOSITORY_LIFECYCLE_POLICY", "disabled").strip()
        if self.lifecycle_policy not in {"disabled", POLICY_VERSION}:
            raise ValueError("V2_REPOSITORY_LIFECYCLE_POLICY must be disabled or verified-status-v1")
        validate_retrieval_runtime()
        self.qdrant_timeout_seconds = self._float_env(
            "QDRANT_TIMEOUT_SECONDS", default=10.0, minimum=1.0, maximum=120.0,
        )
        self.client = client or QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            timeout=self.qdrant_timeout_seconds,
        )
        self.repository_collection = repository_collection
        self.user_collection = user_collection
        # The provider must be a bounded, authoritative snapshot covering all
        # serving-relevant writes/deletes, not a count or process-local counter.
        # No production provider is wired by default: missing/unavailable means
        # genuinely uncached discovery, including when a cache was injected.
        self._discovery_revision_provider = discovery_revision_provider
        self._discovery_cache_scope = uuid.uuid4().hex
        self._discovery_cache = discovery_cache or SharedDiscoveryCache()
        self.max_candidates = max(50, min(max_candidates, 2_000))
        self.candidate_vector_mode = (
            candidate_vector_mode if candidate_vector_mode is not None
            else os.getenv("V2_CANDIDATE_VECTOR_MODE", "deferred")
        ).strip().casefold()
        if self.candidate_vector_mode not in {"deferred", "inline"}:
            raise ValueError("V2_CANDIDATE_VECTOR_MODE must be deferred or inline")
        self.social_policy = social_policy or SocialPolicy(
            mode=os.getenv("V2_SOCIAL_CANDIDATE_MODE", "disabled").strip().casefold(),
            traffic_percent=self._float_env("V2_SOCIAL_CANDIDATE_TRAFFIC_PERCENT", default=100., minimum=0., maximum=100.),
        )
        self.app_env = os.getenv("APP_ENV", "development").strip().casefold()
        if assembler is None:
            assembler = FeedAssemblySystem(
                interleave_exploration=self._boolean_env("V2_INTERLEAVE_EXPLORATION", default=False),
                explore_fraction=self._float_env(
                    "V2_EXPLORATION_FRACTION", default=1 / 3, minimum=0.0, maximum=0.5
                ),
                max_same_language=self._int_env(
                    "V2_MAX_SAME_LANGUAGE", default=5, minimum=1
                ),
            )
        self.assembler = assembler
        self.hybrid_model_version = os.getenv("ML_MODEL_VERSION", "qdrant-hybrid-v2")
        self.embedding_version = REPOSITORY_EMBEDDING_VERSION
        self.embedding_model = REPOSITORY_EMBEDDING_MODEL
        self.embedding_model_names = embedding_model_names(self.embedding_model)
        self.embedding_model_revision = os.getenv(
            "EMBEDDING_MODEL_REVISION", EMBEDDING_MODEL_REVISION
        ).strip()
        if not self.embedding_model_revision:
            raise ValueError("EMBEDDING_MODEL_REVISION must be a non-empty string")
        self.embedding_dim = REPOSITORY_EMBEDDING_DIM
        self.required_content_version = self._int_env(
            "V2_REQUIRED_CONTENT_VERSION", default=1, minimum=1
        )
        self.required_feature_spec_version = (
            os.getenv(
                "V2_REQUIRED_FEATURE_SPEC_VERSION",
                REPOSITORY_FEATURE_SPEC_VERSION,
            ).strip()
        )
        if not self.required_feature_spec_version:
            raise ValueError(
                "V2_REQUIRED_FEATURE_SPEC_VERSION must be a non-empty string"
            )
        if compatible_embedding_versions is None:
            compatible_embedding_versions = self._csv_env(
                "V2_COMPATIBLE_EMBEDDING_VERSIONS",
                default={self.embedding_version},
            )
        normalized_embedding_versions = {
            str(version).strip() for version in compatible_embedding_versions
        }
        if (
            any(
                not version or len(version) > 128
                for version in normalized_embedding_versions
            )
            or len(normalized_embedding_versions) > 8
        ):
            raise ValueError(
                "compatible embedding versions must contain 1 to 8 values "
                "of at most 128 characters"
            )
        self.compatible_embedding_versions = frozenset(
            normalized_embedding_versions
        )
        if not self.compatible_embedding_versions:
            raise ValueError("At least one compatible embedding version is required")
        if self.embedding_version not in self.compatible_embedding_versions:
            raise ValueError(
                "The configured repository embedding version must be included in "
                "V2_COMPATIBLE_EMBEDDING_VERSIONS"
            )
        self.allow_missing_embedding_revision = self._boolean_env(
            "V2_ALLOW_MISSING_EMBEDDING_REVISION", default=False
        )
        if minimum_eligible_repositories is None:
            minimum_eligible_repositories = self._int_env(
                "MIN_ELIGIBLE_REPOSITORIES",
                default=1 if self.app_env == "production" else 0,
                minimum=0,
            )
        if minimum_eligible_repositories < 0:
            raise ValueError("minimum_eligible_repositories must be non-negative")
        self.minimum_eligible_repositories = minimum_eligible_repositories
        self.user_collection_required = self._boolean_env(
            "V2_USER_COLLECTION_REQUIRED",
            default=True,
        )

        heavy_ranker_explicitly_disabled = heavy_ranker_enabled is False
        if heavy_ranker_enabled is None:
            heavy_ranker_enabled = self._boolean_env(
                "V2_HEAVY_RANKER_ENABLED", default=True
            )
        self.heavy_ranker_enabled = heavy_ranker_enabled
        self.ranker_device = os.getenv("V2_HEAVY_RANKER_DEVICE", "auto").strip().casefold()
        if self.ranker_device not in {"auto", "cpu", "cuda"}:
            raise ValueError("V2_HEAVY_RANKER_DEVICE must be auto, cpu or cuda")
        if heavy_ranker_traffic_percent is None:
            heavy_ranker_traffic_percent = (
                self._float_env(
                    "V2_HEAVY_RANKER_TRAFFIC_PERCENT",
                    default=100.0,
                    minimum=0.0,
                    maximum=100.0,
                )
                if self.heavy_ranker_enabled
                else 0.0
            )
        if not 0.0 <= float(heavy_ranker_traffic_percent) <= 100.0:
            raise ValueError("heavy_ranker_traffic_percent must be between 0 and 100")
        self.heavy_ranker_traffic_percent = float(heavy_ranker_traffic_percent)
        if not self.heavy_ranker_enabled and self.heavy_ranker_traffic_percent > 0:
            raise ValueError(
                "V2_HEAVY_RANKER_TRAFFIC_PERCENT must be 0 when the heavy ranker is disabled"
            )
        if heavy_ranker_required is None:
            heavy_ranker_required = (
                False
                if heavy_ranker_explicitly_disabled
                else self._boolean_env(
                    "V2_HEAVY_RANKER_REQUIRED", default=self.heavy_ranker_enabled
                )
            )
        self.heavy_ranker_required = heavy_ranker_required
        if self.heavy_ranker_required and not self.heavy_ranker_enabled:
            raise ValueError(
                "V2_HEAVY_RANKER_REQUIRED cannot be true while the heavy ranker is disabled"
            )
        if self.heavy_ranker_required and self.heavy_ranker_traffic_percent != 100.0:
            raise ValueError(
                "V2_HEAVY_RANKER_TRAFFIC_PERCENT must be 100 when the heavy ranker is required"
            )
        self.diversity_mode = os.getenv('V2_DIVERSITY_MODE', 'disabled').strip().casefold()
        if self.diversity_mode not in {'disabled', 'shadow', 'enabled'}:
            raise ValueError('V2_DIVERSITY_MODE must be disabled, shadow or enabled')
        self.diversity_traffic_percent = self._float_env('V2_DIVERSITY_TRAFFIC_PERCENT', default=0, minimum=0, maximum=100)
        self.diversity_policy = DiversityPolicy(
            relevance_weight=self._float_env('V2_DIVERSITY_RELEVANCE_WEIGHT', default=.7, minimum=0, maximum=1),
            duplicate_cosine=self._float_env('V2_DIVERSITY_DUPLICATE_COSINE', default=.98, minimum=.01, maximum=1),
            max_per_owner=self._int_env('V2_DIVERSITY_MAX_PER_OWNER', default=2, minimum=1),
            max_per_topic=self._int_env('V2_DIVERSITY_MAX_PER_TOPIC', default=5, minimum=1),
            max_per_category=self._int_env('V2_DIVERSITY_MAX_PER_CATEGORY', default=8, minimum=1),
            max_per_fork_family=self._int_env('V2_DIVERSITY_MAX_PER_FAMILY', default=1, minimum=1),
            minimum_exploration=self._int_env('V2_DIVERSITY_MIN_EXPLORATION', default=2, minimum=0),
        )
        if self.diversity_mode == 'enabled' and (not self.heavy_ranker_required or self.max_candidates > 150):
            raise ValueError('Enabled diversity requires strict-heavy ranking with at most150 candidates')
        if allow_unqualified_ranker is None:
            allow_unqualified_ranker = self._boolean_env(
                "V2_ALLOW_UNQUALIFIED_HEAVY_RANKER", default=True
            )
        if allow_unqualified_ranker and self.app_env == "production":
            raise ValueError(
                "V2_ALLOW_UNQUALIFIED_HEAVY_RANKER is a development-only override"
            )
        self.allow_unqualified_ranker = allow_unqualified_ranker
        self._counter_lock = threading.Lock()
        self._ranking_counters = {
            "requests_total": 0,
            "heavy_selected": 0,
            "heavy_served": 0,
            "hybrid_served": 0,
            "social_shadow_candidates": 0,
            "social_injected_candidates": 0,
            "social_lookup_failures": 0,
            "diversity_shadow_requests": 0, "diversity_served_requests": 0,
            "diversity_unavailable_requests": 0, "diversity_unknown_candidates": 0,
            "diversity_exploration_shortfall": 0, "diversity_search_exhausted": 0,
            **{f"fallback_{code.casefold()}": 0 for code in _FALLBACK_MESSAGES},
        }
        self.ranker: RankerService | None = None
        self.ranker_error: str | None = None
        self.heavy_model_version: str | None = None
        self.heavy_ranker_production_qualified = False
        if self.heavy_ranker_enabled:
            try:
                self.ranker = ranker or self._load_ranker()
                if not getattr(self.ranker, "ready", True):
                    raise RuntimeError("heavy ranker artifact is not loaded")
                self.heavy_ranker_production_qualified = bool(
                    getattr(self.ranker, "production_qualified", False)
                )
                if (
                    not self.heavy_ranker_production_qualified
                    and not self.allow_unqualified_ranker
                ):
                    raise RuntimeError(
                        "heavy ranker manifest is not production-qualified"
                    )
                ranker_version = str(
                    getattr(self.ranker, "model_version", "heavy-ranker-unknown")
                )
                self.heavy_model_version = ranker_version
            except Exception as exc:
                self.ranker = None
                self.ranker_error = "heavy ranker initialization failed"
                logger.error(
                    "V2 heavy ranker initialization failed "
                    "error_type=%s",
                    type(exc).__name__,
                )

        # Compatibility for callers that inspect the configured primary model.
        self.model_version = self.heavy_model_version or self.hybrid_model_version
        self._catalog_direction = None
        self._interest_vectors = None
        self._project_query = self._boolean_env("V2_FEED_RELEVANCE", default=False)
        policy = os.getenv("V2_FEED_RANKING_POLICY", "heavy").strip()
        if policy not in {"heavy", "fusion-v1", "interests-v1"}:
            raise ValueError("Unknown V2_FEED_RANKING_POLICY")
        if self._project_query and policy != "heavy":
            raise ValueError("V2_FEED_RELEVANCE cannot be combined with a new ranking policy")
        self.ranking_policy = "projected-fusion-v1" if self._project_query else policy
        self.feed_relevance_enabled = self.ranking_policy != "heavy"
        if self.feed_relevance_enabled and (
            not self.heavy_ranker_required or self.max_candidates > TOTAL_CANDIDATE_POOL
        ):
            raise ValueError("Feed relevance requires strict heavy ranking and a bounded pool")

    def warm_feed_relevance(self) -> None:
        """Estimate common repository content once, independently of any viewer."""
        if self.ranking_policy == "interests-v1" and self._interest_vectors is None:
            self._interest_vectors = precompute_interest_vectors()
        if not self._project_query or self._catalog_direction is not None:
            return
        sample_size = 256
        points, _ = self.client.scroll(
            collection_name=self.repository_collection,
            scroll_filter=self._eligible_filter(),
            limit=sample_size,
            with_payload=_REPOSITORY_RETRIEVAL_PAYLOAD_FIELDS,
            with_vectors=[QDRANT_VECTOR_NAME],
            **qdrant_timeout(self.qdrant_timeout_seconds),
        )
        vectors = [
            candidate.vector for point in points
            if (candidate := self._eligible_repository_point(point)) is not None
        ]
        if len(vectors) != sample_size:
            raise RetrievalDependencyError("Feed relevance needs 256 compatible repository vectors")
        mean = np.mean(vectors, axis=0)
        length = np.linalg.norm(mean)
        if not np.isfinite(length) or length < 1e-6:
            raise RetrievalDependencyError("Invalid catalog direction")
        self._catalog_direction = mean / length

    def _semantic_query(self, vector: list[float]) -> list[float]:
        # Remove only the shared component for nearest-neighbor lookup. The
        # ranker, capture and feedback must all see the original user vector.
        direction = self._catalog_direction
        if direction is None:
            return vector
        query = np.asarray(vector)
        residual = query - (query @ direction) * direction
        length = np.linalg.norm(residual)
        return (residual / length).tolist() if length > 1e-6 else vector

    def _ranking_ready(self) -> bool:
        if self._project_query:
            return self._catalog_direction is not None
        return self.ranking_policy != "interests-v1" or bool(self._interest_vectors)

    @staticmethod
    def _boolean_env(name: str, *, default: bool) -> bool:
        raw = os.getenv(name)
        if raw is None:
            return default
        normalized = raw.strip().casefold()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"{name} must be a boolean; got {raw!r}")

    @staticmethod
    def _int_env(name: str, *, default: int, minimum: int) -> int:
        raw = os.getenv(name)
        try:
            value = default if raw is None else int(raw.strip())
        except (AttributeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer") from exc
        if value < minimum:
            raise ValueError(f"{name} must be at least {minimum}")
        return value

    @staticmethod
    def _float_env(
        name: str,
        *,
        default: float,
        minimum: float,
        maximum: float,
    ) -> float:
        raw = os.getenv(name)
        try:
            value = default if raw is None else float(raw.strip())
        except (AttributeError, ValueError) as exc:
            raise ValueError(f"{name} must be a number") from exc
        if not math.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(f"{name} must be between {minimum} and {maximum}")
        return value

    @staticmethod
    def _csv_env(name: str, *, default: set[str]) -> set[str]:
        raw = os.getenv(name)
        if raw is None:
            return set(default)
        values = {item.strip() for item in raw.split(",") if item.strip()}
        if not values:
            raise ValueError(f"{name} must contain at least one value")
        return values

    def _load_ranker(self) -> RankerService:
        inference_dir = Path(__file__).resolve().parents[1] / "inference"
        return RankerService(
            model_path=str(inference_dir / "heavy_ranker.pt"),
            scaler_path=str(inference_dir / "feature_scaler.json"),
            manifest_path=str(inference_dir / "model_manifest.json"),
            expected_embedding_versions=self.compatible_embedding_versions,
            expected_embedding_model=self.embedding_model,
            expected_embedding_model_revision=self.embedding_model_revision,
            require_production_manifest=not self.allow_unqualified_ranker,
            device=self.ranker_device,
        )

    @staticmethod
    def _canonical_id(point: Any) -> str | None:
        payload = point.payload or {}
        candidate = str(payload.get("repo_id") or point.id)
        try:
            canonical = str(uuid.UUID(candidate))
        except (ValueError, AttributeError):
            return None
        has_canonical_payload = str(payload.get("repo_id")) == canonical
        return canonical if str(point.id) == canonical and has_canonical_payload else None

    @staticmethod
    def _vector(value: Any, preferred: str | None = None) -> list[float] | None:
        if value is None:
            return None
        if isinstance(value, dict):
            if preferred and preferred in value:
                return list(value[preferred])
            if len(value) == 1:
                return list(next(iter(value.values())))
            return None
        return list(value)

    def _eligible_filter(
        self, *, exclude_repo_ids: set[str | int] | None = None, global_catalog: bool = False
    ) -> models.Filter:
        # Filtering in Qdrant happens before the retrieval limit is applied, so
        # stale pre-contract points cannot crowd valid backend repositories out.
        must: list[Any] = [
            models.FieldCondition(
                key=REPOSITORY_SERVING_ELIGIBILITY_FIELD,
                match=models.MatchValue(
                    value=REPOSITORY_SERVING_ELIGIBILITY_VERSION
                ),
            ),
            models.FieldCondition(
                key="content_version",
                range=models.Range(gte=self.required_content_version),
            ),
            models.FieldCondition(
                key="embedding_dim",
                match=models.MatchValue(value=self.embedding_dim),
            ),
            models.FieldCondition(
                key="embedding_model",
                match=models.MatchAny(any=list(self.embedding_model_names)),
            ),
            models.FieldCondition(
                key="embedding_version",
                match=models.MatchAny(
                    any=sorted(self.compatible_embedding_versions)
                ),
            ),
            models.FieldCondition(
                key="model_version",
                match=models.MatchAny(any=list(self.embedding_model_names)),
            ),
            models.FieldCondition(
                key="feature_spec_version",
                match=models.MatchValue(value=self.required_feature_spec_version),
            ),
        ]
        if not self.allow_missing_embedding_revision:
            must.append(
                models.FieldCondition(
                    key="embedding_model_revision",
                    match=models.MatchValue(value=self.embedding_model_revision),
                )
            )
        if self._candidate_ids is not None and not global_catalog:
            must.append(models.HasIdCondition(has_id=sorted(self._candidate_ids)))
        # The store uses canonical backend UUIDs as point IDs, and
        # _canonical_id rejects points whose payload and point ID disagree.
        # Exclude history before *every* channel's bounded selection so a
        # viewed top pool cannot hide eligible unseen repositories behind it.
        lifecycle_exclusions = ([
            models.FieldCondition(key=field, match=models.MatchValue(value=True))
            for field in ("lifecycle_archived", "lifecycle_disabled")
        ] if self.lifecycle_policy == POLICY_VERSION else [])
        return models.Filter(
            must=must,
            must_not=(lifecycle_exclusions + (
                [models.HasIdCondition(has_id=sorted(
                    exclude_repo_ids,
                    key=lambda value: (0, value) if isinstance(value, int) else (1, value),
                ))]
                if exclude_repo_ids else []
            )) or None,
        )

    def _eligible_repository_point(
        self,
        point: Any,
        cache: dict[tuple[str, bool], _EligibleRepositoryPoint | None] | None = None,
        *,
        require_vector: bool = True,
    ) -> _EligibleRepositoryPoint | None:
        point_id = str(getattr(point, "id", ""))
        if self._candidate_ids is not None and point_id not in self._candidate_ids:
            return None
        cache_key = (point_id, require_vector)
        if cache is not None and cache_key in cache:
            return cache[cache_key]

        eligible: _EligibleRepositoryPoint | None = None
        try:
            repo_id = self._canonical_id(point)
            if repo_id is None:
                raise ValueError("repository identity is not canonical")
            payload = dict(point.payload or {})
            validate_diversity_metadata(payload)
            if self.lifecycle_policy == POLICY_VERSION and lifecycle_excluded(payload):
                raise ValueError("repository lifecycle excludes new selection")
            revision = payload.get("embedding_model_revision")
            if (
                payload.get(REPOSITORY_SERVING_ELIGIBILITY_FIELD)
                != REPOSITORY_SERVING_ELIGIBILITY_VERSION
            ):
                raise ValueError("repository serving eligibility is missing")
            if int(payload.get("content_version", 0)) < self.required_content_version:
                raise ValueError("content version is below the serving minimum")
            if int(payload.get("embedding_dim", 0)) != self.embedding_dim:
                raise ValueError("embedding dimension is incompatible")
            if payload.get("embedding_model") not in self.embedding_model_names:
                raise ValueError("embedding model is incompatible")
            if revision is None and self.allow_missing_embedding_revision:
                pass
            elif str(revision) != self.embedding_model_revision:
                raise ValueError("embedding model revision is incompatible")
            embedding_version = str(payload.get("embedding_version") or "")
            if embedding_version not in self.compatible_embedding_versions:
                raise ValueError("embedding version is incompatible")
            if payload.get("model_version") not in self.embedding_model_names:
                raise ValueError("repository model version is incompatible")

            if (
                str(payload.get("feature_spec_version"))
                != self.required_feature_spec_version
            ):
                raise ValueError("ranker feature specification is incompatible")
            for feature_name in FEATURE_ORDER:
                if feature_name == "skill_match_score":
                    continue
                if feature_name not in payload:
                    raise ValueError(f"ranker feature {feature_name} is missing")
                value = payload[feature_name]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                ):
                    raise ValueError(f"ranker feature {feature_name} is invalid")

            vector = None
            if require_vector:
                vector = validate_embedding_vector(
                    self._vector(getattr(point, "vector", None), QDRANT_VECTOR_NAME),
                    expected_size=self.embedding_dim,
                    field_name=f"repository vector {repo_id}",
                )
            eligible = _EligibleRepositoryPoint(
                point=point,
                repo_id=repo_id,
                payload=payload,
                vector=vector,
                embedding_version=embedding_version,
            )
        except (TypeError, ValueError) as exc:
            logger.debug(
                "Rejected ineligible V2 repository point %s: %s",
                point_id or "<unknown>",
                exc,
            )

        if cache is not None:
            cache[cache_key] = eligible
        return eligible

    @span_scope("recommendation", stage="qdrant")
    def _fetch_user_profile(self, user_id: str) -> list[Any]:
        return self.client.retrieve(
            collection_name=self.user_collection,
            ids=[user_point_id(user_id)],
            with_vectors=True,
            with_payload=([*_USER_RETRIEVAL_PAYLOAD_FIELDS, "last_feedback_version"]
                          if self.ranking_policy == "interests-v1" else _USER_RETRIEVAL_PAYLOAD_FIELDS),
            **qdrant_timeout(self.qdrant_timeout_seconds),
        )

    def _fetch_user_model(self, user_id: str) -> list[Any]:
        # A single owned read supplies baseline, ledgers and every revision.
        return self.client.retrieve(collection_name=self.user_collection, ids=[user_point_id(user_id)],
                                    with_payload=True, with_vectors=True, **qdrant_timeout(self.qdrant_timeout_seconds))

    def _fetch_user_profile_for_capture(self, user_id: str) -> list[Any]:
        return self.client.retrieve(
            collection_name=self.user_collection,
            ids=[user_point_id(user_id)],
            with_vectors=True,
            with_payload=[*_USER_RETRIEVAL_PAYLOAD_FIELDS, "profile_version", "last_feedback_version",
                          "feedback_state_revision", "embedding_version"],
            **qdrant_timeout(self.qdrant_timeout_seconds),
        )

    def _profile_from_points(
        self, user_id: str, points: list[Any],
    ) -> tuple[list[float] | None, dict[str, Any]]:
        canonical = user_point_id(user_id)
        if not points:
            return None, {}
        by_id = {str(point.id): point for point in points}
        point = by_id.get(canonical)
        if not point:
            return None, {}
        payload = dict(point.payload or {})
        if payload.get("model_policy_sha256") is not None:
            raise RetrievalDependencyError("negotiated user state requires an applied session model context")
        try:
            vector = validate_embedding_vector(
                self._vector(point.vector, TARGET_VECTOR_NAME),
                expected_size=self.embedding_dim,
                field_name="user profile vector",
            )
            payload_dim = payload.get("embedding_dim")
            if payload_dim is not None and int(payload_dim) != self.embedding_dim:
                raise ValueError("user profile embedding dimension is incompatible")
            payload_model = payload.get("embedding_model")
            if payload_model is not None and payload_model not in self.embedding_model_names:
                raise ValueError("user profile embedding model is incompatible")
            payload_revision = payload.get("embedding_model_revision")
            if (
                payload_revision is None
                and self.allow_missing_embedding_revision
            ):
                pass
            elif str(payload_revision) != self.embedding_model_revision:
                raise ValueError("user profile embedding revision is incompatible")
            return vector, payload
        except (TypeError, ValueError) as exc:
            logger.warning("Ignoring incompatible user profile vector: %s", exc)
            return None, payload

    def _user_profile(self, user_id: str) -> tuple[list[float] | None, dict[str, Any]]:
        with RetrievalWork() as work:
            points = work.result(work.submit("profile", self._fetch_user_profile, user_id))
        return self._profile_from_points(user_id, points)

    def _user_vector(self, user_id: str) -> list[float] | None:
        """Compatibility wrapper retained for existing callers and tests."""
        vector, _ = self._user_profile(user_id)
        return vector

    @staticmethod
    def _profile_terms(payload: dict[str, Any]) -> list[str]:
        terms: list[str] = []
        for field_name in ("skills", "tech_stack", "interests", "topics"):
            raw = payload.get(field_name)
            values = raw if isinstance(raw, (list, tuple, set)) else [raw]
            for value in values:
                if value is not None and (text := str(value).strip()):
                    terms.append(text)
        return list(dict.fromkeys(terms))

    def _candidate_read_budget(self) -> _CandidateReadBudget:
        deadline = current_deadline()
        seconds = (
            deadline.remaining()
            if deadline is not None else recommendation_timeout_seconds()
        )
        return _CandidateReadBudget(
            self.max_candidates * _CANDIDATE_READ_MULTIPLIER,
            time.monotonic() + seconds,
        )

    @span_scope("recommendation", stage="qdrant")
    def _fetch_semantic(
        self,
        vector: list[float],
        limit: int,
        *,
        include_vectors: bool,
        exclude_repo_ids: set[str | int] | None,
    ) -> Any:
        return self.client.query_points(
            collection_name=self.repository_collection,
            query=vector,
            using=QDRANT_VECTOR_NAME,
            query_filter=self._eligible_filter(exclude_repo_ids=exclude_repo_ids),
            limit=min(limit, self.max_candidates),
            with_payload=(
                _REPOSITORY_RETRIEVAL_PAYLOAD_FIELDS
                + (_HEAVY_RANKER_PAYLOAD_FIELDS if include_vectors else [])
            ),
            with_vectors=[QDRANT_VECTOR_NAME] if include_vectors else False,
            **qdrant_timeout(self.qdrant_timeout_seconds),
        )

    @span_scope("recommendation", stage="qdrant")
    def _fetch_retained_vectors(self, repo_ids: list[str]) -> list[Any]:
        return self.client.retrieve(
            collection_name=self.repository_collection,
            ids=repo_ids,
            with_payload=(
                _REPOSITORY_RETRIEVAL_PAYLOAD_FIELDS + _HEAVY_RANKER_PAYLOAD_FIELDS
            ),
            with_vectors=[QDRANT_VECTOR_NAME],
            **qdrant_timeout(self.qdrant_timeout_seconds),
        )

    @span_scope("recommendation", stage="qdrant")
    def _fetch_social_candidates(self, repo_ids: list[str]) -> list[Any]:
        return self.client.retrieve(
            collection_name=self.repository_collection, ids=repo_ids,
            with_payload=_REPOSITORY_RETRIEVAL_PAYLOAD_FIELDS,
            with_vectors=False,
            **qdrant_timeout(self.qdrant_timeout_seconds),
        )

    def _fetch_lifecycle_social_candidates(self, repo_ids: list[str], limit: int) -> list[Any]:
        # The input contract bounds the complete identity set to 100. Apply
        # lifecycle/compatibility before Qdrant's read limit; source-score caps
        # are applied only after this eligible lookup, never before it.
        eligible = self._eligible_filter()
        eligible.must = [*(eligible.must or []), models.HasIdCondition(has_id=repo_ids)]
        records, _ = self.client.scroll(
            collection_name=self.repository_collection, scroll_filter=eligible,
            limit=limit, with_payload=_REPOSITORY_RETRIEVAL_PAYLOAD_FIELDS,
            with_vectors=False, **qdrant_timeout(self.qdrant_timeout_seconds),
        )
        return records

    def _hydrate_retained_candidates(
        self,
        ranked: list[RankedRepository],
        metadata: dict[str, dict[str, Any]],
    ) -> tuple[list[RankedRepository], dict[str, list[float] | None]]:
        if not ranked:
            return [], {}
        # Fusion and max-candidate selection have already deduplicated IDs.
        # Keep this defensive bound if another caller reuses this helper.
        ids = list(dict.fromkeys(item.repo_id for item in ranked))[:self.max_candidates]
        with RetrievalWork() as work:
            records = work.result(work.submit(
                "vectors", self._fetch_retained_vectors, ids,
            ))
        requested = set(ids)
        eligible: dict[str, _EligibleRepositoryPoint] = {}
        seen: set[str] = set()
        for record in records:
            point_id = str(getattr(record, "id", ""))
            if point_id not in requested:
                continue
            if point_id in seen:
                # Ambiguous duplicate responses must not choose a version by
                # response order, even if a broken client returns two copies.
                eligible.pop(point_id, None)
                continue
            seen.add(point_id)
            # Never use the payload-only eligibility cache for this second read.
            point = self._eligible_repository_point(record, require_vector=True)
            previous = metadata.get(point_id)
            if point is None or previous is None:
                continue
            # Do not combine a stale semantic/discovery score with newer
            # content, feature or eligibility metadata. Deleted/changed points
            # are dropped from heavy input AND any optional hybrid fallback.
            if any(
                previous.get(field) != point.payload.get(field)
                for field in _REPOSITORY_RETRIEVAL_PAYLOAD_FIELDS
            ):
                continue
            eligible[point_id] = point
        retained = [item for item in ranked if item.repo_id in eligible]
        vectors = {repo_id: point.vector for repo_id, point in eligible.items()}
        for repo_id, point in eligible.items():
            metadata[repo_id] = point.payload
        return retained, vectors

    def _collect_semantic(
        self, response: Any,
        cache: dict[tuple[str, bool], _EligibleRepositoryPoint | None] | None,
        *, include_vectors: bool,
    ) -> list[tuple[_EligibleRepositoryPoint, float]]:
        eligible: list[tuple[_EligibleRepositoryPoint, float]] = []
        for point in response.points:
            candidate = self._eligible_repository_point(
                point,
                cache,
                require_vector=include_vectors,
            )
            if candidate is not None:
                eligible.append((candidate, float(point.score)))
        return eligible

    def _semantic(
        self,
        vector: list[float],
        limit: int,
        cache: dict[tuple[str, bool], _EligibleRepositoryPoint | None] | None = None,
        *,
        include_vectors: bool = True,
        exclude_repo_ids: set[str | int] | None = None,
        minimum_candidates: int | None = None,
        budget: _CandidateReadBudget | None = None,
        work: RetrievalWork | None = None,
    ) -> list[tuple[_EligibleRepositoryPoint, float]]:
        target = min(limit, self.max_candidates)
        minimum = min(
            target, minimum_candidates if minimum_candidates is not None else target
        )
        budget = budget or self._candidate_read_budget()
        excluded: set[str | int] = set(exclude_repo_ids or ())
        eligible: dict[str, tuple[_EligibleRepositoryPoint, float]] = {}
        with RetrievalWork() if work is None else nullcontext(work) as active_work:
            for _ in range(_MAX_RETRIEVAL_ROUNDS):
                read_limit = budget.reserve(target - len(eligible))
                if not read_limit:
                    break
                try:
                    response = active_work.result(active_work.submit(
                        "semantic", self._fetch_semantic, vector, read_limit,
                        include_vectors=include_vectors, exclude_repo_ids=set(excluded),
                    ))
                except CooperativeDeadlineExceeded:
                    raise
                except Exception:
                    if not eligible:
                        raise
                    # A failed optional refill must not discard a successful read.
                    logger.warning("V2 semantic refill failed; retaining partial candidates")
                    break
                points = response.points
                before = len(eligible)
                for candidate, score in self._collect_semantic(
                    response, cache, include_vectors=include_vectors,
                ):
                    if candidate.repo_id not in excluded and math.isfinite(score):
                        eligible.setdefault(candidate.repo_id, (candidate, score))
                record_candidate_read("semantic", points, len(eligible) - before)
                if len(eligible) >= minimum or len(points) < read_limit:
                    break
                new_ids = _read_point_ids(points) - excluded
                if not new_ids:
                    break
                excluded.update(new_ids)
        return list(eligible.values())[:target]

    @span_scope("recommendation", stage="qdrant")
    def _fetch_discovery_channel(
        self,
        channel: str,
        per_channel: int,
        *,
        include_vectors: bool,
        exclude_repo_ids: set[str | int] | None,
    ) -> list[Any]:
        records, _ = self.client.scroll(
            collection_name=self.repository_collection,
            scroll_filter=self._eligible_filter(exclude_repo_ids=exclude_repo_ids),
            limit=per_channel,
            order_by=models.OrderBy(
                key=REPOSITORY_DISCOVERY_CHANNELS[channel],
                direction=models.Direction.DESC,
            ),
            with_payload=(
                _REPOSITORY_RETRIEVAL_PAYLOAD_FIELDS
                + (_HEAVY_RANKER_PAYLOAD_FIELDS if include_vectors else [])
            ),
            with_vectors=[QDRANT_VECTOR_NAME] if include_vectors else False,
            **qdrant_timeout(self.qdrant_timeout_seconds),
        )
        return records

    def _start_discovery(
        self, work: RetrievalWork, limit: int, *, include_vectors: bool,
        exclude_repo_ids: set[str | int] | None,
        budget: _CandidateReadBudget,
    ) -> list[tuple[str, Future]]:
        target = min(limit, self.max_candidates)
        per_channel = min(self.max_candidates, max(25, math.ceil(target / 2)))
        futures = []
        for channel in _DISCOVERY_SOURCES:
            read_limit = budget.reserve(per_channel)
            if not read_limit:
                break
            futures.append((channel, work.submit(
                channel, self._fetch_discovery_channel, channel, read_limit,
                include_vectors=include_vectors, exclude_repo_ids=exclude_repo_ids,
            )))
        return futures

    def _collect_discovery_channels(
        self,
        work: RetrievalWork,
        futures: list[tuple[str, Future]],
        cache: dict[tuple[str, bool], _EligibleRepositoryPoint | None] | None,
        *,
        include_vectors: bool,
        requested_per_channel: int,
        exclude_repo_ids: set[str | int] | None = None,
        existing_repo_ids: set[str] | None = None,
    ) -> tuple[list[list[tuple[_EligibleRepositoryPoint, str]]], int, bool, set[str | int]]:
        channel_points: list[list[tuple[_EligibleRepositoryPoint, str]]] = []
        successful_channels = 0
        all_short = True
        fresh_ids: set[str] = set(existing_repo_ids or ())
        read_ids: set[str | int] = set()
        excluded = exclude_repo_ids or set()
        # Completion order must never affect candidate eligibility or fusion.
        # Only this admitted request worker validates and publishes its pool.
        for channel, future in futures:
            read_succeeded = False
            try:
                records = work.result(future)
            except CooperativeDeadlineExceeded:
                raise
            except Exception as exc:
                logger.error(
                    "V2 discovery channel failed",
                    extra={
                        "retrieval_context": {
                            "channel": channel,
                            "error_type": type(exc).__name__,
                        }
                    },
                )
                records = []
            else:
                read_succeeded = True
                successful_channels += 1
                read_ids.update(_read_point_ids(records))
                if len(records) >= requested_per_channel:
                    all_short = False
            eligible_points: list[tuple[_EligibleRepositoryPoint, str]] = []
            for point in records[:self.max_candidates]:
                candidate = self._eligible_repository_point(
                    point, cache, require_vector=include_vectors,
                )
                if candidate is not None:
                    eligible_points.append((candidate, _DISCOVERY_SOURCES[channel]))
            fresh = {
                point.repo_id for point, _source in eligible_points
                if point.repo_id not in excluded and point.repo_id not in fresh_ids
            }
            fresh_ids.update(fresh)
            if read_succeeded:
                record_candidate_read(channel, records, len(fresh))
            channel_points.append(eligible_points)

        if successful_channels == 0:
            raise RetrievalDependencyError(
                "all bounded Qdrant discovery channels were unavailable"
            )

        return channel_points, successful_channels, all_short, read_ids

    @staticmethod
    def _merge_discovery_channels(
        channel_points: list[list[tuple[_EligibleRepositoryPoint, str]]],
        target: int,
        exclude_repo_ids: set[str] | None = None,
    ) -> list[tuple[_EligibleRepositoryPoint, str]]:
        # Round-robin prevents one discovery signal from monopolizing the
        # ranker pool before cross-channel deduplication.
        combined: list[tuple[_EligibleRepositoryPoint, str]] = []
        seen_repo_ids: set[str] = set()
        excluded = exclude_repo_ids or set()
        for index in range(max((len(points) for points in channel_points), default=0)):
            for points in channel_points:
                if index < len(points):
                    point, source = points[index]
                    repo_id = point.repo_id
                    if repo_id in seen_repo_ids or repo_id in excluded:
                        continue
                    seen_repo_ids.add(repo_id)
                    combined.append((point, source))
                    if len(combined) >= target:
                        return combined
        return combined

    def _collect_discovery(
        self,
        work: RetrievalWork,
        futures: list[tuple[str, Future]],
        limit: int,
        cache: dict[tuple[str, bool], _EligibleRepositoryPoint | None] | None = None,
        *,
        include_vectors: bool = True,
        exclude_repo_ids: set[str | int] | None = None,
        minimum_candidates: int | None = None,
        existing_repo_ids: set[str] | None = None,
        budget: _CandidateReadBudget | None = None,
        max_rounds: int = _MAX_RETRIEVAL_ROUNDS,
    ) -> list[tuple[_EligibleRepositoryPoint, str]]:
        target = min(limit, self.max_candidates)
        minimum = min(
            target, minimum_candidates if minimum_candidates is not None else target
        )
        budget = budget or self._candidate_read_budget()
        excluded: set[str | int] = set(exclude_repo_ids or ())
        existing = set(existing_repo_ids or ())
        per_channel = min(self.max_candidates, max(25, math.ceil(target / 2)))
        pending = futures
        read_limits: dict[str, int] = {}
        combined: dict[str, tuple[_EligibleRepositoryPoint, str]] = {}
        successful_channels = 0
        for round_index in range(max_rounds):
            channel_points: list[list[tuple[_EligibleRepositoryPoint, str]]] = []
            next_channels: list[str] = []
            round_records: list = []
            round_fresh_ids: set[str] = set()
            for channel, future in pending:
                read_limit = read_limits.get(channel, per_channel)
                try:
                    records = work.result(future)
                except CooperativeDeadlineExceeded:
                    raise
                except Exception as exc:
                    logger.error(
                        "V2 discovery channel failed",
                        extra={"retrieval_context": {
                            "channel": channel, "error_type": type(exc).__name__,
                        }},
                    )
                    continue
                successful_channels += 1
                round_records.extend(records)
                eligible_points = []
                fresh = set()
                for point in records:
                    candidate = self._eligible_repository_point(
                        point, cache, require_vector=include_vectors
                    )
                    if candidate is not None and candidate.repo_id not in excluded:
                        eligible_points.append((candidate, _DISCOVERY_SOURCES[channel]))
                        if (
                            candidate.repo_id not in combined
                            and candidate.repo_id not in existing
                            and candidate.repo_id not in round_fresh_ids
                        ):
                            fresh.add(candidate.repo_id)
                round_fresh_ids.update(fresh)
                record_candidate_read(channel, records, len(fresh))
                channel_points.append(eligible_points)
                if len(records) >= read_limit:
                    next_channels.append(channel)

            # Retain the original round-robin source balance and blending with
            # semantic candidates. Exclusions are request-local, never cached.
            round_size = max((len(points) for points in channel_points), default=0)
            for index in range(round_size):
                for points in channel_points:
                    if index < len(points) and len(combined) < target:
                        point, source = points[index]
                        combined.setdefault(point.repo_id, (point, source))
            if (
                len(existing | combined.keys()) >= minimum
                or len(combined) >= target
                or not next_channels
                or round_index + 1 == max_rounds
            ):
                break
            new_ids = _read_point_ids(round_records) - excluded
            if not new_ids:
                break
            excluded.update(new_ids)
            pending = []
            read_limits = {}
            for channel in next_channels:
                read_limit = budget.reserve(per_channel)
                if not read_limit:
                    break
                read_limits[channel] = read_limit
                pending.append((channel, work.submit(
                    channel, self._fetch_discovery_channel, channel, read_limit,
                    include_vectors=include_vectors, exclude_repo_ids=set(excluded),
                )))

        if successful_channels == 0:
            if time.monotonic() >= budget.deadline:
                raise RecommendationDeadlineExceeded("candidate retrieval deadline exceeded")
            raise RetrievalDependencyError(
                "all bounded Qdrant discovery channels were unavailable"
            )
        return list(combined.values())

    def _discovery_revision(self) -> DiscoveryRevision | None:
        check_deadline()
        provider = self._discovery_revision_provider
        if provider is None:
            return None
        try:
            revision = provider()
        except CooperativeDeadlineExceeded:
            raise
        except Exception:
            return None  # A missing authority is a bypass, never a stale hit.
        check_deadline()
        return revision if isinstance(revision, DiscoveryRevision) else None

    def _prepare_discovery(
        self, work: RetrievalWork, plan: _DiscoveryPlan, limit: int, *,
        include_vectors: bool, exclude_repo_ids: set[str] | None,
    ) -> None:
        plan.budget = plan.budget or self._candidate_read_budget()
        # Status transitions must take effect at the completed refresh boundary,
        # even when a shared cache still holds pre-transition payload snapshots.
        revision = (None if include_vectors or self.lifecycle_policy == POLICY_VERSION
                    else self._discovery_revision())
        if revision is not None:
            per_channel = min(self.max_candidates, max(
                25, math.ceil((min(limit, self.max_candidates) * 2) / len(_DISCOVERY_SOURCES)),
            ))
            # Exclusions, profiles, social context, users and generation seeds
            # are deliberately absent. Cache scope is one retriever/client.
            namespace = (
                self._discovery_cache_scope, self.repository_collection, QDRANT_VECTOR_NAME,
                revision.corpus, revision.eligibility,
                REPOSITORY_SERVING_ELIGIBILITY_FIELD, REPOSITORY_SERVING_ELIGIBILITY_VERSION,
                self.required_content_version, self.embedding_dim, self.embedding_model,
                self.embedding_model_revision, self.allow_missing_embedding_revision,
                tuple(sorted(self.compatible_embedding_versions)),
                self.required_feature_spec_version, self.hybrid_model_version,
                tuple((channel, REPOSITORY_DISCOVERY_CHANNELS[channel])
                      for channel in _DISCOVERY_SOURCES),
                per_channel,
            )
            plan.lease = self._discovery_cache.reserve(namespace)
            plan.revision = revision
            if plan.lease is not None and not plan.lease.owner:
                return
        plan.futures = self._start_discovery(
            work, limit, include_vectors=include_vectors,
            exclude_repo_ids=None if plan.lease is not None else exclude_repo_ids,
            budget=plan.budget,
        )

    def _release_discovery(self, plan: _DiscoveryPlan) -> None:
        # Called outside RetrievalWork, after its actual child-worker drain.
        if plan.lease is not None:
            self._discovery_cache.fail(plan.lease)
            self._discovery_cache.release(plan.lease)

    def _encode_discovery_pool(
        self, channels: list[list[tuple[_EligibleRepositoryPoint, str]]], *,
        all_short: bool,
    ) -> bytes:
        rows: list[list[list[Any]]] = []
        for channel in channels:
            encoded_channel: list[list[Any]] = []
            for point, _source in channel:
                payload: dict[str, Any] = {}
                for name in _REPOSITORY_RETRIEVAL_PAYLOAD_FIELDS:
                    if name not in point.payload:
                        continue
                    value = point.payload[name]
                    # The public retrieval projection is scalar. Refuse odd or
                    # enormous optional payloads rather than retaining them.
                    if not isinstance(value, (str, int, float, bool, type(None))):
                        raise ValueError("non-scalar discovery payload is not cacheable")
                    if isinstance(value, str) and len(value) > 4096:
                        raise ValueError("discovery payload field is too large")
                    payload[name] = value
                encoded_channel.append([point.repo_id, payload])
            rows.append(encoded_channel)
        chunks: list[bytes] = []
        size = 0
        encoder = json.JSONEncoder(allow_nan=False, separators=(",", ":"))
        for chunk in encoder.iterencode({"channels": rows, "all_short": all_short}):
            encoded = chunk.encode()
            size += len(encoded)
            if size > self._discovery_cache.max_bytes:
                raise ValueError("discovery pool exceeds its byte bound")
            chunks.append(encoded)
        return b"".join(chunks)

    def _checked_discovery_pool_current(
        self, plan: _DiscoveryPlan, *, cached_pool: bool,
    ) -> bool:
        # Refill I/O may outlive the authority snapshot or the original TTL.
        # Reusing a checked pool must never silently renew either guarantee.
        if self._discovery_revision() != plan.revision:
            return False
        if plan.lease is None or not self._discovery_cache.lease_fresh(plan.lease):
            return False
        if cached_pool:
            try:
                self._discovery_cache.result(plan.lease)
            except CooperativeDeadlineExceeded:
                raise
            except Exception:
                return False
        return True

    def _complete_discovery(
        self, work: RetrievalWork, plan: _DiscoveryPlan, limit: int,
        cache: dict[tuple[str, bool], _EligibleRepositoryPoint | None] | None, *,
        include_vectors: bool, exclude_repo_ids: set[str] | None,
        minimum_candidates: int | None = None,
        existing_repo_ids: set[str] | None = None,
    ) -> list[tuple[_EligibleRepositoryPoint, str]]:
        target = min(limit, self.max_candidates)
        minimum = min(target, minimum_candidates if minimum_candidates is not None else target)
        existing = set(existing_repo_ids or ())
        budget = plan.budget or self._candidate_read_budget()
        lease = plan.lease
        if lease is None:
            return self._collect_discovery(
                work, plan.futures, limit, cache, include_vectors=include_vectors,
                exclude_repo_ids=exclude_repo_ids,
                minimum_candidates=minimum, existing_repo_ids=existing, budget=budget,
            )
        partial: list[tuple[_EligibleRepositoryPoint, str]] | None = None
        partial_is_cached = False
        try:
            if lease.owner:
                per_channel = min(self.max_candidates, max(25, math.ceil(target / 2)))
                channels, succeeded, all_short, plan.read_ids = self._collect_discovery_channels(
                    work, plan.futures, None, include_vectors=False,
                    requested_per_channel=per_channel,
                    exclude_repo_ids=exclude_repo_ids,
                    existing_repo_ids=existing,
                )
                # Keep validated request-local candidates if encoding or
                # publishing the shared pool fails. They are never cached.
                partial = self._merge_discovery_channels(
                    channels, target, exclude_repo_ids,
                )
                if succeeded != len(_DISCOVERY_SOURCES):
                    self._discovery_cache.fail(lease)
                    if len(existing | {point.repo_id for point, _ in partial}) >= minimum:
                        return partial
                    raise RuntimeError("partial discovery refresh is not cacheable")
                # Explicit public projection only: no raw point payload or
                # per-request eligibility cache enters shared storage.
                data = self._encode_discovery_pool(channels, all_short=all_short)
            else:
                data = self._discovery_cache.result(lease)
            # A refresh or a hit cannot cross a corpus/eligibility transition.
            # Authorities must use monotonic/non-reused tokens (no ABA).
            if self._discovery_revision() != plan.revision:
                raise RuntimeError("discovery revision changed during lookup")
            if lease.owner:
                self._discovery_cache.publish(lease, data)
                data = self._discovery_cache.result(lease)
            decoded = json.loads(data)
            local_channels: list[list[tuple[_EligibleRepositoryPoint, str]]] = []
            for channel, rows in zip(_DISCOVERY_SOURCES, decoded["channels"]):
                local_points: list[tuple[_EligibleRepositoryPoint, str]] = []
                for repo_id, payload in rows:
                    point = self._eligible_repository_point(
                        SimpleNamespace(id=repo_id, payload=payload, vector=None),
                        require_vector=False,
                    )
                    if point is not None:
                        local_points.append((point, _DISCOVERY_SOURCES[channel]))
                local_channels.append(local_points)
            result = self._merge_discovery_channels(
                local_channels, min(limit, self.max_candidates), exclude_repo_ids,
            )
            if (
                len(existing | {point.repo_id for point, _ in result}) >= minimum
                or (not exclude_repo_ids and decoded["all_short"])
            ):
                return result
            # Preserve this already-checked pool across refill. It is still a
            # historical snapshot, not a newly refreshed result; recheck its
            # authority and original TTL immediately before any later reuse.
            partial = result
            partial_is_cached = True
            # Refill is per-request, server-filtered BEFORE channel limits and
            # never written back into the shared unfiltered pool.
        except CooperativeDeadlineExceeded:
            raise
        except RetrievalDependencyError:
            # Every channel already settled. Do not repeat a wholly failed
            # owner's refresh; semantic fallback may still serve this request.
            self._discovery_cache.fail(lease)
            raise
        except Exception:
            if lease.owner:
                # Do not clear a flight while any admitted refresh I/O runs.
                for _channel, future in plan.futures:
                    try:
                        future.result()
                    except BaseException:
                        pass
                self._discovery_cache.fail(lease)
                # A changed authority or expired lease invalidates the owner's
                # initial points and exclusions before fresh retrieval.
                if not self._checked_discovery_pool_current(plan, cached_pool=False):
                    partial = None
                    plan.read_ids.clear()
        refill_exclusions: set[str | int] = set(exclude_repo_ids or ()) | plan.read_ids
        futures = self._start_discovery(
            work, limit, include_vectors=include_vectors, exclude_repo_ids=refill_exclusions,
            budget=budget,
        )
        try:
            refill = self._collect_discovery(
                work, futures, limit, cache, include_vectors=include_vectors,
                exclude_repo_ids=refill_exclusions,
                minimum_candidates=minimum,
                existing_repo_ids=existing | {point.repo_id for point, _ in (partial or [])},
                budget=budget,
                max_rounds=2 if lease.owner else _MAX_RETRIEVAL_ROUNDS,
            )
        except RetrievalDependencyError:
            if partial and self._checked_discovery_pool_current(
                plan, cached_pool=partial_is_cached,
            ):
                return partial  # Still-valid checked points, not fabricated fresh data.
            raise
        combined = self._merge_discovery_channels(
            [partial or [], refill], min(limit, self.max_candidates), exclude_repo_ids,
        )
        if partial and self._checked_discovery_pool_current(
            plan, cached_pool=partial_is_cached,
        ):
            return combined
        return refill

    def discovery_cache_status(self) -> dict[str, Any]:
        return {
            "revision_provider_configured": self._discovery_revision_provider is not None,
            **self._discovery_cache.snapshot(),
        }

    def _discovery(
        self,
        limit: int,
        cache: dict[tuple[str, bool], _EligibleRepositoryPoint | None] | None = None,
        *,
        include_vectors: bool = True,
        exclude_repo_ids: set[str] | None = None,
        minimum_candidates: int | None = None,
        existing_repo_ids: set[str] | None = None,
        budget: _CandidateReadBudget | None = None,
    ) -> list[tuple[_EligibleRepositoryPoint, str]]:
        plan = _DiscoveryPlan(budget=budget)
        try:
            with RetrievalWork() as work:
                self._prepare_discovery(
                    work, plan, limit, include_vectors=include_vectors,
                    exclude_repo_ids=exclude_repo_ids,
                )
                return self._complete_discovery(
                    work, plan, limit, cache, include_vectors=include_vectors,
                    exclude_repo_ids=exclude_repo_ids,
                    minimum_candidates=minimum_candidates,
                    existing_repo_ids=existing_repo_ids,
                )
        finally:
            self._release_discovery(plan)

    @staticmethod
    def _number(value: Any, *, default: float = 0.0) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        return number if math.isfinite(number) else default

    @staticmethod
    def _discovery_score(payload: dict[str, Any]) -> tuple[float, str]:
        stars = max(0, int(QdrantV2Retriever._number(payload.get("star_count"))))
        velocity = max(
            0.0,
            QdrantV2Retriever._number(
                payload.get("trend_velocity") or payload.get("delta_7d")
            ),
        )
        activity = max(
            0.0, QdrantV2Retriever._number(payload.get("activity_score"))
        )
        raw_pushed_days = payload.get("pushed_days_ago")
        pushed_days = (
            999
            if raw_pushed_days is None
            else max(0, int(QdrantV2Retriever._number(raw_pushed_days, default=999)))
        )
        freshness = math.exp(-pushed_days / 60)
        score = (
            0.35 * math.log1p(stars)
            + 0.35 * math.log1p(velocity)
            + 0.2 * activity
            + 0.1 * freshness
        )
        source = (
            "trending"
            if velocity > 0
            else "fresh"
            if pushed_days <= 30
            else "popular"
        )
        return score, source

    def _catalog_exhausted(self, excluded: set[str], budget: _CandidateReadBudget) -> bool:
        # Neither ANN nor ordered discovery can prove that every eligible ID
        # was seen. Check one complete, ID-only page, within the same budget.
        minimum = max(1, self.minimum_eligible_repositories)
        if self._candidate_ids is not None:
            # Only an explicitly empty SQL window proves exhaustion. Missing
            # or incompatible vectors for a nonempty window are retryable.
            if self._candidate_ids:
                return False
            try:
                result = run_retrieval_io("semantic", lambda: self.client.count(
                    collection_name=self.repository_collection,
                    count_filter=self._eligible_filter(global_catalog=True),
                    exact=True, **qdrant_timeout(self.qdrant_timeout_seconds),
                ))
                return result.count >= minimum
            except CooperativeDeadlineExceeded:
                raise
            except Exception as exc:
                raise RetrievalDependencyError("Cannot verify eligible catalog minimum") from exc
        if len(excluded) < minimum:
            return False
        limit = budget.reserve(len(excluded))
        if limit < minimum:
            return False
        try:
            points, next_offset = run_retrieval_io("semantic", lambda: self.client.scroll(
                collection_name=self.repository_collection,
                scroll_filter=self._eligible_filter(),
                limit=limit,
                with_payload=False,
                with_vectors=False,
                **qdrant_timeout(self.qdrant_timeout_seconds),
            ))
        except CooperativeDeadlineExceeded:
            raise
        except Exception as exc:
            raise RetrievalDependencyError("Cannot confirm catalog exhaustion") from exc
        ids = _read_point_ids(points)
        return next_offset is None and minimum <= len(ids) == len(points) and ids <= excluded

    def _heavy_rank(
        self,
        *,
        user_vector: list[float] | None,
        user_profile: dict[str, Any],
        ranked: list[RankedRepository],
        metadata: dict[str, dict[str, Any]],
        vectors: dict[str, list[float] | None],
    ) -> tuple[list[RankedRepository] | None, str | None, str | None]:
        if self.ranker is None:
            code = "HEAVY_UNAVAILABLE"
            return None, code, _FALLBACK_MESSAGES[code]
        if user_vector is None:
            code = "USER_VECTOR_UNAVAILABLE"
            return None, code, _FALLBACK_MESSAGES[code]
        if not ranked:
            code = "NO_ELIGIBLE_CANDIDATES"
            return None, code, _FALLBACK_MESSAGES[code]

        ranker_candidates: list[dict[str, Any]] = []
        for item in ranked:
            payload = metadata.get(item.repo_id, {})
            ranker_candidates.append(
                {
                    **payload,
                    "id": item.repo_id,
                    "embedding": vectors.get(item.repo_id),
                    "languages": payload.get("languages")
                    or ([payload["primary_language"]] if payload.get("primary_language") else []),
                    "topics": payload.get("topics") or [],
                    "tags": payload.get("tags") or [],
                }
            )

        try:
            # Prefer compact serving results, retaining compatibility with
            # older/custom rankers that expose only the diagnostic API.
            score_batch = getattr(self.ranker, "score_batch_compact", None)
            if not callable(score_batch):
                score_batch = self.ranker.score_batch
            check_deadline()
            with span_scope("recommendation", stage="ranking"):
                results = score_batch(
                    user_vector,
                    self._profile_terms(user_profile),
                    ranker_candidates,
                )
            expected_ids = {item.repo_id for item in ranked}
            returned_ids = [str(result.get("repo_id")) for result in results]
            if (
                len(results) != len(ranked)
                or len(set(returned_ids)) != len(returned_ids)
                or set(returned_ids) != expected_ids
                or any(
                    not math.isfinite(self._number(result.get("final_score"), default=math.nan))
                    for result in results
                )
            ):
                code = "INVALID_HEAVY_OUTPUT"
                return None, code, _FALLBACK_MESSAGES[code]
            sources = {item.repo_id: item.source for item in ranked}
            retrieval_scores = {item.repo_id: item.retrieval_scores for item in ranked}
            return (
                [
                    RankedRepository(
                        repo_id=str(result["repo_id"]),
                        score=float(result["final_score"]),
                        source=sources[str(result["repo_id"])],
                        retrieval_scores=retrieval_scores[str(result["repo_id"])],
                    )
                    for result in results
                ],
                None,
                None,
            )
        except CooperativeDeadlineExceeded:
            raise
        except Exception as exc:
            logger.error(
                "V2 heavy ranking failed for one request",
                extra={
                    "ranking_context": {"error_type": type(exc).__name__}
                },
            )
            code = "HEAVY_SCORING_FAILED"
            return None, code, _FALLBACK_MESSAGES[code]

    def _heavy_ranker_selected(self, user_id: str) -> bool:
        if not self.heavy_ranker_enabled or self.heavy_ranker_traffic_percent <= 0:
            return False
        if self.heavy_ranker_traffic_percent >= 100:
            return True
        salt = os.getenv("V2_HEAVY_RANKER_CANARY_SALT", "v2-heavy-ranker")
        digest = hashlib.blake2b(
            f"{salt}:{user_id}".encode("utf-8"), digest_size=8
        ).digest()
        basis_point = int.from_bytes(digest, "big") % 10_000
        return basis_point < round(self.heavy_ranker_traffic_percent * 100)

    def _record_ranking_result(
        self,
        *,
        heavy_selected: bool,
        ranker_applied: bool,
        fallback_code: str | None,
        served: bool = True,
    ) -> None:
        keys = ["requests_total"]
        if heavy_selected:
            keys.append("heavy_selected")
        if served:
            keys.append("heavy_served" if ranker_applied else "hybrid_served")
        if fallback_code in _FALLBACK_MESSAGES:
            keys.append(f"fallback_{fallback_code.casefold()}")
        with self._counter_lock:
            for key in keys:
                self._ranking_counters[key] = min(
                    _COUNTER_LIMIT, self._ranking_counters[key] + 1
                )

    def _ranking_counter_snapshot(self) -> dict[str, int]:
        with self._counter_lock:
            return dict(self._ranking_counters)

    @staticmethod
    def _served_embedding_versions(
        items: list[RankedRepository],
        metadata: dict[str, dict[str, Any]],
    ) -> tuple[str, tuple[str, ...]]:
        versions = tuple(
            sorted(
                {
                    str(metadata[item.repo_id]["embedding_version"])
                    for item in items
                    if item.repo_id in metadata
                    and metadata[item.repo_id].get("embedding_version")
                }
            )
        )
        if not versions:
            return "none", ()
        if len(versions) == 1:
            return versions[0], versions
        return f"compatible-mixed:{','.join(versions)}", versions

    @staticmethod
    def _apply_social_boost(
        ranked: list[RankedRepository],
        social_repo_ids: set[str],
        limit: int,
    ) -> list[RankedRepository]:
        """Apply a small, capped boost after ranking without injecting candidates."""
        if not ranked or not social_repo_ids or limit <= 0:
            return ranked
        eligible = [item for item in ranked if item.repo_id in social_repo_ids]
        if not eligible:
            return ranked

        output_size = min(limit, len(ranked))
        boost_cap = max(1, int(output_size * SOCIAL_BOOSTED_BATCH_FRACTION))
        boosted_ids = {item.repo_id for item in eligible[:boost_cap]}
        scores = [item.score for item in ranked]
        score_span = max(scores) - min(scores)
        boost = min(
            SOCIAL_BOOST_MAX,
            max(SOCIAL_BOOST_MIN, score_span * SOCIAL_BOOST_FRACTION),
        )
        positions = {item.repo_id: index for index, item in enumerate(ranked)}
        adjusted = [
            RankedRepository(
                repo_id=item.repo_id,
                score=item.score + boost if item.repo_id in boosted_ids else item.score,
                source=item.source,
                retrieval_scores=item.retrieval_scores,
            )
            for item in ranked
        ]
        return sorted(
            adjusted,
            key=lambda item: (-item.score, positions[item.repo_id]),
        )

    def recommend_batch(
        self,
        user_id: str,
        limit: int,
        exclude_repo_ids: list[str],
        generation_seed: str | None = None,
        cold_start: bool = False,
        social_repo_ids: list[str] | None = None,
        social_candidates: list[SocialCandidate] | None = None,
        scoring_capture: CaptureOptions | None = None,
        model_context=None,
    ) -> RecommendationBatch:
        check_deadline()
        if not self._ranking_ready():
            raise RetrievalDependencyError("Feed relevance warmup is incomplete")
        effective_input = None
        def decode_profile(points):
            nonlocal effective_input
            if model_context is None:
                # Only an empty point lookup permits the backend to consider
                # onboarding repair. Invalid or unreadable state must stay fenced.
                if (self.heavy_ranker_required and heavy_selected and self.ranker is not None
                        and scoring_capture is None and isinstance(points, list) and not points):
                    self._record_ranking_result(
                        heavy_selected=True, ranker_applied=False,
                        fallback_code="USER_VECTOR_UNAVAILABLE", served=False,
                    )
                    raise MissingUserProfileError(_FALLBACK_MESSAGES["USER_VECTOR_UNAVAILABLE"])
                return self._profile_from_points(user_id, points)
            from feedback.model_runtime import model_runtime
            from feedback.model_serving import owned_input
            if len(points) != 1:
                raise RetrievalDependencyError("required applied user model is unavailable")
            runtime = model_runtime()
            effective_input = owned_input(points[0], runtime.users, runtime.policy, model_context)
            excluded.update(effective_input.explicit_negative_repo_ids)
            vector, payload = self._profile_from_points(user_id, [SimpleNamespace(
                id=user_id, vector=list(effective_input.vector), payload=effective_input.profile_payload)])
            if vector is None:
                raise RetrievalDependencyError("applied user model embedding identity differs")
            return list(effective_input.vector), payload
        excluded = {str(uuid.UUID(item)) for item in exclude_repo_ids}
        candidates: dict[str, RankedRepository] = {}
        metadata: dict[str, dict[str, Any]] = {}
        vectors: dict[str, list[float] | None] = {}
        eligibility_cache: dict[
            tuple[str, bool], _EligibleRepositoryPoint | None
        ] = {}
        budget = self._candidate_read_budget()
        heavy_selected = self._heavy_ranker_selected(user_id)
        social_policy = self.social_policy.for_user(user_id)
        diversity_cohort = int.from_bytes(hashlib.sha256(str(uuid.UUID(user_id)).encode()).digest()[:8], 'big') % 10000
        diversity_selected = self.diversity_mode != 'disabled' and diversity_cohort < self.diversity_traffic_percent * 100
        social_rows = social_candidates or []
        lifecycle_social = self.lifecycle_policy == POLICY_VERSION
        lookup_policy = replace(social_policy, max_lookup=100) if lifecycle_social else social_policy
        social_ids = lookup_social_ids(social_rows, lookup_policy, excluded)
        if self._candidate_ids is not None:
            social_ids = [repo_id for repo_id in social_ids if repo_id in self._candidate_ids]
        social_read_limit = 0
        if social_policy.injects and social_ids:
            social_read_limit = budget.reserve(len(social_ids))
            if not lifecycle_social:
                social_ids = social_ids[:social_read_limit]
        social_points: dict[str, _EligibleRepositoryPoint] = {}
        # Inline is an explicit high-RTT alternative only for required-heavy.
        # It never uses the shared discovery pool or a previous request's pair.
        inline_vectors = bool(
            self.candidate_vector_mode == "inline" and self.heavy_ranker_required
            and heavy_selected and self.ranker is not None
        )
        snapshots = InlineCandidateSnapshots(
            core_fields=_REPOSITORY_RETRIEVAL_PAYLOAD_FIELDS,
            extra_fields=_HEAVY_RANKER_PAYLOAD_FIELDS,
            # Social reads were already reserved but are observed by the same
            # request-local proof. Include them without increasing the RPC cap.
            max_entries=max(1, min(20_000, budget.remaining + (len(social_ids) if social_policy.injects else 0))),
        ) if inline_vectors else None
        if snapshots is not None:
            eligibility_cache = snapshots
        discovery_plan = _DiscoveryPlan(budget=budget)
        try:
            with RetrievalWork() as work:
                profile_reader = (self._fetch_user_model if model_context is not None else
                                  self._fetch_user_profile if scoring_capture is None else self._fetch_user_profile_for_capture)
                profile_future = work.submit("profile", profile_reader, user_id)
                def submit_social(read_limit):
                    if lifecycle_social:
                        return work.submit("social", self._fetch_lifecycle_social_candidates, social_ids, read_limit)
                    return work.submit("social", self._fetch_social_candidates, social_ids)
                social_future = (submit_social(social_read_limit)
                                 if social_policy.injects and social_ids and social_read_limit else None)
                # Validate the required profile before any vector-bearing
                # repository RPC. Deferred mode retains its parallel overlap.
                if inline_vectors:
                    user_vector, user_profile = decode_profile(work.result(profile_future))
                    if user_vector is None:
                        self._record_ranking_result(
                            heavy_selected=heavy_selected, ranker_applied=False,
                            fallback_code="USER_VECTOR_UNAVAILABLE", served=False,
                        )
                        raise RetrievalDependencyError(
                            "the required V2 heavy ranker needs a compatible user vector"
                        )
                self._prepare_discovery(
                    work, discovery_plan, max(limit * 8, 200),
                    include_vectors=inline_vectors,
                    exclude_repo_ids=excluded,
                )
                if not inline_vectors:
                    user_vector, user_profile = decode_profile(work.result(profile_future))
                if self.heavy_ranker_required and not heavy_selected:
                    raise RetrievalDependencyError(
                        "the required V2 heavy ranker was not selected"
                    )
                include_candidate_vectors = bool(
                    heavy_selected and self.ranker is not None and user_vector is not None
                )
                retrieval_mode = (
                    "cold_start_profile"
                    if cold_start and user_vector is not None
                    else "cold_start_discovery"
                    if cold_start
                    else "personalized"
                    if user_vector is not None
                    else "profile_missing_discovery"
                )
                if user_vector:
                    try:
                        semantic = self._semantic(
                            self._semantic_query(user_vector), max(limit * 5, 100), eligibility_cache,
                            include_vectors=inline_vectors, exclude_repo_ids=excluded,
                            minimum_candidates=limit, budget=budget,
                            work=work,
                        )
                    except CooperativeDeadlineExceeded:
                        raise
                    except Exception as exc:
                        logger.error(
                            "V2 semantic retrieval failed; continuing with discovery",
                            extra={
                                "retrieval_context": {
                                    "channel": "semantic",
                                    "error_type": type(exc).__name__,
                                }
                            },
                        )
                        semantic = []
                    for point, score in semantic:
                        repo_id = point.repo_id
                        if repo_id not in excluded and math.isfinite(score):
                            candidates[repo_id] = RankedRepository(repo_id, score, "semantic", {"semantic": score})
                            metadata[repo_id] = point.payload
                            vectors[repo_id] = point.vector


                discovery: list[tuple[str, float, str, dict[str, Any], list[float] | None]] = []
                try:
                    discovery_points = self._complete_discovery(
                        work, discovery_plan, max(limit * 8, 200), eligibility_cache,
                        include_vectors=inline_vectors, exclude_repo_ids=excluded,
                        minimum_candidates=limit, existing_repo_ids=set(candidates),
                    )
                except RetrievalDependencyError:
                    if not candidates and not (social_policy.injects and social_future is not None):
                        raise
                    discovery_points = []
                # Shadow evaluation cannot reserve reads needed by serving
                # retrieval/refills. It may inspect only the remaining budget.
                if social_policy.mode == 'shadow' and social_ids:
                    social_read_limit = budget.reserve(len(social_ids))
                    if not lifecycle_social:
                        social_ids = social_ids[:social_read_limit]
                    if social_ids and social_read_limit:
                        social_future = submit_social(social_read_limit)
                if social_future is not None:
                    try:
                        records = work.result(social_future)
                    except CooperativeDeadlineExceeded:
                        raise
                    except Exception as exc:
                        logger.warning("Social candidate lookup failed", extra={
                            "retrieval_context": {"channel": "social", "error_type": type(exc).__name__},
                        })
                        with self._counter_lock:
                            self._ranking_counters["social_lookup_failures"] = min(
                                _COUNTER_LIMIT, self._ranking_counters["social_lookup_failures"] + 1,
                            )
                    else:
                        requested = set(social_ids)
                        seen_social = set()
                        for record in records:
                            point_id = str(getattr(record, "id", ""))
                            if point_id not in requested:
                                continue
                            if point_id in seen_social:
                                social_points.pop(point_id, None)
                                continue
                            seen_social.add(point_id)
                            point = self._eligible_repository_point(
                                record, snapshots if social_policy.injects else None, require_vector=False,
                            )
                            if point is not None and point.repo_id not in excluded:
                                social_points[point.repo_id] = point
                        record_candidate_read("social", records, len(social_points))

        finally:
            self._release_discovery(discovery_plan)
        for point, channel_source in discovery_points:
            repo_id = point.repo_id
            if repo_id in excluded:
                continue
            payload = point.payload
            score, inferred_source = self._discovery_score(payload)
            if math.isfinite(score):
                discovery.append(
                    (
                        repo_id,
                        score,
                        channel_source or inferred_source,
                        payload,
                        point.vector,
                    )
                )

        maximum_discovery = max((item[1] for item in discovery), default=0.0)
        for repo_id, score, source, payload, vector in discovery:
            normalized_discovery = (
                score / maximum_discovery if maximum_discovery > 0 else 0.0
            )
            current = candidates.get(repo_id)
            discovery_weight = 0.35 if cold_start else 0.15
            combined = discovery_weight * normalized_discovery
            if current is not None:
                combined += current.score
            if math.isfinite(combined):
                candidates[repo_id] = RankedRepository(
                    repo_id, combined, current.source if current else source,
                    {**(current.retrieval_scores if current else {}), source: score},
                )
                metadata[repo_id] = payload
                vectors[repo_id] = vector or vectors.get(repo_id)

        # Do not attach social evidence to a different content/feature snapshot.
        compatible_social = {
            repo_id for repo_id, point in social_points.items()
            if repo_id not in metadata or all(
                metadata[repo_id].get(key) == point.payload.get(key)
                for key in _REPOSITORY_RETRIEVAL_PAYLOAD_FIELDS
            )
        }
        selected_social = select_social_candidates(
            ([row for row in social_rows if row.repo_id in compatible_social] if lifecycle_social else social_rows),
            social_policy, eligible_repo_ids=compatible_social, excluded=excluded,
        )[:self.max_candidates]
        reserved_social = set()
        if selected_social:
            key = "social_injected_candidates" if social_policy.injects else "social_shadow_candidates"
            with self._counter_lock:
                self._ranking_counters[key] = min(_COUNTER_LIMIT, self._ranking_counters[key] + len(selected_social))
        if social_policy.injects:
            maximum = max((row.fusion_score for row in selected_social), default=1.)
            for row in selected_social:
                current = candidates.get(row.repo_id)
                if current is None:
                    candidates[row.repo_id] = RankedRepository(
                        row.repo_id, .15 * row.fusion_score / maximum,
                        row.primary_source, row.source_scores,
                    )
                    metadata[row.repo_id] = social_points[row.repo_id].payload
                    vectors[row.repo_id] = None
                else:
                    candidates[row.repo_id] = RankedRepository(
                        current.repo_id, current.score, current.source,
                        {**current.retrieval_scores, **row.source_scores},
                    )
                reserved_social.add(row.repo_id)

        if snapshots is not None:
            if snapshots.overflowed:
                raise RetrievalDependencyError("inline candidate snapshot bound exceeded")
            # A later conflicting or invalid observation invalidates every
            # contribution from that canonical ID, regardless of channel order.
            for repo_id in snapshots.conflicts:
                candidates.pop(repo_id, None)
                metadata.pop(repo_id, None)
                vectors.pop(repo_id, None)
                reserved_social.discard(repo_id)
        check_deadline()
        ordered_candidates = sorted(candidates.values(), key=lambda item: (-item.score, item.repo_id))
        # Preserve the overall pool bound while allowing genuinely new social IDs
        # to reach heavy ranking rather than disappearing behind the ANN prefix.
        reserved_pool = set(reserved_social)
        if diversity_selected and self.diversity_mode == 'enabled':
            # Reserve bounded discovery breadth, not exactly the minimum:
            # those first few choices can conflict by family or cosine once
            # fresh vectors arrive. Reuse the existing 20 discovery allowance.
            # No extra vector reads or larger ranker pool are authorized here.
            required = max(0, min(limit, self.diversity_policy.minimum_exploration))
            semantic = next((item for item in ordered_candidates if item.source == 'semantic'), None)
            capacity = self.max_candidates - int(semantic is not None)
            if required > capacity:
                raise RetrievalDependencyError(
                    'Configured diversity exploration quota is incompatible with the personalized candidate floor'
                )
            independent = [item for item in ordered_candidates if item.source != 'semantic']
            # Already reserved social IDs cannot consume the discovery breadth;
            # overlapping identities are counted once by the reservation set.
            independent = ([item for item in independent if item.repo_id not in reserved_social]
                           + [item for item in independent if item.repo_id in reserved_social])
            breadth = min(max(DISCOVERY_LIMIT, required), capacity)
            reserved_pool = {semantic.repo_id} if semantic is not None else set()
            reserved_pool.update(item.repo_id for item in independent[:breadth])
            # Preserve existing social reservations wherever the common cap
            # permits. Enabled diversity gives discovery breadth and a present
            # personalized candidate precedence in tiny/full-social pools.
            for item in ordered_candidates:
                if item.repo_id in reserved_social and len(reserved_pool) < self.max_candidates:
                    reserved_pool.add(item.repo_id)
        base_quota = max(0, self.max_candidates - len(reserved_pool))
        hybrid_ranked = sorted(
            [item for item in ordered_candidates if item.repo_id not in reserved_pool][:base_quota]
            + [item for item in ordered_candidates if item.repo_id in reserved_pool],
            key=lambda item: (-item.score, item.repo_id),
        )
        heavy_ranked: list[RankedRepository] | None = None
        fallback_code: str | None = None
        fallback_reason: str | None = None
        if include_candidate_vectors and not (
            snapshots is not None and all(
                snapshots.has_pair(item.repo_id) and vectors.get(item.repo_id) is not None
                for item in hybrid_ranked
            )
        ):
            # Metadata-only social IDs and any missing pair retain the full
            # fresh hydration path rather than borrowing a vector by identity.
            try:
                hybrid_ranked, vectors = self._hydrate_retained_candidates(
                    hybrid_ranked, metadata,
                )
            except CooperativeDeadlineExceeded:
                raise
            except Exception as exc:
                logger.error(
                    "V2 retained vector retrieval failed",
                    extra={"retrieval_context": {
                        "channel": "vectors", "error_type": type(exc).__name__,
                    }},
                )
                fallback_code = "CANDIDATE_VECTORS_UNAVAILABLE"
                fallback_reason = _FALLBACK_MESSAGES[fallback_code]
        captured_scoring = None
        if heavy_selected and fallback_code is None:
            if scoring_capture is None:
                heavy_ranked, fallback_code, fallback_reason = self._heavy_rank(
                    user_vector=user_vector, user_profile=user_profile,
                    ranked=hybrid_ranked, metadata=metadata, vectors=vectors,
                )
            elif hybrid_ranked:
                context = scoring_context_for(ranker=self.ranker, user_id=user_id,
                    generation_id=generation_seed, user_vector=user_vector, profile=user_profile,
                    candidates=hybrid_ranked, metadata=metadata, options=scoring_capture)
                result, captured_scoring = score_with_capture(context, lambda: self._heavy_rank(
                    user_vector=user_vector, user_profile=user_profile,
                    ranked=hybrid_ranked, metadata=metadata, vectors=vectors,
                ))
                heavy_ranked, fallback_code, fallback_reason = result
            else:
                # Keep the existing no-eligible heavy failure; no synthetic
                # empty scoring result is created for capture requests.
                heavy_ranked, fallback_code, fallback_reason = self._heavy_rank(
                    user_vector=user_vector, user_profile=user_profile,
                    ranked=hybrid_ranked, metadata=metadata, vectors=vectors,
                )
        if self.heavy_ranker_required and heavy_ranked is None:
            if (
                fallback_code == "NO_ELIGIBLE_CANDIDATES" and scoring_capture is None
                and not candidates
                and all(not f.cancelled() and f.exception() is None for f in work.futures)
                and self._catalog_exhausted(excluded, budget)
            ):
                from feedback.model_serving import input_identity
                self._record_ranking_result(
                    heavy_selected=True, ranker_applied=False, fallback_code=None, served=False,
                )
                return RecommendationBatch(
                    items=[], model_version=self.model_version, embedding_version="none",
                    served_ranker="heavy", heavy_ranker_selected=True, ranker_applied=False,
                    retrieval_mode=retrieval_mode,
                    model_context=None if effective_input is None else input_identity(effective_input),
                )
            self._record_ranking_result(
                heavy_selected=heavy_selected,
                ranker_applied=False,
                fallback_code=fallback_code,
                served=False,
            )
            raise RetrievalDependencyError(
                "the required V2 heavy ranker could not serve this request: "
                f"{fallback_reason or 'unknown ranker failure'}"
            )
        if scoring_capture is not None and captured_scoring is None and (heavy_ranked or hybrid_ranked or fallback_code):
            raise RetrievalDependencyError("Requested scoring capture requires actual compatible heavy scoring")
        ranker_applied = heavy_ranked is not None
        ranked = heavy_ranked if heavy_ranked is not None else hybrid_ranked
        if ranker_applied and self.feed_relevance_enabled:
            # Both the backend and the applied profile must agree about cold start.
            version = user_profile.get("last_feedback_version")
            use_interests = (cold_start and model_context is None and self._interest_vectors is not None
                             and type(version) is int and version == 0)
            ranked = fuse_relevance(
                ranked, profile=user_profile if use_interests else None,
                vectors=vectors, interest_vectors=self._interest_vectors,
            )
        ranked = self._apply_social_boost(
            ranked,
            {str(uuid.UUID(repo_id)) for repo_id in (social_repo_ids or [])},
            limit,
        )
        model_version = (
            self.heavy_model_version
            if ranker_applied and self.heavy_model_version
            else self.hybrid_model_version
        )

        assembly_input = [
            {
                "repo_id": item.repo_id,
                "score": item.score,
                "final_score": item.score,
                "source": item.source,
                "retrieval_scores": item.retrieval_scores,
                "primary_language": metadata.get(item.repo_id, {}).get(
                    "primary_language"
                ),
                "owner_github_id": metadata.get(item.repo_id, {}).get('owner_github_id'),
                "fork_family_github_id": metadata.get(item.repo_id, {}).get('fork_family_github_id'),
                "topics": metadata.get(item.repo_id, {}).get('topics') or [],
                "category": metadata.get(item.repo_id, {}).get('category'),
                "candidate_bucket": ('personalized' if item.source == 'semantic' else
                    'adjacent' if 'adjacent_interest' in item.retrieval_scores else
                    'trending' if item.source == 'trending' else 'exploration'),
                "created_at": metadata.get(item.repo_id, {}).get("created_at"),
            }
            for item in ranked
        ]
        check_deadline()
        shaped = self.assembler.shape_batch(
            assembly_input,
            seen_repo_ids=excluded,
            randomizer=random.Random(generation_seed),
            generation_id=generation_seed,
            target_size=limit,
            input_is_unique=True,
        )
        if diversity_selected:
            def count(name, amount=1):
                with self._counter_lock:
                    self._ranking_counters[name] = min(_COUNTER_LIMIT, self._ranking_counters[name] + amount)
            def report(result):
                count('diversity_unknown_candidates', result.unknown_identity)
                count('diversity_exploration_shortfall', result.exploration_shortfall)
                count('diversity_search_exhausted', int(result.quota_search_exhausted))
            if self.diversity_mode == 'shadow':
                count('diversity_shadow_requests')
            if not ranker_applied or len(assembly_input) > 150:
                count('diversity_unavailable_requests')
                if self.diversity_mode == 'enabled':
                    raise RetrievalDependencyError('Configured diversity requires qualified vector candidates')
            else:
                parent = current_deadline()
                shadow_seconds = min(.01, parent.remaining() - .05) if parent is not None else .01
                if self.diversity_mode == 'shadow' and shadow_seconds <= 0:
                    # Preserve a return margin instead of spending the final
                    # request budget on diagnostics after the baseline is ready.
                    count('diversity_unavailable_requests')
                else:
                    optional = _DiversityShadowDeadline(shadow_seconds, parent) if self.diversity_mode == 'shadow' else None
                    try:
                        with deadline_scope(optional) if optional is not None else nullcontext():
                            diverse = self.assembler.shape_batch(
                                assembly_input, seen_repo_ids=excluded, generation_id=generation_seed,
                                target_size=limit, input_is_unique=True, diversity_policy=self.diversity_policy,
                                diversity_vectors=vectors, diversity_seed=generation_seed or user_id,
                                diversity_report=report,
                            )
                        if self.diversity_mode == 'enabled':
                            shaped = diverse
                            count('diversity_served_requests')
                    except (CooperativeDeadlineExceeded, ValueError, DiversityUnavailableError) as exc:
                        count('diversity_unavailable_requests')
                        if self.diversity_mode == 'enabled':
                            if isinstance(exc, CooperativeDeadlineExceeded):
                                raise
                            raise RetrievalDependencyError('Configured diversity metadata or exploration is unavailable') from exc
                    # Child expiry never cancels the parent; real request
                    # cancellation/expiry must nevertheless remain authoritative.
                    check_deadline()
        items = [
            RankedRepository(
                repo_id=str(item["repo_id"]),
                score=round(float(item["final_score"]), 6),
                source=str(item["source"]),
                retrieval_scores=item.get("retrieval_scores", {}),
            )
            for item in shaped
        ]
        served_embedding_version, served_embedding_versions = (
            self._served_embedding_versions(items, metadata)
        )
        self._record_ranking_result(
            heavy_selected=heavy_selected,
            ranker_applied=ranker_applied,
            fallback_code=fallback_code,
        )
        from feedback.model_serving import input_identity
        return RecommendationBatch(
            items=items,
            model_version=model_version,
            embedding_version=served_embedding_version,
            ranker_applied=ranker_applied,
            fallback_reason=fallback_reason,
            embedding_versions=served_embedding_versions,
            served_ranker="heavy" if ranker_applied else "hybrid",
            heavy_ranker_selected=heavy_selected,
            fallback_code=fallback_code,
            retrieval_mode=retrieval_mode,
            captured_scoring=captured_scoring,
            model_context=(None if effective_input is None else input_identity(effective_input)),
        )

    def recommend(
        self,
        user_id: str,
        limit: int,
        exclude_repo_ids: list[str],
        generation_seed: str | None = None,
        cold_start: bool = False,
        social_repo_ids: list[str] | None = None,
        social_candidates: list[SocialCandidate] | None = None,
    ) -> list[RankedRepository]:
        """Compatibility wrapper returning only the recommendation items."""
        return self.recommend_batch(
            user_id,
            limit,
            exclude_repo_ids,
            generation_seed,
            cold_start,
            social_repo_ids,
            social_candidates,
        ).items

    @staticmethod
    def _qdrant_server_version(raw_version: Any) -> tuple[int, int, int]:
        match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:[-+].*)?", str(raw_version))
        if match is None:
            raise RuntimeError("Qdrant server returned an invalid version")
        return tuple(int(part) for part in match.groups())

    @staticmethod
    def _validate_collection_contract(
        info: Any,
        *,
        collection_name: str,
        vector_name: str | None,
        expected_size: int,
        expected_distance: str,
    ) -> None:
        try:
            vectors = info.config.params.vectors
        except AttributeError as exc:
            raise RuntimeError(
                f"Qdrant collection {collection_name!r} has no vector configuration"
            ) from exc

        if vector_name is None:
            if isinstance(vectors, Mapping):
                raise RuntimeError(
                    f"Qdrant collection {collection_name!r} must use an unnamed vector"
                )
            vector_config = vectors
        else:
            if not isinstance(vectors, Mapping) or vector_name not in vectors:
                raise RuntimeError(
                    f"Qdrant collection {collection_name!r} does not define "
                    f"vector {vector_name!r}"
                )
            vector_config = vectors[vector_name]

        if int(getattr(vector_config, "size", 0)) != expected_size:
            raise RuntimeError(
                f"Qdrant collection {collection_name!r} has an incompatible vector size"
            )
        actual_distance = getattr(
            getattr(vector_config, "distance", None),
            "value",
            getattr(vector_config, "distance", None),
        )
        if str(actual_distance).casefold() != str(expected_distance).casefold():
            raise RuntimeError(
                f"Qdrant collection {collection_name!r} has an incompatible distance"
            )

    @staticmethod
    def _validate_repository_payload_indexes(info: Any, *, lifecycle_policy: str = "disabled") -> None:
        payload_schema = getattr(info, "payload_schema", None)
        if not isinstance(payload_schema, Mapping):
            raise RuntimeError("Qdrant repository payload index schema is unavailable")
        for field, expected_type in QDRANT_PAYLOAD_INDEX_SCHEMA.items():
            if field in {"lifecycle_archived", "lifecycle_disabled"} and lifecycle_policy == "disabled":
                continue
            actual = payload_schema.get(field)
            if actual is None:
                raise RuntimeError(
                    f"Qdrant repository payload index {field!r} is missing"
                )
            if isinstance(actual, Mapping):
                actual = actual.get("data_type")
            else:
                actual = getattr(actual, "data_type", actual)
            actual = getattr(actual, "value", actual)
            if str(actual).casefold() != expected_type:
                raise RuntimeError(
                    f"Qdrant repository payload index {field!r} has an incompatible type"
                )

    def health(self) -> dict[str, Any]:
        if not self._ranking_ready():
            raise RuntimeError("Feed relevance warmup is incomplete")
        if self.heavy_ranker_required and self.ranker is None:
            raise RuntimeError(
                "V2 heavy ranker is required but unavailable: "
                f"{self.ranker_error or 'unknown initialization failure'}"
            )
        version_info = self.client.info()
        qdrant_server_version = str(getattr(version_info, "version", ""))
        if (
            self._qdrant_server_version(qdrant_server_version)
            < _MINIMUM_QDRANT_SERVER_VERSION
        ):
            raise RuntimeError(
                "Qdrant server 1.18.0 or newer is required for conditional writes"
            )
        info = self.client.get_collection(self.repository_collection)
        self._validate_collection_contract(
            info,
            collection_name=self.repository_collection,
            vector_name=QDRANT_VECTOR_NAME,
            expected_size=REPOSITORY_COLLECTION_CONTRACT.vector_size,
            expected_distance=QDRANT_DISTANCE,
        )
        self._validate_repository_payload_indexes(info, lifecycle_policy=self.lifecycle_policy)
        user_collection_contract = "not_required"
        if self.user_collection_required:
            user_info = self.client.get_collection(self.user_collection)
            self._validate_collection_contract(
                user_info,
                collection_name=self.user_collection,
                vector_name=TARGET_VECTOR_NAME,
                expected_size=USER_PROFILE_COLLECTION_CONTRACT.vector_size,
                expected_distance=QDRANT_DISTANCE,
            )
            user_collection_contract = "healthy"

        health: dict[str, Any] = {
            "qdrant": "healthy",
            "qdrant_server_version": qdrant_server_version,
            "minimum_qdrant_server_version": "1.18.0",
            "repository_points": int(info.points_count or 0),
            "repository_collection_contract": "healthy",
            "user_collection_contract": user_collection_contract,
            "embedding_model": self.embedding_model,
            "embedding_model_revision": self.embedding_model_revision,
            "configured_embedding_version": self.embedding_version,
            "compatible_embedding_versions": sorted(
                self.compatible_embedding_versions
            ),
            "required_content_version": self.required_content_version,
            "required_feature_spec_version": self.required_feature_spec_version,
            "serving_eligibility_version": (
                REPOSITORY_SERVING_ELIGIBILITY_VERSION
            ),
            "serving_eligibility_evidence": "validated_vector_at_atomic_upsert",
            "allow_missing_embedding_revision": self.allow_missing_embedding_revision,
            "minimum_eligible_repository_points": self.minimum_eligible_repositories,
            "heavy_ranker_enabled": self.heavy_ranker_enabled,
            "feed_relevance_enabled": self.feed_relevance_enabled,
            "feed_ranking_policy": self.ranking_policy,
            "interleave_exploration": getattr(self.assembler, "interleave_exploration", False),
            "diversity_mode": self.diversity_mode,
            "diversity_traffic_percent": self.diversity_traffic_percent,
            "heavy_ranker_required": self.heavy_ranker_required,
            "heavy_ranker_ready": self.ranker is not None,
            "heavy_ranker_production_qualified": self.heavy_ranker_production_qualified,
            "heavy_ranker_traffic_percent": self.heavy_ranker_traffic_percent,
            "heavy_ranker_model_version": self.heavy_model_version,
            "hybrid_fallback_model_version": self.hybrid_model_version,
            "ranking_counters": self._ranking_counter_snapshot(),
            "social_candidate_mode": self.social_policy.mode,
            "social_candidate_traffic_percent": self.social_policy.traffic_percent,
        }
        if self.ranker_error:
            health["heavy_ranker_error"] = self.ranker_error
        eligible = self.client.count(
            collection_name=self.repository_collection,
            count_filter=self._eligible_filter(),
            # Every contract field in this filter has a payload index. Exact
            # counting therefore gives the deployment gate a truthful corpus
            # minimum without scrolling repository payloads or vectors.
            exact=True,
        )
        eligible_count = int(eligible.count or 0)
        health["eligible_repository_points"] = eligible_count
        health["eligible_repository_count_exact"] = True
        if eligible_count < self.minimum_eligible_repositories:
            raise RuntimeError(
                "Eligible repository corpus is below the configured minimum: "
                f"{eligible_count} < {self.minimum_eligible_repositories}"
            )
        return health
