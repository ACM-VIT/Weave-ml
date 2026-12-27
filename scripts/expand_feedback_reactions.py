"""Offline conversion of frozen, ordinary Qdrant PointStruct JSONL exports.

This only restores the previous reaction encoding. It cannot reconstruct SQL
first-occurrence history or downgrade ordered journals or deletion fences.
Keep compatible consumers until those separate prerequisites are satisfied.
Never import into a live collection. Verify a staged restore before cutover.
"""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from qdrant_client.models import PointStruct

from embedding.vector_contract import user_point_id
from feedback.event_handlers import ADJUSTMENTS_KEY, LATENT_KEY
from feedback.v2 import FeedbackStateError, OrderedFeedbackApplier
from feedback.v2_settings import V2FeedbackSettings


def expand_export(source: Path, target: Path, expected_points: int) -> None:
    """Publish a new private file only if every point fits the target limits."""
    settings = V2FeedbackSettings.from_env()
    reader = OrderedFeedbackApplier
    dimension = settings.vector_dimension
    seen = set()
    with source.open("rb") as lines, NamedTemporaryFile(dir=target.parent) as output:
        for number, line in enumerate(lines, 1):
            try:
                record = json.loads(line)
                point = PointStruct.model_validate(record)
                payload = record["payload"]
                if not isinstance(payload, dict) or "account_deleted" in payload or "model_policy_sha256" in payload:
                    raise FeedbackStateError("not an ordinary profile")
                uid = user_point_id(payload["user_id"])
                if str(point.id) != uid or uid in seen:
                    raise FeedbackStateError("mismatched or duplicate point")
                seen.add(uid)
                reader._last_version(payload)
                vector, _ = reader._vector(point.vector, settings.user_vector_name)
                reader._finite_vector(vector, dimension, label="user vector")
                if LATENT_KEY in payload:
                    reader._finite_vector(payload[LATENT_KEY], dimension, label="feedback latent vector")
                adjustments = reader._adjustments(payload, dimension)
                if len(adjustments.keys() | reader._applied_signals(payload).keys()) > settings.max_tracked_repositories:
                    raise FeedbackStateError("too many tracked projects")
                for repo, state in adjustments.items():
                    if "reaction" in state:
                        delta = reader._reaction_delta(state["reaction"], dimension)
                        reaction = payload[ADJUSTMENTS_KEY][repo]["reaction"]
                        reaction.pop("delta_f64_v1", None)
                        reaction["delta"] = delta.tolist()
                if reader._feedback_state_bytes(payload) > settings.max_user_state_bytes:
                    raise FeedbackStateError("expanded state exceeds target byte limit")
                output.write(json.dumps(record, allow_nan=False).encode() + b"\n")
            except FeedbackStateError as exc:
                raise ValueError(f"Cannot convert point {number}: {exc}") from None
            except (KeyError, TypeError, ValueError, OverflowError):
                raise ValueError(f"Invalid point {number}") from None
        if not seen or len(seen) != expected_points:
            raise ValueError("Frozen point count mismatch")
        output.flush()
        os.fsync(output.fileno())
        os.link(output.name, target)  # Atomic and cannot clobber a prior export.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--expected-points", type=int, required=True)
    args = parser.parse_args()
    expand_export(args.source, args.target, args.expected_points)
