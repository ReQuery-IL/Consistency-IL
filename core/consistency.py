from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Sequence

import numpy as np


class FeedbackDecision(str, Enum):
    """How to handle a candidate demonstration segment."""

    KEEP = "keep"
    DISCARD = "discard"
    REQUERY = "requery"
    CORRECT = "correct"


@dataclass(slots=True)
class ConflictConfig:
    """Thresholds for proposal-aligned consistency checking.

    The first implementation intentionally keeps the rules simple:
    1. Retrieve top-k similar segments in latent space.
    2. If no sufficiently similar context exists, keep the segment.
    3. If similar contexts exist, compare action and reward summaries.
    4. Escalate to re-query or discard depending on conflict severity.
    """

    segment_len: int = 10
    top_k: int = 5
    similarity_threshold: float = 0.80
    action_threshold: float = 0.40
    reward_threshold: float = 0.75
    hard_action_threshold: float = 0.80
    hard_reward_threshold: float = 1.50
    min_reference_segments: int = 1
    min_similar_matches_for_conflict: int = 2
    min_severe_matches_for_discard: int = 3
    discard_severe_fraction: float = 0.60


@dataclass(slots=True)
class SegmentRecord:
    """Container for one trajectory segment and its summaries."""

    embedding: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    states: np.ndarray | None = None
    source: str = "unknown"
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Normalize stored arrays after initialization."""
        self.embedding = _as_1d_float_array(self.embedding)
        self.actions = _as_2d_float_array(self.actions)
        self.rewards = _as_1d_float_array(self.rewards)
        if self.states is not None:
            self.states = _as_2d_float_array(self.states)

    @property
    def mean_action(self) -> np.ndarray:
        """Return the mean action vector of the segment."""
        return self.actions.mean(axis=0)

    @property
    def mean_reward(self) -> float:
        """Return the mean reward of the segment."""
        return float(self.rewards.mean())

    def checkpoint_payload(self) -> dict:
        """Serialize the segment record for checkpointing."""
        return {
            "embedding": self.embedding,
            "actions": self.actions,
            "rewards": self.rewards,
            "states": self.states,
            "source": self.source,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_checkpoint_payload(cls, payload: dict) -> "SegmentRecord":
        """Restore a segment record from checkpoint data."""
        return cls(
            embedding=payload["embedding"],
            actions=payload["actions"],
            rewards=payload["rewards"],
            states=payload.get("states"),
            source=payload.get("source", "unknown"),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass(slots=True)
class RetrievedMatch:
    """One retrieved memory item and its pairwise comparison stats."""

    segment: SegmentRecord
    similarity: float
    action_gap: float
    reward_gap: float


@dataclass(slots=True)
class ConflictResult:
    """Output of the conflict detector for one candidate segment."""

    has_similar_context: bool
    has_conflict: bool
    decision: FeedbackDecision
    nearest_similarity: float
    mean_similarity: float
    mean_action_gap: float
    mean_reward_gap: float
    matches: list[RetrievedMatch]
    reason: str


def _as_1d_float_array(values) -> np.ndarray:
    """Convert input values to a 1D float array."""
    arr = np.asarray(values, dtype=np.float32)
    return arr.reshape(-1)


def _as_2d_float_array(values) -> np.ndarray:
    """Convert input values to a 2D float array."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity with small epsilon guard for zero vectors."""

    a = _as_1d_float_array(a)
    b = _as_1d_float_array(b)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


def action_gap(candidate: SegmentRecord, reference: SegmentRecord) -> float:
    """Mean L2 action discrepancy between two segments."""

    cand = candidate.mean_action
    ref = reference.mean_action
    return float(np.linalg.norm(cand - ref))


def reward_gap(candidate: SegmentRecord, reference: SegmentRecord) -> float:
    """Absolute difference between mean rewards."""

    return float(abs(candidate.mean_reward - reference.mean_reward))


class SegmentMemory:
    """Lightweight in-memory store for encoded trajectory segments."""

    def __init__(self) -> None:
        """Create an empty segment memory."""
        self.records: list[SegmentRecord] = []

    def add(self, record: SegmentRecord) -> None:
        """Store one segment record."""
        self.records.append(record)

    def extend(self, records: Iterable[SegmentRecord]) -> None:
        """Store multiple segment records."""
        self.records.extend(records)

    def __len__(self) -> int:
        """Return the number of stored segments."""
        return len(self.records)

    def top_k(self, query: SegmentRecord, k: int) -> list[RetrievedMatch]:
        """Return the top-k nearest segments for a query."""
        scored: list[RetrievedMatch] = []
        for record in self.records:
            sim = cosine_similarity(query.embedding, record.embedding)
            scored.append(
                RetrievedMatch(
                    segment=record,
                    similarity=sim,
                    action_gap=action_gap(query, record),
                    reward_gap=reward_gap(query, record),
                )
            )

        scored.sort(key=lambda item: item.similarity, reverse=True)
        return scored[:k]

    def checkpoint_payload(self) -> list[dict]:
        """Serialize all stored segment records."""
        return [record.checkpoint_payload() for record in self.records]

    @classmethod
    def from_checkpoint_payload(cls, payload: list[dict] | None) -> "SegmentMemory":
        """Restore segment memory from checkpoint data."""
        restored = cls()
        for record_payload in payload or []:
            restored.add(SegmentRecord.from_checkpoint_payload(record_payload))
        return restored


class FeedbackDecisionPolicy:
    """Maps pairwise conflict metrics to keep/discard/re-query decisions."""

    def __init__(self, config: ConflictConfig | None = None) -> None:
        """Create a rule-based conflict decision policy."""
        self.config = config or ConflictConfig()

    def decide(self, matches: Sequence[RetrievedMatch]) -> tuple[FeedbackDecision, bool, str]:
        """Map retrieved matches to a feedback decision."""
        if not matches:
            return FeedbackDecision.KEEP, False, "no similar reference segments"

        mean_action = float(np.mean([m.action_gap for m in matches]))
        mean_reward = float(np.mean([m.reward_gap for m in matches]))
        action_matches = [
            m for m in matches
            if m.action_gap > self.config.action_threshold
        ]
        reward_matches = [
            m for m in matches
            if m.reward_gap > self.config.reward_threshold
        ]
        severe_matches = [
            m for m in matches
            if m.action_gap > self.config.hard_action_threshold
            or m.reward_gap > self.config.hard_reward_threshold
        ]
        severe_fraction = len(severe_matches) / max(len(matches), 1)

        severe = (
            len(severe_matches) >= self.config.min_severe_matches_for_discard
            and severe_fraction >= self.config.discard_severe_fraction
        )
        mild = (
            len(matches) >= self.config.min_similar_matches_for_conflict
            and len(action_matches) >= self.config.min_similar_matches_for_conflict
        )

        if severe:
            return (
                FeedbackDecision.DISCARD,
                True,
                f"strong conflict: severe_matches={len(severe_matches)}/{len(matches)} "
                f"action_matches={len(action_matches)}/{len(matches)} "
                f"reward_matches={len(reward_matches)}/{len(matches)} "
                f"mean_action={mean_action:.3f} mean_reward={mean_reward:.3f}",
            )
        if mild:
            return (
                FeedbackDecision.REQUERY,
                True,
                f"moderate conflict: action_matches={len(action_matches)}/{len(matches)} "
                f"reward_matches={len(reward_matches)}/{len(matches)} "
                f"mean_action={mean_action:.3f} mean_reward={mean_reward:.3f}",
            )
        if reward_matches:
            return (
                FeedbackDecision.KEEP,
                False,
                f"reward mismatch only: action_matches={len(action_matches)}/{len(matches)} "
                f"reward_matches={len(reward_matches)}/{len(matches)} "
                f"mean_action={mean_action:.3f} mean_reward={mean_reward:.3f}",
            )
        return FeedbackDecision.KEEP, False, "similar contexts agree"


class ConflictDetector:
    """Proposal-oriented conflict detector over retrieved similar segments."""

    def __init__(
        self,
        config: ConflictConfig | None = None,
        policy: FeedbackDecisionPolicy | None = None,
    ) -> None:
        """Create a detector that compares candidates against memory."""
        self.config = config or ConflictConfig()
        self.policy = policy or FeedbackDecisionPolicy(self.config)

    def evaluate(self, candidate: SegmentRecord, memory: SegmentMemory) -> ConflictResult:
        """Evaluate one candidate segment against stored memory."""
        if len(memory) < self.config.min_reference_segments:
            return ConflictResult(
                has_similar_context=False,
                has_conflict=False,
                decision=FeedbackDecision.KEEP,
                nearest_similarity=0.0,
                mean_similarity=0.0,
                mean_action_gap=0.0,
                mean_reward_gap=0.0,
                matches=[],
                reason="insufficient reference memory",
            )

        retrieved = memory.top_k(candidate, self.config.top_k)
        matches = [
            match for match in retrieved if match.similarity >= self.config.similarity_threshold
        ]

        if not matches:
            nearest = retrieved[0].similarity if retrieved else 0.0
            return ConflictResult(
                has_similar_context=False,
                has_conflict=False,
                decision=FeedbackDecision.KEEP,
                nearest_similarity=float(nearest),
                mean_similarity=float(np.mean([m.similarity for m in retrieved])) if retrieved else 0.0,
                mean_action_gap=0.0,
                mean_reward_gap=0.0,
                matches=[],
                reason="no sufficiently similar context found",
            )

        decision, has_conflict, reason = self.policy.decide(matches)
        return ConflictResult(
            has_similar_context=True,
            has_conflict=has_conflict,
            decision=decision,
            nearest_similarity=float(max(m.similarity for m in matches)),
            mean_similarity=float(np.mean([m.similarity for m in matches])),
            mean_action_gap=float(np.mean([m.action_gap for m in matches])),
            mean_reward_gap=float(np.mean([m.reward_gap for m in matches])),
            matches=list(matches),
            reason=reason,
        )
