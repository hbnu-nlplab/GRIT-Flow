from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class WorkflowCandidate:
    """A code-represented workflow and its prompt module."""

    graph_source: str
    prompt_source: str
    modification: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def sha256(self) -> str:
        payload = json.dumps(
            {
                "graph_source": self.graph_source,
                "prompt_source": self.prompt_source,
                "modification": self.modification,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "WorkflowCandidate":
        return cls(
            graph_source=str(value["graph_source"]),
            prompt_source=str(value["prompt_source"]),
            modification=str(value["modification"]),
            metadata=dict(value.get("metadata") or {}),
        )


@dataclass(slots=True)
class EvaluationResult:
    """A candidate's validation result.

    ``score`` is the search-time optimization score. Paper metrics such as
    route accuracy, cost error, POI accuracy, F1, and their macro average live
    in ``metrics`` and are deliberately kept separate.
    """

    score: float
    metrics: dict[str, Any]
    failures: list[dict[str, Any]]
    sample_count: int
    cost_usd: float = 0.0
    samples: list[dict[str, Any]] = field(default_factory=list)
    repeat_summaries: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score must be in [0, 1], got {self.score}")
        if self.sample_count < 0:
            raise ValueError("sample_count cannot be negative")

    def summary_dict(self) -> dict[str, Any]:
        summary = {
            "score": self.score,
            "metrics": self.metrics,
            "failure_count": len(self.failures),
            "sample_count": self.sample_count,
            "cost_usd": self.cost_usd,
        }
        if self.repeat_summaries:
            summary["repeat_summaries"] = self.repeat_summaries
        return summary

    @classmethod
    def average(cls, results: list["EvaluationResult"]) -> "EvaluationResult":
        if not results:
            raise ValueError("at least one evaluation result is required")
        return cls(
            score=sum(result.score for result in results) / len(results),
            metrics=_merge_metric_dicts([result.metrics for result in results]),
            failures=[failure for result in results for failure in result.failures],
            sample_count=sum(result.sample_count for result in results),
            cost_usd=sum(result.cost_usd for result in results),
            samples=[sample for result in results for sample in result.samples],
            repeat_summaries=[
                summary
                for result in results
                for summary in result.repeat_summaries
            ],
        )


def _merge_metric_dicts(values: list[dict[str, Any]]) -> dict[str, Any]:
    keys = {key for value in values for key in value}
    merged: dict[str, Any] = {}
    for key in sorted(keys):
        present = [value[key] for value in values if key in value]
        if present and all(isinstance(item, dict) for item in present):
            merged[key] = _merge_metric_dicts(present)
        elif present and all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in present
        ):
            merged[key] = (
                sum(present) if key in {"count", "sample_count"} else sum(present) / len(present)
            )
        elif present:
            merged[key] = present[-1]
    return merged


@dataclass(slots=True, frozen=True)
class ParentContext:
    parent_round: int
    parent_score: float
    experiences: str
    failure_logs: tuple[dict[str, Any], ...]
    operator_descriptions: str
    question_type: str


@dataclass(slots=True)
class RoundRecord:
    round_id: int
    parent_round: int | None
    parent_score: float | None
    score: float
    modification: str
    improved: bool
    candidate_sha256: str
    metrics: dict[str, Any]
    sample_count: int
    cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RoundRecord":
        return cls(
            round_id=int(value["round_id"]),
            parent_round=(
                None if value.get("parent_round") is None else int(value["parent_round"])
            ),
            parent_score=(
                None
                if value.get("parent_score") is None
                else float(value["parent_score"])
            ),
            score=float(value["score"]),
            modification=str(value["modification"]),
            improved=bool(value["improved"]),
            candidate_sha256=str(value["candidate_sha256"]),
            metrics=dict(value.get("metrics") or {}),
            sample_count=int(value.get("sample_count", 0)),
            cost_usd=float(value.get("cost_usd", 0.0)),
        )


@dataclass(slots=True, frozen=True)
class OptimizationConfig:
    """GRIT-Flow search settings.

    ``max_rounds`` is the number of optimized child rounds after the separately
    evaluated round-1 root. A value of 20 therefore persists rounds 1 through 21
    after all children complete. Unlike the legacy runner, failed expansions do
    not consume a round identifier; the run stops and can be resumed safely.
    """

    max_rounds: int = 20
    inner_turns: int = 3
    score_threshold: float = 0.5
    top_k: int = 4
    selection_alpha: float = 0.2
    uniform_mix: float = 0.3
    validation_repeats: int = 1
    failure_log_samples: int = 3
    generator_only: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        if self.max_rounds < 1:
            raise ValueError("max_rounds must be at least 1")
        if self.inner_turns < 1:
            raise ValueError("inner_turns must be at least 1")
        if not 0.0 <= self.score_threshold <= 1.0:
            raise ValueError("score_threshold must be in [0, 1]")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")
        if not math.isfinite(self.selection_alpha) or self.selection_alpha < 0:
            raise ValueError("selection_alpha must be finite and non-negative")
        if not 0.0 <= self.uniform_mix <= 1.0:
            raise ValueError("uniform_mix must be in [0, 1]")
        if self.validation_repeats < 1:
            raise ValueError("validation_repeats must be at least 1")
        if self.failure_log_samples < 0:
            raise ValueError("failure_log_samples cannot be negative")
