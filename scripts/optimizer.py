from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

from .models import (
    EvaluationResult,
    OptimizationConfig,
    ParentContext,
    RoundRecord,
    WorkflowCandidate,
)
from .protocols import CandidateEvaluator, Generator, Reviewer
from .optimizer_utils.selection import ParentSelector
from .optimizer_utils.store import FileRunStore
from .workflow import validate_candidate


class GRITFlowOptimizer:
    """Paper-faithful GRIT-Flow outer search and inner refinement recurrence."""

    def __init__(
        self,
        *,
        config: OptimizationConfig,
        generator: Generator,
        reviewer: Reviewer,
        evaluator: CandidateEvaluator,
        store: FileRunStore,
        operator_descriptions: str,
        question_type: str,
        usage_snapshot: Callable[[], dict[str, Any]] | None = None,
    ):
        self.config = config
        self.generator = generator
        self.reviewer = reviewer
        self.evaluator = evaluator
        self.store = store
        self.operator_descriptions = operator_descriptions
        self.question_type = question_type
        self.usage_snapshot = usage_snapshot
        self.selector = ParentSelector(
            top_k=config.top_k,
            alpha=config.selection_alpha,
            uniform_mix=config.uniform_mix,
            rng=random.Random(config.seed),
        )

    async def run(self, initial: WorkflowCandidate) -> list[RoundRecord]:
        records = self.store.list_records()
        if not records:
            validate_candidate(initial)
            usage_before = self._usage()
            evaluation = await self._evaluate_repeated(initial, round_id=1)
            usage_after = self._usage()
            initial_record = RoundRecord(
                round_id=1,
                parent_round=None,
                parent_score=None,
                score=evaluation.score,
                modification=initial.modification,
                improved=True,
                candidate_sha256=initial.sha256,
                metrics=evaluation.metrics,
                sample_count=evaluation.sample_count,
                cost_usd=self._known_cost_delta(
                    usage_before, usage_after, fallback=evaluation.cost_usd
                ),
            )
            self.store.save_round(
                initial_record,
                initial,
                evaluation,
                {
                    "round": 1,
                    "inner_steps": [],
                    "note": "initial workflow evaluation",
                    "usage_before": usage_before,
                    "usage_after": usage_after,
                    "executor_evaluation_cost_usd": evaluation.cost_usd,
                },
            )
            records = [initial_record]

        target_record_count = self.config.max_rounds + 1
        while len(records) < target_record_count:
            round_id = max(record.round_id for record in records) + 1
            usage_before = self._usage()
            parent = self.selector.select(
                records,
                rng=random.Random(f"{self.config.seed}:parent-selection:{round_id}"),
            )
            parent_candidate = self.store.load_candidate(parent.round_id)
            context = ParentContext(
                parent_round=parent.round_id,
                parent_score=parent.score,
                experiences=self.store.format_experiences(parent.round_id),
                failure_logs=self.store.sample_failures(
                    parent.round_id, self.config.failure_log_samples
                ),
                operator_descriptions=self.operator_descriptions,
                question_type=self.question_type,
            )
            final_candidate, trace = await self._expand(parent_candidate, context)
            evaluation = await self._evaluate_repeated(final_candidate, round_id)
            usage_after = self._usage()
            record = RoundRecord(
                round_id=round_id,
                parent_round=parent.round_id,
                parent_score=parent.score,
                score=evaluation.score,
                modification=final_candidate.modification,
                improved=evaluation.score > parent.score,
                candidate_sha256=final_candidate.sha256,
                metrics=evaluation.metrics,
                sample_count=evaluation.sample_count,
                cost_usd=self._known_cost_delta(
                    usage_before, usage_after, fallback=evaluation.cost_usd
                ),
            )
            trace.update(
                {
                    "round": round_id,
                    "parent_round": parent.round_id,
                    "parent_score": parent.score,
                    "final_candidate_sha256": final_candidate.sha256,
                    "usage_before": usage_before,
                    "usage_after": usage_after,
                    "executor_evaluation_cost_usd": evaluation.cost_usd,
                }
            )
            self.store.save_round(record, final_candidate, evaluation, trace)
            records.append(record)
        return sorted(records, key=lambda record: record.round_id)

    async def _expand(
        self, parent: WorkflowCandidate, context: ParentContext
    ) -> tuple[WorkflowCandidate, dict[str, Any]]:
        inner_steps: list[dict[str, Any]] = []
        if self.config.generator_only:
            candidate = parent
            for turn in range(self.config.inner_turns + 1):
                candidate = await self.generator.generate(candidate, context, None)
                validate_candidate(candidate)
                inner_steps.append(self._candidate_step("generate", turn + 1, candidate, None))
            return candidate, {"mode": "generator_only", "inner_steps": inner_steps}

        seed_feedback: str | None = None
        if context.parent_score < self.config.score_threshold:
            seed_feedback = await self.reviewer.review(parent, context)
            inner_steps.append(
                {
                    "kind": "seed_review",
                    "turn": 0,
                    "candidate_sha256": parent.sha256,
                    "feedback": seed_feedback,
                }
            )

        candidate = await self.generator.generate(parent, context, seed_feedback)
        validate_candidate(candidate)
        inner_steps.append(self._candidate_step("generate", 1, candidate, seed_feedback))

        for turn in range(1, self.config.inner_turns + 1):
            feedback = await self.reviewer.review(candidate, context)
            inner_steps.append(
                {
                    "kind": "review",
                    "turn": turn,
                    "candidate_sha256": candidate.sha256,
                    "feedback": feedback,
                }
            )
            candidate = await self.generator.generate(candidate, context, feedback)
            validate_candidate(candidate)
            inner_steps.append(
                self._candidate_step("generate", turn + 1, candidate, feedback)
            )

        return candidate, {"mode": "generator_reviewer", "inner_steps": inner_steps}

    @staticmethod
    def _candidate_step(
        kind: str,
        turn: int,
        candidate: WorkflowCandidate,
        feedback: str | None,
    ) -> dict[str, Any]:
        return {
            "kind": kind,
            "turn": turn,
            "candidate_sha256": candidate.sha256,
            "modification": candidate.modification,
            "feedback_used": feedback,
            "candidate": candidate.to_dict(),
        }

    async def _evaluate_repeated(
        self, candidate: WorkflowCandidate, round_id: int
    ) -> EvaluationResult:
        results: list[EvaluationResult] = []
        repeat_summaries: list[dict[str, Any]] = []
        for repeat_id in range(1, self.config.validation_repeats + 1):
            result = await self.evaluator.evaluate(candidate, round_id)
            for row in result.samples:
                row["repeat_id"] = repeat_id
            for failure in result.failures:
                failure["repeat_id"] = repeat_id
            repeat_summaries.append(
                {"repeat_id": repeat_id, **result.summary_dict()}
            )
            results.append(result)
        averaged = EvaluationResult.average(results)
        averaged.repeat_summaries = repeat_summaries
        return averaged

    def _usage(self) -> dict[str, Any] | None:
        return None if self.usage_snapshot is None else self.usage_snapshot()

    @staticmethod
    def _known_cost_delta(
        before: dict[str, Any] | None,
        after: dict[str, Any] | None,
        *,
        fallback: float,
    ) -> float:
        if before is None or after is None:
            return fallback
        return sum(
            float((after.get(role) or {}).get("cost_usd", 0.0))
            - float((before.get(role) or {}).get("cost_usd", 0.0))
            for role in ("optimizer", "executor")
        )
