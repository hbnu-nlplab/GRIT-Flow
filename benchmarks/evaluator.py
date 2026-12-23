from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, Iterable

from scripts.async_llm import WorkflowLLM
from scripts.models import EvaluationResult, WorkflowCandidate
from scripts.operators import InstructOSMTools
from scripts.runtime import ResourceManager
from scripts.workflow import WorkflowLoader

from .metrics import aggregate_metrics, extract_json_object, score_prediction


@dataclass(slots=True, frozen=True)
class EvaluationSettings:
    concurrency: int = 20
    timeout_seconds: float = 120.0
    retries: int = 2
    max_llm_calls_per_sample: int = 8
    max_prompt_chars: int = 100_000
    max_prediction_chars: int = 2_000_000

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise ValueError("concurrency must be positive")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.retries < 0:
            raise ValueError("retries cannot be negative")
        if self.max_llm_calls_per_sample < 1:
            raise ValueError("max_llm_calls_per_sample must be positive")
        if self.max_prompt_chars < 1:
            raise ValueError("max_prompt_chars must be positive")
        if self.max_prediction_chars < 1:
            raise ValueError("max_prediction_chars must be positive")


class InstructOSMEvaluator:
    """Evaluate one immutable workflow candidate on a fixed sample sequence."""

    def __init__(
        self,
        *,
        samples: Iterable[dict[str, Any]],
        resources: ResourceManager,
        llm: Any,
        settings: EvaluationSettings | None = None,
    ):
        self.samples = [dict(sample) for sample in samples]
        self.resources = resources
        self.llm = llm
        self.settings = settings or EvaluationSettings()
        self.tools = InstructOSMTools(resources)

    async def evaluate(
        self, candidate: WorkflowCandidate, round_id: int
    ) -> EvaluationResult:
        usage = getattr(self.llm, "usage", None)
        cost_before = float(getattr(usage, "cost_usd", 0.0))
        semaphore = asyncio.Semaphore(self.settings.concurrency)

        async def bounded(index: int, sample: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            async with semaphore:
                return index, await self._evaluate_sample(candidate, sample)

        completed = await asyncio.gather(
            *(bounded(index, sample) for index, sample in enumerate(self.samples))
        )
        ordered = [row for _, row in sorted(completed, key=lambda item: item[0])]
        scored = [row.pop("_sample_result") for row in ordered]
        metrics = aggregate_metrics(scored)
        failures = [
            {
                "instruction_id": row["instruction_id"],
                "graph_id": row["graph_id"],
                "type": row["type"],
                "instruction": row["instruction"],
                "expected_answer": row["expected_answer"],
                "error": row.get("error"),
                "model_output": row.get("model_output"),
                "prediction": row.get("prediction"),
                "sample_result": row["sample_result"],
            }
            for row in ordered
            if row.get("error") or not row["sample_result"].get("exact", False)
        ]
        total_cost = float(getattr(usage, "cost_usd", 0.0)) - cost_before
        return EvaluationResult(
            score=float(metrics["optimization_score"]),
            metrics=metrics,
            failures=failures,
            sample_count=len(ordered),
            cost_usd=total_cost,
            samples=ordered,
        )

    async def _evaluate_sample(
        self, candidate: WorkflowCandidate, sample: dict[str, Any]
    ) -> dict[str, Any]:
        public_sample = {
            "instruction_id": str(sample["instruction_id"]),
            "graph_id": str(sample["graph_id"]),
            "instruction": str(sample["instruction"]),
        }
        error: str | None = None
        raw_prediction: Any = None
        workflow_llm = WorkflowLLM(
            self.llm,
            max_calls=self.settings.max_llm_calls_per_sample,
            max_prompt_chars=self.settings.max_prompt_chars,
        )
        for attempt in range(self.settings.retries + 1):
            try:
                workflow = WorkflowLoader(workflow_llm, self.tools).load(candidate)
                raw_prediction = await asyncio.wait_for(
                    workflow(json.dumps(public_sample, ensure_ascii=False)),
                    timeout=self.settings.timeout_seconds,
                )
                if isinstance(raw_prediction, tuple) and raw_prediction:
                    raw_prediction = raw_prediction[0]
                raw_prediction = self._normalize_prediction(raw_prediction)
                error = None
                break
            except Exception as exc:  # failures are evaluation data, not control flow
                error = f"{type(exc).__name__}: {exc}"[:2_000]
                if attempt == self.settings.retries:
                    raw_prediction = None

        prediction = extract_json_object(raw_prediction)
        graph = await asyncio.to_thread(
            self.resources.get_graph, str(sample["graph_id"])
        )
        sample_result = score_prediction(graph, sample, prediction)
        row = {
            **public_sample,
            "type": str(sample["type"]),
            "expected_answer": sample.get("answer"),
            "model_output": raw_prediction,
            "prediction": prediction if prediction is not None else str(raw_prediction),
            "sample_result": sample_result.to_dict(),
            "error": error,
            "_sample_result": sample_result,
        }
        return row

    def _normalize_prediction(self, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, dict):
            serialized = json.dumps(value, ensure_ascii=False, allow_nan=False)
            if len(serialized) > self.settings.max_prediction_chars:
                raise ValueError(
                    "workflow prediction exceeds "
                    f"{self.settings.max_prediction_chars} characters"
                )
            return json.loads(serialized)
        text = str(value)
        if len(text) > self.settings.max_prediction_chars:
            raise ValueError(
                "workflow prediction exceeds "
                f"{self.settings.max_prediction_chars} characters"
            )
        return text
