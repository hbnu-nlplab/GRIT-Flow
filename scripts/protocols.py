from __future__ import annotations

from typing import Protocol

from .models import EvaluationResult, ParentContext, WorkflowCandidate


class Generator(Protocol):
    async def generate(
        self,
        candidate: WorkflowCandidate,
        context: ParentContext,
        feedback: str | None,
    ) -> WorkflowCandidate: ...


class Reviewer(Protocol):
    async def review(
        self, candidate: WorkflowCandidate, context: ParentContext
    ) -> str: ...


class CandidateEvaluator(Protocol):
    async def evaluate(
        self, candidate: WorkflowCandidate, round_id: int
    ) -> EvaluationResult: ...


class LLMClient(Protocol):
    async def complete(self, prompt: str, *, system: str | None = None) -> str: ...
