from __future__ import annotations

import re

from .models import ParentContext, WorkflowCandidate
from .prompts.optimize_prompt import (
    GENERATOR_SYSTEM,
    REVIEWER_SYSTEM,
    generator_prompt,
    reviewer_prompt,
)
from .protocols import LLMClient
from .workflow import CandidateValidationError, validate_candidate


class CandidateGenerationError(RuntimeError):
    pass


class ReviewError(RuntimeError):
    pass


def _extract_xml_field(response: str, field: str) -> str | None:
    match = re.search(
        rf"<{re.escape(field)}>(.*?)</{re.escape(field)}>",
        response,
        flags=re.DOTALL,
    )
    if not match:
        return None
    value = match.group(1).strip()
    return value or None


class LLMGenerator:
    def __init__(self, llm: LLMClient, *, max_attempts: int = 3):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.llm = llm
        self.max_attempts = max_attempts

    async def generate(
        self,
        candidate: WorkflowCandidate,
        context: ParentContext,
        feedback: str | None,
    ) -> WorkflowCandidate:
        prompt = generator_prompt(candidate, context, feedback)
        errors: list[str] = []
        for attempt in range(1, self.max_attempts + 1):
            retry_prompt = prompt
            if errors:
                retry_prompt += (
                    "\nYour previous response was rejected. Correct these errors and return all three XML fields:\n- "
                    + "\n- ".join(errors[-2:])
                )
            response = await self.llm.complete(retry_prompt, system=GENERATOR_SYSTEM)
            modification = _extract_xml_field(response, "modification")
            graph = _extract_xml_field(response, "graph")
            prompts = _extract_xml_field(response, "prompt")
            if not all((modification, graph, prompts)):
                errors.append(f"attempt {attempt}: missing or empty XML field")
                continue
            proposed = WorkflowCandidate(
                graph_source=graph,
                prompt_source=prompts,
                modification=modification,
                metadata={"generator_attempt": attempt},
            )
            try:
                validate_candidate(proposed)
            except CandidateValidationError as exc:
                errors.append(f"attempt {attempt}: {exc}")
                continue
            return proposed
        raise CandidateGenerationError(
            f"Generator failed after {self.max_attempts} attempts: {'; '.join(errors)}"
        )


class LLMReviewer:
    def __init__(self, llm: LLMClient, *, max_attempts: int = 2):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.llm = llm
        self.max_attempts = max_attempts

    async def review(
        self, candidate: WorkflowCandidate, context: ParentContext
    ) -> str:
        prompt = reviewer_prompt(candidate, context)
        for _ in range(self.max_attempts):
            response = await self.llm.complete(prompt, system=REVIEWER_SYSTEM)
            if response and response.strip():
                return response.strip()
            prompt += "\nThe prior response was empty. Return diagnostic prose only."
        raise ReviewError(f"Reviewer returned no feedback after {self.max_attempts} attempts")
