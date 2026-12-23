from __future__ import annotations

import json

from ..models import ParentContext, WorkflowCandidate


GENERATOR_SYSTEM = """You are the Generator in GRIT-Flow. Modify a Python workflow and its prompt constants.
Return exactly three XML elements: <modification>, <graph>, and <prompt>.
The graph must define class Workflow with __init__(self, llm, tools, prompts) and async __call__(self, problem).
Keep helper functions as Workflow methods; do not define other top-level classes or use from-import statements.
Use only the documented tool interface. Make one focused structural change and return complete runnable sources."""

REVIEWER_SYSTEM = """You are the diagnostic Reviewer in GRIT-Flow.
Analyze structure, operator ordering, variable handoff, prompt logic, and failures.
Do not execute the candidate. Do not repair it. Do not generate replacement code.
Return concrete diagnostic prose for the next Generator call."""


def generator_prompt(
    candidate: WorkflowCandidate,
    context: ParentContext,
    feedback: str | None,
) -> str:
    feedback_section = (
        "No seed or prior-turn reviewer feedback was supplied."
        if feedback is None
        else f"Reviewer feedback to address:\n{feedback}"
    )
    return f"""Optimize the current workflow for {context.question_type} tasks.

Parent round: {context.parent_round}
Stored parent score: {context.parent_score:.8f} (maximum 1)

Experience records:
{context.experiences}

Parent-round failed execution logs:
{json.dumps(context.failure_logs, ensure_ascii=False, indent=2)}

Available operators:
{context.operator_descriptions}

{feedback_section}

Current graph.py:
```python
{candidate.graph_source}
```

Current prompt.py:
```python
{candidate.prompt_source}
```

Output only:
<modification>one focused change and rationale</modification>
<graph>complete graph.py source</graph>
<prompt>complete prompt.py source</prompt>
"""


def reviewer_prompt(candidate: WorkflowCandidate, context: ParentContext) -> str:
    return f"""Review this candidate statically for {context.question_type} tasks.

Reference parent round: {context.parent_round}
Reference parent score: {context.parent_score:.8f} (the candidate is not evaluated)

Experience records inherited from the parent:
{context.experiences}

Available operators:
{context.operator_descriptions}

Parent-round failed execution logs:
{json.dumps(context.failure_logs, ensure_ascii=False, indent=2)}

graph.py:
```python
{candidate.graph_source}
```

prompt.py:
```python
{candidate.prompt_source}
```

Provide these sections: Structure Analysis, Issues Identified, Suggested Improvements.
Focus on one highest-impact modification. Do not generate code.
"""
