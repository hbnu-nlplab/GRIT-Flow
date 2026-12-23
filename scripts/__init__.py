"""GRIT-Flow: Generator-Reviewer Inner-Turn workflow optimization."""

from .models import (
    EvaluationResult,
    OptimizationConfig,
    ParentContext,
    RoundRecord,
    WorkflowCandidate,
)
from .optimizer import GRITFlowOptimizer

__all__ = [
    "EvaluationResult",
    "GRITFlowOptimizer",
    "OptimizationConfig",
    "ParentContext",
    "RoundRecord",
    "WorkflowCandidate",
]

__version__ = "0.1.0"
