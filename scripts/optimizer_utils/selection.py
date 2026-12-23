from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from ..models import RoundRecord


def mixed_selection_probabilities(
    scores: list[float], *, alpha: float = 0.2, uniform_mix: float = 0.3
) -> list[float]:
    """Return AFlow-style uniform/softmax mixed probabilities.

    Scores are scaled to percentages before applying ``alpha`` to preserve the
    selection behavior of the released experimental fork.
    """

    if not scores:
        raise ValueError("scores cannot be empty")
    if not 0.0 <= uniform_mix <= 1.0:
        raise ValueError("uniform_mix must be in [0, 1]")
    scaled = [score * 100.0 for score in scores]
    maximum = max(scaled)
    weights = [math.exp(alpha * (score - maximum)) for score in scaled]
    total = sum(weights)
    softmax = [weight / total for weight in weights]
    uniform = 1.0 / len(scores)
    probabilities = [
        uniform_mix * uniform + (1.0 - uniform_mix) * probability
        for probability in softmax
    ]
    normalization = sum(probabilities)
    return [probability / normalization for probability in probabilities]


@dataclass(slots=True)
class ParentSelector:
    top_k: int = 4
    alpha: float = 0.2
    uniform_mix: float = 0.3
    rng: random.Random = field(default_factory=random.Random)

    def select(
        self,
        records: list[RoundRecord],
        *,
        rng: random.Random | None = None,
    ) -> RoundRecord:
        if not records:
            raise ValueError("cannot select a parent without round records")
        candidates = sorted(records, key=lambda record: (-record.score, record.round_id))[
            : self.top_k
        ]
        probabilities = mixed_selection_probabilities(
            [candidate.score for candidate in candidates],
            alpha=self.alpha,
            uniform_mix=self.uniform_mix,
        )
        return (rng or self.rng).choices(candidates, weights=probabilities, k=1)[0]
