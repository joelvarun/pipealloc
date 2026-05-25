"""Pipeline step definition with quality-vs-tokens modeling."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class PipelineStep:
    """A single step in an LLM pipeline with a modeled quality curve.

    The quality function maps token budget to output quality in [0, 1].
    Default model: saturating exponential q(t) = alpha * (1 - exp(-beta * t))
    where alpha is the ceiling quality and beta controls how fast quality
    rises with more tokens.
    """

    name: str
    min_tokens: int = 64
    max_tokens: int = 8192
    alpha: float = 1.0
    beta: float = 0.001
    propagation_weight: float = 1.0
    custom_quality_fn: Optional[Callable[[int], float]] = field(default=None, repr=False)

    def quality(self, tokens: int) -> float:
        """Return quality score in [0, 1] for a given token allocation."""
        t = max(0, min(tokens, self.max_tokens))
        if self.custom_quality_fn is not None:
            return float(max(0.0, min(1.0, self.custom_quality_fn(t))))
        raw = self.alpha * (1.0 - math.exp(-self.beta * t))
        return max(0.0, min(1.0, raw))

    def marginal_quality(self, tokens: int, delta: int = 1) -> float:
        """Marginal quality gain from one additional token at the given level."""
        return self.quality(tokens + delta) - self.quality(tokens)

    def efficiency(self, tokens: int) -> float:
        """Quality per token at the given allocation level."""
        if tokens <= 0:
            return 0.0
        return self.quality(tokens) / tokens

    def saturation_point(self, threshold: float = 0.99) -> int:
        """Token count at which quality reaches threshold * alpha.

        Returns max_tokens if the threshold is never reached within bounds.
        """
        if self.alpha <= 0 or self.beta <= 0:
            return self.max_tokens
        target = threshold * self.alpha
        if target >= self.alpha:
            return self.max_tokens
        # Solve: alpha * (1 - exp(-beta * t)) = target
        # => t = -ln(1 - target/alpha) / beta
        ratio = 1.0 - target / self.alpha
        if ratio <= 0:
            return self.max_tokens
        t = -math.log(ratio) / self.beta
        return min(int(math.ceil(t)), self.max_tokens)
