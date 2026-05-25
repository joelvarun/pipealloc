"""Pipeline: ordered collection of steps with error propagation modeling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from pipealloc.step import PipelineStep


@dataclass
class Pipeline:
    """An ordered multi-step LLM pipeline.

    Models end-to-end quality as the product of per-step qualities, with
    upstream error propagation: each step's effective quality is penalized
    proportionally to upstream quality shortfall.
    """

    steps: List[PipelineStep] = field(default_factory=list)
    propagation_gamma: float = 0.5

    def add_step(self, step: PipelineStep) -> None:
        self.steps.append(step)

    @property
    def num_steps(self) -> int:
        return len(self.steps)

    @property
    def min_budget(self) -> int:
        """Minimum viable budget: sum of all step minimums."""
        return sum(s.min_tokens for s in self.steps)

    def step_quality(self, allocations: Dict[str, int]) -> Dict[str, float]:
        """Compute raw (independent) quality for each step given allocations."""
        return {s.name: s.quality(allocations.get(s.name, s.min_tokens)) for s in self.steps}

    def effective_quality(self, allocations: Dict[str, int]) -> Dict[str, float]:
        """Compute effective quality with upstream error propagation.

        For step i, effective quality is:
            q_eff_i = q_i * product(q_eff_j ^ (gamma * w_i) for j < i)

        where gamma is the global propagation strength and w_i is the step's
        propagation weight (how sensitive it is to upstream errors).
        """
        raw = self.step_quality(allocations)
        effective: Dict[str, float] = {}
        cumulative_upstream = 1.0

        for step in self.steps:
            q_raw = raw[step.name]
            penalty = cumulative_upstream ** (self.propagation_gamma * step.propagation_weight)
            q_eff = q_raw * penalty
            effective[step.name] = q_eff
            cumulative_upstream *= q_raw

        return effective

    def end_to_end_quality(self, allocations: Dict[str, int]) -> float:
        """Aggregate end-to-end pipeline quality (geometric mean of effective qualities)."""
        eff = self.effective_quality(allocations)
        if not eff:
            return 0.0
        product = 1.0
        for q in eff.values():
            product *= max(q, 1e-12)
        return product ** (1.0 / len(eff))

    def total_tokens(self, allocations: Dict[str, int]) -> int:
        return sum(allocations.get(s.name, s.min_tokens) for s in self.steps)

    def uniform_allocation(self, total_budget: int) -> Dict[str, int]:
        """Allocate budget uniformly across all steps, respecting minimums."""
        n = self.num_steps
        if n == 0:
            return {}

        alloc: Dict[str, int] = {}
        remaining = total_budget
        # First pass: give every step its minimum
        for s in self.steps:
            alloc[s.name] = s.min_tokens
            remaining -= s.min_tokens

        if remaining <= 0:
            return alloc

        # Second pass: distribute remainder equally, clipped to max_tokens
        per_step = remaining // n
        leftover = remaining - per_step * n
        for i, s in enumerate(self.steps):
            extra = per_step + (1 if i < leftover else 0)
            alloc[s.name] = min(alloc[s.name] + extra, s.max_tokens)

        return alloc

    def describe(self) -> str:
        lines = [f"Pipeline with {self.num_steps} steps (gamma={self.propagation_gamma}):"]
        for i, s in enumerate(self.steps):
            sat = s.saturation_point()
            lines.append(
                f"  [{i+1}] {s.name}: tokens=[{s.min_tokens}, {s.max_tokens}], "
                f"alpha={s.alpha:.2f}, beta={s.beta:.4f}, saturation={sat}"
            )
        lines.append(f"  Minimum total budget: {self.min_budget}")
        return "\n".join(lines)
