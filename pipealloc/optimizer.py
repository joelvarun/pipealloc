"""Constrained optimization of token budget allocation across pipeline steps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from pipealloc.pipeline import Pipeline


@dataclass
class OptimizationResult:
    """Result of a budget allocation optimization run."""

    allocations: Dict[str, int]
    end_to_end_quality: float
    per_step_quality: Dict[str, float]
    total_tokens_used: int
    total_budget: int
    method: str
    uniform_quality: float
    improvement_pct: float

    def summary(self) -> str:
        lines = [
            f"Optimization result ({self.method}):",
            f"  Total budget: {self.total_budget} tokens",
            f"  Tokens used:  {self.total_tokens_used}",
            f"  End-to-end quality (optimized): {self.end_to_end_quality:.4f}",
            f"  End-to-end quality (uniform):   {self.uniform_quality:.4f}",
            f"  Improvement: {self.improvement_pct:+.1f}%",
            f"  Per-step allocation and quality:",
        ]
        for name, tokens in self.allocations.items():
            q = self.per_step_quality.get(name, 0.0)
            lines.append(f"    {name}: {tokens} tokens, quality={q:.4f}")
        return "\n".join(lines)


class BudgetOptimizer:
    """Finds optimal token allocation across pipeline steps to maximize
    end-to-end quality under a total budget constraint.

    Uses a two-phase approach:
      1. Water-filling: greedy allocation guided by marginal quality gains
      2. Local refinement: SLSQP polish from the water-filling solution

    The water-filling phase avoids local minima that trap gradient-based
    solvers when step quality curves have very different saturation rates.
    """

    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline

    def optimize(
        self,
        total_budget: int,
        method: str = "waterfill",
        n_restarts: int = 10,
    ) -> OptimizationResult:
        """Run the optimization and return the best allocation found.

        Methods:
          - 'waterfill': greedy marginal-gain allocation + SLSQP refinement (default)
          - 'slsqp': multi-start SLSQP only
        """
        steps = self.pipeline.steps
        n = len(steps)

        if total_budget < self.pipeline.min_budget:
            raise ValueError(
                f"Budget {total_budget} is below minimum viable budget "
                f"{self.pipeline.min_budget}"
            )

        if method == "waterfill":
            alloc_dict = self._waterfill(total_budget)
            # Polish with SLSQP from waterfill solution
            polished = self._slsqp_polish(alloc_dict, total_budget)
            if polished is not None:
                q_polished = self.pipeline.end_to_end_quality(polished)
                q_waterfill = self.pipeline.end_to_end_quality(alloc_dict)
                if q_polished > q_waterfill:
                    alloc_dict = polished
        else:
            alloc_dict = self._multistart_slsqp(total_budget, n_restarts)

        # Compute qualities
        e2e_quality = self.pipeline.end_to_end_quality(alloc_dict)
        per_step = self.pipeline.effective_quality(alloc_dict)

        # Baseline: uniform
        uniform_alloc = self.pipeline.uniform_allocation(total_budget)
        uniform_quality = self.pipeline.end_to_end_quality(uniform_alloc)

        improvement = 0.0
        if uniform_quality > 0:
            improvement = ((e2e_quality - uniform_quality) / uniform_quality) * 100.0

        return OptimizationResult(
            allocations=alloc_dict,
            end_to_end_quality=e2e_quality,
            per_step_quality=per_step,
            total_tokens_used=sum(alloc_dict.values()),
            total_budget=total_budget,
            method=method,
            uniform_quality=uniform_quality,
            improvement_pct=improvement,
        )

    def _waterfill(self, total_budget: int) -> Dict[str, int]:
        """Water-filling allocation: iteratively assign tokens to the step
        with the highest marginal quality gain.

        Uses a multi-resolution approach: allocate in chunks of 50, then 10,
        then 1 for efficiency and precision.
        """
        steps = self.pipeline.steps
        n = len(steps)

        # Initialize at minimums
        alloc = {s.name: s.min_tokens for s in steps}
        remaining = total_budget - sum(alloc.values())

        if remaining <= 0:
            return alloc

        # Multi-resolution fill: coarse to fine
        for chunk_size in [50, 10, 1]:
            while remaining >= chunk_size:
                # Evaluate marginal gain for each step
                best_gain = -1.0
                best_step = None

                current_q = self.pipeline.end_to_end_quality(alloc)

                for step in steps:
                    # Skip if at max
                    if alloc[step.name] + chunk_size > step.max_tokens:
                        continue

                    # Try adding chunk to this step
                    trial = dict(alloc)
                    trial[step.name] += chunk_size
                    trial_q = self.pipeline.end_to_end_quality(trial)
                    gain = trial_q - current_q

                    if gain > best_gain:
                        best_gain = gain
                        best_step = step

                if best_step is None or best_gain <= 0:
                    break

                alloc[best_step.name] += chunk_size
                remaining -= chunk_size

        return alloc

    def _slsqp_polish(
        self, initial: Dict[str, int], total_budget: int
    ) -> Optional[Dict[str, int]]:
        """Run SLSQP from the water-fill solution to find a nearby local optimum."""
        steps = self.pipeline.steps
        n = len(steps)
        bounds = [(s.min_tokens, min(s.max_tokens, total_budget)) for s in steps]

        x0 = np.array([float(initial[s.name]) for s in steps])

        def objective(x):
            alloc = {s.name: int(round(x[i])) for i, s in enumerate(steps)}
            return -self.pipeline.end_to_end_quality(alloc)

        constraint = {"type": "ineq", "fun": lambda x: total_budget - np.sum(x)}

        try:
            result = minimize(
                objective, x0, method="SLSQP",
                bounds=bounds, constraints=[constraint],
                options={"maxiter": 2000, "ftol": 1e-14},
            )
            if result.success:
                rounded = self._round_allocation(result.x, total_budget, bounds)
                return {s.name: rounded[i] for i, s in enumerate(steps)}
        except Exception:
            pass
        return None

    def _multistart_slsqp(
        self, total_budget: int, n_restarts: int
    ) -> Dict[str, int]:
        """Multi-start SLSQP with diverse initial points."""
        steps = self.pipeline.steps
        n = len(steps)
        bounds = [(s.min_tokens, min(s.max_tokens, total_budget)) for s in steps]

        def objective(x):
            alloc = {s.name: int(round(x[i])) for i, s in enumerate(steps)}
            return -self.pipeline.end_to_end_quality(alloc)

        constraint = {"type": "ineq", "fun": lambda x: total_budget - np.sum(x)}

        best_x = None
        best_obj = float("inf")
        rng = np.random.RandomState(42)

        for trial in range(n_restarts):
            if trial == 0:
                # Start from uniform
                uniform = self.pipeline.uniform_allocation(total_budget)
                x0 = np.array([float(uniform[s.name]) for s in steps])
            elif trial <= n:
                # Start with most budget concentrated on one step
                x0 = np.array([float(s.min_tokens) for s in steps])
                focus = trial - 1
                remaining = total_budget - sum(s.min_tokens for s in steps)
                x0[focus] = min(steps[focus].max_tokens, x0[focus] + remaining)
                leftover = total_budget - x0.sum()
                if leftover > 0:
                    for i in range(n):
                        if i != focus:
                            add = min(leftover, steps[i].max_tokens - x0[i])
                            x0[i] += add
                            leftover -= add
            else:
                # Random Dirichlet start
                alpha = rng.uniform(0.1, 3.0, size=n)
                raw = rng.dirichlet(alpha)
                mins = np.array([float(s.min_tokens) for s in steps])
                remaining = total_budget - mins.sum()
                x0 = mins + raw * max(0, remaining)
                for i in range(n):
                    x0[i] = np.clip(x0[i], bounds[i][0], bounds[i][1])

            result = minimize(
                objective, x0, method="SLSQP",
                bounds=bounds, constraints=[constraint],
                options={"maxiter": 2000, "ftol": 1e-14},
            )
            if result.fun < best_obj:
                best_obj = result.fun
                best_x = result.x

        rounded = self._round_allocation(best_x, total_budget, bounds)
        return {s.name: rounded[i] for i, s in enumerate(steps)}

    def _round_allocation(
        self, x: np.ndarray, budget: int, bounds: List[Tuple[float, float]]
    ) -> List[int]:
        """Round continuous allocation to integers respecting budget and bounds."""
        n = len(x)
        rounded = [int(round(x[i])) for i in range(n)]

        for i in range(n):
            rounded[i] = max(int(bounds[i][0]), min(int(bounds[i][1]), rounded[i]))

        # Adjust to use full budget
        total = sum(rounded)
        diff = total - budget
        if diff > 0:
            indices = sorted(range(n), key=lambda i: rounded[i], reverse=True)
            for idx in indices:
                reduce = min(diff, rounded[idx] - int(bounds[idx][0]))
                rounded[idx] -= reduce
                diff -= reduce
                if diff <= 0:
                    break
        elif diff < 0:
            shortfall = -diff
            indices = sorted(
                range(n), key=lambda i: int(bounds[i][1]) - rounded[i], reverse=True
            )
            for idx in indices:
                room = int(bounds[idx][1]) - rounded[idx]
                add = min(shortfall, room)
                rounded[idx] += add
                shortfall -= add
                if shortfall <= 0:
                    break

        return rounded

    def sensitivity_analysis(
        self, total_budget: int, perturbation_pct: float = 0.1
    ) -> Dict[str, float]:
        """Measure how sensitive end-to-end quality is to each step's allocation.

        Returns a dict mapping step name to sensitivity score: the quality
        drop when that step's allocation is reduced by perturbation_pct
        (tokens redistributed uniformly to other steps).
        """
        base_result = self.optimize(total_budget)
        base_q = base_result.end_to_end_quality
        sensitivities: Dict[str, float] = {}

        for step in self.pipeline.steps:
            perturbed = dict(base_result.allocations)
            reduction = max(1, int(perturbed[step.name] * perturbation_pct))
            new_val = max(step.min_tokens, perturbed[step.name] - reduction)
            actual_reduction = perturbed[step.name] - new_val
            perturbed[step.name] = new_val

            # Redistribute removed tokens to other steps
            others = [s for s in self.pipeline.steps if s.name != step.name]
            if others and actual_reduction > 0:
                per_other = actual_reduction // len(others)
                remainder = actual_reduction - per_other * len(others)
                for i, other in enumerate(others):
                    extra = per_other + (1 if i < remainder else 0)
                    perturbed[other.name] = min(
                        perturbed[other.name] + extra, other.max_tokens
                    )

            perturbed_q = self.pipeline.end_to_end_quality(perturbed)
            sensitivities[step.name] = base_q - perturbed_q

        return sensitivities
