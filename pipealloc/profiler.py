"""Step profiler: utilities for measuring and fitting quality-vs-tokens curves."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import curve_fit

from pipealloc.step import PipelineStep


@dataclass
class ProfilePoint:
    """A single measurement: tokens allocated and resulting quality."""
    tokens: int
    quality: float


class StepProfiler:
    """Profiles a pipeline step by measuring quality at different token budgets
    and fitting a parametric quality curve.

    In practice, you run your LLM step at several token budgets, measure output
    quality (via an evaluator), and then fit the curve to get a PipelineStep
    with calibrated parameters.
    """

    def __init__(self, name: str, min_tokens: int = 64, max_tokens: int = 8192):
        self.name = name
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.measurements: List[ProfilePoint] = []

    def add_measurement(self, tokens: int, quality: float) -> None:
        self.measurements.append(ProfilePoint(tokens=tokens, quality=quality))

    def add_measurements(self, data: List[Tuple[int, float]]) -> None:
        for tokens, quality in data:
            self.add_measurement(tokens, quality)

    def fit(self, propagation_weight: float = 1.0) -> PipelineStep:
        """Fit alpha and beta parameters to the collected measurements.

        Returns a PipelineStep with the fitted quality curve.
        Raises ValueError if fewer than 3 measurements are available.
        """
        if len(self.measurements) < 3:
            raise ValueError(
                f"Need at least 3 measurements to fit, got {len(self.measurements)}"
            )

        x = np.array([m.tokens for m in self.measurements], dtype=float)
        y = np.array([m.quality for m in self.measurements], dtype=float)

        def model(t: np.ndarray, alpha: float, beta: float) -> np.ndarray:
            return alpha * (1.0 - np.exp(-beta * t))

        try:
            popt, _ = curve_fit(
                model, x, y,
                p0=[1.0, 0.001],
                bounds=([0.01, 1e-6], [1.0, 1.0]),
                maxfev=10000,
            )
            alpha_fit, beta_fit = popt
        except RuntimeError:
            # Fallback: estimate from data
            alpha_fit = min(1.0, float(np.max(y)) * 1.05)
            median_idx = len(x) // 2
            if y[median_idx] > 0 and alpha_fit > 0:
                ratio = 1.0 - y[median_idx] / alpha_fit
                if ratio > 0:
                    beta_fit = -math.log(ratio) / x[median_idx]
                else:
                    beta_fit = 0.001
            else:
                beta_fit = 0.001

        return PipelineStep(
            name=self.name,
            min_tokens=self.min_tokens,
            max_tokens=self.max_tokens,
            alpha=float(alpha_fit),
            beta=float(beta_fit),
            propagation_weight=propagation_weight,
        )

    def grid_schedule(self, n_points: int = 10) -> List[int]:
        """Generate a logarithmically-spaced schedule of token budgets to test."""
        log_min = math.log(max(1, self.min_tokens))
        log_max = math.log(self.max_tokens)
        points = np.logspace(
            log_min / math.log(10),
            log_max / math.log(10),
            n_points,
        )
        return sorted(set(int(round(p)) for p in points))

    def residuals(self, step: PipelineStep) -> Dict[str, float]:
        """Compute fit quality metrics against collected measurements."""
        if not self.measurements:
            return {"mae": 0.0, "rmse": 0.0, "max_error": 0.0}

        errors = []
        for m in self.measurements:
            predicted = step.quality(m.tokens)
            errors.append(abs(predicted - m.quality))

        arr = np.array(errors)
        return {
            "mae": float(np.mean(arr)),
            "rmse": float(np.sqrt(np.mean(arr ** 2))),
            "max_error": float(np.max(arr)),
        }
