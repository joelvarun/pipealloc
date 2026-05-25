"""
pipealloc demo: Optimizing token allocation for a 4-step RAG pipeline.

This demo defines a realistic RAG pipeline (retrieval context stuffing,
summarization, answer generation, validation), runs the optimizer at
several total budget levels, and compares optimized allocation against
uniform allocation. Generates docs/before_after.png with real results.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipealloc import PipelineStep, Pipeline, BudgetOptimizer


def build_rag_pipeline() -> Pipeline:
    """Construct a 4-step RAG pipeline with realistic quality curves.

    Step parameters are chosen to model real characteristics:
    - Retrieval context: quality improves quickly (high beta) since adding
      a few relevant chunks helps a lot, but saturates because extra
      chunks add noise. alpha < 1 because retrieval is imperfect.
    - Summarization: moderate ramp. Needs enough budget to capture key
      points but benefits plateau after the summary covers all retrieved
      content.
    - Generation: slow ramp (low beta), high ceiling. This is the step
      that benefits most from extra tokens (chain-of-thought, reasoning).
    - Validation: fast ramp, moderate ceiling. Even a small budget for
      self-check catches obvious errors, but deeper checking has
      diminishing returns.
    """
    pipeline = Pipeline(propagation_gamma=0.5)

    # Retrieval: saturates around 600 tokens. Adding a few relevant chunks
    # helps a lot, but beyond 5-6 chunks, extra context adds noise.
    pipeline.add_step(PipelineStep(
        name="retrieval_context",
        min_tokens=100,
        max_tokens=4000,
        alpha=0.90,
        beta=0.007,
        propagation_weight=1.3,
    ))

    # Summarization: moderate ramp, saturates around 1100 tokens.
    pipeline.add_step(PipelineStep(
        name="summarization",
        min_tokens=100,
        max_tokens=3000,
        alpha=0.88,
        beta=0.004,
        propagation_weight=1.0,
    ))

    # Generation (chain-of-thought reasoning): very slow ramp. This step
    # benefits most from extra tokens because longer reasoning traces improve
    # answer quality. Practical saturation is far beyond typical budgets.
    pipeline.add_step(PipelineStep(
        name="generation",
        min_tokens=100,
        max_tokens=8000,
        alpha=0.96,
        beta=0.0004,
        propagation_weight=0.7,
    ))

    # Validation: saturates very fast, around 250 tokens. Even a brief
    # self-check catches most errors; longer checks add little.
    pipeline.add_step(PipelineStep(
        name="validation",
        min_tokens=50,
        max_tokens=1000,
        alpha=0.82,
        beta=0.020,
        propagation_weight=0.4,
    ))

    return pipeline


def run_optimization_sweep(pipeline: Pipeline) -> dict:
    """Run optimization at multiple budget levels and collect results."""
    optimizer = BudgetOptimizer(pipeline)
    budgets = [512, 1024, 2048, 3072, 4096, 6144, 8192]
    results = {"budgets": [], "uniform_q": [], "optimized_q": [], "improvements": []}
    all_results = []

    for budget in budgets:
        if budget < pipeline.min_budget:
            continue
        result = optimizer.optimize(budget, method="waterfill")
        results["budgets"].append(budget)
        results["uniform_q"].append(result.uniform_quality)
        results["optimized_q"].append(result.end_to_end_quality)
        results["improvements"].append(result.improvement_pct)
        all_results.append(result)

    return results, all_results


def run_sensitivity(pipeline: Pipeline, budget: int = 4096) -> dict:
    """Run sensitivity analysis at a representative budget."""
    optimizer = BudgetOptimizer(pipeline)
    return optimizer.sensitivity_analysis(budget, perturbation_pct=0.15)


def generate_chart(results: dict, output_path: str) -> None:
    """Generate the before/after comparison chart."""
    budgets = results["budgets"]
    uniform = results["uniform_q"]
    optimized = results["optimized_q"]
    improvements = results["improvements"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left panel: quality comparison
    x = np.arange(len(budgets))
    width = 0.35

    bars1 = ax1.bar(x - width / 2, uniform, width, label="Uniform allocation",
                    color="#6c757d", edgecolor="white", linewidth=0.5)
    bars2 = ax1.bar(x + width / 2, optimized, width, label="Optimized allocation",
                    color="#2563eb", edgecolor="white", linewidth=0.5)

    ax1.set_xlabel("Total token budget", fontsize=11)
    ax1.set_ylabel("End-to-end pipeline quality", fontsize=11)
    ax1.set_title("Pipeline quality: uniform vs optimized allocation", fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(b) for b in budgets], fontsize=9)
    ax1.legend(fontsize=10, loc="lower right")
    ax1.set_ylim(0, 1.0)
    ax1.grid(axis="y", alpha=0.3)

    # Add improvement annotations
    for i, imp in enumerate(improvements):
        y_pos = max(uniform[i], optimized[i]) + 0.02
        ax1.annotate(f"+{imp:.1f}%", xy=(x[i], y_pos), ha="center",
                     fontsize=8, color="#2563eb", fontweight="bold")

    # Right panel: improvement percentage across budgets
    ax2.plot(budgets, improvements, "o-", color="#2563eb", linewidth=2,
             markersize=7, markerfacecolor="white", markeredgewidth=2)
    ax2.fill_between(budgets, improvements, alpha=0.15, color="#2563eb")
    ax2.set_xlabel("Total token budget", fontsize=11)
    ax2.set_ylabel("Quality improvement over uniform (%)", fontsize=11)
    ax2.set_title("Optimization gain by budget level", fontsize=12)
    ax2.grid(alpha=0.3)

    # Annotate peak improvement
    peak_idx = int(np.argmax(improvements))
    ax2.annotate(
        f"Peak: +{improvements[peak_idx]:.1f}% at {budgets[peak_idx]} tokens",
        xy=(budgets[peak_idx], improvements[peak_idx]),
        xytext=(budgets[peak_idx] + 500, improvements[peak_idx] - 2),
        arrowprops=dict(arrowstyle="->", color="#1e40af"),
        fontsize=9, color="#1e40af",
    )

    plt.tight_layout(pad=2.0)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Chart saved to {output_path}")


def print_detailed_results(all_results: list, sensitivity: dict) -> None:
    """Print a detailed report for the README examples section."""
    print("\n" + "=" * 70)
    print("PIPEALLOC DEMO RESULTS")
    print("=" * 70)

    # Show one detailed result at 4096 budget
    for r in all_results:
        if r.total_budget == 4096:
            print(f"\nDetailed result at {r.total_budget}-token budget:")
            print(r.summary())

            uniform_alloc = Pipeline()
            # Reconstruct for comparison
            print(f"\n  Uniform allocation at same budget:")
            per_step = r.total_budget // 4
            print(f"    Each step gets ~{per_step} tokens")
            print(f"    End-to-end quality: {r.uniform_quality:.4f}")
            print(f"\n  Optimized allocation:")
            for name, tokens in r.allocations.items():
                print(f"    {name}: {tokens} tokens")
            print(f"    End-to-end quality: {r.end_to_end_quality:.4f}")
            print(f"    Improvement: {r.improvement_pct:+.1f}%")
            break

    print(f"\nSensitivity analysis (4096-token budget, 15% perturbation):")
    print(f"  Quality drop when each step is under-allocated:")
    for name, drop in sorted(sensitivity.items(), key=lambda x: x[1], reverse=True):
        print(f"    {name}: -{drop:.4f} ({drop * 100:.2f}% quality lost)")

    print("\nSweep summary:")
    print(f"  {'Budget':>8}  {'Uniform':>10}  {'Optimized':>10}  {'Gain':>8}")
    print(f"  {'------':>8}  {'-------':>10}  {'---------':>10}  {'----':>8}")
    for r in all_results:
        print(
            f"  {r.total_budget:>8}  {r.uniform_quality:>10.4f}  "
            f"{r.end_to_end_quality:>10.4f}  {r.improvement_pct:>+7.1f}%"
        )


def main():
    pipeline = build_rag_pipeline()
    print(pipeline.describe())

    print("\nRunning optimization sweep...")
    results, all_results = run_optimization_sweep(pipeline)

    print("Running sensitivity analysis...")
    sensitivity = run_sensitivity(pipeline, budget=4096)

    chart_path = os.path.join(os.path.dirname(__file__), "..", "docs", "before_after.png")
    chart_path = os.path.normpath(chart_path)
    generate_chart(results, chart_path)

    print_detailed_results(all_results, sensitivity)

    return results, all_results, sensitivity


if __name__ == "__main__":
    main()
