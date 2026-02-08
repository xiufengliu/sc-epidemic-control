"""
Control strategies and robustness evaluation.

Provides:
  - Strategy definitions (no-control, uniform, degree-based, adaptive)
  - Robustness sweep runner
  - Summary statistics helper
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dynamics import simulate_sis_euler


@dataclass
class Strategy:
    """A disruption control strategy."""

    name: str
    u_level: float  # transmission-reduction intensity
    v_level: float  # recovery-enhancement intensity
    penalty_u: float = 0.0  # cost coefficient for u
    penalty_v: float = 0.0  # cost coefficient for v


# Pre-defined strategies (intensities calibrated in the paper)
STRATEGIES: dict[str, Strategy] = {
    "No control": Strategy("No control", 0.00, 0.00, 0.00, 0.00),
    "Uniform": Strategy("Uniform", 0.18, 0.12, 0.03, 0.02),
    "Degree-based": Strategy("Degree-based", 0.24, 0.16, 0.04, 0.03),
    "Adaptive": Strategy("Adaptive", 0.30, 0.22, 0.06, 0.05),
}


def evaluate_strategy(
    adjacency: np.ndarray,
    strategy: Strategy,
    beta: float,
    gamma: float,
    initial: np.ndarray,
    implementation: float = 1.0,
    horizon: float = 20.0,
    dt: float = 0.02,
) -> float:
    """Evaluate a strategy under given parameters and return robust cost J^R."""
    beta_eff = beta * (1.0 - implementation * 0.55 * strategy.u_level)
    gamma_eff = gamma * (1.0 + implementation * 0.45 * strategy.v_level)

    time_grid, history = simulate_sis_euler(
        adjacency, beta_eff, gamma_eff, initial, horizon, dt
    )
    mean_disruption = np.mean(history, axis=1)

    disruption_cost = float(np.trapezoid(mean_disruption, time_grid))
    control_cost = float(
        np.trapezoid(np.full_like(time_grid, strategy.u_level), time_grid)
        * strategy.penalty_u
        + np.trapezoid(np.full_like(time_grid, strategy.v_level), time_grid)
        * strategy.penalty_v
    )
    return disruption_cost + control_cost


def robustness_sweep(
    adjacency: np.ndarray,
    rho: float,
    n_scenarios: int = 120,
    seed: int = 7,
    gamma_base: float = 1.0,
    beta_base_r0: float = 2.2,
    beta_perturb: float = 0.25,
    gamma_perturb: float = 0.15,
    impl_range: tuple[float, float] = (0.75, 1.00),
) -> tuple[dict[str, list[float]], dict[str, int]]:
    """Run robustness sweep across uncertainty scenarios.

    Returns
    -------
    costs : {strategy_name: [cost_per_scenario]}
    wins  : {strategy_name: win_count}
    """
    rng = np.random.default_rng(seed)
    n_nodes = adjacency.shape[0]
    beta_base = beta_base_r0 / rho

    costs: dict[str, list[float]] = {s: [] for s in STRATEGIES}
    wins: dict[str, int] = {s: 0 for s in STRATEGIES}

    for _ in range(n_scenarios):
        beta = beta_base * rng.uniform(1.0 - beta_perturb, 1.0 + beta_perturb)
        gamma = gamma_base * rng.uniform(1.0 - gamma_perturb, 1.0 + gamma_perturb)
        implementation = rng.uniform(*impl_range)
        initial = rng.uniform(0.05, 0.15, size=n_nodes)

        scenario: dict[str, float] = {}
        for name, strategy in STRATEGIES.items():
            cost = evaluate_strategy(
                adjacency, strategy, beta, gamma, initial, implementation
            )
            costs[name].append(cost)
            scenario[name] = cost

        winner = min(scenario, key=scenario.get)  # type: ignore[arg-type]
        wins[winner] += 1

    return costs, wins


def summarize(values: np.ndarray) -> dict[str, float]:
    """Compute mean, std, P10, P90 for a cost array."""
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "p10": float(np.quantile(values, 0.10)),
        "p90": float(np.quantile(values, 0.90)),
    }
