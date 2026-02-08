#!/usr/bin/env python3
"""
Robustness analysis for strategy ranking under parameter and
implementation uncertainty on the Email-EU network.

Generates:
  - results/robustness_summary.csv
  - results/robustness_wins.csv

Usage
-----
    python scripts/robustness_analysis.py
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

# Ensure project root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

import config as cfg
from src.analysis import spectral_radius
from src.control import STRATEGIES, robustness_sweep, summarize
from src.networks import load_email_network

OUT_SUMMARY = cfg.RESULTS_DIR / "robustness_summary.csv"
OUT_WINS = cfg.RESULTS_DIR / "robustness_wins.csv"


def main() -> None:
    np.seterr(all="ignore")

    adjacency, _ = load_email_network(cfg.EMAIL_EU_PATH)
    rho = spectral_radius(adjacency)
    print(f"Email-EU: N={adjacency.shape[0]}, ρ={rho:.2f}")

    costs, wins = robustness_sweep(
        adjacency,
        rho,
        n_scenarios=cfg.N_ROBUSTNESS_SCENARIOS,
        seed=cfg.ROBUSTNESS_SEED,
        gamma_base=cfg.GAMMA,
        beta_perturb=cfg.BETA_PERTURBATION,
        gamma_perturb=cfg.GAMMA_PERTURBATION,
        impl_range=(cfg.IMPLEMENTATION_LO, cfg.IMPLEMENTATION_HI),
    )

    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with OUT_SUMMARY.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["strategy", "mean", "std", "p10", "p90"])
        writer.writeheader()
        for name in STRATEGIES:
            row = {"strategy": name}
            row.update(summarize(np.array(costs[name])))
            writer.writerow(row)

    with OUT_WINS.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["strategy", "wins", "win_rate"])
        writer.writeheader()
        for name in STRATEGIES:
            writer.writerow(
                {
                    "strategy": name,
                    "wins": wins[name],
                    "win_rate": wins[name] / cfg.N_ROBUSTNESS_SCENARIOS,
                }
            )

    print(f"Wrote summary: {OUT_SUMMARY}")
    print(f"Wrote wins:    {OUT_WINS}")


if __name__ == "__main__":
    main()
