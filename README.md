# sc-epidemic-control

**Disruption Propagation and Optimal Resilience Investment in Supply Chain Networks: An Epidemic-Inspired Approach**

Companion code for our paper submitted to the *European Journal of Operational Research* (EJOR).

---

## Overview

This repository contains all code, data, and scripts required to reproduce the
numerical experiments in the paper.  The model treats supply-chain disruption
propagation as a network SIS (Susceptible–Infected–Susceptible) process and
derives:

1. **Threshold conditions** for disruption extinction vs. persistence  
2. **Transcritical and Hopf bifurcations** under propagation delay  
3. **Optimal control strategies** (Pontryagin-based and heuristic) with budget
   constraints  
4. **Robustness analysis** under parameter and implementation uncertainty  

## Repository structure

```
.
├── config.py                  # Centralised parameters (paths, seeds, model constants)
├── requirements.txt           # Python dependencies
├── src/
│   ├── __init__.py
│   ├── networks.py            # Network loading (SNAP) and synthetic generation
│   ├── dynamics.py            # SIS simulation (odeint, delayed, Euler)
│   ├── analysis.py            # Spectral radius, R₀, equilibria, bifurcation
│   ├── control.py             # Control strategies and robustness sweep
│   └── plotting.py            # Publication-quality matplotlib utilities
├── scripts/
│   ├── generate_figures.py    # Generate all manuscript figures (1–7)
│   └── robustness_analysis.py # Robustness sweep → CSV results
├── data/
│   ├── email-Eu-core.txt      # SNAP Email-EU communication network
│   └── amazon0302.txt         # SNAP Amazon co-purchasing network
├── figures/                   # Generated PDF figures
└── results/                   # Generated CSV / JSON outputs
```

## Quick start

```bash
# 1. Clone and install dependencies
git clone git@github.com:xiufengliu/sc-epidemic-control.git
cd sc-epidemic-control
pip install -r requirements.txt

# 2. Generate all manuscript figures
python scripts/generate_figures.py

# 3. Run the robustness analysis
python scripts/robustness_analysis.py
```

Generate a subset of figures by passing their IDs:

```bash
python scripts/generate_figures.py 1 3 5   # Figures 1, 3, and 5 only
```

## Data

| Dataset | Source | Nodes | Edges |
|---------|--------|------:|------:|
| Email-EU | [SNAP](https://snap.stanford.edu/data/email-Eu-core.html) | 1,005 | 25,571 |
| Amazon | [SNAP](https://snap.stanford.edu/data/amazon0302.html) | 262,111 | 1,234,877 |

The Amazon network is BFS-sampled to 500 nodes for computational tractability.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{liu2025disruption,
  title   = {Disruption Propagation and Optimal Resilience Investment in
             Supply Chain Networks: An Epidemic-Inspired Approach},
  author  = {Liu, Chunting and Liu, Xiufeng},
  journal = {European Journal of Operational Research},
  year    = {2025},
  note    = {Submitted}
}
```

## License

This project is released under the [MIT License](LICENSE).
