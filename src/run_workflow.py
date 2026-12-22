from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

# Stages that solve the reconciliation problems need Pyomo and GAMS/BARON (Nash needs only SciPy). Their outputs are
# already in mcdm/data/profiles/ and results/plot_inputs/, so the "paper" stages run without them.
PROFILE_STAGES = {
    "ed": ["src/weight_generation/euclidean.py", "--scope", "both"],
    "rawlsian": ["src/weight_generation/rawlsian.py", "--scope", "both"],
    "cvar": ["src/weight_generation/cvar.py", "--scope", "both"],
    "dsr": ["src/weight_generation/dsr.py", "--scope", "both"],
    "dsr-vary": ["src/weight_generation/dsr_sensitivity.py"],
    "nash": ["src/weight_generation/nash.py", "--scope", "both"],
    "influence": ["src/weight_generation/stakeholder_influence.py"],
    "monte-carlo": ["src/analysis/mc_uncertainty_stakeholder.py"],
}
PAPER_STAGES = {
    "dsr-exceedance": ["src/analysis/dsr_exceedance.py"],
    "ranking": ["mcdm/run_all.py"],
    "figures": ["figures/make_figures_2_to_7.py"],
    "figures-ranking": ["figures/make_figures_8_to_14.py"],
    "table1": ["tables/table1.py"],
    "dataset-s1": ["supplementary/make_dataset_s1.py"],
}
STAGES = {**PROFILE_STAGES, **PAPER_STAGES}


def run_stage(name: str, extra_args: list[str]) -> None:
    command = [sys.executable, *STAGES[name], *extra_args]
    print(f"\n=== Running {name}: {' '.join(command)} ===")
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the stakeholder LCA paper workflow.")
    parser.add_argument(
        "stages",
        nargs="*",
        choices=list(STAGES) + ["paper", "all"],
        default=["paper"],
        help='Stages to run. "paper" (default) rebuilds every figure, table and checked number from the stored '
             'profiles; "all" first regenerates the profiles (needs GAMS/BARON).',
    )
    args, extra_args = parser.parse_known_args()

    if extra_args[:1] == ["--"]:
        extra_args = extra_args[1:]

    if "all" in args.stages:
        selected = list(STAGES)
    elif "paper" in args.stages:
        selected = list(PAPER_STAGES)
    else:
        selected = args.stages
    for stage in selected:
        run_stage(stage, extra_args)


if __name__ == "__main__":
    main()
