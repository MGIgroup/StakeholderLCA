from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyomo.environ import ConcreteModel, Constraint, NonNegativeReals, Objective, Param, Set, Var, minimize, value

WEIGHT_GENERATION_DIR = Path(__file__).resolve().parents[1] / "weight_generation"
sys.path.insert(0, str(WEIGHT_GENERATION_DIR))

from common import add_common_arguments, build_preference_matrix, case_path, solve_with_gams  # noqa: E402


def build_model(preferences: pd.DataFrame, selected_stakeholders: np.ndarray):
    subset = preferences[selected_stakeholders]
    indicators = preferences.index.astype(str).to_numpy()

    model = ConcreteModel()
    model.StakeHolders = Set(initialize=selected_stakeholders.tolist(), doc="Stakeholders")
    model.Indicators = Set(initialize=indicators.tolist(), doc="Midpoint indicators")
    model.preferences = Param(
        model.Indicators,
        model.StakeHolders,
        initialize=subset.stack().to_dict(),
    )
    model.X = Var(model.Indicators, domain=NonNegativeReals)
    model.Constraint1 = Constraint(expr=sum(model.X[i] for i in model.Indicators) == 1)
    model.objective = Objective(
        expr=sum(
            (model.preferences[i, s] - model.X[i]) ** 2
            for i in model.Indicators
            for s in model.StakeHolders
        ),
        sense=minimize,
    )
    return model


def run_monte_carlo(args) -> pd.DataFrame:
    preferences = build_preference_matrix(case_path(args.raw_dir, "US"), chunk_size=args.chunk_size)
    stakeholders = preferences.columns.astype(str).to_numpy()
    rng = np.random.default_rng(args.seed)

    result_rows = []
    for run_id in range(args.runs):
        include_flags = rng.random(len(stakeholders)) >= args.exclusion_probability
        selected = stakeholders[include_flags]
        if len(selected) == 0:
            continue

        print(f"Monte Carlo run {run_id}: {len(selected)} stakeholders")
        model = build_model(preferences, selected)
        try:
            solve_with_gams(model, state_name=f"mc_{run_id}", args=args)
        except Exception as exc:
            print(f"Solver failed on run {run_id}: {exc}")
            continue

        row = {indicator: value(model.X[indicator]) for indicator in model.Indicators}
        row["Objective Value"] = value(model.objective)
        row["Num Stakeholders"] = len(selected)
        row["RunID"] = run_id
        result_rows.append(row)

    return pd.DataFrame(result_rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Monte Carlo stakeholder endpoint weights used by paper figures."
    )
    add_common_arguments(parser, include_scope=False)
    parser.add_argument("--runs", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--exclusion-probability",
        type=float,
        default=0.5,
        help="Probability that each industry stakeholder is excluded from a run.",
    )
    args = parser.parse_args()

    results = run_monte_carlo(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.output_dir / "monte_carlo_endpoint_weights.xlsx", engine="openpyxl") as writer:
        results.to_excel(writer, sheet_name="Results", index=False)


if __name__ == "__main__":
    main()
