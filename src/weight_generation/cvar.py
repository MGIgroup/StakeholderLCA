from __future__ import annotations

import argparse

import pandas as pd
from pyomo.environ import ConcreteModel, Constraint, NonNegativeReals, Objective, Param, Set, Var, minimize, value

from common import (
    add_common_arguments,
    build_preference_matrix,
    iter_input_cases,
    model_results_series,
    solve_with_gams,
    write_results,
)


def build_model(preferences, c_value: float):
    model = ConcreteModel()
    stakeholders = preferences.columns.to_numpy()
    indicators = preferences.index.to_numpy()

    model.StakeHolders = Set(initialize=stakeholders, doc="Stakeholders")
    model.Indicators = Set(initialize=indicators, doc="Midpoint indicators")
    model.preferences = Param(
        model.Indicators,
        model.StakeHolders,
        initialize=preferences.stack().to_dict(),
        doc="Stakeholder preferences",
    )
    model.X = Var(model.Indicators, domain=NonNegativeReals)
    model.VaR = Var(doc="Value at risk")
    model.psi = Var(model.StakeHolders, domain=NonNegativeReals, doc="CVaR excess")
    model.Constraint1 = Constraint(expr=sum(model.X[i] for i in model.Indicators) == 1)

    def psi_rule(model, stakeholder):
        dissatisfaction = sum(
            (model.preferences[i, stakeholder] - model.X[i]) ** 2
            for i in model.Indicators
        )
        return dissatisfaction - model.VaR <= model.psi[stakeholder]

    model.Constraint2 = Constraint(model.StakeHolders, rule=psi_rule)
    model.objective = Objective(
        expr=(1 / ((1 - c_value) * len(stakeholders)))
        * sum(model.psi[s] for s in model.StakeHolders)
        + model.VaR,
        sense=minimize,
    )
    return model


def sector_dissatisfaction_rows(model, state_name: str) -> list[dict]:
    rows = []
    threshold = value(model.VaR)
    for stakeholder in model.StakeHolders:
        dissatisfaction = sum(
            (value(model.preferences[i, stakeholder]) - value(model.X[i])) ** 2
            for i in model.Indicators
        )
        rows.append(
            {
                "State": state_name,
                "Sector": stakeholder,
                "Dissatisfaction": dissatisfaction,
                "Threshold": threshold,
                "Method": "CVaR",
            }
        )
    return rows


def run_scope(args, scope: str) -> tuple[dict[str, object], list[dict]]:
    results = {}
    dissatisfaction_rows = []
    for state_name, input_path in iter_input_cases(args.raw_dir, scope):
        print(f"Processing {state_name} from {input_path}")
        preferences = build_preference_matrix(input_path, chunk_size=args.chunk_size)
        model = build_model(preferences, c_value=args.c)
        solve_with_gams(model, state_name=state_name, args=args)
        results[state_name] = model_results_series(model, model.objective)
        dissatisfaction_rows.extend(sector_dissatisfaction_rows(model, state_name))
        print(f"Processed {state_name}")
    return results, dissatisfaction_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CVaR endpoint weights.")
    add_common_arguments(parser)
    parser.add_argument("--c", type=float, default=0.95, help="CVaR risk parameter.")
    args = parser.parse_args()
    c_label = f"{args.c:.2f}".rstrip("0").rstrip(".").replace(".", "_")

    if args.scope in {"states", "both"}:
        results, rows = run_scope(args, "states")
        write_results(results, args.output_dir / "cvar_state_weights.csv")
        pd.DataFrame(rows).to_csv(args.output_dir / f"cvar_dissatisfaction_c_{c_label}.csv", index=False)

    if args.scope in {"us", "both"}:
        results, _ = run_scope(args, "us")
        write_results(results, args.output_dir / "cvar_us_weights.csv")


if __name__ == "__main__":
    main()
