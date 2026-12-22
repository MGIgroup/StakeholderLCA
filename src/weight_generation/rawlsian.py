from __future__ import annotations

import argparse

from pyomo.environ import ConcreteModel, Constraint, NonNegativeReals, Objective, Param, Set, Var, minimize

from common import (
    add_common_arguments,
    build_preference_matrix,
    iter_input_cases,
    model_results_series,
    solve_with_gams,
    write_results,
)


def build_model(preferences):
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
    model.OF = Var()
    model.Constraint1 = Constraint(expr=sum(model.X[i] for i in model.Indicators) == 1)

    def max_dissatisfaction_rule(model, stakeholder):
        return (
            sum((model.X[i] - model.preferences[i, stakeholder]) ** 2 for i in model.Indicators)
            <= model.OF
        )

    model.Constraint2 = Constraint(model.StakeHolders, rule=max_dissatisfaction_rule)
    model.objective = Objective(expr=model.OF, sense=minimize)
    return model


def run_scope(args, scope: str) -> dict[str, object]:
    results = {}
    for state_name, input_path in iter_input_cases(args.raw_dir, scope):
        print(f"Processing {state_name} from {input_path}")
        preferences = build_preference_matrix(input_path, chunk_size=args.chunk_size)
        model = build_model(preferences)
        solve_with_gams(model, state_name=state_name, args=args)
        results[state_name] = model_results_series(model, model.objective)
        print(f"Processed {state_name}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Rawlsian minimax endpoint weights.")
    add_common_arguments(parser)
    args = parser.parse_args()

    if args.scope in {"states", "both"}:
        write_results(run_scope(args, "states"), args.output_dir / "rawlsian_state_weights.csv")

    if args.scope in {"us", "both"}:
        write_results(run_scope(args, "us"), args.output_dir / "rawlsian_us_weights.csv")


if __name__ == "__main__":
    main()
