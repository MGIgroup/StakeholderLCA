from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from pyomo.environ import ConcreteModel, Constraint, NonNegativeReals, Objective, Param, Set, Var, minimize, value

from common import (
    add_common_arguments,
    build_preference_matrix,
    PLOT_INPUTS_DIR,
    case_path,
    solve_with_gams,
)


DEFAULT_STATES = ["CA", "TX", "DE", "IL", "MN", "WA"]


def build_model(preferences: pd.DataFrame, l_value: float):
    model = ConcreteModel()
    stakeholders = preferences.columns.to_numpy()
    indicators = preferences.index.to_numpy()

    model.StakeHolders = Set(initialize=stakeholders)
    model.Indicators = Set(initialize=indicators)
    model.preferences = Param(
        model.Indicators,
        model.StakeHolders,
        initialize=preferences.stack().to_dict(),
    )
    model.L = Param(initialize=l_value)
    model.X = Var(model.Indicators, domain=NonNegativeReals)
    model.psi = Var(model.StakeHolders, domain=NonNegativeReals)
    model.Constraint1 = Constraint(expr=sum(model.X[i] for i in model.Indicators) == 1)

    def psi_rule(model, stakeholder):
        dissatisfaction = sum(
            (model.preferences[i, stakeholder] - model.X[i]) ** 2
            for i in model.Indicators
        )
        return dissatisfaction - model.L <= model.psi[stakeholder]

    model.Constraint2 = Constraint(model.StakeHolders, rule=psi_rule)
    model.objective = Objective(
        expr=sum(model.psi[s] for s in model.StakeHolders),
        sense=minimize,
    )
    return model


def l_values(start: float, stop: float, step: float) -> list[float]:
    return [round(float(value), 10) for value in np.arange(start, stop + step / 2, step)]


def run(args) -> tuple[pd.DataFrame, pd.DataFrame]:
    result_rows = []
    indicator_dissatisfaction_rows = []

    for l_value in l_values(args.l_start, args.l_stop, args.l_step):
        print(f"Running DSR sensitivity for L={l_value:.2f}")
        for state in args.states:
            input_path = case_path(args.raw_dir, state)
            print(f"Processing {state} from {input_path}")
            preferences = build_preference_matrix(input_path, chunk_size=args.chunk_size)
            model = build_model(preferences, l_value=l_value)
            solve_with_gams(model, state_name=f"{state}_L_{l_value:.2f}", args=args)
            objective_value = value(model.objective)

            for indicator in model.Indicators:
                result_rows.append(
                    {
                        "L": l_value,
                        "State": state,
                        "Indicator": indicator,
                        "Weight": value(model.X[indicator]),
                        "Objective Value": objective_value,
                    }
                )

            for stakeholder in model.StakeHolders:
                for indicator in model.Indicators:
                    indicator_dissatisfaction_rows.append(
                        {
                            "L": l_value,
                            "State": state,
                            "Sector": stakeholder,
                            "Indicator": indicator,
                            "Indicator Dissatisfaction": (
                                value(model.preferences[indicator, stakeholder])
                                - value(model.X[indicator])
                            )
                            ** 2,
                            "Objective Value": objective_value,
                        }
                    )

    return pd.DataFrame(result_rows), pd.DataFrame(indicator_dissatisfaction_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DSR sensitivity outputs over L.")
    add_common_arguments(parser, include_scope=False)
    parser.add_argument("--states", nargs="+", default=DEFAULT_STATES)
    parser.add_argument("--l-start", type=float, default=0.05)
    parser.add_argument("--l-stop", type=float, default=0.95)
    parser.add_argument("--l-step", type=float, default=0.05)
    parser.set_defaults(output_dir=PLOT_INPUTS_DIR)
    args = parser.parse_args()

    weights, indicator_dissatisfaction = run(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    weights.to_csv(args.output_dir / "dsr_refined_selected_state_weights.csv", index=False)
    weights[weights["State"] == "DE"].to_csv(args.output_dir / "dsr_weights_de.csv", index=False)  # Figure 5
    indicator_dissatisfaction.to_csv(
        args.output_dir / "dsr_refined_indicator_dissatisfaction_selected_states.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
