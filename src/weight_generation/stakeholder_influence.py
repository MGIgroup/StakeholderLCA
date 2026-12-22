from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from pyomo.environ import (
    ConcreteModel,
    Constraint,
    NonNegativeReals,
    Objective,
    Param,
    Set,
    Var,
    minimize,
    prod,
    value,
)

from common import PLOT_INPUTS_DIR, add_common_arguments, build_preference_matrix, case_path, solve_with_gams


GOVERNMENT_PUBLIC_PREFERENCES = pd.DataFrame(
    {
        "Public": [
            0.038087313,
            0.178466266,
            0.267123288,
            0.267123288,
            0.134937908,
            0.038087313,
            0.038087313,
            0.038087313,
        ],
        "Government": [
            0.003978595,
            0.037765226,
            0.468577733,
            0.468577733,
            0.009164927,
            0.003978595,
            0.003978595,
            0.003978595,
        ],
    },
    index=[
        "Acidification Air (kg SO2 eq / kg substance)-CALC",
        "Ecotox",
        "HHC",
        "HHNC",
        "Global Climate Air (kg CO2 eq / kg substance)-CALC",
        "HH Particulate Air (PM2.5 eq / kg substance)-CALC",
        "Ozone Depletion Air (kg CFC-11 eq / kg substance)-CALC",
        "Photochemical Oxidation Formation Air (kg O3 eq / kg substance)-CALC",
    ],
)


def preference_data(args):
    industry = build_preference_matrix(case_path(args.raw_dir, "US"), chunk_size=args.chunk_size)
    preferences = pd.concat([industry, GOVERNMENT_PUBLIC_PREFERENCES], axis=1)
    stakeholder_coefficients = dict.fromkeys(preferences.columns.astype(str), 1.0)
    k_values = np.linspace(1, len(industry.columns), num=args.k_points)
    return preferences, stakeholder_coefficients, k_values


def base_model(preferences: pd.DataFrame, stakeholder_coefficients: dict[str, float]):
    model = ConcreteModel()
    model.StakeHolders = Set(initialize=preferences.columns.astype(str).to_numpy())
    model.Indicators = Set(initialize=preferences.index.astype(str).to_numpy())
    model.preferences = Param(
        model.Indicators,
        model.StakeHolders,
        initialize=preferences.stack().to_dict(),
    )
    model.Stakeholder_Coeff = Param(model.StakeHolders, initialize=stakeholder_coefficients)
    model.X = Var(model.Indicators, domain=NonNegativeReals)
    model.Constraint1 = Constraint(expr=sum(model.X[i] for i in model.Indicators) == 1)
    return model


def build_ed_model(preferences, stakeholder_coefficients):
    model = base_model(preferences, stakeholder_coefficients)
    model.objective = Objective(
        expr=sum(
            model.Stakeholder_Coeff[s] * (model.preferences[i, s] - model.X[i]) ** 2
            for i in model.Indicators
            for s in model.StakeHolders
        ),
        sense=minimize,
    )
    return model


def build_cvar_model(preferences, stakeholder_coefficients, c_value: float):
    model = base_model(preferences, stakeholder_coefficients)
    model.VaR = Var(doc="Value at risk")
    model.psi = Var(model.StakeHolders, domain=NonNegativeReals)

    def psi_rule(model, stakeholder):
        dissatisfaction = sum(
            (model.preferences[i, stakeholder] - model.X[i]) ** 2
            for i in model.Indicators
        )
        return dissatisfaction - model.VaR <= model.psi[stakeholder]

    model.Constraint2 = Constraint(model.StakeHolders, rule=psi_rule)
    coefficient_sum = sum(stakeholder_coefficients.values())
    model.objective = Objective(
        expr=(1 / ((1 - c_value) * coefficient_sum))
        * sum(model.Stakeholder_Coeff[s] * model.psi[s] for s in model.StakeHolders)
        + model.VaR,
        sense=minimize,
    )
    return model


def build_dsr_model(preferences, stakeholder_coefficients, l_value: float):
    model = base_model(preferences, stakeholder_coefficients)
    model.L = Param(initialize=l_value)
    model.psi = Var(model.StakeHolders, domain=NonNegativeReals)

    def psi_rule(model, stakeholder):
        dissatisfaction = sum(
            (model.preferences[i, stakeholder] - model.X[i]) ** 2
            for i in model.Indicators
        )
        return dissatisfaction - model.L <= model.psi[stakeholder]

    model.Constraint2 = Constraint(model.StakeHolders, rule=psi_rule)
    model.objective = Objective(
        expr=sum(model.Stakeholder_Coeff[s] * model.psi[s] for s in model.StakeHolders),
        sense=minimize,
    )
    return model


def build_nash_model(preferences, stakeholder_coefficients):
    model = base_model(preferences, stakeholder_coefficients)
    model.objective = Objective(
        expr=prod(
            sum((model.preferences[i, s] - model.X[i]) ** 2 for i in model.Indicators)
            ** model.Stakeholder_Coeff[s]
            for s in model.StakeHolders
        ),
        sense=minimize,
    )
    return model


def build_rawlsian_model(preferences, stakeholder_coefficients):
    model = base_model(preferences, stakeholder_coefficients)
    model.OF = Var()

    def max_dissatisfaction_rule(model, stakeholder):
        return (
            model.Stakeholder_Coeff[stakeholder]
            * sum((model.X[i] - model.preferences[i, stakeholder]) ** 2 for i in model.Indicators)
            <= model.OF
        )

    model.Constraint2 = Constraint(model.StakeHolders, rule=max_dissatisfaction_rule)
    model.objective = Objective(expr=model.OF, sense=minimize)
    return model


def run_model(args, method_name, builder, preferences, stakeholder_coefficients, k_value):
    coefficients = stakeholder_coefficients.copy()
    coefficients["Public"] = k_value
    coefficients["Government"] = k_value
    model = builder(preferences, coefficients)
    solve_with_gams(model, state_name=f"US_{method_name}_K_{k_value:.2f}", args=args)
    values = {indicator: value(model.X[indicator]) for indicator in model.Indicators}
    values["Objective Value"] = value(model.objective)
    return pd.Series(values, name=f"K={k_value:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate government/public influence sensitivity outputs."
    )
    add_common_arguments(parser, include_scope=False)
    parser.add_argument("--k-points", type=int, default=5)
    parser.add_argument("--c", type=float, default=0.05)
    parser.add_argument("--l", type=float, default=0.15)
    parser.set_defaults(output_dir=PLOT_INPUTS_DIR)
    args = parser.parse_args()

    preferences, stakeholder_coefficients, k_values = preference_data(args)
    builders = {
        "ED": lambda pref, coeff: build_ed_model(pref, coeff),
        "CVaR": lambda pref, coeff: build_cvar_model(pref, coeff, c_value=args.c),
        "DSR": lambda pref, coeff: build_dsr_model(pref, coeff, l_value=args.l),
        "Nash": lambda pref, coeff: build_nash_model(pref, coeff),
        "Rawlsian": lambda pref, coeff: build_rawlsian_model(pref, coeff),
    }

    master_results = {}
    for method_name, builder in builders.items():
        method_runs = {}
        for k_value in k_values:
            print(f"Running {method_name} with K={k_value:.2f}")
            series = run_model(
                args,
                method_name,
                builder,
                preferences,
                stakeholder_coefficients,
                float(k_value),
            )
            method_runs[series.name] = series
        master_results[method_name] = pd.DataFrame(method_runs)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    final = pd.concat(master_results, axis=1)
    final.columns.names = ["Method", "K"]
    final.to_csv(args.output_dir / "influence_sensitivity.csv")
    final.to_csv(args.output_dir / "influence_sensitivity_all_methods.csv")


if __name__ == "__main__":
    main()
