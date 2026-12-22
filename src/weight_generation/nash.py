"""Nash welfare weights: maximize the product of stakeholder satisfaction (Eqs. 11-12 of the manuscript).

theta_s = squared distance between the weights and stakeholder s's preferences (Eq. 3), between 0 and 2
S_s     = 1 - theta_s / 2 (Eq. 11), between 0 and 1
Maximizing the product of S_s is the same as minimizing -sum(log S_s), which is what SciPy solves here.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, minimize

from common import add_common_arguments, build_preference_matrix, iter_input_cases


MAX_DISSATISFACTION = 2.0  # largest squared distance between two points on the simplex
LOG_EPSILON = 1e-12
METHOD_LABEL = "NASH_MAXSAT_SCIPY"
DEFAULT_TOL = 1e-12
MAX_ITER = 1000


def project_to_simplex(values: np.ndarray) -> np.ndarray:
    sorted_values = np.sort(values)[::-1]
    cumulative = np.cumsum(sorted_values)
    rho = np.nonzero(sorted_values * np.arange(1, len(values) + 1) > (cumulative - 1))[0][-1]
    theta = (cumulative[rho] - 1) / (rho + 1.0)
    return np.maximum(values - theta, 0.0)


def stakeholder_satisfaction(x: np.ndarray, preferences: np.ndarray) -> np.ndarray:
    diff = preferences - x[np.newaxis, :]
    dissatisfaction = np.sum(diff * diff, axis=1)        # Eq. 3
    return 1.0 - dissatisfaction / MAX_DISSATISFACTION   # Eq. 11


def objective_value(x: np.ndarray, preferences: np.ndarray) -> float:
    satisfaction = stakeholder_satisfaction(x, preferences)
    return float(-np.sum(np.log(satisfaction + LOG_EPSILON)))  # Eq. 12, as a minimization


def objective_gradient(x: np.ndarray, preferences: np.ndarray) -> np.ndarray:
    diff = x[np.newaxis, :] - preferences
    satisfaction = stakeholder_satisfaction(x, preferences) + LOG_EPSILON
    return (2.0 / MAX_DISSATISFACTION) * np.sum(diff / satisfaction[:, np.newaxis], axis=0)


def solve_nash(preference_matrix: pd.DataFrame):
    preferences = preference_matrix.T.to_numpy(dtype=float)
    indicator_count = preferences.shape[1]
    initial_x = np.full(indicator_count, 1.0 / indicator_count)
    constraints = ({
        "type": "eq",
        "fun": lambda x: np.sum(x) - 1.0,
        "jac": lambda x: np.ones_like(x),
    },)
    result = minimize(
        fun=objective_value,
        x0=initial_x,
        args=(preferences,),
        jac=objective_gradient,
        method="SLSQP",
        bounds=Bounds(np.zeros(indicator_count), np.ones(indicator_count)),
        constraints=constraints,
        options={"ftol": DEFAULT_TOL, "maxiter": MAX_ITER, "disp": False},
    )
    solution = project_to_simplex(result.x)
    if not result.success:
        raise RuntimeError(f"SciPy optimizer failed: {result.message}")
    return result, solution


def build_output_rows(state_name: str, preference_matrix: pd.DataFrame, result, solution: np.ndarray):
    indicators = preference_matrix.index.astype(str).to_numpy()
    stakeholders = preference_matrix.columns.astype(str).to_numpy()
    preferences = preference_matrix.T.to_numpy(dtype=float)
    final_objective = objective_value(solution, preferences)

    weights = pd.Series(
        {indicator: solution[index] for index, indicator in enumerate(indicators)},
        name=state_name,
    )
    weights.loc["Objective Value"] = final_objective

    dissatisfaction_rows = []
    indicator_rows = []
    stakeholder_diff = preferences - solution[np.newaxis, :]
    total_dissatisfaction = np.sum(stakeholder_diff * stakeholder_diff, axis=1)

    for stakeholder_index, stakeholder in enumerate(stakeholders):
        dissatisfaction = float(total_dissatisfaction[stakeholder_index])
        satisfaction = 1.0 - dissatisfaction / MAX_DISSATISFACTION
        dissatisfaction_rows.append(
            {
                "State": state_name,
                "Sector": stakeholder,
                "Dissatisfaction": dissatisfaction,
                "Satisfaction": satisfaction,
                "Threshold": np.nan,
                "Method": METHOD_LABEL,
            }
        )

        for indicator_index, indicator in enumerate(indicators):
            indicator_rows.append(
                {
                    "State": state_name,
                    "Sector": stakeholder,
                    "Indicator": indicator,
                    "Indicator_Dissatisfaction": float(
                        stakeholder_diff[stakeholder_index, indicator_index] ** 2
                    ),
                    "Total_Dissatisfaction": dissatisfaction,
                    "Satisfaction": satisfaction,
                    "Threshold": np.nan,
                    "Method": METHOD_LABEL,
                }
            )

    solver_row = {
        "State": state_name,
        "Method": METHOD_LABEL,
        "Solver": "SLSQP",
        "Success": bool(result.success),
        "Message": str(result.message),
        "Iterations": getattr(result, "nit", np.nan),
        "Function_Evaluations": getattr(result, "nfev", np.nan),
        "Gradient_Evaluations": getattr(result, "njev", np.nan),
        "Simplex_Residual": float(abs(np.sum(solution) - 1.0)),
        "Objective_Value": final_objective,
        "Max_Dissatisfaction": MAX_DISSATISFACTION,
    }
    return weights, dissatisfaction_rows, indicator_rows, solver_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Nash welfare endpoint weights (maximum satisfaction) using SciPy.")
    add_common_arguments(parser)
    args = parser.parse_args()

    results = {}
    dissatisfaction_rows = []
    indicator_rows = []
    solver_rows = []

    for state_name, input_path in iter_input_cases(args.raw_dir, args.scope):
        print(f"Processing {state_name} from {input_path}")
        preferences = build_preference_matrix(input_path, chunk_size=args.chunk_size)
        result, solution = solve_nash(preferences)
        weights, diss_rows, ind_rows, solver_row = build_output_rows(
            state_name, preferences, result, solution
        )
        results[state_name] = weights
        dissatisfaction_rows.extend(diss_rows)
        indicator_rows.extend(ind_rows)
        solver_rows.append(solver_row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    weights_df = pd.DataFrame(results)
    weights_df.to_csv(args.output_dir / "nash_state_weights.csv")
    if "US" in weights_df.columns:
        weights_df[["US"]].to_csv(args.output_dir / "nash_us_weights.csv")
    pd.DataFrame(dissatisfaction_rows).to_csv(
        args.output_dir / "nash_dissatisfaction.csv",
        index=False,
    )
    pd.DataFrame(indicator_rows).to_csv(
        args.output_dir / "nash_indicator_dissatisfaction.csv",
        index=False,
    )
    pd.DataFrame(solver_rows).to_csv(
        args.output_dir / "nash_solver_diagnostics.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
