from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from pyomo.environ import SolverFactory, value


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = REPO_ROOT / "raw_inputs"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "mcdm" / "data" / "profiles"  # importance profiles and the Monte Carlo file, read by mcdm/
PLOT_INPUTS_DIR = REPO_ROOT / "results" / "plot_inputs"  # DSR sensitivity and stakeholder influence, read by figures/
DEFAULT_GAMS_OUTPUT_DIR = REPO_ROOT / "gams-output"
PREFERENCES_DIR = REPO_ROOT / "data" / "stakeholder_preferences"  # processed preference matrices, one CSV per geography
CHUNK_SIZE = 100_000

DROP_COLUMN_POSITIONS = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11]

ECOTOX_COLUMNS = [
    "Ecotox. CF [CTUeco/kg], Em.airU, freshwater-CALC",
    "Ecotox. CF [CTUeco/kg], Em.airC, freshwater-CALC",
    "Ecotox. CF [CTUeco/kg], Em.fr.waterC, freshwater-CALC",
    "Ecotox. CF [CTUeco/kg], Em.sea waterC, freshwater-CALC",
    "Ecotox. CF [CTUeco/kg], Em.nat.soilC, freshwater-CALC",
    "Ecotox. CF [CTUeco/kg], Em.agr.soilC, freshwater-CALC",
]

HHC_COLUMNS = [
    "Human health CF  [CTUcancer/kg], Emission to urban air, cancer-CALC",
    "Human health CF  [CTUcancer/kg], Emission to cont. rural air, cancer-CALC",
    "Human health CF  [CTUcancer/kg], Emission to cont. freshwater, cancer-CALC",
    "Human health CF  [CTUcancer/kg], Emission to cont. sea water, cancer-CALC",
    "Human health CF  [CTUcancer/kg], Emission to cont. natural soil, cancer-CALC",
    "Human health CF  [CTUcancer/kg], Emission to cont. agric. Soil, cancer-CALC",
]

HHNC_COLUMNS = [
    "Human health CF  [CTUnoncancer/kg], Emission to urban air, non-canc.-CALC",
    "Human health CF  [CTUnoncancer/kg], Emission to cont. rural air, non-canc.-CALC",
    "Human health CF  [CTUnoncancer/kg], Emission to cont. freshwater, non-canc.-CALC",
    "Human health CF  [CTUnoncancer/kg], Emission to cont. sea water, non-canc.-CALC",
    "Human health CF  [CTUnoncancer/kg], Emission to cont. natural soil, non-canc.-CALC",
    "Human health CF  [CTUnoncancer/kg], Emission to cont. agric. Soil, non-canc.-CALC",
]


def add_common_arguments(parser: argparse.ArgumentParser, *, include_scope: bool = True) -> argparse.ArgumentParser:
    if include_scope:
        parser.add_argument(
            "--scope",
            choices=["us", "states", "both"],
            default="both",
            help="Which geography set to run.",
        )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--gams-output-dir", type=Path, default=DEFAULT_GAMS_OUTPUT_DIR)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--solver", default="BARON")
    parser.add_argument("--gams-executable", type=str, default=None)
    parser.add_argument("--quiet", action="store_true", help="Suppress solver output.")
    parser.add_argument("--no-keepfiles", action="store_true", help="Do not keep GAMS scratch files.")
    return parser


def case_path(raw_dir: Path, name: str) -> Path:
    """Raw NEI impacts for a geography if they are present, otherwise its processed preference matrix."""
    raw = raw_dir / "Impacts.csv" if name == "US" else raw_dir / "States" / f"{name}.csv"
    if raw.exists():
        return raw
    processed = PREFERENCES_DIR / f"{name}.csv"
    if processed.exists():
        return processed
    raise FileNotFoundError(f"Neither {raw} nor {processed} exists")


def iter_input_cases(raw_dir: Path, scope: str) -> list[tuple[str, Path]]:
    cases: list[tuple[str, Path]] = []
    if scope in {"states", "both"}:
        states_dir = raw_dir / "States"
        names = sorted(path.stem for path in states_dir.glob("*.csv")) if states_dir.exists() else \
            sorted(path.stem for path in PREFERENCES_DIR.glob("*.csv") if path.stem != "US")
        cases.extend((name, case_path(raw_dir, name)) for name in names)
    if scope in {"us", "both"}:
        cases.append(("US", case_path(raw_dir, "US")))
    return cases


def read_large_csv(path: Path, chunk_size: int = CHUNK_SIZE) -> pd.DataFrame:
    chunks = [chunk for chunk in pd.read_csv(path, chunksize=chunk_size)]
    return pd.concat(chunks, ignore_index=True)


def build_preference_matrix(path: Path, chunk_size: int = CHUNK_SIZE) -> pd.DataFrame:
    if path.parent == PREFERENCES_DIR:  # already processed: midpoints x stakeholders (NAICS codes)
        preferences = pd.read_csv(path, index_col=0, dtype={0: str})
        preferences.columns = preferences.columns.astype(str)
        return preferences
    df = read_large_csv(path, chunk_size=chunk_size)
    df = df.drop(columns=[df.columns[i] for i in DROP_COLUMN_POSITIONS])
    df_grouped = df.groupby("primary naics code", as_index=False).sum()

    df_grouped["Ecotox"] = df_grouped[ECOTOX_COLUMNS].sum(axis=1)
    df_grouped = df_grouped.drop(columns=ECOTOX_COLUMNS)

    df_grouped["HHC"] = df_grouped[HHC_COLUMNS].sum(axis=1)
    df_grouped = df_grouped.drop(columns=HHC_COLUMNS)

    df_grouped["HHNC"] = df_grouped[HHNC_COLUMNS].sum(axis=1)
    df_grouped = df_grouped.drop(columns=HHNC_COLUMNS)

    df_normalized = df_grouped.copy()
    df_normalized.iloc[:, 1:] = (
        df_grouped.iloc[:, 1:] - df_grouped.iloc[:, 1:].min()
    ) / (df_grouped.iloc[:, 1:].max() - df_grouped.iloc[:, 1:].min())

    transposed = df_normalized.T
    transposed.columns = transposed.iloc[0]
    transposed = transposed.iloc[1:]

    preferences = transposed.div(transposed.sum(), axis=1).fillna(0)
    preferences.columns = preferences.columns.astype(str)
    preferences.index = preferences.index.astype(str)
    return preferences


def solve_with_gams(model, *, state_name: str, args) -> None:
    kwargs = {"solver": args.solver}
    if args.gams_executable:
        kwargs["executable"] = args.gams_executable
    solver = SolverFactory("gams", **kwargs)

    tmpdir = args.gams_output_dir / state_name
    tmpdir.mkdir(parents=True, exist_ok=True)
    solver.solve(
        model,
        tee=not args.quiet,
        keepfiles=not args.no_keepfiles,
        tmpdir=str(tmpdir),
    )


def model_results_series(model, objective) -> pd.Series:
    series = pd.Series({indicator: value(model.X[indicator]) for indicator in model.Indicators})
    series.loc["Objective Value"] = value(objective)
    return series


def write_results(results: dict[str, pd.Series], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output_path)
