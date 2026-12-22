from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


SELECTED_COLUMN_POSITIONS = [0, 4, 5, 9, 10, 11, 12, 23, 24, 26, 27]
TON_TO_LB = 2000
NEI_POLLUTANT_COLUMN = "Database Values"
TRACI_MATCH_COLUMN = "Final Match"
TRACI_SUBSTANCE_COLUMN = "Substance Name"
MATCH_KEY_COLUMN = "_traci_match_key"


def normalize_match(value) -> str | None:
    if pd.isna(value):
        return None
    normalized = str(value).strip().casefold()
    return normalized or None


def read_crosswalk(path: Path) -> pd.DataFrame:
    crosswalk = pd.read_excel(path, sheet_name="FINAL")
    if NEI_POLLUTANT_COLUMN not in crosswalk.columns:
        crosswalk = pd.read_excel(path, sheet_name="FINAL", skiprows=1)
    crosswalk = crosswalk.rename(columns={NEI_POLLUTANT_COLUMN: "pollutant desc"})
    if "pollutant desc" not in crosswalk.columns:
        raise ValueError(f"Crosswalk must include a '{NEI_POLLUTANT_COLUMN}' column.")
    if TRACI_MATCH_COLUMN not in crosswalk.columns:
        raise ValueError(f"Crosswalk must include a '{TRACI_MATCH_COLUMN}' column.")
    crosswalk[MATCH_KEY_COLUMN] = crosswalk[TRACI_MATCH_COLUMN].map(normalize_match)
    return crosswalk[["pollutant desc", TRACI_MATCH_COLUMN, MATCH_KEY_COLUMN]]


def read_traci_factors(path: Path) -> pd.DataFrame:
    factors = pd.read_excel(path, sheet_name="Substances")
    if TRACI_SUBSTANCE_COLUMN not in factors.columns:
        raise ValueError(f"TRACI workbook must include a '{TRACI_SUBSTANCE_COLUMN}' column.")
    factors = factors.rename(columns={TRACI_SUBSTANCE_COLUMN: TRACI_MATCH_COLUMN})
    factor_columns = [
        column
        for column in factors.columns
        if column
        and column not in {"CAS #", "Formatted CAS #", TRACI_MATCH_COLUMN}
        and not str(column).startswith("CF Flag")
    ]
    factors[factor_columns] = factors[factor_columns].apply(pd.to_numeric, errors="coerce").fillna(0)
    factors[MATCH_KEY_COLUMN] = factors[TRACI_MATCH_COLUMN].map(normalize_match)
    factors = factors.dropna(subset=[MATCH_KEY_COLUMN])
    factors = factors.drop_duplicates(subset=[MATCH_KEY_COLUMN], keep="first")
    return factors[[MATCH_KEY_COLUMN, *factor_columns]]


def build_lookup(crosswalk_path: Path, traci_path: Path) -> pd.DataFrame:
    crosswalk = read_crosswalk(crosswalk_path)
    factors = read_traci_factors(traci_path)
    lookup = crosswalk.merge(factors, on=MATCH_KEY_COLUMN, how="left")
    factor_columns = [
        column
        for column in lookup.columns
        if column not in {"pollutant desc", TRACI_MATCH_COLUMN, MATCH_KEY_COLUMN}
    ]
    lookup[factor_columns] = lookup[factor_columns].fillna(0)
    lookup[TRACI_MATCH_COLUMN] = lookup[TRACI_MATCH_COLUMN].fillna(0)
    return lookup.drop(columns=[MATCH_KEY_COLUMN])


def process_nei_chunk(chunk: pd.DataFrame, crosswalk: pd.DataFrame) -> pd.DataFrame:
    missing_state = chunk["state"].isna()
    chunk.loc[missing_state, "state"] = chunk.loc[missing_state, "postal abbreviation"]

    selected_columns = [chunk.columns[index] for index in SELECTED_COLUMN_POSITIONS]
    chunk = chunk.loc[:, selected_columns].copy()

    ton_rows = chunk["emissions uom"] == "TON"
    chunk.loc[ton_rows, "total emissions"] = chunk.loc[ton_rows, "total emissions"] * TON_TO_LB
    chunk["emissions uom"] = "LB"

    merged = chunk.merge(crosswalk, on="pollutant desc", how="left")
    factor_columns = [
        column
        for column in crosswalk.columns
        if column not in {"pollutant desc", TRACI_MATCH_COLUMN}
    ]

    for column in factor_columns:
        merged[f"{column}-CALC"] = merged[column].fillna(0) * merged["total emissions"]

    return merged.drop(columns=factor_columns)


def write_impacts(
    nei_csv: Path,
    crosswalk_xlsx: Path,
    traci_xlsx: Path,
    output_csv: Path,
    chunksize: int,
) -> None:
    crosswalk = build_lookup(crosswalk_xlsx, traci_xlsx)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    wrote_header = False
    for chunk in pd.read_csv(nei_csv, chunksize=chunksize):
        processed = process_nei_chunk(chunk, crosswalk)
        processed.to_csv(output_csv, mode="a", index=False, header=not wrote_header)
        wrote_header = True


def write_state_partitions(impacts_csv: Path, states_dir: Path, chunksize: int) -> None:
    if states_dir.exists():
        shutil.rmtree(states_dir)
    states_dir.mkdir(parents=True)

    written_states: set[str] = set()
    for chunk in pd.read_csv(impacts_csv, chunksize=chunksize):
        for state, state_rows in chunk.groupby("state", dropna=False):
            state_name = str(state)
            output = states_dir / f"{state_name}.csv"
            state_rows.to_csv(output, mode="a", index=False, header=state_name not in written_states)
            written_states.add(state_name)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate NEI impact data and optional state partitions."
    )
    parser.add_argument(
        "--nei-csv",
        required=True,
        type=Path,
        help="Path to the downloaded EPA facility-level emissions CSV.",
    )
    parser.add_argument(
        "--crosswalk-xlsx",
        required=True,
        type=Path,
        help="Path to the curated NEI-to-TRACI pollutant crosswalk workbook.",
    )
    parser.add_argument(
        "--traci-xlsx",
        required=True,
        type=Path,
        help="Path to the downloaded TRACI characterization-factor workbook.",
    )
    parser.add_argument(
        "--output-csv",
        required=True,
        type=Path,
        help="Path where Impacts.csv should be written.",
    )
    parser.add_argument(
        "--states-dir",
        type=Path,
        help="Optional output directory for state CSVs derived from Impacts.csv.",
    )
    parser.add_argument("--chunksize", type=int, default=100000)
    args = parser.parse_args()

    if args.output_csv.exists():
        args.output_csv.unlink()

    write_impacts(args.nei_csv, args.crosswalk_xlsx, args.traci_xlsx, args.output_csv, args.chunksize)

    if args.states_dir:
        write_state_partitions(args.output_csv, args.states_dir, args.chunksize)


if __name__ == "__main__":
    main()
