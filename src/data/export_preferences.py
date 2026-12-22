"""Write the processed stakeholder preference matrix of every geography to data/stakeholder_preferences/.

Each CSV has one row per TRACI midpoint and one column per industry stakeholder (NAICS code). It is the output of
build_preference_matrix (common.py): impacts summed by NAICS code, toxicity summed over six emission compartments,
min-max scaling within each midpoint (Eq. 1a), then each stakeholder's values divided by their sum (Eq. 1b).
With these files every weight-generation script runs without the 750 MB Impacts.csv.

    python src/data/export_preferences.py --raw-dir raw_inputs
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "weight_generation"))
from common import PREFERENCES_DIR, build_preference_matrix  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, required=True, help="Folder with Impacts.csv and States/*.csv")
    parser.add_argument("--output-dir", type=Path, default=PREFERENCES_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = [("US", args.raw_dir / "Impacts.csv")] + [(p.stem, p) for p in sorted((args.raw_dir / "States").glob("*.csv"))]
    for name, path in cases:
        preferences = build_preference_matrix(path)
        preferences.index.name = "midpoint"
        preferences.columns = [str(int(float(c))) for c in preferences.columns]  # NAICS codes as whole numbers
        preferences.to_csv(args.output_dir / f"{name}.csv", float_format="%.17g")
        print(f"{name}: {preferences.shape[1]} stakeholders")


if __name__ == "__main__":
    main()
