"""Where the pipeline reads and writes."""

from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
CASE_DATA = HOME / "data" / "cases"
PROFILE_DATA = HOME / "data" / "profiles"
RESULTS = HOME / "results"
FIGURES = RESULTS / "figures"
