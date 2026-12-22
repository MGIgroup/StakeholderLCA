"""The 255 importance profiles: five reconciliation objectives x (the U.S. and the 50 states).

A profile is eight nonnegative coefficients, in the order of CRITERIA, that sum to one. The profiles are
inputs here: src/weight_generation produces them (see data/SOURCES.md).
"""

import csv
from itertools import combinations

import numpy as np
import pandas as pd

from .criteria import CRITERIA, PROFILE_LABELS

OBJECTIVES = ["ED", "DSR", "CVaR", "Nash", "Rawlsian"]
STATES = ("AK AL AR AZ CA CO CT DE FL GA HI IA ID IL IN KS KY LA MA MD ME MI MN MO MS MT NC ND NE NH NJ NM NV NY "
          "OH OK OR PA RI SC SD TN TX UT VA VT WA WI WV WY").split()
GEOGRAPHIES = ["US", *STATES]
FILES = {  # objective -> (national table, state table)
    "ED": ("ed_us_weights.csv", "ed_state_weights.csv"),
    "DSR": ("dsr_us_weights_l_0_15.csv", "dsr_state_weights_l_0_15.csv"),
    "CVaR": ("cvar_us_weights.csv", "cvar_state_weights.csv"),
    "Nash": ("nash_us_weights.csv", "nash_state_weights.csv"),
    "Rawlsian": ("rawlsian_us_weights.csv", "rawlsian_state_weights.csv"),
}


def _validated(raw, label):
    """Accept solver noise only: finite, no real negatives, sum within 1e-5 of one. Then renormalize."""
    if not np.isfinite(raw).all() or raw.min() < -1e-9 or abs(raw.sum() - 1) > 1e-5:
        raise ValueError(f"Invalid importance profile for {label}: {raw}")
    clipped = np.maximum(raw, 0)
    return clipped / clipped.sum()


def build_profiles(directory):
    """Read the ten source tables and return {(geography, objective): coefficients}."""
    profiles = {}
    for objective, (national, state) in FILES.items():
        us = pd.read_csv(directory / national, index_col=0)
        by_state = pd.read_csv(directory / state, index_col=0)
        for geography in GEOGRAPHIES:
            table = us if geography == "US" else by_state
            raw = table.loc[list(PROFILE_LABELS.values()), geography].to_numpy(float)
            profiles[geography, objective] = _validated(raw, f"{geography} {objective}")
    return profiles


def write_profiles(path, profiles):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("geography", "objective", *CRITERIA))
        writer.writerows((*key, *(float(c) for c in w)) for key, w in profiles.items())


def read_profiles(path):
    with open(path, newline="", encoding="utf-8") as handle:
        profiles = {(r["geography"], r["objective"]): np.array([float(r[c]) for c in CRITERIA])
                    for r in csv.DictReader(handle)}
    if len(profiles) != len(OBJECTIVES) * len(GEOGRAPHIES):
        raise ValueError(f"Expected 255 profiles, found {len(profiles)}")
    return profiles


def rounded(profiles):
    """The profiles at 5 decimals.

    The published EPA check, winner leads and their comparison with profile moves (Fig. 11A-B) were computed
    from profiles stored at this precision; the rankings and median distances, from the full-precision ones.
    Both are kept so that the published values are reproduced exactly. Using full precision everywhere changes
    no reported number.
    """
    return {key: np.array([round(float(c), 5) for c in w]) for key, w in profiles.items()}


def distance(p, q):
    """Eq. 18: the importance that must be moved to turn p into q, in points (0-100)."""
    return 50 * float(np.abs(p - q).sum())


def objective_pairs():
    """The 510 matched comparisons that change only the objective."""
    return [((g, a), (g, b)) for g in GEOGRAPHIES for a, b in combinations(OBJECTIVES, 2)]


def geography_pairs():
    """The 250 matched comparisons that replace the U.S. profile with a state profile."""
    return [(("US", o), (g, o)) for o in OBJECTIVES for g in STATES]


def count_changes(outcome):
    """How often an outcome {(geography, objective): value} differs between matched profiles."""
    return {name: [sum(outcome[a] != outcome[b] for a, b in pairs), len(pairs)]
            for name, pairs in (("objective", objective_pairs()), ("geography", geography_pairs()))}
