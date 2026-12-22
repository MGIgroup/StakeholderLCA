"""The three fixed sets of alternatives and their eight midpoint impacts."""

import csv
from dataclasses import dataclass

import numpy as np

from .criteria import CRITERIA
from .paths import CASE_DATA


@dataclass(frozen=True)
class Case:
    ids: list
    names: dict        # id -> name
    x: np.ndarray      # impacts: one row per alternative, one column per midpoint


def _case(filename, keep):
    with open(CASE_DATA / filename, newline="", encoding="utf-8-sig") as handle:
        rows = [r for r in csv.DictReader(handle) if keep(r)]
    ids = [r["id"] for r in rows]
    x = np.array([[float(r[c]) for c in CRITERIA] for r in rows])
    if len(set(ids)) != len(ids) or not np.isfinite(x).all():
        raise ValueError(f"{filename}: ids must be unique and impacts finite")
    return Case(ids, {r["id"]: r["name"] for r in rows}, x)


def wastewater():
    """The six EPA (2023) designs that meet the illustrative effluent target: TN <= 6 and TP <= 0.25 mg/L."""
    return _case("wastewater_epa_2023.csv", lambda r: float(r["tn_mg_l"]) <= 6 and float(r["tp_mg_l"]) <= 0.25)


def electricity():
    """Ten FERC-region consumption mixes (FLCAC 2023), impacts per MJ."""
    return _case("electricity_flcac_2023.csv", lambda r: True)


def useeio():
    """The 408 of 411 USEEIO v2.0.1 commodities with any nonzero impact, per 2012 USD of output."""
    return _case("useeio_v2.0.1.csv", lambda r: any(float(r[c]) != 0 for c in CRITERIA))
