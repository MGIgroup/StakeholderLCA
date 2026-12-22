"""Stage 2. Explain the rankings: dominance, matched changes, margins, distances, the EPA practical-difference
check, winner leads, and the input-output diagnostics.

Reads stage 1. Writes wastewater.json, winner_leads.csv, profile_distances.json, electricity.json, useeio.json.
In the JSON files a pair "a|b" means "a compared with b": positive votes and margins favor a.
"""

import csv
import json
import logging
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

from ranking import cases, rules
from ranking.criteria import CRITERIA, TOXICITY_INDEX
from ranking.leads import KemenyLeads, promethee_lead
from ranking.paths import RESULTS
from ranking.profiles import (GEOGRAPHIES, OBJECTIVES, STATES, count_changes, distance, objective_pairs,
                              read_profiles, rounded)

BARDENPHO, UCT, MBR = "3-1", "3-2", "4-2"
LEADING_PAIRS = [(BARDENPHO, MBR), (BARDENPHO, UCT), (UCT, MBR)]
# EPA does not say what its "30 percent" is relative to. The paper reports "larger".
EPA_READINGS = {"smaller": 1.30, "mean": 2.3 / 1.7, "larger": 1 / 0.7}


def write_json(name, content):
    (RESULTS / name).write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def read_ranks(case, rule):
    """{(geography, objective): {id: rank}} from stage 1, with 1 = lowest impact."""
    table = pd.read_csv(RESULTS / f"ranks_{case}.csv.gz")
    table = table[table.rule == rule]
    if (table.best_rank != table.worst_rank).any():
        raise ValueError(f"{case}, {rule}: some profiles have several co-optimal orderings")
    out = {}
    for g, o, i, rank in zip(table.geography, table.objective, table.id, table.best_rank):
        out.setdefault((g, o), {})[i] = int(rank)
    return out


def first(ranks):
    (winner,) = [i for i, rank in ranks.items() if rank == 1]
    return winner


def dominated_by(case):
    return {i: [case.ids[b] for b in better] for i, better in zip(case.ids, rules.dominators(case.x))}


# ---------- profile distances (Eq. 18) ----------

def spread(distances, high):
    """5th and `high`-th elements, counting from 0, of the sorted distances, and their median.

    For the 51 geographies of an objective pair the median is element 25. For the 50 states it is the mean of the two
    middle values.
    """
    d = sorted(distances)
    return {"p10": d[5], "median": float(np.median(d)), "p90": d[high]}


def profile_distances(profiles):
    return {
        "objective_pairs": {f"{a}–{b}": spread([distance(profiles[g, a], profiles[g, b]) for g in GEOGRAPHIES], 45)
                            for a, b in combinations(OBJECTIVES, 2)},
        "us_vs_state": {o: spread([distance(profiles["US", o], profiles[g, o]) for g in STATES], 44)
                        for o in OBJECTIVES},
    }


# ---------- wastewater ----------

def head_to_head(case, v, pairs, w):
    """Margins in points, e.g. {"3-1|4-2": 16.0}."""
    at = case.ids.index
    M = 100 * rules.margins(v, w)[0]
    return {f"{a}|{b}": round(float(M[at(a), at(b)]), 2) for a, b in pairs}


def possible_winners(case, v, w):
    """The design heading every co-optimal Kemeny ordering, or "tie:a/b/..."."""
    heads = sorted({case.ids[o[0]] for o in rules.kemeny_orders(v, w)})
    return heads[0] if len(heads) == 1 else "tie:" + "/".join(heads)


def epa_check(case, profiles, ratio):
    """Eq. 19: Kemeny winners when a midpoint votes only on a practically meaningful difference."""
    v = rules.practical_votes(case.x, ratio)
    at = case.ids.index
    winner = {key: possible_winners(case, v, w) for key, w in profiles.items()}
    return {
        "ratio": ratio,
        "winners": dict(Counter(winner.values())),
        "by_objective": {o: dict(Counter(f for (_, obj), f in winner.items() if obj == o)) for o in OBJECTIVES},
        "changes": count_changes(winner),
        "midpoints_still_voting": {f"{a}|{b}": [c for c, s in zip(CRITERIA, v[at(a), at(b)]) if s]
                                   for a, b in LEADING_PAIRS},
        "tied_profiles": [{"geography": g, "objective": o,
                           "ozone_points": round(100 * float(profiles[g, o][CRITERIA.index("ozone")]), 3)}
                          for (g, o), f in winner.items() if f.startswith("tie")],
    }


def wastewater(profiles, profiles_5dp):
    case = cases.wastewater()
    at = case.ids.index
    v = rules.votes(case.x)
    kemeny, promethee = read_ranks("wastewater", "Kemeny"), read_ranks("wastewater", "Binary PROMETHEE")

    references = {}
    for name, w in (("equal", np.full(8, 1 / 8)), ("climate_only", np.eye(8)[0])):
        orders = [[case.ids[a] for a in o] for o in rules.kemeny_orders(v, w)]
        references[name] = {"kemeny_orders": [">".join(o) for o in orders],
                            "possible_first": sorted({o[0] for o in orders}),
                            "margins": head_to_head(case, v, LEADING_PAIRS, w)}

    write_json("wastewater.json", {
        "criteria": CRITERIA,
        "names": case.names,
        "impacts": dict(zip(case.ids, case.x.tolist())),
        "dominated_by": dominated_by(case),
        "votes": {f"{a}|{b}": v[at(a), at(b)].astype(int).tolist() for a, b in LEADING_PAIRS},
        "profiles": [{"geography": g, "objective": o, "winner": first(kemeny[g, o]), "kemeny": kemeny[g, o],
                      "promethee": promethee[g, o], "margins": head_to_head(case, v, LEADING_PAIRS, w)}
                     for (g, o), w in profiles.items()],
        "winner_changes": count_changes({key: first(r) for key, r in kemeny.items()}),
        "bardenpho_vs_mbr_by_midpoint": {
            f"{g} {o}": (100 * profiles[g, o] * v[at(BARDENPHO), at(MBR)]).round(2).tolist()
            for g, o in (("US", "DSR"), ("WA", "DSR"), ("WA", "CVaR"))},
        "references": references,
        "epa_check": {name: epa_check(case, profiles_5dp, ratio) for name, ratio in EPA_READINGS.items()},
    })
    write_leads(case, profiles_5dp, kemeny)


def write_leads(case, profiles, kemeny):
    solver = KemenyLeads(case.x)
    with open(RESULTS / "winner_leads.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("geography", "objective", "kemeny_winner", "kemeny_lead", "promethee_winner", "promethee_lead"))
        for (g, o), w in profiles.items():
            winner = first(kemeny[g, o])
            runner, runner_lead = promethee_lead(case.x, w)
            writer.writerow((g, o, winner, round(float(solver.lead(w, case.ids.index(winner))), 4),
                             case.ids[runner], round(float(runner_lead), 4)))
    logging.warning("Kemeny leads: %d of %d linear programs are infeasible (that ordering can never catch up "
                    "with the winner) and were skipped", solver.infeasible, solver.solved)


# ---------- electricity ----------

def electricity(profiles):
    case = cases.electricity()
    at = case.ids.index
    v = rules.votes(case.x)
    kemeny, promethee = read_ranks("electricity", "Kemeny"), read_ranks("electricity", "Binary PROMETHEE")
    pair = [("CAISO", "Northwest")]
    write_json("electricity.json", {
        "criteria": CRITERIA,
        "ids": case.ids,
        "dominated_by": dominated_by(case),
        "votes": {"CAISO|Northwest": v[at("CAISO"), at("Northwest")].astype(int).tolist()},
        "profiles": [{"geography": g, "objective": o, "kemeny": kemeny[g, o], "promethee": promethee[g, o],
                      "toxicity_points": round(float(100 * w[TOXICITY_INDEX].sum()), 2),
                      "margins": head_to_head(case, v, pair, w)}
                     for (g, o), w in profiles.items()],
    })


# ---------- input-output: 1 = highest impact from here on ----------

def top_ten_summary(top, layer):
    """Which commodities fill the 2,550 top-ten places, and how many of them lie on the worst Pareto layer."""
    count = Counter(i for ten in top.values() for i in ten)
    return count, {"distinct": len(count), "distinct_on_layer": sum(i in layer for i in count),
                   "places": sum(count.values()), "places_on_layer": sum(n for i, n in count.items() if i in layer)}


def useeio(profiles):
    case = cases.useeio()
    ids, names, x, n = case.ids, case.names, case.x, len(case.ids)
    index = {i: a for a, i in enumerate(ids)}
    h = -rules.flow_by_midpoint(x)  # standing on each midpoint: positive = higher impact than most commodities
    score = {key: h @ w for key, w in profiles.items()}
    place = {key: rules.positions(s) for key, s in score.items()}

    top = {key: [ids[a] for a in np.argsort(p)[:10]] for key, p in place.items()}
    stage1 = {rule: {key: {i for i, rank in ranks.items() if rank > n - 10}
                     for key, ranks in read_ranks("useeio", rule).items()} for rule in ("Binary PROMETHEE", "TOPSIS")}
    if any(set(top[key]) != stage1["Binary PROMETHEE"][key] for key in profiles):
        raise ValueError("Top tens differ from stage 1")

    # worst Pareto layer: no other commodity has an impact at least as high on every midpoint
    layer = [i for i, higher in zip(ids, rules.dominators(-x)) if not higher]
    count, promethee_summary = top_ten_summary(top, set(layer))
    _, topsis_summary = top_ten_summary(stage1["TOPSIS"], set(layer))

    rho = np.corrcoef(np.argsort(np.argsort(x, axis=0), axis=0).astype(float).T)
    spearman = [[CRITERIA[a], CRITERIA[b], round(float(rho[a, b]), 3)] for a, b in combinations(range(8), 2)]

    write_json("useeio.json", {
        "criteria": CRITERIA,
        "commodities": n,
        "worst_layer": [{"id": i, "name": names[i]} for i in layer],
        "top_ten": {"promethee": promethee_summary, "topsis": topsis_summary},
        "spearman_between_midpoints": spearman,
        "stability": stability(case, place, count, set(layer)),
        "swap": swap(case, profiles, h, score, place, top, count),
        "drivers": drivers(case, profiles, top, count, index),
    })


def stability(case, place, count, layer):
    """How far each commodity that ever enters a top ten moves across the 255 profiles."""
    rows = []
    for i, entries in count.items():
        p = np.array([places[case.ids.index(i)] for places in place.values()])
        rows.append({"id": i, "name": case.names[i], "on_worst_layer": i in layer, "in_top_ten": entries,
                     "median": float(np.median(p)), "p05": float(np.percentile(p, 5)),
                     "p95": float(np.percentile(p, 95)), "best": int(p.min()), "worst": int(p.max())})
    return sorted(rows, key=lambda r: (r["median"], -r["in_top_ten"]))


def swap(case, profiles, h, score, place, top, count):
    """Worked example: why the top ten changes when Illinois' DSR profile replaces the U.S. one."""
    us, il = ("US", "DSR"), ("IL", "DSR")
    by_count = lambda members: sorted(members, key=lambda i: (-count[i], i))
    entrants, leavers = by_count(set(top[il]) - set(top[us])), by_count(set(top[us]) - set(top[il]))
    e, l = ([case.ids.index(i) for i in group] for group in (entrants, leavers))
    moved = profiles[il] - profiles[us]
    advantage = h[e].mean(axis=0) - h[l].mean(axis=0)  # entrants' mean standing minus leavers'
    gap = {key: score[key][e].mean() - score[key][l].mean() for key in (us, il)}
    np.testing.assert_allclose(gap[il] - gap[us], (moved * advantage).sum(), atol=1e-9)
    shown = sorted((a for a in range(len(case.ids)) if min(place[us][a], place[il][a]) <= 16),
                   key=lambda a: place[us][a])
    return {"from": "US DSR", "to": "IL DSR",
            "entrants": [case.names[i] for i in entrants], "leavers": [case.names[i] for i in leavers],
            "importance_moved_points": (100 * moved).round(2).tolist(),
            "entrant_advantage": advantage.round(4).tolist(),
            "contribution_points": (100 * moved * advantage).round(3).tolist(),
            "gap_from": round(float(100 * gap[us]), 3), "gap_to": round(float(100 * gap[il]), 3),
            "positions": [{"name": case.names[case.ids[a]], "us": int(place[us][a]), "il": int(place[il][a])}
                          for a in shown]}


def drivers(case, profiles, top, count, index):
    """Which coefficients bring each borderline commodity (in 25 to 230 of the 255 top tens) into the top ten."""
    W = np.array(list(profiles.values()))
    pool = case.x[[index[i] for i in count]]
    enters, leaves = Counter(), Counter()
    for o in OBJECTIVES:
        us = set(top["US", o])
        for g in STATES:
            enters.update(set(top[g, o]) - us)
            leaves.update(us - set(top[g, o]))
    rows = []
    for i in sorted((i for i in count if 25 <= count[i] <= 230), key=lambda i: -count[i]):
        inside = np.array([i in ten for ten in top.values()], float)
        rows.append({"id": i, "name": case.names[i], "in_top_ten": count[i],
                     "correlation": [round(float(np.corrcoef(W[:, j], inside)[0, 1]), 3) for j in range(8)],
                     "percentile_in_pool": (100 * (pool < case.x[index[i]]).sum(axis=0) / (len(pool) - 1)).round(1).tolist(),
                     "enters_vs_us": enters[i], "leaves_vs_us": leaves[i]})
    return {"pool_size": len(pool), "commodities": rows}


def main():
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    profiles = read_profiles(RESULTS / "profiles.csv")
    write_json("profile_distances.json", profile_distances(profiles))
    wastewater(profiles, rounded(profiles))
    electricity(profiles)
    useeio(profiles)
    print("Wrote profile_distances, wastewater, electricity and useeio (.json) and winner_leads.csv")


if __name__ == "__main__":
    main()
