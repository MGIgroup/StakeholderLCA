"""Stage 1. Check the 255 importance profiles, then rank every case under every profile and rule.

Writes results/profiles.csv and results/ranks_<case>.csv.gz. In the rank files, rank 1 = lowest impact for
every case; best_rank and worst_rank differ only if Kemeny ranking has several co-optimal orderings.
"""

import numpy as np
import pandas as pd

from ranking import cases, rules
from ranking.paths import PROFILE_DATA, RESULTS
from ranking.profiles import build_profiles, write_profiles


def rank_case(case, names, W):
    """Yield (rule, best ranks, worst ranks), each with one row per profile."""
    for rule in names:
        if rule == "Kemeny":
            best, worst = rules.kemeny_ranks(rules.votes(case.x), W)
            yield rule, best, worst
            continue
        if rule == "Binary PROMETHEE":
            scores = rules.net_flows(case.x, W)
            rules.check_net_flows(case.x, W, scores)
        else:
            scores = rules.topsis_scores(case.x, W)
        ranks = rules.competition_ranks(scores)
        yield rule, ranks, ranks  # one rank per alternative, so best and worst are the same


def main():
    RESULTS.mkdir(exist_ok=True)
    profiles = build_profiles(PROFILE_DATA)
    write_profiles(RESULTS / "profiles.csv", profiles)
    W = np.array(list(profiles.values()))
    plan = {  # exact Kemeny ranking of 408 commodities is not feasible
        "wastewater": (cases.wastewater(), ("Kemeny", "Binary PROMETHEE")),
        "electricity": (cases.electricity(), ("Kemeny", "Binary PROMETHEE")),
        "useeio": (cases.useeio(), ("Binary PROMETHEE", "TOPSIS")),
    }
    for name, (case, rule_names) in plan.items():
        rows = [(geography, objective, rule, i, case.names[i], best[p, a], worst[p, a])
                for rule, best, worst in rank_case(case, rule_names, W)
                for p, (geography, objective) in enumerate(profiles)
                for a, i in enumerate(case.ids)]
        table = pd.DataFrame(rows, columns=["geography", "objective", "rule", "id", "name", "best_rank", "worst_rank"])
        table.to_csv(RESULTS / f"ranks_{name}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        print(f"{name}: {len(case.ids)} alternatives x {len(profiles)} profiles x {len(rule_names)} rules")


if __name__ == "__main__":
    main()
