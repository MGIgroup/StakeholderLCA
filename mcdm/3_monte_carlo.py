"""Stage 3. Do the rankings survive resampling the stakeholders?

Ranks every case under 10,000 national ED profiles, each from a random half of the 1,048 industry
stakeholders (src/analysis/mc_uncertainty_stakeholder.py), and compares each draw with the profile from all of
them. R_m (Eq. 13) is the mean absolute change in rank. Writes monte_carlo.json.
"""

import json
from collections import Counter

import numpy as np
import pandas as pd

from ranking import cases, rules
from ranking.criteria import PROFILE_LABELS
from ranking.paths import PROFILE_DATA, RESULTS
from ranking.profiles import read_profiles


def read_draws():
    sheet = pd.read_excel(PROFILE_DATA / "monte_carlo_endpoint_weights.xlsx", sheet_name="Results")
    W = sheet[list(PROFILE_LABELS.values())].to_numpy(float)
    if W.shape != (10_000, 8) or not sheet.RunID.is_unique or W.min() < -1e-9:
        raise ValueError("Unexpected Monte Carlo workbook")
    np.testing.assert_allclose(W.sum(axis=1), 1, atol=1e-7)
    return W / W.sum(axis=1, keepdims=True), sheet["Num Stakeholders"]


def summary(changes):
    """R_m over the draws, given each alternative's rank change in each draw."""
    rm = np.abs(changes).mean(axis=1)
    return {"mean": float(rm.mean()), "median": float(np.median(rm)), "p95": float(np.quantile(rm, 0.95)),
            "max": float(rm.max()), "share_zero": float((rm == 0).mean())}


def winners(ids, ranks):
    return dict(Counter(ids[a] for a in ranks.argmin(axis=1)))


def kemeny_case(case, W, reference):
    """Kemeny ranking, with binary PROMETHEE II as the check. Rank 1 = lowest impact."""
    v = rules.votes(case.x)
    (ref,), (ref_worst,) = rules.kemeny_ranks(v, reference)
    if (ref != ref_worst).any():
        raise ValueError("The reference profile has several co-optimal orderings")
    # if a draw had several co-optimal orderings, each alternative would count at its best rank; none does
    best, worst = rules.kemeny_ranks(v, W)
    check_ref = rules.positions(rules.net_flows(case.x, reference))
    check = rules.positions(rules.net_flows(case.x, W))
    top3 = ref <= 3
    return {
        "reference_rank": dict(zip(case.ids, ref.tolist())),
        "draws_with_cooptimal_orders": int((best != worst).any(axis=1).sum()),
        "winners": winners(case.ids, best),
        "same_order_as_reference": int((best == ref).all(axis=1).sum()),
        "same_top3_as_reference": int(((best <= 3) == top3).all(axis=1).sum()),
        "Rm": summary(best - ref),
        "promethee": {"reference_winner": case.ids[check_ref.argmin()], "winners": winners(case.ids, check),
                      "Rm": summary(check - check_ref)},
    }


def useeio_case(case, W, reference):
    """Binary PROMETHEE II with 1 = highest impact."""
    ref = rules.positions(-rules.net_flows(case.x, reference))[0]
    place = rules.positions(-rules.net_flows(case.x, W))
    shared = ((place <= 10) & (ref <= 10)).sum(axis=1)
    return {
        "reference_top10": [case.names[case.ids[a]] for a in np.argsort(ref)[:10]],
        "same_top10_as_reference": int((shared == 10).sum()),
        "top10_shared_with_reference": {int(k): int(n) for k, n in sorted(Counter(shared.tolist()).items())},
        "Rm": summary(place - ref),
        "Rm_draws": np.abs(place - ref).mean(axis=1).round(6).tolist(),
    }


def main():
    W, stakeholders = read_draws()
    reference = read_profiles(RESULTS / "profiles.csv")["US", "ED"][None, :]
    out = {"draws": len(W),
           "stakeholders_per_draw": [int(stakeholders.min()), int(stakeholders.median()), int(stakeholders.max())],
           "wastewater": kemeny_case(cases.wastewater(), W, reference),
           "electricity": kemeny_case(cases.electricity(), W, reference),
           "useeio": useeio_case(cases.useeio(), W, reference)}
    (RESULTS / "monte_carlo.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for name in ("wastewater", "electricity", "useeio"):
        print(f"{name}: R_m mean {out[name]['Rm']['mean']:.3f}, max {out[name]['Rm']['max']:.3f}")


if __name__ == "__main__":
    main()
