"""Figure 5B-C inputs: how far each Delaware stakeholder's dissatisfaction exceeds the DSR threshold L.

For every L in results/plot_inputs/dsr_weights_de.csv (DSR coefficients of Delaware at each L, from
src/weight_generation/dsr_sensitivity.py), the dissatisfaction of stakeholder s is theta_s = sum_j (p_js - p*_j)^2
(Eq. 3) and its exceedance is max(theta_s - L, 0). A stakeholder is counted as active when its exceedance is above
1e-6; smaller values are solver noise. Writes, for all 75 sectors, dsr_sector_exceedance_de_all.csv and the
summary dsr_exceedance_summary_de.csv (fraction active, top-5 and top-10 shares of the total exceedance).

    python src/analysis/dsr_exceedance.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "weight_generation"))
INPUTS = ROOT / "results" / "plot_inputs"
ACTIVE = 1e-6


def main() -> None:
    preferences = pd.read_csv(ROOT / "data" / "stakeholder_preferences" / "DE.csv", index_col=0)
    weights = pd.read_csv(INPUTS / "dsr_weights_de.csv")
    weights = weights.pivot(index="L", columns="Indicator", values="Weight")[preferences.index]
    rows, summary = [], []
    for level, p_star in weights.iterrows():
        theta = ((preferences.sub(p_star.values, axis=0)) ** 2).sum(axis=0)
        excess = (theta - level).clip(lower=0)
        excess = excess.where(excess > ACTIVE, 0.0)
        rows += [{"L": level, "sector": s, "exceedance": e} for s, e in excess.items()]
        ordered = excess.sort_values(ascending=False); total = ordered.sum()
        summary.append({"L": level, "Num_Active_Sectors": int((ordered > 0).sum()), "Frac_Active_Sectors": (ordered > 0).mean(),
                        "Total_Exceedance": total, "Top5_Share": ordered.iloc[:5].sum() / total if total else np.nan,
                        "Top10_Share": ordered.iloc[:10].sum() / total if total else np.nan})
    pd.DataFrame(rows).to_csv(INPUTS / "dsr_sector_exceedance_de_all.csv", index=False)
    pd.DataFrame(summary).to_csv(INPUTS / "dsr_exceedance_summary_de.csv", index=False)
    print(pd.DataFrame(summary)[["L", "Num_Active_Sectors", "Top5_Share", "Top10_Share"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
