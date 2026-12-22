"""Table 1 of the paper: the smallest and largest importance coefficient of each midpoint under five sources of
variation. Each column is computed from the data of one figure. Writes tables/table1.csv and prints the table.

    python tables/table1.py

Method Variation        U.S. profiles of the five objective functions (Fig. 2)
Geographic Variation    Euclidean-distance profiles of TX, CA, DE, IL and the United States (Fig. 3)
Risk Threshold          Delaware DSR profiles for L = 0.05 to 0.95 (Fig. 5A)
Stakeholder Influence   Euclidean-distance profiles at each government and public influence, and the two
                        government and public preference profiles themselves (Fig. 6)
Monte Carlo             The 10,000 Monte Carlo profiles, seed 42 (Fig. 7)
"""
import importlib.util
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("figs", HERE.parent / "figures" / "make_figures_2_to_7.py")
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)


def ranges() -> pd.DataFrame:
    method = pd.DataFrame({label: F.us_profile(key) for key, label, _, _ in F.METHODS})
    geography = F.profiles("ed", "state")[["TX", "CA", "DE", "IL"]].join(F.profiles("ed", "us")[["US"]]).reindex(F.ORDER)
    dsr = pd.read_csv(F.PLOT_INPUTS / "dsr_weights_de.csv"); dsr["Indicator"] = dsr["Indicator"].map(lambda s: F.LABEL[s.strip()])
    risk = dsr.pivot(index="Indicator", columns="L", values="Weight").reindex(F.ORDER)
    _, influence = F.fig6()
    mc = pd.read_excel(F.PROFILES / "monte_carlo_endpoint_weights.xlsx", sheet_name="Results").rename(columns=F.LABEL)[F.ORDER].T
    columns = {"Method Variation": method, "Geographic Variation": geography, "Risk Threshold Variation": risk,
               "Stakeholder Influence": influence, "Sensitivity (Monte Carlo)": mc}
    return pd.DataFrame({name: [f"{d.loc[k].min():.3f} - {d.loc[k].max():.3f}" for k in F.ORDER] for name, d in columns.items()},
                        index=pd.Index(F.ORDER, name="Category"))


if __name__ == "__main__":
    table = ranges()
    table.to_csv(HERE / "table1.csv")
    print(table.to_string())
