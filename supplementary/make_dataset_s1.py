"""Supplementary Dataset S1: the position of all 408 USEEIO commodity categories under each of the 255 importance
profiles, for binary PROMETHEE II (the rule used in the paper) and TOPSIS (Section S1). Reads
mcdm/results/ranks_useeio.csv.gz (run mcdm/run_all.py first) and writes supplementary/Dataset_S1_useeio_rankings.xlsx.

    python supplementary/make_dataset_s1.py
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OBJECTIVES = ["ED", "DSR", "CVaR", "Nash", "Rawlsian"]

ranks = pd.read_csv(HERE.parent / "mcdm" / "results" / "ranks_useeio.csv.gz")
order = ["US"] + sorted(set(ranks.geography) - {"US"})
with pd.ExcelWriter(HERE / "Dataset_S1_useeio_rankings.xlsx", engine="openpyxl") as writer:
    pd.DataFrame({"About this file": [
        "Position of each of the 408 USEEIO v2.0.1 commodity categories under each of the 255 importance profiles.",
        "Position 1 = highest impact per 2012 U.S. dollar of commodity output. Tied categories share the best position.",
        "Columns: geography (US or state), then objective function (ED, DSR, CVaR, Nash, Rawlsian).",
        "Sheets: binary PROMETHEE II (used in the paper) and TOPSIS (comparison, supplementary Section S1)."]}
    ).to_excel(writer, sheet_name="Read me", index=False)
    writer.sheets["Read me"].column_dimensions["A"].width = 110
    for rule, sheet in (("Binary PROMETHEE", "PROMETHEE II"), ("TOPSIS", "TOPSIS")):
        table = (ranks[ranks.rule == rule].assign(position=lambda d: 409 - d.worst_rank, col=lambda d: d.geography + " " + d.objective)
                 .pivot(index=["id", "name"], columns="col", values="position")[[f"{g} {o}" for g in order for o in OBJECTIVES]])
        assert table.shape == (408, 255) and table.min().min() == 1 and not table.isna().any().any()
        table.reset_index().rename(columns={"id": "Code", "name": "Commodity category"}).to_excel(writer, sheet_name=sheet, index=False)
        writer.sheets[sheet].freeze_panes = "C2"; writer.sheets[sheet].column_dimensions["B"].width = 45
print("Dataset_S1_useeio_rankings.xlsx written")
