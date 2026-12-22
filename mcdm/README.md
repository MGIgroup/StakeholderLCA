# Ranking Alternatives with the Importance Profiles

This folder applies the importance profiles to the three cases of Section 2.2: six wastewater treatment designs, ten
U.S. regional electricity mixes and the 408 commodity categories of USEEIO v2.0.1.

## What Is Included

```text
data/
  profiles/            Importance profiles of the U.S. and the 50 states (five objective functions)
  cases/               Impact data of the three cases
  SOURCES.md           Where each data file comes from
ranking/               Pairwise vote, Kemeny ranking, binary PROMETHEE II and TOPSIS
0_extract_useeio.py    Builds cases/useeio_v2.0.1.csv from the USEEIO v2.0.1 workbook
1_rank_all.py          Ranks every case under every profile
2_analyses.py          Winner changes, winner leads, profile distances and the EPA practical-difference check
3_monte_carlo.py       Ranks the cases under the 10,000 Monte Carlo profiles (Figure 8)
5_figures.py           Plotting functions used by figures/make_figures_8_to_14.py
run_all.py             Runs stages 1-3
results/               Outputs of run_all.py
```

## Run

From the repository root:

```bash
python mcdm/run_all.py
```

`src/run_workflow.py paper` runs this step together with the figures and tables.
