# Multi-Stakeholder Importance Profiles for LCA

This repository contains the code and data for *A Multi-Stakeholder Optimization Framework for Life Cycle Assessment
Decision-Making* (Huynh, Badejo, Hernández and Ierapetritou). It recreates the figures, tables and results of the paper.
The code is released under the [MIT License](LICENSE).

## What Is Included

```text
data/
  stakeholder_preferences/            Industry stakeholder preferences, one CSV per state and the U.S.
  nei_traci_crosswalk.xlsx            Curated NEI pollutant to TRACI substance lookup
  Public_Government_Preferences.xlsx  Government and public preferences (Figure 6)
mcdm/
  data/                               Importance profiles and the data of the three application cases
  results/                            Rankings and analyses (Sections 3.2-3.6)
results/
  plot_inputs/                        Inputs for Figures 5 and 6
src/
  weight_generation/                  Scripts that regenerate the importance profiles
  analysis/                           Monte Carlo and DSR sensitivity
  data/                               Builds the stakeholder preferences from raw NEI data
  run_workflow.py                     Runner for the workflow stages
figures/
  output/                             Figures 2-14 and Supplementary Figures S1-S2
tables/
  table1.csv                          Table 1
supplementary/                        Supplementary material: TOPSIS comparison, Figures S1-S2, Dataset S1
```

Figure 1 is a hand-drawn diagram (`figures/Fig01_workflow.png`). Table 2 is a qualitative assessment and has no code.

## Setup

Use Python 3.11.

```bash
pip install -r requirements.txt
```

To recreate the figures, tables and results of the paper from the stored importance profiles:

```bash
python src/run_workflow.py paper
```

This takes about six minutes and needs no commercial solver. The outputs are written to:

```text
figures/output/                Figures 2-14, S1 and S2
tables/table1.csv              Table 1
mcdm/results/                  Rankings and analyses
supplementary/                 Dataset S1
```

## External Data

To regenerate the stakeholder preferences from raw data, download:

- EPA 2021 Air Emissions Data: https://www.epa.gov/air-emissions-inventories/2021-air-emissions-data
- EPA TRACI 2.2 characterization factors: https://www.epa.gov/chemical-research/tool-reduction-and-assessment-chemicals-and-other-environmental-impacts-traci

Then build the raw inputs and the preference files:

```bash
python src/data/prepare_impacts.py \
  --nei-csv path/to/2021_NEI_Facility_summary.csv \
  --crosswalk-xlsx data/nei_traci_crosswalk.xlsx \
  --traci-xlsx path/to/traci_2_2.xlsx \
  --output-csv raw_inputs/Impacts.csv \
  --states-dir raw_inputs/States
python src/data/export_preferences.py --raw-dir raw_inputs
```

`raw_inputs/Impacts.csv` is about 750 MB and is not committed. When `raw_inputs/` is absent, the scripts read the
processed preferences in `data/stakeholder_preferences/`.

The wastewater, electricity and input-output case data are listed with their sources in `mcdm/data/SOURCES.md`.

## Regenerate the Importance Profiles

The importance profiles in `mcdm/data/profiles/` are stored, so the paper can be recreated without a solver. To
regenerate them, install the profile environment and GAMS with the BARON solver (Nash needs only SciPy):

```bash
pip install -r requirements-profiles.txt
python src/run_workflow.py ed rawlsian cvar dsr nash dsr-vary influence monte-carlo
python src/run_workflow.py paper
```

## Using `run_workflow.py`

`src/run_workflow.py` runs one or more named stages. Without arguments it runs `paper`.

Available stages:

```text
ed                 Euclidean distance (social welfare) profiles
rawlsian           Rawlsian profiles
cvar               CVaR profiles
dsr                Downside risk profiles
dsr-vary           Downside risk sensitivity (Figure 5)
nash               Nash welfare profiles
influence          Government and public influence (Figure 6)
monte-carlo        Stakeholder resampling (Figure 7)
dsr-exceedance     Figure 5 panels B and C
ranking            Ranking application (Sections 3.2-3.6)
figures            Figures 2-7
figures-ranking    Figures 8-14, S1 and S2
table1             Table 1
dataset-s1         Supplementary Dataset S1
paper              All stages from dsr-exceedance to dataset-s1
all                All stages, in order
```

Examples:

```bash
python src/run_workflow.py paper
python src/run_workflow.py ed rawlsian cvar
python src/run_workflow.py all
```
