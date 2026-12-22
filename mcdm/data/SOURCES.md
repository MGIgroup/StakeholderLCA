# Data Sources

## Cases (`cases/`)

- `wastewater_epa_2023.csv`: U.S. EPA (2023), *2023 Revision to: Life Cycle and Cost Assessments of Nutrient Removal
  Technologies in Wastewater Treatment Plants*, EPA 832-R-21-006A, Table 8-1, with acidification from Figure 6-7 and
  climate change from the 2023 errata.
  <https://www.epa.gov/system/files/documents/2023-06/life-cycle-nutrient-removal-2023-update.pdf>
- `electricity_flcac_2023.csv`: Federal LCA Commons, *Electricity Baseline Results and Differences*, "Consumption"
  results for the ten regions, 2023.
  <https://github.com/FLCAC-admin/FLCAC-docs/blob/e13797a11a4c8f483152d488eadc67f2e6dc6e49/docs/eLCI_Results.md>
- `useeio_v2.0.1.csv`: U.S. EPA USEEIO v2.0.1 model, sheet `N`, extracted with `0_extract_useeio.py`.
  <https://zenodo.org/records/15272306>

## Importance profiles (`profiles/`)

The importance profiles were produced with the scripts in `src/weight_generation/` from the 2021 National Emissions
Inventory and TRACI 2.2 (see the main README). `monte_carlo_endpoint_weights.xlsx` was produced with
`src/analysis/mc_uncertainty_stakeholder.py`.
