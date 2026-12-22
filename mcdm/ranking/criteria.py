"""The eight midpoint impact categories, in the order used everywhere (all are costs: lower is better)."""

# short name -> row label in the profile tables written by src/weight_generation
PROFILE_LABELS = {
    "climate": "Global Climate Air (kg CO2 eq / kg substance)-CALC",
    "acidification": "Acidification Air (kg SO2 eq / kg substance)-CALC",
    "particulate": "HH Particulate Air (PM2.5 eq / kg substance)-CALC",
    "ozone": "Ozone Depletion Air (kg CFC-11 eq / kg substance)-CALC",
    "smog": "Photochemical Oxidation Formation Air (kg O3 eq / kg substance)-CALC",
    "ecotoxicity": "Ecotox",
    "cancer": "HHC",
    "noncancer": "HHNC",
}
CRITERIA = list(PROFILE_LABELS)
TOXICITY = ["ecotoxicity", "cancer", "noncancer"]
TOXICITY_INDEX = [CRITERIA.index(c) for c in TOXICITY]
