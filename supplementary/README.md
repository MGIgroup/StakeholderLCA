# Supplementary material

Supplementary material for *A Multi-Stakeholder Optimization Framework for Life Cycle Assessment Decision-Making*
(Huynh, Badejo, Hernández and Ierapetritou). Figures S1 and S2 are drawn by `figures/make_figures_8_to_14.py`, and
Dataset S1 is written by `supplementary/make_dataset_s1.py`, both from the results of `mcdm/run_all.py`.

## S1. Comparison with TOPSIS for the input-output case

In the paper, the 408 commodity categories are ranked with binary PROMETHEE II. Here those rankings are compared with
the Technique for Order of Preference by Similarity to Ideal Solution (TOPSIS) (Hwang and Yoon 1981). TOPSIS first
scales each midpoint to the range from 0 to 1 with min–max normalization and multiplies the scaled impacts by the
importance coefficients. It then scores each category by its distance from the best and the worst values. Because it
multiplies impacts by the coefficients, TOPSIS treats them as trade-off weights (Wątróbski et al. 2019). Its results
therefore show how the ranking changes under that different interpretation, and no conclusion in the paper relies on them.

The exact top ten depends on the rule. Binary PROMETHEE II and TOPSIS produce different top tens under all 255
profiles, with a median of six of ten entries replaced. Corn products appear in all 255 binary PROMETHEE II top tens
but in only 5 of the 255 TOPSIS top tens.

The overall order and the group of candidates depend on the rule much less. Under the U.S. DSR profile, the two rules
order the 408 categories almost identically (Spearman ρ = 0.98), although their top tens share only four entries
(Figure S1). Across the 255 TOPSIS top tens, 25 different categories appear. Of these, 17 are among the 39
categories that no other category dominates (Section 3.6 of the paper), and they fill 2,289 of the 2,550 top-ten
places (89.8%). Under binary PROMETHEE II, 21 of 25 categories are not dominated and fill 99.4% of the places.

![Figure S1](../figures/output/FigS1.png)

**Figure S1.** Position of each of the 408 commodity categories under binary PROMETHEE II and under TOPSIS, for the
U.S. DSR profile. A position of 1 is the highest impact. Both axes use a log scale. The dashed lines mark the top ten
cutoffs. Categories with both markers are in both top tens.

## S2. Replacing the U.S. profile with the Illinois profile

Figure S2 shows the example discussed in Section 3.6 of the paper. Compared with the U.S. DSR profile, the Illinois
DSR profile places 18.9 more points of importance on particulate matter and 4.1 more on smog. It places less
importance on cancer toxicity (−8.1 points), noncancer toxicity (−4.3), ecotoxicity (−3.9), ozone depletion (−3.6),
acidification (−2.7) and climate change (−0.3). Cattle ranches, dairies and cement enter the top ten, and cardboard,
paper and basic organic chemicals leave it.

![Figure S2](../figures/output/FigS2.png)

**Figure S2.** Position of commodity categories under the U.S. and Illinois DSR profiles, ranked with binary
PROMETHEE II. Categories above the dashed line are in the top ten. Numbers in parentheses give positions that are too
low to draw to scale.

## S3. Full rankings of the input-output categories

[Dataset_S1_useeio_rankings.xlsx](Dataset_S1_useeio_rankings.xlsx) gives the position of all 408 commodity categories
under each of the 255 importance profiles, for binary PROMETHEE II and for TOPSIS.

## References

- Hwang CL, Yoon K (1981) Multiple attribute decision making: methods and applications. Lecture Notes in Economics
  and Mathematical Systems 186. Springer, Berlin. https://doi.org/10.1007/978-3-642-48318-9
- Wątróbski J, Jankowski J, Ziemba P, Karczmarczyk A, Zioło M (2019) Generalised framework for multi-criteria method
  selection. Omega 86:107–124. https://doi.org/10.1016/j.omega.2018.07.004
