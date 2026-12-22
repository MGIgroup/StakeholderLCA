"""Stage 5. Draw Figs. 8-14, S1 and S2 at journal width (174 mm) as 600-dpi PNG and SVG.

Usage: python 5_figures.py [OUTPUT_FOLDER]   (default: results/figures)
Reads stages 1-4 and calculates nothing new. The published figures use Arial; without it, Matplotlib
substitutes another font and the layout shifts slightly.
"""

import csv
import json
import sys
from itertools import permutations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from ranking.paths import FIGURES, RESULTS
from ranking.profiles import GEOGRAPHIES, OBJECTIVES, distance, geography_pairs, read_profiles, rounded

INK, GRAY, LIGHT, PALE = "#20363e", "#4b646c", "#c9d3d6", "#eef2f3"
TEAL, PURPLE, ORANGE = "#187e6f", "#81518b", "#bd552d"
BLUE, GOLD = "#2a78d6", "#a86f00"
DESIGN_COLOR = {"3-1": TEAL, "3-2": PURPLE, "4-2": ORANGE}
DESIGN_MARKER = {"3-1": "o", "3-2": "s", "4-2": "^"}
DESIGN = {"3-1": "Bardenpho", "3-2": "Modified UCT", "4-1": "Bardenpho + denit. filter",
          "4-2": "MBR", "5-1": "Bardenpho + RO", "5-2": "MBR + RO"}
MIDPOINTS = ["Climate", "Acidification", "Particulate\nmatter", "Ozone\ndepletion", "Smog",
             "Ecotoxicity", "Cancer\ntoxicity", "Noncancer\ntoxicity"]
MIDPOINTS_SHORT = ["Climate", "Acidif.", "PM", "Ozone", "Smog", "Ecotox.", "Cancer", "Noncancer"]
COMMODITY = {
    "Fresh wheat, corn, rice, and other grains": "Grains (wheat, corn, rice)",
    "Tobacco, cotton, sugarcane, peanuts, sugar beets, herbs and spices, and other crops": "Tobacco, cotton, other crops",
    "Iron, gold, silver, and other metal ores": "Metal ores",
    "Fresh soybeans, canola, flaxseeds, and other oilseeds": "Oilseeds",
    "Fresh vegetables, melons, and potatoes": "Vegetables, melons, potatoes",
    "Solid waste combustors and incinerators": "Waste incinerators",
    "Packaged meat (except poultry)": "Packaged meat (not poultry)",
    "Other basic organic chemicals": "Basic organic chemicals",
    "Cattle ranches and feedlots": "Cattle ranches, feedlots",
}
FULL_WIDTH = 174 / 25.4  # inches
TITLE_SIZE = 8.2
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": GRAY, "ytick.color": GRAY, "axes.edgecolor": GRAY,
                     "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
                     "svg.fonttype": "none", "svg.hashsalt": "mcdm"})  # fixed salt: identical SVGs on every run


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def panel_title(ax, text, pad=6):
    ax.set_title(text, loc="left", fontsize=TITLE_SIZE, fontweight="bold", pad=pad)


def hide_spines(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)


def short(name):
    if name.startswith("Ground or treated"):
        return "Ground or treated minerals"
    return COMMODITY.get(name, name if len(name) <= 30 else name[:28] + "…")


def monte_carlo():
    """Fig. 8: how far stakeholder resampling moves the input-output ranking."""
    mc = load("monte_carlo")["useeio"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.4), gridspec_kw={"width_ratios": [1.35, 1], "wspace": .38})
    rm = np.array(mc["Rm_draws"])
    top = np.ceil(rm.max() / .05) * .05 + .05  # every draw inside the bins
    # R_m is a multiple of 1/408 (408 categories, whole ranks); edges offset by half of that never touch a draw
    a.hist(rm, bins=np.arange(0, top + 1e-9, .05) - .5 / 408, color=TEAL, edgecolor="white", linewidth=.4)
    a.axvline(rm.mean(), color=INK, lw=.9)
    a.text(rm.mean() + .03, a.get_ylim()[1] * .95, f"mean {rm.mean():.2f}", fontsize=6.5, va="top")
    a.set_xlabel("$R_m$: mean absolute change in rank across the 408 categories (positions)")
    a.set_ylabel("Draws")
    a.set_xlim(0, top)
    panel_title(a, "A   USEEIO, binary PROMETHEE II")
    draws = {int(k): n for k, n in mc["top10_shared_with_reference"].items()}
    b.bar(draws.keys(), draws.values(), color=TEAL, width=.6)
    for k, n in draws.items():
        b.text(k, n + 120, f"{n:,}", ha="center", fontsize=6.5)
    b.set_xticks(list(draws)); b.set_xlabel("Categories shared with the reference top ten")
    b.set_ylabel("Draws"); b.set_ylim(0, max(draws.values()) * 1.15)
    panel_title(b, "B   USEEIO high-impact ten")
    return fig


def wastewater_structure():
    """Fig. 9: each design's impacts relative to the lowest, and which designs are dominated."""
    ww = load("wastewater")
    impacts = np.array(list(ww["impacts"].values()))
    lowest = impacts.min(axis=0)
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 2.55))
    for row, (i, better) in enumerate(ww["dominated_by"].items()):
        for k in range(8):
            ratio = impacts[row, k] / lowest[k]
            alpha = max(.06, 1 - min(1, (ratio - 1) / 1.2) * .94)
            ax.add_patch(Rectangle((k + .04, row + .06), .92, .88, color=TEAL, alpha=alpha * (.45 if better else 1), lw=0))
            ax.text(k + .5, row + .5, f"{ratio:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if (alpha > .55 and not better) else INK)
        ax.text(-.1, row + .5, DESIGN[i], ha="right", va="center", fontsize=6.8,
                fontweight="normal" if better else "bold", color=GRAY if better else INK)
        if better:
            ax.text(8.1, row + .5, "dominated by\n" + ", ".join(DESIGN[d] for d in better), va="center", fontsize=6, color=GRAY)
    ax.set_xlim(0, 8); ax.set_ylim(6, 0)
    ax.set_xticks(np.arange(8) + .5); ax.set_xticklabels(MIDPOINTS, fontsize=6.5); ax.xaxis.tick_top()
    ax.set_yticks([]); hide_spines(ax); ax.tick_params(length=0)
    return fig


def wastewater_mechanism():
    """Fig. 10: the head-to-head margins that decide the winner, and the Washington example."""
    ww = load("wastewater")
    rows = [{"geo": r["geography"], "obj": r["objective"], "winner": r["winner"], "x": r["margins"]["3-1|4-2"],
             "y": r["margins"]["3-1|3-2"], "z": r["margins"]["3-2|4-2"]} for r in ww["profiles"]]

    def is_cycle(r):
        x, y, z = r["x"], r["y"], r["z"]
        return (x < 0 < y and z > 0) or (y < 0 < x and z < 0)

    fig = plt.figure(figsize=(FULL_WIDTH, 3.3))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.12, 1], wspace=.42)
    ax = fig.add_subplot(grid[0])
    for w in ("3-1", "4-2", "3-2"):
        plain = [r for r in rows if r["winner"] == w and not is_cycle(r)]
        cycles = [r for r in rows if r["winner"] == w and is_cycle(r)]
        ax.scatter([r["x"] for r in plain], [r["y"] for r in plain], s=11, marker=DESIGN_MARKER[w], color=DESIGN_COLOR[w],
                   edgecolor="white", linewidth=.3, alpha=.9, label=f"{DESIGN[w]} first ({len(plain) + len(cycles)})", zorder=3)
        ax.scatter([r["x"] for r in cycles], [r["y"] for r in cycles], s=13, marker=DESIGN_MARKER[w], facecolor="white",
                   edgecolor=DESIGN_COLOR[w], linewidth=.9, zorder=3)
    ax.scatter([], [], s=13, marker="o", facecolor="white", edgecolor=GRAY, linewidth=.9, label="Open: cycle")
    note = dict(fontsize=5.8, color=GRAY, style="italic")
    ax.text(79, 99, "Bardenpho beats both", ha="right", va="top", **note)
    ax.text(-41, -3, "Loses to both:\nUCT vs. MBR\ndecides", ha="left", va="top", **note)
    ax.text(78, -3, "Beats MBR,\nloses to UCT", ha="right", va="top", **note)
    ax.text(-40, 99, "Beats UCT,\nloses to MBR", ha="left", va="top", **note)
    ax.axvline(0, color=GRAY, lw=.7, ls="--"); ax.axhline(0, color=GRAY, lw=.7, ls="--")
    ax.scatter([0], [0], marker="*", s=80, color="white", edgecolor=INK, linewidth=.9, zorder=4)
    ax.annotate("Equal coefficients:\nboth contests tie", (0, 0), xytext=(42, 10), textcoords="data", fontsize=6,
                arrowprops=dict(arrowstyle="-", color=GRAY, lw=.5))
    for g, o, dx, dy in (("WA", "DSR", -26, 12), ("WA", "CVaR", 3, 5), ("US", "DSR", 3, 5), ("HI", "DSR", 3, -10)):
        r = next(r for r in rows if r["geo"] == g and r["obj"] == o)
        ax.annotate(f"{g} {o}", (r["x"], r["y"]), xytext=(r["x"] + dx, r["y"] + dy),
                    fontsize=6, fontweight="bold", arrowprops=dict(arrowstyle="-", color=GRAY, lw=.5))
    ax.set_xlabel("Bardenpho − MBR margin (points); > 0: Bardenpho wins")
    ax.set_ylabel("Bardenpho − UCT margin (points); > 0: Bardenpho wins")
    ax.grid(color=LIGHT, lw=.4, alpha=.6)
    ax.set_ylim(-30, 101); ax.set_xlim(-42, 82)
    ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(-.04, -.15), ncol=2, handletextpad=.2, columnspacing=.8)
    fig.text(.075, .99, "A   Head-to-head margins, all 255 profiles", fontsize=TITLE_SIZE, fontweight="bold", va="top")
    fig.text(.53, .99, "B   Washington: Bardenpho vs. MBR by midpoint", fontsize=TITLE_SIZE, fontweight="bold", va="top")

    sub = grid[1].subgridspec(1, 2, wspace=.08)
    labels = [c.replace("\n", " ") for c in MIDPOINTS]
    for j, key in enumerate(("WA DSR", "WA CVaR")):
        a = fig.add_subplot(sub[j])
        values = ww["bardenpho_vs_mbr_by_midpoint"][key]
        net = sum(values)
        a.barh(range(8), values, color=[TEAL if v >= 0 else ORANGE for v in values], height=.62)
        a.barh([9], [net], color=TEAL if net >= 0 else ORANGE, height=.75, edgecolor=INK, linewidth=.8)
        a.text(net + (1.5 if net >= 0 else -1.5), 9, f"{net:+.1f}", va="center", ha="left" if net >= 0 else "right",
               fontsize=6.4, fontweight="bold")
        a.axhline(8.3, color=LIGHT, lw=.7)
        a.axvline(0, color=GRAY, lw=.6)
        a.set_ylim(9.7, -.6); a.set_xlim(-42, 42)
        a.set_yticks(list(range(8)) + [9]); a.set_yticklabels(labels + ["Net margin"] if j == 0 else [], fontsize=6.3)
        if j == 0:
            a.get_yticklabels()[-1].set_fontweight("bold"); a.get_yticklabels()[-1].set_color(INK)
        a.set_title(f"{key}\n{'Bardenpho' if net > 0 else 'MBR'} wins", fontsize=6.6)
        a.set_xlabel("Points")
        a.tick_params(axis="y", length=0)
    fig.legend(handles=[Patch(color=TEAL, label="Favors Bardenpho"), Patch(color=ORANGE, label="Favors MBR")],
               loc="lower right", bbox_to_anchor=(.98, -.06), ncol=2, frameon=False, fontsize=6.3)
    return fig


def winner_lead():
    """Fig. 11: each winner's lead against how far apart the matched profiles are."""
    profiles = rounded(read_profiles(RESULTS / "profiles.csv"))
    with open(RESULTS / "winner_leads.csv", newline="", encoding="utf-8") as handle:
        rows = {(r["geography"], r["objective"]): r for r in csv.DictReader(handle)}
    lead = {key: float(r["kemeny_lead"]) for key, r in rows.items()}
    winner = {key: r["kemeny_winner"] for key, r in rows.items()}
    leads = list(lead.values())
    move = lambda a, b: distance(profiles[a], profiles[b])
    # sorted only so that overlapping points are drawn in the published order
    by_objective = [((g, a), (g, b)) for g in sorted(GEOGRAPHIES) for a, b in permutations(OBJECTIVES, 2)]
    by_geography = geography_pairs()

    fig = plt.figure(figsize=(FULL_WIDTH, 2.75))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, .6], wspace=.1)
    ax1 = fig.add_subplot(grid[0]); ax2 = fig.add_subplot(grid[1], sharey=ax1); side = fig.add_subplot(grid[2], sharey=ax1)
    top = 42
    limit = 5 * np.ceil((max(move(a, b) for a, b in by_objective + by_geography) + 1) / 5)
    for ax, pairs, title in ((ax1, by_objective, "A   Changing the objective"), (ax2, by_geography, "B   US → state profile")):
        xs = np.array([move(a, b) for a, b in pairs]); ys = np.array([lead[a] for a, b in pairs])
        changed = np.array([winner[a] != winner[b] for a, b in pairs])
        ax.fill_between([0, limit], [0, limit], top, color=PALE, lw=0, zorder=0)
        ax.plot([0, limit], [0, limit], color=GRAY, lw=.7, ls="--", zorder=1)
        ax.scatter(xs[~changed], ys[~changed], s=4, color=GRAY, alpha=.45, lw=0, zorder=2, label=f"Winner kept ({(~changed).sum()})")
        ax.scatter(xs[changed], ys[changed], s=6, color=ORANGE, alpha=.9, lw=0, zorder=3, label=f"Winner changed ({changed.sum()})")
        ax.set_xlim(0, limit); ax.set_ylim(0, top)
        ax.text(limit - 1, top - 1, "Above the diagonal the move is\nsmaller than the lead: the\nwinner cannot change",
                fontsize=5.8, ha="right", color=INK, va="top", style="italic",
                bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1), zorder=4)
        ax.set_xlabel("Profile move (points)")
        ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(-.04, -.16), ncol=1, handletextpad=.2,
                  markerscale=2)
        panel_title(ax, title)
    ax1.set_ylabel("Starting winner's lead (points)")
    plt.setp(ax2.get_yticklabels(), visible=False)

    side.hist(leads, bins=np.arange(0, top + 2, 2), orientation="horizontal", color=GRAY, edgecolor="white", linewidth=.4)
    median = float(np.median(leads))
    side.axhline(median, color=INK, lw=.8)
    widest = side.get_xlim()[1]; side.set_xlim(0, widest * 2.1)
    side.text(widest * 2.08, median + .5, f"median lead {median:.1f}", ha="right", va="bottom", fontsize=5.8, color=INK,
              bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=.5))
    spread = load("profile_distances")
    marks = [(pair, spread["objective_pairs"][pair]["median"]) for pair in ("ED–Nash", "DSR–CVaR", "ED–Rawlsian")]
    marks.append(("US vs. state (DSR)", spread["us_vs_state"]["DSR"]["median"]))
    for label, value in marks:
        side.axhline(value, color=TEAL, lw=.9, ls="--")
        below = label.startswith("US vs.")  # sits 2.2 points under DSR-CVaR: label it under its line
        side.text(widest * 2.08, value - .5 if below else value + .5, f"{label}: {value:.1f}", ha="right",
                  va="top" if below else "bottom", fontsize=5.8, color=TEAL,
                  bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=.5))
    side.set_xlabel("Profiles")
    plt.setp(side.get_yticklabels(), visible=False)
    panel_title(side, "C   Lead, 255 profiles")
    return fig


def electricity():
    """Fig. 12: electricity ranks, and the toxicity share that decides CAISO against Northwest."""
    el = load("electricity")
    rows, n = el["profiles"], len(el["profiles"])
    count = {i: [sum(r["kemeny"][i] == k + 1 for r in rows) for k in range(10)] for i in el["ids"]}
    order = sorted(el["ids"], key=lambda i: np.mean([r["kemeny"][i] for r in rows]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.9), gridspec_kw={"width_ratios": [1.05, 1], "wspace": .35})
    for row, i in enumerate(order):
        for k in range(10):
            share = count[i][k] / n
            a.add_patch(Rectangle((k + .05, row + .06), .9, .88, color=TEAL if share > 0 else PALE,
                                  alpha=(.08 + .92 * np.sqrt(share)) if share > 0 else 1, lw=0))
            if share >= .01:
                a.text(k + .5, row + .5, f"{round(share * 100)}", ha="center", va="center", fontsize=5.8,
                       color="white" if np.sqrt(share) > .55 else INK)
    a.set_xlim(0, 10); a.set_ylim(10, 0)
    a.set_xticks(np.arange(10) + .5); a.set_xticklabels(range(1, 11)); a.xaxis.tick_top()
    a.set_yticks(np.arange(10) + .5); a.set_yticklabels(order); a.tick_params(length=0)
    hide_spines(a)
    panel_title(a, "A   Share of 255 profiles at each Kemeny rank (%)", pad=16)

    rng = np.random.default_rng(3)  # vertical jitter only
    for j, o in enumerate(OBJECTIVES):
        xs = np.array([r["toxicity_points"] for r in rows if r["objective"] == o])
        ys = j + rng.uniform(-.28, .28, len(xs))
        b.scatter(xs[xs < 50], ys[xs < 50], s=7, marker="o", color=BLUE, edgecolor="white", linewidth=.2, zorder=3)
        b.scatter(xs[xs >= 50], ys[xs >= 50], s=8, marker="D", color=GOLD, edgecolor="white", linewidth=.2, zorder=3)
    for g in ("US", "WA"):
        x = next(r["toxicity_points"] for r in rows if r["geography"] == g and r["objective"] == "DSR")
        b.scatter([x], [1], s=40, facecolor="none", edgecolor=INK, lw=.8, zorder=4)
        b.annotate(g, (x, 1), xytext=(x + 2, .5), fontsize=6.3, fontweight="bold")
    b.axvline(50, color=INK, lw=.8)
    b.text(49, -.85, "← CAISO wins", ha="right", fontsize=6.3); b.text(51, -.85, "Northwest wins →", fontsize=6.3)
    b.set_yticks(range(5)); b.set_yticklabels(OBJECTIVES); b.set_ylim(4.6, -1.2); b.set_xlim(0, 80)
    b.set_xlabel("Ecotoxicity + cancer + noncancer coefficients (% of total)")
    b.tick_params(axis="y", length=0)
    panel_title(b, "B   CAISO vs. Northwest head to head", pad=16)
    return fig


def useeio_stability():
    """Fig. 13: how far each commodity that ever enters a top ten moves across the profiles."""
    rows = load("useeio")["stability"]
    fig, a = plt.subplots(figsize=(FULL_WIDTH * .72, 4.3))
    a.axvspan(.8, 10.5, color=PALE, lw=0, zorder=0)
    a.text(1.0, -1.4, "High-impact ten", fontsize=6, color=GRAY, style="italic")
    for i, r in enumerate(rows):
        color = TEAL if r["on_worst_layer"] else GRAY
        a.plot([max(r["p05"], 1), r["p95"]], [i, i], color=color, lw=2.2, alpha=.35, solid_capstyle="round", zorder=2)
        a.scatter([r["median"]], [i], s=16, zorder=3, facecolor=color if r["on_worst_layer"] else "white", edgecolor=color, linewidth=1)
        a.text(130, i, f"{r['in_top_ten']}", va="center", ha="right", fontsize=6, color=INK)
    a.text(130, -.9, "In top ten\n(of 255)", va="bottom", ha="right", fontsize=5.8, color=GRAY)
    a.set_xscale("log"); a.set_xlim(.8, 135)
    ticks = [1, 2, 5, 10, 20, 50, 100]
    a.set_xticks(ticks); a.set_xticklabels([str(t) for t in ticks])
    a.set_yticks(np.arange(len(rows))); a.set_yticklabels([short(r["name"]) for r in rows], fontsize=6.2)
    a.set_ylim(len(rows) - .4, -2.4)
    a.tick_params(axis="y", length=0)
    a.set_xlabel("Impact position across 255 profiles (1 = highest impact; log scale)")
    a.legend(handles=[Line2D([], [], marker="o", ls="", ms=4, color=TEAL, label="On the worst Pareto layer"),
                      Line2D([], [], marker="o", ls="", ms=4, markerfacecolor="white", markeredgecolor=GRAY, label="Not on the layer"),
                      Line2D([], [], color=GRAY, lw=2.2, alpha=.35, label="5th–95th percentile")],
             frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(-.02, -.11), ncol=3)
    return fig


def useeio_drivers():
    """Fig. 14: where each borderline commodity's impact is high, and which coefficients bring it in."""
    data = load("useeio")["drivers"]
    rows = data["commodities"]
    percentile = np.array([r["percentile_in_pool"] for r in rows]); corr = np.array([r["correlation"] for r in rows])
    fig = plt.figure(figsize=(FULL_WIDTH, 3.4))
    grid = fig.add_gridspec(1, 2, width_ratios=[1, 1.22], wspace=.05)
    b = fig.add_subplot(grid[0]); c = fig.add_subplot(grid[1])
    b.imshow(percentile, cmap=LinearSegmentedColormap.from_list("seq", ["#f4f7f7", "#0f5a50"]), vmin=0, vmax=100, aspect="auto")
    for i in range(len(rows)):
        for k in range(8):
            b.text(k, i, f"{percentile[i, k]:.0f}", ha="center", va="center", fontsize=5.6, color="white" if percentile[i, k] > 60 else INK)
    b.set_xticks(range(8)); b.set_xticklabels(MIDPOINTS_SHORT, rotation=35, ha="right", fontsize=6.2)
    b.set_yticks(range(len(rows))); b.set_yticklabels([short(r["name"]) for r in rows], fontsize=6.2)
    b.tick_params(length=0); hide_spines(b)
    panel_title(b, "A   Where each category's impact is high", pad=16)
    b.text(0, 1.012, f"Percentile among the {data['pool_size']} flagged categories (100 = highest)",
           transform=b.transAxes, fontsize=5.8, color=GRAY, va="bottom")

    c.imshow(corr, cmap=LinearSegmentedColormap.from_list("div", [BLUE, "#f4f4f2", ORANGE]), norm=TwoSlopeNorm(0, -.8, .8), aspect="auto")
    for i, r in enumerate(rows):
        for k in range(8):
            c.text(k, i, f"{corr[i, k]:+.2f}", ha="center", va="center", fontsize=5.4, color="white" if abs(corr[i, k]) > .5 else INK)
        c.text(8.2, i, f"{r['enters_vs_us']}", ha="center", va="center", fontsize=6, color=ORANGE)
        c.text(9.1, i, f"{r['leaves_vs_us']}", ha="center", va="center", fontsize=6, color=BLUE)
    c.text(8.2, -.62, "in", ha="center", va="bottom", fontsize=6, color=ORANGE, fontweight="bold")
    c.text(9.1, -.62, "out", ha="center", va="bottom", fontsize=6, color=BLUE, fontweight="bold")
    c.set_xlim(-.5, 9.6)
    c.set_xticks(range(8)); c.set_xticklabels(MIDPOINTS_SHORT, rotation=35, ha="right", fontsize=6.2)
    c.set_yticks([]); c.tick_params(length=0); hide_spines(c)
    panel_title(c, "B   Which coefficients put it in the top ten", pad=16)
    c.text(0, 1.012, "r over 255 profiles; orange: raising it brings in, blue: pushes out",
           transform=c.transAxes, fontsize=5.8, color=GRAY, va="bottom")
    return fig


def useeio_swap():
    """Fig. S2: positions when Illinois' DSR profile replaces the U.S. one."""
    swap = load("useeio")["swap"]
    last = 21  # positions beyond this are drawn at the bottom and labelled
    fig, a = plt.subplots(figsize=(4.6, 4.4))
    a.axhspan(.5, 10.5, color=PALE, lw=0, zorder=0)
    a.axhline(10.5, color=GRAY, lw=.7, ls="--")
    for r in swap["positions"]:
        color = ORANGE if r["name"] in swap["entrants"] else (BLUE if r["name"] in swap["leavers"] else "#aab6ba")
        strong = color in (ORANGE, BLUE)
        y0, y1 = min(r["us"], last + .6), min(r["il"], last + .6)
        a.plot([0, 1], [y0, y1], color=color, lw=1.6 if strong else .8, marker="o", ms=3 if strong else 2.4,
               zorder=3 if strong else 2, clip_on=False, ls="-" if color != BLUE else (0, (4, 1.5)))
        text = dict(fontsize=6.2 if strong else 5.9, color=INK if strong else GRAY, fontweight="bold" if strong else "normal", va="center")
        a.text(-.04, y0, short(r["name"]) + ("" if r["us"] <= last else f" ({r['us']}th)"), ha="right", **text)
        a.text(1.04, y1, short(r["name"]) + ("" if r["il"] <= last else f" ({r['il']}th)"), ha="left", **text)
    a.set_ylim(last + 1, .3); a.set_xlim(-.02, 1.02)
    a.set_xticks([0, 1]); a.set_xticklabels(["US DSR", "Illinois DSR"], fontsize=7, fontweight="bold")
    a.xaxis.tick_top(); a.tick_params(axis="x", length=0, pad=6)
    a.set_yticks([]); hide_spines(a)
    return fig


DRAWINGS = {
    "Fig08_mc_rank_robustness": monte_carlo,
    "Fig09_wastewater_structure": wastewater_structure,
    "Fig10_wastewater_mechanism": wastewater_mechanism,
    "Fig11_winner_lead": winner_lead,
    "Fig12_electricity": electricity,
    "Fig13_useeio_stability": useeio_stability,
    "Fig14_useeio_drivers": useeio_drivers,
    "FigS2_useeio_swap": useeio_swap,
}


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else FIGURES
    folder.mkdir(parents=True, exist_ok=True)
    for name, draw in DRAWINGS.items():
        fig = draw()
        for suffix in ("png", "svg"):
            fig.savefig(folder / f"{name}.{suffix}", dpi=600, bbox_inches="tight", facecolor="white",
                        metadata={"Date": None} if suffix == "svg" else None)
        plt.close(fig)
    print(f"{len(DRAWINGS)} figures written to {folder}")


if __name__ == "__main__":
    main()
