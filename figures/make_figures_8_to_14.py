"""Figures 8-14, S1 and S2 of the paper, from the ranking results in mcdm/results/ (run mcdm/run_all.py first).
Calculates nothing new: every value drawn is read from those results. Writes figures/output/.

    python figures/make_figures_8_to_14.py            # all
    python figures/make_figures_8_to_14.py Fig11      # one figure
"""
import importlib.util
import sys
from itertools import permutations
from pathlib import Path

HERE = Path(__file__).resolve().parent
MCDM = HERE.parent / "mcdm"
OUT = HERE / "output"
sys.path.insert(0, str(MCDM))
spec = importlib.util.spec_from_file_location("old", MCDM / "5_figures.py")
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
import csv                                                              # noqa: E402
import matplotlib.pyplot as plt                                         # noqa: E402
import numpy as np                                                      # noqa: E402
import pandas as pd                                                     # noqa: E402
from matplotlib.lines import Line2D                                     # noqa: E402
from matplotlib.patches import Patch                                    # noqa: E402

load, short = old.load, old.short
BLUE, RED, GREEN, PURPLE, ORANGE = "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"
INK, GREY = "#222222", "#8c8c8c"
OBJ_COLOR = {"ED": ORANGE, "DSR": RED, "CVaR": BLUE, "Nash": GREEN, "Rawlsian": PURPLE}      # as in Fig. 2
OBJ_MARK = {"ED": "P", "DSR": "s", "CVaR": "o", "Nash": "^", "Rawlsian": "D"}                # as in Fig. 2
OBJ_NAME = {"ED": "Euclidean"}
ORDER = [1, 0, 2, 3, 4, 5, 6, 7]                          # Figs. 2-7 start with acidification; the data start with climate
NAMES = ["Acidification", "Climate Change", "Particulate Matter", "Ozone Depletion", "Smog", "Ecotoxicity", "Health Cancer",
         "Health Noncancer"]
DESIGN = {"3-1": "Bardenpho", "3-2": "UCT", "4-1": "Bardenpho + filter", "4-2": "MBR", "5-1": "Bardenpho + RO", "5-2": "MBR + RO"}
D_COLOR, D_MARK = {"3-1": BLUE, "3-2": GREEN, "4-2": RED}, {"3-1": "o", "3-2": "s", "4-2": "^"}
W = 174 / 25.4
plt.rcParams.update({
    "font.family": "Arial", "font.size": 7, "text.color": INK, "axes.labelcolor": INK, "axes.labelweight": "bold", "axes.labelsize": 8,
    "axes.titleweight": "bold", "axes.titlesize": 8, "axes.edgecolor": INK, "axes.linewidth": .9, "axes.spines.top": True, "axes.spines.right": True,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.major.width": .8, "ytick.major.width": .8,
    "legend.frameon": True, "legend.edgecolor": "black", "legend.fancybox": True, "legend.framealpha": 1, "legend.fontsize": 6.5,
    "svg.hashsalt": "mcdm"})
EDGE = dict(edgecolor="black", linewidth=.4)


def finish(fig):
    for ax in fig.axes:
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            t.set_fontweight("bold")
        if ax.get_legend():
            [t.set_fontweight("bold") for t in ax.get_legend().get_texts()]
    for leg in fig.legends:
        [t.set_fontweight("bold") for t in leg.get_texts()]
    return fig


def letter(ax, text, x=0., y=1.02):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def cell_text(ax, x, y, s, dark, size=6):
    ax.text(x, y, s, ha="center", va="center", fontsize=size, fontweight="bold", color="white" if dark else INK)


def heat(ax, values, cmap, vmin, vmax, aspect="auto"):
    im = ax.pcolormesh(np.arange(values.shape[1] + 1) - .5, np.arange(values.shape[0] + 1) - .5, values, cmap=cmap, vmin=vmin, vmax=vmax,
                       edgecolor="white", linewidth=.5)
    ax.set_ylim(values.shape[0] - .5, -.5); ax.set_xlim(-.5, values.shape[1] - .5)
    ax.tick_params(length=2)
    return im


def slanted(ax, labels):
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=40, ha="right", rotation_mode="anchor")


def bar_for(fig, im, ax, label, **k):
    c = fig.colorbar(im, ax=ax, **k); c.set_label(label, fontweight="bold", fontsize=7); c.ax.tick_params(labelsize=6.5); c.outline.set_linewidth(.6)
    return c


def fig08():
    mc = load("monte_carlo")["useeio"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw={"width_ratios": [1.3, 1], "wspace": .32})
    rm = np.array(mc["Rm_draws"])
    top = np.ceil(rm.max() / .05) * .05 + .05  # every draw inside the bins
    # R_m is a multiple of 1/408 (408 categories, whole ranks); edges offset by half of that never touch a draw
    a.hist(rm, bins=np.arange(0, top + 1e-9, .05) - .5 / 408, color=BLUE, **EDGE)
    a.axvline(rm.mean(), color=RED, lw=1.4, ls="--", label=f"Mean ({rm.mean():.2f})"); a.legend(loc="upper right")
    a.set_xlabel("Mean Absolute Rank Change, $\\mathbf{R_m}$ (positions)"); a.set_ylabel("Number of Draws"); a.set_xlim(0, top)
    d = {int(k): n for k, n in mc["top10_shared_with_reference"].items()}
    b.bar(d.keys(), d.values(), color=BLUE, width=.6, edgecolor="black", linewidth=.8)
    for k, n in d.items():
        b.text(k, n + 120, f"{n:,}", ha="center", fontsize=7, fontweight="bold")
    b.set_xticks(list(d)); b.set_xlabel("Reference Top Ten Categories Retained"); b.set_ylabel("Number of Draws"); b.set_ylim(0, max(d.values()) * 1.15)
    letter(a, "A."); letter(b, "B.")
    return fig


def fig09():
    ww = load("wastewater"); x = np.array(list(ww["impacts"].values()))[:, ORDER]; r = x / x.min(axis=0)
    fig, ax = plt.subplots(figsize=(W, 2.9))
    im = heat(ax, r, "YlOrRd", 1, 3)
    for i in range(6):
        for k in range(8):
            cell_text(ax, k, i, f"{r[i, k]:.2f}", r[i, k] > 2.1, 7)
    ax.set_yticks(range(6)); ax.set_yticklabels([DESIGN[i] + (" *" if better else "") for i, better in ww["dominated_by"].items()])
    slanted(ax, NAMES); ax.set_xlabel("Impact Category"); ax.set_ylabel("Treatment Design")
    bar_for(fig, im, ax, "Impact Relative to\nthe Lowest Design", pad=.02)
    return fig


def fig10():
    ww = load("wastewater")
    rows = [dict(w=r["winner"], x=r["margins"]["3-1|4-2"], y=r["margins"]["3-1|3-2"], z=r["margins"]["3-2|4-2"]) for r in ww["profiles"]]
    cyc = lambda r: (r["x"] < 0 < r["y"] and r["z"] > 0) or (r["y"] < 0 < r["x"] and r["z"] < 0)
    fig = plt.figure(figsize=(W, 3.5)); g = fig.add_gridspec(1, 2, width_ratios=[1.1, 1], wspace=.52); ax = fig.add_subplot(g[0])
    ax.grid(color="#dddddd", lw=.4); ax.set_axisbelow(True)
    ax.axvline(0, color="black", lw=.8, ls="--"); ax.axhline(0, color="black", lw=.8, ls="--")
    for w in ("3-1", "4-2", "3-2"):
        for c in (False, True):
            p = [r for r in rows if r["w"] == w and cyc(r) == c]
            ax.scatter([r["x"] for r in p], [r["y"] for r in p], s=15, marker=D_MARK[w], color=None if c else D_COLOR[w], facecolor="white" if c else D_COLOR[w],
                       edgecolor=D_COLOR[w] if c else "black", linewidth=.9 if c else .35, zorder=4 if c else 3)
    n = {w: sum(r["w"] == w for r in rows) for w in D_MARK}
    h = [Line2D([], [], ls="", marker=D_MARK[w], ms=4.5, mfc=D_COLOR[w], mec="black", mew=.4, label=f"{DESIGN[w]} First ({n[w]})") for w in ("3-1", "4-2", "3-2")]
    h.append(Line2D([], [], ls="", marker="o", ms=4.5, mfc="white", mec=INK, label=f"Open Marker: Cycle ({sum(map(cyc, rows))})"))
    ax.scatter([0], [0], marker="*", s=85, color="#ffd92f", zorder=5, **EDGE)
    h.append(Line2D([], [], ls="", marker="*", ms=8, mfc="#ffd92f", mec="black", mew=.4, label="Equal Coefficients"))
    ax.set_xlabel("Bardenpho − MBR Margin (points)"); ax.set_ylabel("Bardenpho − UCT Margin (points)")
    ax.set_xlim(-42, 82); ax.set_ylim(-30, 101)
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2, handletextpad=.3, columnspacing=.8)
    sub = g[1].subgridspec(1, 2, wspace=.1); axs = []
    for j, (key, name) in enumerate((("WA DSR", "DSR"), ("WA CVaR", "CVaR"))):
        v = np.array(ww["bardenpho_vs_mbr_by_midpoint"][key]); net = v.sum(); v = v[ORDER]; a = fig.add_subplot(sub[j]); axs.append(a)
        col = lambda t: BLUE if t >= 0 else RED
        a.barh(range(8), v, color=[col(t) for t in v], height=.65, edgecolor="black", linewidth=.6)
        a.barh([9], [net], color=col(net), height=.75, edgecolor="black", linewidth=1.2)
        a.text(net + (2 if net > 0 else -2), 9, f"{net:+.1f}".replace("-", "−"), va="center", ha="left" if net > 0 else "right", fontsize=6.5, fontweight="bold")
        a.axhline(8.25, color="black", lw=.6); a.axvline(0, color="black", lw=.8); a.set_ylim(9.7, -.7); a.set_xlim(-48, 62)
        a.set_yticks(list(range(8)) + [9]); a.set_yticklabels(NAMES + ["Net Margin"] if j == 0 else []); a.set_title(name, pad=4)
        a.set_xlabel("Margin (points)", fontsize=7.5)
    axs[0].set_ylabel("Impact Category", labelpad=2)
    fig.legend(handles=[Patch(fc=BLUE, ec="black", label="Favors Bardenpho"), Patch(fc=RED, ec="black", label="Favors MBR")], loc="upper center",
               bbox_to_anchor=(.765, -.005), ncol=2, columnspacing=.8)
    letter(ax, "A."); letter(axs[0], "B.", x=-1.0)
    return fig


def fig11():
    P = old.rounded(old.read_profiles(old.RESULTS / "profiles.csv"))
    with open(old.RESULTS / "winner_leads.csv", newline="", encoding="utf-8") as f:
        R = {(r["geography"], r["objective"]): r for r in csv.DictReader(f)}
    lead = {k: float(r["kemeny_lead"]) for k, r in R.items()}; win = {k: r["kemeny_winner"] for k, r in R.items()}
    move = lambda a, b: old.distance(P[a], P[b])
    fig = plt.figure(figsize=(W, 3.0)); g = fig.add_gridspec(1, 3, width_ratios=[.8, 1, 1], wspace=.12)
    side = fig.add_subplot(g[0]); ax = [fig.add_subplot(g[1], sharey=side), fig.add_subplot(g[2], sharey=side)]
    side.hist(list(lead.values()), bins=np.arange(0, 44, 2), orientation="horizontal", color=BLUE, **EDGE)
    med = float(np.median(list(lead.values()))); side.axhline(med, color=RED, lw=1.4, ls="--", label=f"Median Lead ({med:.1f})")
    side.set_xlabel("Number of Profiles"); side.set_ylabel("Winner Lead (points)"); side.set_ylim(0, 42)
    spread = load("profile_distances")                                   # median distance between profiles, as in the old panel C
    marks = [(pair, spread["objective_pairs"][pair]["median"]) for pair in ("ED–Nash", "DSR–CVaR", "ED–Rawlsian")]
    marks.append(("US vs. State (DSR)", spread["us_vs_state"]["DSR"]["median"]))
    right = side.get_xlim()[1]
    for label, value in marks:
        side.axhline(value, color=GREEN, lw=1.0, ls=":")
        below = label.startswith("US vs.")
        side.text(right * .98, value - .4 if below else value + .4, f"{label}: {value:.1f}", ha="right", va="top" if below else "bottom",
                  fontsize=5.8, fontweight="bold", color=GREEN, bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=.4))
    side.plot([], [], color=GREEN, lw=1.0, ls=":", label="Median Profile Distance")
    side.legend(loc="upper center", bbox_to_anchor=(.5, -.17))
    pairs = ([((s, a), (s, b)) for s in sorted(old.GEOGRAPHIES) for a, b in permutations(old.OBJECTIVES, 2)], old.geography_pairs())
    for a, p in zip(ax, pairs):
        x = np.array([move(*q) for q in p]); y = np.array([lead[q[0]] for q in p]); c = np.array([win[q[0]] != win[q[1]] for q in p])
        a.grid(color="#dddddd", lw=.4); a.set_axisbelow(True); a.plot([0, 60], [0, 60], color="black", lw=.9, ls="--", label="Move = Lead")
        a.scatter(x[~c], y[~c], s=7, color=GREY, alpha=.55, lw=0, label=f"Winner Kept ({(~c).sum()})", zorder=2)
        a.scatter(x[c], y[c], s=12, color=ORANGE, edgecolor="black", linewidth=.35, label=f"Winner Changed ({c.sum()})", zorder=3)
        a.set_xlim(0, 60); a.set_xlabel("Profile Move (points)"); a.legend(loc="upper center", bbox_to_anchor=(.5, -.17), handletextpad=.3)
        plt.setp(a.get_yticklabels(), visible=False)
    letter(side, "A."); letter(ax[0], "B."); letter(ax[1], "C.")
    return fig


def fig12():
    el = load("electricity"); rows, n = el["profiles"], len(el["profiles"])
    order = sorted(el["ids"], key=lambda i: np.mean([r["kemeny"][i] for r in rows]))
    share = np.array([[100 * sum(r["kemeny"][i] == k + 1 for r in rows) / n for k in range(10)] for i in order])
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.1), gridspec_kw={"width_ratios": [1.25, 1], "wspace": .52})
    im = heat(a, share, "YlOrRd", 0, 85)
    for i in range(10):
        for k in range(10):
            if share[i, k] >= 1:
                cell_text(a, k, i, f"{round(share[i, k])}", share[i, k] > 45, 6.3)
    a.set_xticks(range(10)); a.set_xticklabels(range(1, 11)); a.set_yticks(range(10)); a.set_yticklabels(order)
    a.set_xlabel("Kemeny Rank"); a.set_ylabel("Electricity Mix"); bar_for(fig, im, a, "Share of Profiles (%)", pad=.03, fraction=.05)
    rng = np.random.default_rng(3); b.grid(axis="x", color="#dddddd", lw=.4); b.set_axisbelow(True)
    for j, o in enumerate(old.OBJECTIVES):
        x = np.array([r["toxicity_points"] for r in rows if r["objective"] == o]); y = j + rng.uniform(-.28, .28, len(x))
        for m, c, k in ((x < 50, BLUE, "o"), (x >= 50, ORANGE, "D")):
            b.scatter(x[m], y[m], s=13, marker=k, color=c, edgecolor="black", linewidth=.35, zorder=3)
    b.axvline(50, color="black", lw=1, ls="--"); b.set_yticks(range(5)); b.set_yticklabels([OBJ_NAME.get(o, o) for o in old.OBJECTIVES])
    b.set_ylim(4.6, -.6); b.set_xlim(0, 80); b.set_xlabel("Combined Toxicity Coefficient (%)"); b.set_ylabel("Objective Function", labelpad=1)
    b.legend(handles=[Line2D([], [], ls="", marker=k, ms=4.5, mfc=c, mec="black", mew=.4, label=t) for k, c, t in (("o", BLUE, "CAISO Beats Northwest"), ("D", ORANGE, "Northwest Beats CAISO"))],
             loc="upper center", bbox_to_anchor=(.4, -.17), ncol=1, handletextpad=.2, columnspacing=.6)
    letter(a, "A."); letter(b, "B.")
    return fig


def fig13():
    rows = load("useeio")["stability"]; fig, a = plt.subplots(figsize=(W * .8, 4.6))
    a.axvline(10.5, color="black", lw=.9, ls="--", zorder=1); a.grid(axis="x", color="#dddddd", lw=.4); a.set_axisbelow(True)
    for i, r in enumerate(rows):
        c = BLUE if r["on_worst_layer"] else GREY
        a.plot([max(r["p05"], 1), r["p95"]], [i, i], color=c, lw=3, alpha=.45, solid_capstyle="butt", zorder=2)
        a.scatter([r["median"]], [i], s=24, zorder=3, facecolor=c if r["on_worst_layer"] else "white", edgecolor="black", linewidth=.7)
    a.set_xscale("log"); a.set_xlim(.85, 135); t = [1, 2, 5, 10, 20, 50, 100]; a.set_xticks(t); a.set_xticklabels(map(str, t)); a.minorticks_off()
    a.set_yticks(range(len(rows))); a.set_yticklabels([short(r["name"]) for r in rows]); a.set_ylim(len(rows) - .4, -.6)
    a.set_xlabel("Position (1 = highest impact, log scale)"); a.set_ylabel("Commodity Category")
    b = a.twinx(); b.set_ylim(a.get_ylim()); b.set_yticks(range(len(rows))); b.set_yticklabels([r["in_top_ten"] for r in rows]); b.tick_params(length=0)
    b.set_ylabel("Profiles with the Category in the Top Ten (of 255)", rotation=270, labelpad=11)
    a.legend(handles=[Line2D([], [], marker="o", ls="", ms=5, mfc=BLUE, mec="black", label="Median, Not Dominated"),
                      Line2D([], [], marker="o", ls="", ms=5, mfc="white", mec="black", label="Median, Dominated"),
                      Line2D([], [], color=BLUE, lw=3, alpha=.45, label="5th–95th Percentile"), Line2D([], [], color="black", lw=.9, ls="--", label="Top Ten Cutoff")],
             loc="upper center", bbox_to_anchor=(.4, -.1), ncol=2)
    return fig


def fig14():
    rows = load("useeio")["drivers"]["commodities"]
    p = np.array([r["percentile_in_pool"] for r in rows])[:, ORDER]; c = np.array([r["correlation"] for r in rows])[:, ORDER]
    fig = plt.figure(figsize=(W, 4.3)); g = fig.add_gridspec(1, 3, width_ratios=[1, 1.12, .24], wspace=.07)
    a, b, d = (fig.add_subplot(g[i]) for i in range(3))
    i1 = heat(a, p, "YlOrRd", 0, 100); i2 = heat(b, c, "RdBu_r", -.8, .8)
    for i in range(len(rows)):
        for k in range(8):
            cell_text(a, k, i, f"{p[i, k]:.0f}", p[i, k] > 60, 5.8); cell_text(b, k, i, f"{c[i, k]:+.2f}".replace("-", "−"), abs(c[i, k]) > .5, 5.2)
        for k, key in enumerate(("enters_vs_us", "leaves_vs_us")):
            d.text(k, i, rows[i][key], ha="center", va="center", fontsize=6.3, fontweight="bold")
    a.set_yticks(range(len(rows))); a.set_yticklabels([short(r["name"]) for r in rows]); b.set_yticks([]); d.set_yticks([])
    slanted(a, NAMES); slanted(b, NAMES); d.set_xlim(-.5, 1.5); d.set_ylim(a.get_ylim()); slanted(d, ["Enters", "Leaves"])
    a.set_ylabel("Commodity Category"); a.set_xlabel("Impact Category"); b.set_xlabel("Importance Coefficient"); d.set_xlabel("Times")
    for im, ax, lab in ((i1, a, "Impact Percentile (100 = highest)"), (i2, b, "Correlation with Being in the Top Ten")):
        x = bar_for(fig, im, ax, lab, orientation="horizontal", location="top", pad=.03, fraction=.035, aspect=32); x.ax.xaxis.set_label_position("top")
        x.set_ticks([0, 25, 50, 75] if im is i1 else [-.6, -.3, 0, .3, .6])
    # the color bars shrink A and B; bring the count panel to the same height
    fig.canvas.draw(); q, r = a.get_position(), d.get_position(); d.set_position([r.x0, q.y0, r.width, q.height])
    letter(a, "A.", x=-.0, y=1.15); letter(b, "B.", y=1.15); letter(d, "C.", y=1.02)
    return fig


def figS1():
    t = pd.read_csv(old.RESULTS / "ranks_useeio.csv.gz"); t = t[(t.geography == "US") & (t.objective == "DSR")]
    x, y = (409 - t[t.rule == r].best_rank.to_numpy() for r in ("Binary PROMETHEE", "TOPSIS")); A, B = x <= 10, y <= 10
    fig, ax = plt.subplots(figsize=(3.7, 3.4))
    ax.scatter(x[~(A | B)], y[~(A | B)], s=8, color=GREY, alpha=.5, lw=0, label="Other Categories")
    ax.scatter(x[A], y[A], s=20, color=BLUE, zorder=3, label="PROMETHEE II Top Ten", **EDGE)
    ax.scatter(x[B], y[B], s=34, marker="D", facecolor="none", edgecolor=RED, lw=1.1, zorder=4, label="TOPSIS Top Ten")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(.85, 480); ax.set_ylim(.85, 480)
    for s in ("x", "y"):
        getattr(ax, f"set_{s}ticks")([1, 10, 100, 400]); getattr(ax, f"set_{s}ticklabels")(["1", "10", "100", "400"])
    ax.axvline(10.5, color="black", lw=.8, ls="--"); ax.axhline(10.5, color="black", lw=.8, ls="--"); ax.minorticks_off()
    ax.set_xlabel("PROMETHEE II Position (1 = highest impact)"); ax.set_ylabel("TOPSIS Position (1 = highest impact)"); ax.legend(loc="lower right")
    return fig


def figS2():
    s = load("useeio")["swap"]; last = 21; fig, a = plt.subplots(figsize=(W * .8, 4.4))
    a.axhline(10.5, color="black", lw=.9, ls="--")
    for r in s["positions"]:
        c = ORANGE if r["name"] in s["entrants"] else BLUE if r["name"] in s["leavers"] else "#b5b5b5"; k = c != "#b5b5b5"
        y = min(r["us"], last + .7), min(r["il"], last + .7)
        a.plot([0, 1], y, color=c, lw=2 if k else 1, marker="o", ms=5 if k else 3.5, mec="black", mew=.5, zorder=3 if k else 2, clip_on=False)
        f = dict(fontsize=6.8, fontweight="bold" if k else "normal", va="center")
        a.text(-.04, y[0], short(r["name"]) + (f" ({r['us']})" if r["us"] > last else ""), ha="right", **f); a.text(1.04, y[1], short(r["name"]) + (f" ({r['il']})" if r["il"] > last else ""), ha="left", **f)
    a.set_ylim(last + 1.2, .3); a.set_xlim(-.02, 1.02); a.set_xticks([0, 1]); a.set_xticklabels(["United States", "Illinois"]); a.set_yticks([])
    a.set_xlabel("DSR Profile"); a.text(-.5, 11, "Position (highest impact at the top)", rotation=90, va="center", ha="center", fontweight="bold", fontsize=8)
    a.legend(handles=[Line2D([], [], color=ORANGE, lw=2, marker="o", mec="black", label="Enters the Top Ten"), Line2D([], [], color=BLUE, lw=2, marker="o", mec="black", label="Leaves the Top Ten"),
                      Line2D([], [], color="black", lw=.9, ls="--", label="Top Ten Cutoff")], loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3)
    return fig


DRAW = {"Fig08": fig08, "Fig09": fig09, "Fig10": fig10, "Fig11": fig11, "Fig12": fig12, "Fig13": fig13, "Fig14": fig14, "FigS1": figS1, "FigS2": figS2}
if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, draw in DRAW.items():
        if len(sys.argv) > 1 and name not in sys.argv[1:]:
            continue
        fig = finish(draw())
        for ext in ("png", "svg"):
            fig.savefig(OUT / f"{name}.{ext}", dpi=600, bbox_inches="tight", facecolor="white", metadata={"Date": None} if ext == "svg" else None)
        plt.close(fig)
