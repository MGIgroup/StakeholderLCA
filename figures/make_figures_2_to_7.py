"""Figures 2-7 of the paper: importance profiles, their geography, welfare objectives, DSR sensitivity, stakeholder
influence and Monte Carlo spread. Reads mcdm/data/profiles/ and results/plot_inputs/; writes figures/output/.

    python figures/make_figures_2_to_7.py

Fig. 2  U.S. profiles of the five objective functions.
Fig. 3  Euclidean-distance profiles of Texas, California, Delaware, Illinois and the United States.
Fig. 4  Minimum, average and maximum coefficient across the 50 states (DC, Puerto Rico, Guam, the Virgin Islands and
        Federal Waters excluded) under social welfare (= Euclidean distance), Rawlsian and Nash welfare.
Fig. 5  Delaware DSR coefficients against the threshold L (A), concentration of the exceedance (B; a sector is active
        when its exceedance is above 1e-6) and the exceedance of the 20 largest sectors (C).
Fig. 6  Euclidean-distance profile as government and public influence grows, beside the two preference profiles.
Fig. 7  Coefficients of the 10,000 Monte Carlo draws (seed 42).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / "output"
PROFILES = REPO / "mcdm" / "data" / "profiles"
PLOT_INPUTS = REPO / "results" / "plot_inputs"
ACTIVE = 1e-6

LABEL = {
    "Acidification Air (kg SO2 eq / kg substance)-CALC": "Acidification",
    "Global Climate Air (kg CO2 eq / kg substance)-CALC": "Climate Change",
    "HH Particulate Air (PM2.5 eq / kg substance)-CALC": "Particulate Matter",
    "Ozone Depletion Air (kg CFC-11 eq / kg substance)-CALC": "Ozone Depletion",
    "Photochemical Oxidation Formation Air (kg O3 eq / kg substance)-CALC": "Smog",
    "Ecotox": "Ecotoxicity", "HHC": "Health Cancer", "HHNC": "Health Noncancer",
}
ORDER = ["Acidification", "Climate Change", "Particulate Matter", "Ozone Depletion", "Smog", "Ecotoxicity", "Health Cancer",
         "Health Noncancer"]
RADAR_ORDER = ["Particulate Matter", "Climate Change", "Acidification", "Ozone Depletion", "Smog", "Ecotoxicity",
               "Health Noncancer", "Health Cancer"]
RADAR_LABEL = {"Climate Change": "Climate\nChange", "Particulate Matter": "Particulate\nMatter", "Ozone Depletion": "Ozone\nDepletion",
               "Health Cancer": "Health\nCancer", "Health Noncancer": "Health\nNoncancer"}
COLORS = {"Acidification": "#1f77b4", "Climate Change": "#d62728", "Particulate Matter": "#2ca02c", "Ozone Depletion": "#9467bd",
          "Smog": "#ff7f0e", "Ecotoxicity": "#8c564b", "Health Cancer": "#e377c2", "Health Noncancer": "#17becf"}
WELFARE = {"Average": "#1f77b4", "Max": "#d62728", "Min": "#2ca02c"}
STATE_COLORS = {"TX": "#1f77b4", "CA": "#d62728", "DE": "#2ca02c", "IL": "#9467bd", "US": "#ff7f0e"}
STATES50 = ["AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI",
            "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT",
            "VT", "VA", "WA", "WV", "WI", "WY"]

plt.style.use("default")
plt.rcParams.update({"axes.facecolor": "white", "axes.grid": False, "font.family": "Arial", "font.size": 15, "font.weight": "bold", "axes.labelweight": "bold",
                     "axes.titleweight": "bold", "axes.labelsize": 17, "xtick.labelsize": 14, "ytick.labelsize": 14,
                     "legend.fontsize": 14, "svg.hashsalt": "fix7"})


def profiles(objective, scope):
    d = pd.read_csv(PROFILES / f"{objective}_{scope}_weights.csv", index_col=0).drop(index="Objective Value", errors="ignore")
    d.index = [LABEL[i.strip()] for i in d.index]
    return d.apply(pd.to_numeric)


def axis(ax, xlabel=None, ylabel=None, title=None, rot=0, ha="center"):
    if title: ax.set_title(title, fontsize=18, weight="bold", pad=12)
    if xlabel: ax.set_xlabel(xlabel, fontsize=17, weight="bold", labelpad=10)
    if ylabel: ax.set_ylabel(ylabel, fontsize=17, weight="bold")
    for t in ax.get_xticklabels():
        t.set_rotation(rot); t.set_ha(ha); t.set_fontweight("bold")
    for t in ax.get_yticklabels():
        t.set_fontweight("bold")


def legend_style(leg):
    leg.get_frame().set_edgecolor("black"); leg.get_frame().set_linewidth(1.0)
    for t in leg.get_texts():
        t.set_fontweight("bold")


def fig3():
    d = profiles("ed", "state")[["TX", "CA", "DE", "IL"]].join(profiles("ed", "us")[["US"]]).reindex(ORDER)
    x = np.arange(len(d)); w = .8 / d.shape[1]; off = (np.arange(d.shape[1]) - (d.shape[1] - 1) / 2) * w
    fig, ax = plt.subplots(figsize=(12, 6.75))
    for i, s in enumerate(d.columns):
        ax.bar(x + off[i], d[s], width=w, label=s, color=STATE_COLORS[s], edgecolor="black", linewidth=1.6)
    ax.set_xticks(x); ax.set_xticklabels(d.index)
    axis(ax, "Impact Categories", "Importance Coefficient", rot=40, ha="right")
    legend_style(ax.legend(loc="lower center", bbox_to_anchor=(.5, -.78), ncol=5, frameon=True))
    fig.subplots_adjust(bottom=.36)
    return fig, d


def fig4():
    panels = [("Social Welfare", profiles("ed", "state")[STATES50]), ("Rawlsian Welfare", profiles("rawlsian", "state")[STATES50]),
              ("Nash Welfare", profiles("nash", "state")[STATES50])]
    top = max(float(p.max().max()) for _, p in panels); top = np.ceil(top * 10) / 10
    fig, axs = plt.subplots(1, 3, figsize=(18, 7.6), subplot_kw={"polar": True}); stats = {}
    for ax, (name, p) in zip(axs, panels):
        p = p.reindex(RADAR_ORDER); s = {"Average": p.mean(axis=1), "Max": p.max(axis=1), "Min": p.min(axis=1)}; stats[name] = s
        ang = np.linspace(0, 2 * np.pi, len(p) + 1)
        for k, ls, lw, a in (("Average", "--", 2.5, .18), ("Max", "-", 2.2, .10), ("Min", "-", 2.2, .10)):
            v = list(s[k]) + [s[k].iloc[0]]
            ax.plot(ang, v, label=k, color=WELFARE[k], linewidth=lw, linestyle=ls); ax.fill(ang, v, color=WELFARE[k], alpha=a)
        ax.set_xticks(ang[:-1]); ax.set_xticklabels([RADAR_LABEL.get(i, i) for i in p.index], fontsize=15, fontweight="bold")
        ax.tick_params(axis="x", pad=22); ax.set_ylim(0, top); t = np.linspace(0, top, 3); ax.set_yticks(t)
        ax.set_yticklabels([f"{v:.2f}" for v in t], fontsize=13, fontweight="bold")
        ax.set_title(name, fontsize=19, fontweight="bold", pad=24); ax.grid(True, color="#cfcfcf", linewidth=.8, alpha=.8)
        ax.spines["polar"].set_color("#999999")
    legend_style(axs[-1].legend(loc="upper right", bbox_to_anchor=(1.62, 1.18), frameon=True))
    plt.subplots_adjust(left=.03, right=.86, top=.93, bottom=.08, wspace=.5)
    return fig, stats


def fig5():
    wt = pd.read_csv(PLOT_INPUTS / "dsr_weights_de.csv"); wt["Indicator"] = wt["Indicator"].replace(LABEL)
    wt = wt.pivot(index="L", columns="Indicator", values="Weight").sort_index()
    wt = wt[[c for c in ["Acidification", "Climate Change", "Particulate Matter", "Ozone Depletion", "Ecotoxicity", "Smog", "Health Cancer",
                         "Health Noncancer"] if c in wt.columns]]
    summ = pd.read_csv(PLOT_INPUTS / "dsr_exceedance_summary_de.csv")  # from src/analysis/dsr_exceedance.py
    allx = pd.read_csv(PLOT_INPUTS / "dsr_sector_exceedance_de_all.csv")
    top = allx.groupby("sector")["exceedance"].sum().nlargest(20).index
    heat = allx[allx["sector"].isin(top)].pivot(index="sector", columns="L", values="exceedance").fillna(0.0)
    heat.columns = [f"{float(c):.2f}".rstrip("0").rstrip(".") for c in heat.columns]; heat = heat.reindex(heat.sum(axis=1).sort_values(ascending=False).index)
    fig = plt.figure(figsize=(15, 11)); gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.35])
    a, b, c = fig.add_subplot(gs[0, 0:3]), fig.add_subplot(gs[0, 3:6]), fig.add_subplot(gs[1, 1:5])
    for k in wt.columns:
        a.plot(wt.index, wt[k], marker="o", linewidth=2.0, markersize=3.5, color=COLORS[k], label=k)
    axis(a, "L", "Importance Coefficient", "A. Importance Coefficients"); a.grid(alpha=.3)
    legend_style(a.legend(loc="upper center", bbox_to_anchor=(.5, -.30), ncol=4, fontsize=10))
    b.plot(summ["L"], summ["Frac_Active_Sectors"], marker="o", linewidth=2.2, color="black", label="Fraction Active")
    axis(b, "L", "Fraction of Sectors Active", "B. Exceedance Concentration"); b.grid(alpha=.3)
    r = b.twinx()
    r.plot(summ["L"], summ["Top5_Share"], marker="s", linewidth=2.2, color="darkred", label="Top 5 Share")
    r.plot(summ["L"], summ["Top10_Share"], marker="^", linewidth=2.2, color="darkorange", label="Top 10 Share")
    r.set_ylabel("Share of Total Exceedance", fontsize=17, fontweight="bold", color="darkred"); r.tick_params(axis="y", labelcolor="darkred")
    for t in r.get_yticklabels():
        t.set_fontweight("bold")
    lines = b.get_lines() + r.get_lines()
    legend_style(b.legend(lines, [l.get_label() for l in lines], loc="upper center", bbox_to_anchor=(.5, -.30), ncol=3))
    m = c.pcolormesh(heat.values, cmap="YlOrRd", edgecolors="white", linewidth=.2)
    c.set_xticks(np.arange(heat.shape[1]) + .5); c.set_xticklabels(heat.columns, rotation=90)
    c.set_yticks(np.arange(heat.shape[0]) + .5); c.set_yticklabels(heat.index); c.invert_yaxis()
    for side in c.spines.values():
        side.set_visible(False)
    cb = fig.colorbar(m, ax=c); cb.set_label("Exceedance", fontsize=17, fontweight="bold")
    for t in cb.ax.get_yticklabels():
        t.set_fontweight("bold")
    axis(c, "L", "Sector", "C. Sector Exceedance Heatmap")
    for t in c.get_xticklabels():
        t.set_rotation(90); t.set_ha("center")
    fig.tight_layout(rect=[0, .16, 1, 1])
    return fig, summ


METHODS = [("cvar", "CVaR", "#1f77b4", "o"), ("dsr", "DSR", "#d62728", "s"), ("nash", "Nash", "#2ca02c", "^"), ("rawlsian", "Rawlsian", "#9467bd", "D"),
           ("ed", "Euclidean", "#ff7f0e", "P")]


def us_profile(objective):
    name = {"dsr": "dsr_us_weights_l_0_15"}.get(objective, f"{objective}_us_weights")
    d = pd.read_csv(PROFILES / f"{name}.csv", index_col=0).drop(index="Objective Value", errors="ignore")
    d.index = [LABEL[i.strip()] for i in d.index]
    return d.iloc[:, 0].astype(float).reindex(ORDER)


def fig2():
    d = pd.DataFrame({label: us_profile(key) for key, label, _, _ in METHODS})
    fig, ax = plt.subplots(figsize=(12.8, 7.25)); x = np.arange(len(ORDER))
    for i, k in enumerate(ORDER):
        ax.add_patch(plt.Rectangle((i - .22, d.loc[k].min()), .44, d.loc[k].max() - d.loc[k].min(), alpha=.2, color="#9ecae1", zorder=1))
    for _, label, color, marker in METHODS:
        ax.scatter(x, d[label], label=label, marker=marker, s=70, color=color, edgecolor="black", linewidth=.7, alpha=.9, zorder=2)
    ax.set_xticks(x); ax.set_xticklabels(ORDER); axis(ax, "Indicator", "Importance Coefficients", rot=42, ha="right")
    leg = ax.legend(title="Method", bbox_to_anchor=(1.06, 1.02), loc="upper left", frameon=True); legend_style(leg); leg.get_title().set_fontweight("bold")
    plt.tight_layout(rect=[0, .03, .84, 1])
    return fig, d


GOVERNMENT_PUBLIC = pd.DataFrame({  # as in src/weight_generation/stakeholder_influence.py, from data/Public_Government_Preferences.xlsx
    "Government": {"Acidification": .003978595, "Ecotoxicity": .037765226, "Climate Change": .009164927, "Health Cancer": .468577733,
                   "Health Noncancer": .468577733, "Particulate Matter": .003978595, "Ozone Depletion": .003978595, "Smog": .003978595},
    "Public": {"Acidification": .038087313, "Ecotoxicity": .178466266, "Climate Change": .134937908, "Health Cancer": .267123288,
               "Health Noncancer": .267123288, "Particulate Matter": .038087313, "Ozone Depletion": .038087313, "Smog": .038087313}})
K_LABEL = {"K=1.00": "(0)", "K=262.75": "(1/6)", "K=262.85": "(1/6)", "K=524.50": "(1/4)", "K=786.25": "(3/10)", "K=1048.00": "(1/3)"}


def fig6():
    raw = pd.read_csv(PLOT_INPUTS / "influence_sensitivity.csv", header=[0, 1])  # from src/weight_generation/stakeholder_influence.py
    ed = raw.loc[:, [("Method", "K")] + [c for c in raw.columns if c[0] == "ED"]].copy()
    ed.columns = ["Indicator"] + [v for _, v in ed.columns[1:]]
    ed["Indicator"] = ed["Indicator"].map(lambda s: LABEL.get(s.strip(), s.strip())); ed = ed.set_index("Indicator").reindex(ORDER)
    ed.columns = [K_LABEL.get(c, c) for c in ed.columns]; d = pd.concat([ed.astype(float), GOVERNMENT_PUBLIC.reindex(ORDER)], axis=1)
    fig, ax = plt.subplots(figsize=(12, 7.8)); x = np.arange(d.shape[1]); bottom = np.zeros(d.shape[1])
    for k in ORDER:
        ax.bar(x, d.loc[k].values, bottom=bottom, label=k, color=COLORS[k], edgecolor="black", linewidth=1.2); bottom += d.loc[k].values
    ax.set_xticks(x); ax.set_xticklabels(d.columns); ax.set_ylim(0, 1)
    axis(ax, "Government and Public Influence", "Importance Coefficient")
    legend_style(ax.legend(loc="center left", bbox_to_anchor=(1.02, .5), frameon=True)); fig.subplots_adjust(right=.79)
    return fig, d


def fig7():
    """Violins of the 10,000 draws, width-scaled with inner points and saturation 0.75, as in the original Fig. 7 (Arial)."""
    import colorsys
    import matplotlib.colors as mcolors
    df = pd.read_excel(PROFILES / "monte_carlo_endpoint_weights.xlsx", sheet_name="Results").rename(columns=LABEL)
    with plt.rc_context({"font.family": "Arial"}):
        fig, ax = plt.subplots(figsize=(12, 7))
        parts = ax.violinplot([df[k].values for k in ORDER], positions=range(len(ORDER)), widths=.8, showextrema=False, points=400)
        for body, k in zip(parts["bodies"], ORDER):
            h, l, s = colorsys.rgb_to_hls(*mcolors.to_rgb(COLORS[k]))
            body.set_facecolor(colorsys.hls_to_rgb(h, l, s * .75)); body.set_edgecolor("#3f3f3f"); body.set_linewidth(1.2); body.set_alpha(1)
        for i, k in enumerate(ORDER):
            ax.scatter(np.full(len(df), i), df[k], s=4, color="#3f3f3f", zorder=3, linewidths=0)
        ax.set_xticks(range(len(ORDER))); ax.set_xticklabels(ORDER, rotation=42, ha="right", fontsize=15, fontweight="bold")
        ax.set_xlabel("Indicator", fontsize=18, fontweight="bold", labelpad=10)
        ax.set_ylabel("Indicator Importance Coefficient", fontsize=18, fontweight="bold"); ax.tick_params(axis="y", labelsize=15)
        for t in ax.get_yticklabels():
            t.set_fontweight("bold")
        ax.set_ylim(0, .35); ax.set_xlim(-.6, len(ORDER) - .4)
        plt.tight_layout()
    return fig, df[ORDER].agg(["min", "max"])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, draw in (("Fig02", fig2), ("Fig03", fig3), ("Fig04", fig4), ("Fig05", fig5), ("Fig06", fig6), ("Fig07", fig7)):
        fig, _ = draw()
        for ext in ("png", "svg"):
            fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white", metadata={"Date": None} if ext == "svg" else None)
        plt.close(fig); print(f"{name} written")
