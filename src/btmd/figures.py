"""Figures from results/results.json and results/tables (run the pipeline first)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import data as D

RES = D.ROOT / "results"
FIG = D.ROOT / "figures"

INK = "#222222"
GREY = "#8C8C8C"
LIGHT = "#C8C8C8"
ACCENT = "#3F75A6"  # muted blue; every accent element also differs by marker or label

plt.rcParams.update({
    "font.family": "Inter", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "lines.linewidth": 0.7, "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    "savefig.dpi": 600,
})
MM = 1 / 25.4


def _panel(ax, letter, x=-0.16):
    ax.text(x, 1.04, letter, transform=ax.transAxes, fontsize=8, va="bottom", ha="left")


def _save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.tif", dpi=600, bbox_inches="tight", pad_inches=0.02,
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def _jp_line(ax, R, d, color, ls="-"):
    jp = R["joinpoint"][d]
    yrs = np.arange(1999, 2025)
    ax.plot(yrs, jp["fitted"], color=color, lw=0.8, ls=ls, zorder=2)


def figure1(R, yr):
    fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 56 * MM), gridspec_kw=dict(wspace=0.42))
    yrs = yr.index.values
    ax = axes[0]
    for d, c, m, lab in [("broad", INK, "s", "Broad\n(C71, D33.0–D33.2,\nD43.0–D43.2)"), ("narrow", ACCENT, "o", "Narrow (C71)")]:
        ax.errorbar(yrs, yr[f"aamr_{d}"], yerr=[yr[f"aamr_{d}"] - yr[f"aamr_{d}_lo"], yr[f"aamr_{d}_hi"] - yr[f"aamr_{d}"]],
                    fmt="none", ecolor=c, elinewidth=0.5, capsize=0, zorder=1)
        ax.plot(yrs, yr[f"aamr_{d}"], ls="none", marker=m, ms=2.6, mfc="white", mec=c, mew=0.6, zorder=3)
        _jp_line(ax, R, d, c)
    ax.text(2011, 5.2, "Broad definition", color=INK, fontsize=6.5, va="bottom", ha="left")
    ax.text(2024.6, yr.aamr_narrow.iloc[-1] - 0.08, "C71 only", color=ACCENT, fontsize=6.5, va="top", ha="right")
    ax.set_yscale("log")
    ax.set_ylim(3.8, 5.9)
    ax.set_yticks([4.0, 4.5, 5.0, 5.5])
    ax.set_yticklabels(["4.0", "4.5", "5.0", "5.5"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylabel("Age-standardised deaths per 100,000\n(log scale)")
    _panel(ax, "A", -0.22)
    ax = axes[1]
    ax.errorbar(yrs, yr.aamr_d43, yerr=[yr.aamr_d43 - yr.aamr_d43_lo, yr.aamr_d43_hi - yr.aamr_d43],
                fmt="none", ecolor=ACCENT, elinewidth=0.5, capsize=0)
    ax.plot(yrs, yr.aamr_d43, ls="none", marker="D", ms=2.4, mfc="white", mec=ACCENT, mew=0.6, zorder=3)
    _jp_line(ax, R, "d43", ACCENT)
    for j in R["joinpoint"]["d43"]["joins"]:
        ax.axvline(j, color=LIGHT, lw=0.5, zorder=0)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.4, 0.8, 1.2])
    ax.set_ylabel("D43.0–D43.2, age-standardised\ndeaths per 100,000")
    _panel(ax, "B", -0.22)
    ax = axes[2]
    ax.plot(yrs, yr.pct_d43_of_broad, color=INK, marker="o", ms=2.4, mfc="white", mec=INK, mew=0.6, lw=0.6)
    ax.set_ylim(0, 21)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_ylabel("D43.0–D43.2 share of\nbrain-coded deaths (%)")
    _panel(ax, "C", -0.22)
    for ax in axes:
        ax.set_xlim(1998, 2025)
        ax.set_xticks([2000, 2006, 2012, 2018, 2024])
        ax.set_xlabel("Year of death")
    _save(fig, "figure1_national_series")


def figure_s2(R):
    bands = [r for r in R["age_bands"] if r["period"] == "trend"]
    fig, ax = plt.subplots(figsize=(85 * MM, 62 * MM))
    labels = [b["band"] for b in bands]
    y = np.arange(len(bands))[::-1]
    for key, off, c, m, lab in [("apc_narrow", 0.22, ACCENT, "o", "C71"),
                                ("apc_broad", 0.0, INK, "s", "Broad"),
                                ("apc_d43", -0.22, GREY, "D", "D43.0–D43.2")]:
        est = np.array([b[key]["apc"] for b in bands])
        lo = np.array([b[key]["lo"] for b in bands])
        hi = np.array([b[key]["hi"] for b in bands])
        ax.hlines(y + off, lo, hi, color=c, lw=0.7)
        ax.plot(est, y + off, ls="none", marker=m, ms=3, mfc="white", mec=c, mew=0.7, label=lab)
    ax.axvline(0, color=LIGHT, lw=0.5, zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([l.replace("-", "–") for l in labels])
    ax.set_ylabel("Age at death (years)")
    ax.set_xlabel("Annual percentage change, 1999–2024 (95% CI)")
    ax.set_xlim(-6, 2)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=6.5, handletextpad=0.3)
    _save(fig, "figureS2_age_specific_apc")


def figure3(R, sdf):
    fig, axes = plt.subplots(1, 3, figsize=(180 * MM, 62 * MM), gridspec_kw=dict(wspace=0.45, width_ratios=[1.0, 1, 1]))
    ax = axes[0]
    s = sdf.sort_values("d43_share")
    x = np.arange(len(s))
    k, m = s.d43_n.values, s.broad_n.values
    lo = 100 * stats.beta.ppf(0.025, k, m - k + 1)
    hi = 100 * stats.beta.ppf(0.975, k + 1, m - k)
    ax.vlines(x, lo, hi, color=LIGHT, lw=0.6)
    ax.plot(x, s.d43_share, ls="none", marker="o", ms=2.2, mfc="white", mec=INK, mew=0.5)
    pooled = R["states"]["share_heterogeneity"]["pooled_share"]
    ax.axhline(pooled, color=ACCENT, lw=0.6, ls="--")
    ax.text(1, pooled + 0.6, "United States", color=ACCENT, fontsize=6, va="bottom")
    for st in [s.index[0], s.index[-1]]:
        i = list(s.index).index(st)
        ax.text(i + (2 if i < 10 else -2), s.d43_share[st], st, fontsize=6, va="center",
                ha="left" if i < 10 else "right")
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("Jurisdictions, ranked")
    ax.set_ylabel("D43.0–D43.2 share of\nbrain-coded deaths (%)")
    ax.set_ylim(0, 27)
    _panel(ax, "A", -0.22)
    ax = axes[1]
    ax.plot(sdf.d43, sdf.narrow, ls="none", marker="o", ms=2.6, mfc="white", mec=INK, mew=0.5)
    rho = R["states"]["spearman_d43rate_narrow"]
    ax.text(0.98, 0.98, f"Spearman ρ = {rho['rho']:.2f}\n(95% CI {rho['lo']:.2f} to {rho['hi']:.2f})".replace("-", "−"),
            transform=ax.transAxes, ha="right", va="top", fontsize=6)
    ax.set_xlabel("D43.0–D43.2, age-standardised\nrate per 100,000")
    ax.set_ylabel("C71, age-standardised\nrate per 100,000")
    ax.set_xlim(0.2, 1.2)
    ax.set_ylim(2.4, 5.6)
    ax.set_yticks([3, 4, 5])
    _panel(ax, "B", -0.22)
    ax = axes[2]
    moved = sdf.q_narrow != sdf.q_broad
    ax.plot(sdf.narrow[~moved], sdf.broad[~moved], ls="none", marker="o", ms=2.6, mfc="white", mec=GREY, mew=0.5,
            label="Same quartile")
    ax.plot(sdf.narrow[moved], sdf.broad[moved], ls="none", marker="^", ms=3.0, mfc="white", mec=ACCENT, mew=0.7,
            label="Quartile changed")
    lim = (2.4, 6.2)
    ax.plot(lim, np.array(lim) * sdf.broad.sum() / sdf.narrow.sum(), color=LIGHT, lw=0.5, zorder=0)
    ax.set_xlim(2.4, 5.6)
    ax.set_ylim(3.0, 6.2)
    ax.set_yticks([3, 4, 5, 6])
    ax.set_xticks([3, 4, 5])
    ax.set_xlabel("C71, age-standardised\nrate per 100,000")
    ax.set_ylabel("Broad definition, age-standardised\nrate per 100,000")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.18), ncol=2, fontsize=6, handletextpad=0.2,
              columnspacing=0.8, borderaxespad=0.0)
    _panel(ax, "C", -0.22)
    _save(fig, "figure3_state_variation")


def figure_s1(R):
    fig, axes = plt.subplots(1, 2, figsize=(160 * MM, 58 * MM), gridspec_kw=dict(wspace=0.6))
    ax = axes[0]
    a = R["age_specificity"]
    x = np.arange(len(a))
    ax.plot(x, [r["pct"] for r in a], color=INK, marker="o", ms=2.6, mfc="white", mec=INK, mew=0.6, lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([r["age"].replace(" years", "").replace(" year", "").replace("-", "–") for r in a], rotation=45, ha="right")
    ax.set_xlabel("Age at death (years)")
    ax.set_ylabel("C71.9 share of C71 deaths (%)")
    ax.set_ylim(40, 100)
    _panel(ax, "A", -0.2)
    ax = axes[1]
    comp = dict(R["comparators"])
    comp["Brain"] = dict(code="C71", pct=R["family_specificity"]["C71"]["pct"])
    items = sorted(comp.items(), key=lambda t: t[1]["pct"])
    y = np.arange(len(items))
    for i, (k, v) in enumerate(items):
        c = ACCENT if k == "Brain" else INK
        ax.plot(v["pct"], i, marker="o", ms=3, mfc="white", mec=c, mew=0.7, ls="none")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{k} ({v['code']})" for k, v in items])
    ax.set_xlim(85, 100.5)
    ax.set_xlabel("Unspecified-subsite code (%)")
    _panel(ax, "B", -0.45)
    _save(fig, "figureS1_site_specificity")


def figure2(R):
    """Absolute age-specific rates in the three oldest bands and the change between
    1999-2003 and 2020-2024 in every band."""
    bands = {r["band"]: r for r in R["age_bands"] if r["period"] == "trend"}
    fig = plt.figure(figsize=(180 * MM, 60 * MM))
    gs = fig.add_gridspec(1, 4, wspace=0.62, width_ratios=[1, 1, 1, 1.25])
    yrs = np.arange(1999, 2025)
    for i, b in enumerate(["65-74", "75-84", "85+"]):
        ax = fig.add_subplot(gs[0, i])
        r = bands[b]
        for key, c, m, lab in [("rate_broad", INK, "s", "Broad"), ("rate_narrow", ACCENT, "o", "C71"),
                               ("rate_d43", GREY, "D", "D43.0–D43.2")]:
            v = np.array(r[key])
            lim = np.array(r[key.replace("rate_", "ci_")])
            ax.vlines(yrs, lim[:, 0], lim[:, 1], color=c, lw=0.4, zorder=1)
            ax.plot(yrs, v, color=c, lw=0.6, marker=m, ms=1.9, mfc="white", mec=c, mew=0.5, zorder=2)
            if i == 0:
                ypos = {"rate_broad": v[:6].mean() + 2.6, "rate_narrow": v[:6].mean() - 2.6,
                        "rate_d43": v[:6].mean() + 2.4}[key]
                ax.text(1999.5, ypos, lab, color=c, fontsize=6, va="center", ha="left")
        ax.set_ylim(0, 36)
        ax.set_yticks([0, 10, 20, 30])
        ax.set_xlim(1998, 2025)
        ax.set_xticks([2000, 2012, 2024])
        ax.set_xlabel("Year of death")
        if i == 0:
            ax.set_ylabel("Deaths per 100,000")
        ax.text(0.5, 1.0, f"{b.replace('-', '–')} years", transform=ax.transAxes, fontsize=6.5, va="bottom", ha="center")
        _panel(ax, "ABC"[i], -0.3)
    ax = fig.add_subplot(gs[0, 3])
    AO = R["age_offset"]
    names = ["0-14", "15-44", "45-64", "65-74", "75-84", "85+"]
    y = np.arange(len(names))[::-1]
    for key, off, c, m, lab in [("d_c71", 0.16, ACCENT, "o", "C71"), ("d_d43", -0.16, GREY, "D", "D43.0–D43.2")]:
        est = np.array([AO[b]["est"][key] for b in names])
        lo = np.array([AO[b]["ci"][key][0] for b in names])
        hi = np.array([AO[b]["ci"][key][1] for b in names])
        ax.hlines(y + off, lo, hi, color=c, lw=0.7)
        ax.plot(est, y + off, ls="none", marker=m, ms=2.8, mfc="white", mec=c, mew=0.7)
        ax.text(1.0, y[0] + off, lab, color=c, fontsize=6, va="center", ha="left")
    ax.axvline(0, color=LIGHT, lw=0.5, zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([b.replace("-", "–") for b in names])
    ax.set_ylabel("Age at death (years)")
    ax.set_xlabel("Change in rate per 100,000,\n1999–2003 to 2020–2024")
    ax.set_xlim(-8, 7)
    ax.set_xticks([-6, -3, 0, 3, 6])
    _panel(ax, "D", -0.3)
    _save(fig, "figure2_age_specific_rates")


def figure_s3(R):
    """Series under additional definitions, and candidate destination codes at 75+ years."""
    fig, axes = plt.subplots(1, 2, figsize=(160 * MM, 60 * MM), gridspec_kw=dict(wspace=0.5))
    ax = axes[0]
    yrs = np.arange(1999, 2025)
    series = [("Any mention of C71, D33.0–D33.2 or D43.0–D43.2", [R["any_mention"]["years"][str(y)][0] for y in yrs], INK, "^"),
              ("Broad (underlying cause)", [R["years"][str(y)]["aamr_broad"][0] for y in yrs], INK, "s"),
              ("C70–C72 (underlying cause)", [R["c70_c72"]["years"][str(y)][0] for y in yrs], GREY, "v"),
              ("C71 (underlying cause)", [R["years"][str(y)]["aamr_narrow"][0] for y in yrs], ACCENT, "o")]
    for lab, v, c, m in series:
        ax.plot(yrs, v, color=c, lw=0.6, marker=m, ms=2.0, mfc="white", mec=c, mew=0.5)
    ax.set_ylim(3.5, 6.5)
    ax.set_xlim(1998, 2025)
    ax.set_xticks([2000, 2006, 2012, 2018, 2024])
    ax.set_xlabel("Year of death")
    ax.set_ylabel("Age-standardised deaths per 100,000")
    ax.legend([plt.Line2D([], [], color=c, marker=m, ms=2.5, mfc="white", mec=c, lw=0.6) for _, _, c, m in series],
              [l for l, *_ in series], loc="upper left", bbox_to_anchor=(0.0, 1.32), fontsize=5.8, ncol=1,
              handletextpad=0.3, borderaxespad=0)
    _panel(ax, "A", -0.22)
    ax = axes[1]
    DS = R["destinations"]
    styles = {"G93.5-G93.6": (INK, "o"), "G93.8-G93.9": (GREY, "s"), "D48.9": (ACCENT, "D"), "C79.3": (GREY, "^")}
    labels = {"G93.5-G93.6": "G93.5–G93.6", "G93.8-G93.9": "G93.8–G93.9", "D48.9": "D48.9", "C79.3": "C79.3"}
    for g, (c, m) in styles.items():
        if DS.get(g) is None:
            continue
        v = DS[g]["85+"]["series"]
        ax.plot(yrs, v, color=c, lw=0.6, marker=m, ms=2.0, mfc="white", mec=c, mew=0.5)
        nudge = {"G93.5-G93.6": 0.18, "D48.9": -0.18}.get(g, 0.0)
        ax.text(2025, v[-1] + nudge, labels[g], color=c, fontsize=6, va="center", ha="left")
    ax.set_xlim(1998, 2025)
    ax.set_xticks([2000, 2006, 2012, 2018, 2024])
    ax.set_ylim(0, None)
    ax.set_xlabel("Year of death")
    ax.set_ylabel("Deaths per 100,000, 85 years or older")
    _panel(ax, "B", -0.22)
    _save(fig, "figureS3_other_definitions")


def run():
    R = json.loads((RES / "results.json").read_text())
    yr = pd.read_csv(RES / "tables" / "national_year.csv", index_col=0)
    sdf = pd.read_csv(RES / "tables" / "state_1999_2020.csv", index_col=0)
    figure1(R, yr)
    figure2(R)
    figure3(R, sdf)
    figure_s1(R)
    figure_s2(R)
    figure_s3(R)


if __name__ == "__main__":
    run()
