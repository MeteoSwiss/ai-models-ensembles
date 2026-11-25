"""Ensemble-mean RMSE and ensemble spread against lead time, per variable.

The standard calibration diagnostic of ML ensemble papers: for each of seven
(variable, level) channels, the cos(lat)-weighted RMSE of the ensemble mean
(solid) and the ensemble spread sqrt((M+1)/M * mean variance) (dashed) on the
112-init production grid, from the first 6-h step to 360 h, for the eight
headline baselines; the last panel is the spread/RMSE ratio averaged over the
twelve scored channels (1 = calibrated). IFS-ENS archive gaps are skipped
(per-init NaN rows dropped), as everywhere else in the paper.

Input: $STORE/analysis/revision1/scores/ens_<baseline>.csv
(tools/compute_per_init_scores.py). Output: figures/spread_rmse_vs_lead.pdf.
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _env import ANALYSIS, FIGURES  # noqa: E402
from model_colors import color_for  # noqa: E402

SCORES = ANALYSIS / "revision1" / "scores"
OUT = FIGURES / "spread_rmse_vs_lead.pdf"
BASELINES = [
    "aifs_perturbed",
    "graphcast_all",
    "aurora_encoder",
    "sfno_modes10",
    "aifsens",
    "atlas",
    "fcn3",
    "ifs_ens",
]
PRETTY = {
    "aifs_perturbed": "aifs_perturbed",
    "graphcast_all": "graphcast_all",
    "aurora_encoder": "aurora_encoder",
    "sfno_modes10": "sfno_modes10",
    "aifsens": "AIFS-ENS",
    "atlas": "Atlas",
    "fcn3": "FCN3",
    "ifs_ens": "IFS-ENS",
}
PANELS = [
    ("2m_temperature", None, "2-m temperature", "K", 1.0),
    ("mean_sea_level_pressure", None, "Mean sea-level pressure", "hPa", 0.01),
    ("geopotential", 500, "Geopotential, 500 hPa", "m$^2$ s$^{-2}$", 1.0),
    ("temperature", 850, "Temperature, 850 hPa", "K", 1.0),
    ("u_component_of_wind", 850, "u wind, 850 hPa", "m s$^{-1}$", 1.0),
    ("v_component_of_wind", 850, "v wind, 850 hPa", "m s$^{-1}$", 1.0),
    ("specific_humidity", 850, "Specific humidity, 850 hPa", "g kg$^{-1}$", 1000.0),
]


def load() -> pd.DataFrame:
    frames = [pd.read_csv(SCORES / f"ens_{b}.csv") for b in BASELINES]
    df = pd.concat(frames, ignore_index=True)
    df["level"] = df["level"].fillna(-1).astype(int)
    return df


def curves(df: pd.DataFrame) -> pd.DataFrame:
    """RMSE and spread per (baseline, variable, level, lead), NaN inits skipped."""
    d = df.dropna(subset=["mse", "var"])
    g = d.groupby(["baseline", "variable", "level", "lead"]).agg(
        mse=("mse", "mean"), var=("var", "mean"), m=("n_members", "max"), n=("mse", "size")
    )
    g["rmse"] = np.sqrt(g["mse"])
    g["spread"] = np.sqrt(g["var"] * (g["m"] + 1) / g["m"])
    g["ratio"] = g["spread"] / g["rmse"]
    return g.reset_index()


def main() -> None:
    c = curves(load())
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), sharex=True)
    for ax, (var, lvl, title, unit, scale) in zip(axes.flat, PANELS):
        sub = c[(c.variable == var) & (c.level == (lvl if lvl is not None else -1))]
        for b in BASELINES:
            s = sub[sub.baseline == b].sort_values("lead")
            if s.empty:
                continue
            ax.plot(s.lead, s.rmse * scale, color=color_for(b), lw=1.2, ls="-")
            ax.plot(s.lead, s.spread * scale, color=color_for(b), lw=1.2, ls="--")
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(True, lw=0.4, alpha=0.5)
    ax = axes.flat[-1]
    mean_ratio = c.groupby(["baseline", "lead"]).ratio.mean().reset_index()
    for b in BASELINES:
        s = mean_ratio[mean_ratio.baseline == b].sort_values("lead")
        ax.plot(s.lead, s.ratio, color=color_for(b), lw=1.4, ls="-", label=PRETTY[b])
    ax.axhline(1.0, color="black", lw=0.8, alpha=0.6)
    ax.set_title("Spread / RMSE, 12-channel mean")
    ax.set_ylabel("ratio (1 = calibrated)")
    ax.set_ylim(0, 1.5)
    ax.grid(True, lw=0.4, alpha=0.5)
    for a in axes[-1]:
        a.set_xlabel("Lead time (h)")
        a.set_xticks([0, 72, 144, 216, 288, 360])
    handles, labels = ax.get_legend_handles_labels()
    from matplotlib.lines import Line2D

    handles += [Line2D([], [], color="black", ls="-"), Line2D([], [], color="black", ls="--")]
    labels += ["RMSE of ensemble mean", "ensemble spread"]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(f"-> {OUT}")

    print("\nspread/RMSE (12-channel mean) at 24/120/240/360 h:")
    for b in BASELINES:
        s = mean_ratio[mean_ratio.baseline == b].set_index("lead").ratio
        print(
            f"  {PRETTY[b]:16s} "
            + "  ".join(f"{s.get(L, np.nan):.2f}" for L in (24, 120, 240, 360))
        )
    print("\nRMSE/spread (12-channel mean of per-channel ratios) at 24 h:")
    c24 = c[c.lead == 24].assign(inv=lambda x: x.rmse / x.spread)
    for b in BASELINES:
        print(f"  {PRETTY[b]:16s} {c24[c24.baseline == b].inv.mean():.2f}")
    q = c[(c.variable == "specific_humidity")]
    print("\nspecific humidity spread/RMSE (500/850 mean) at 24/120/240 h:")
    for b in BASELINES:
        s = q[q.baseline == b].groupby("lead").ratio.mean()
        print(f"  {PRETTY[b]:16s} " + "  ".join(f"{s.get(L, np.nan):.2f}" for L in (24, 120, 240)))


if __name__ == "__main__":
    main()
