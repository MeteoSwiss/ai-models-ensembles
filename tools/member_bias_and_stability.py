"""Per-member systematic bias and rollout stability of every ensemble.

The weight noise of member m is seeded with seed + m and so is the same at every
initialisation: member m is one fixed perturbed model, as in a perturbed-parameter
ensemble. This script quantifies what that implies, from the per-member global
means written by tools/compute_per_init_scores.py (mem_<baseline>.csv):

  b_m(l)   = mean_i [Phi_{m,i}(l) - Phi^y_i(l)]   init-mean bias of member m
  P(l)     = var_m b_m(l) / mean_i var_m Phi_{m,i}(l)
             the share of the spatial-mean ensemble variance that recurs from
             case to case; ~1/n_inits for exchangeable members, ->1 for members
             that are fixed models with their own drift.

Stability: non-finite counts and max |value| (ens_<baseline>.csv), and the
global-mean mean sea-level pressure (a coarse check on mass drift) and 500/850 hPa kinetic
energy of every member relative to ERA5 out to the last lead time.

Outputs: figures/member_bias.pdf, $STORE/analysis/revision1/member_bias_summary.csv,
$STORE/analysis/revision1/stability_summary.csv; key numbers printed.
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
from model_colors import color_for, style_for  # noqa: E402

SCORES = ANALYSIS / "revision1" / "scores"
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
CHANNELS = [
    ("2m_temperature", -1),
    ("mean_sea_level_pressure", -1),
    ("geopotential", 500),
    ("geopotential", 850),
    ("temperature", 500),
    ("temperature", 850),
    ("u_component_of_wind", 500),
    ("u_component_of_wind", 850),
    ("v_component_of_wind", 500),
    ("v_component_of_wind", 850),
    ("specific_humidity", 500),
    ("specific_humidity", 850),
]


def load_mem(b: str) -> pd.DataFrame:
    df = pd.read_csv(SCORES / f"mem_{b}.csv")
    df["level"] = df["level"].fillna(-1).astype(int)
    df["err"] = df["spatial_mean"] - df["truth_spatial_mean"]
    return df


def persistence(df: pd.DataFrame) -> pd.DataFrame:
    """b_m, P and the RMS member bias per (variable, level, lead)."""
    d = df[df.variable != "kinetic_energy"].dropna(subset=["err"])
    bm = d.groupby(["variable", "level", "lead", "member"]).err.mean()
    var_b = bm.groupby(["variable", "level", "lead"]).var(ddof=1)
    var_i = d.groupby(["variable", "level", "lead", "init"]).spatial_mean.var(ddof=1)
    mean_var = var_i.groupby(["variable", "level", "lead"]).mean()
    n_init = d.groupby(["variable", "level", "lead"]).init.nunique()
    out = pd.DataFrame({"var_bias": var_b, "mean_var": mean_var, "n_init": n_init})
    out["P"] = out.var_bias / out.mean_var
    return out.reset_index()


def main() -> None:
    rows, stab = [], []
    mems = {b: load_mem(b) for b in BASELINES}
    for b, df in mems.items():
        p = persistence(df)
        p["baseline"] = b
        rows.append(p)
        ens = pd.read_csv(SCORES / f"ens_{b}.csv")
        last = int(df.lead.max())
        row = {
            "baseline": b,
            "last_lead_h": last,
            "n_nonfinite": int(ens.n_nonfinite.sum()) if b != "ifs_ens" else np.nan,
            "max_t2m_K": ens[ens.variable == "2m_temperature"].max_abs.max(),
        }
        for lead in (24, last):
            msl = df[(df.variable == "mean_sea_level_pressure") & (df.lead == lead)].dropna(
                subset=["err"]
            )
            ke = df[(df.variable == "kinetic_energy") & (df.lead == lead)].dropna(
                subset=["spatial_mean"]
            )
            ratio = ke.spatial_mean / ke.truth_spatial_mean
            row[f"msl_abs_err_p95_hpa_{lead}h"] = np.percentile(msl.err.abs(), 95) / 100
            for q in (5, 50, 95):
                row[f"ke_ratio_p{q}_{lead}h"] = np.percentile(ratio, q)
        stab.append(row)
    per = pd.concat(rows, ignore_index=True)
    per.to_csv(ANALYSIS / "revision1" / "member_bias_summary.csv", index=False)
    st = pd.DataFrame(stab)
    st.to_csv(ANALYSIS / "revision1" / "stability_summary.csv", index=False)

    chan = per.merge(pd.DataFrame(CHANNELS, columns=["variable", "level"]))
    pm = chan.groupby(["baseline", "lead"]).P.mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    for b in BASELINES:
        s = pm[pm.baseline == b].sort_values("lead")
        ax.plot(s.lead, s.P, color=color_for(b), ls=style_for(b), lw=1.6, label=PRETTY[b])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Lead time (h)")
    ax.set_ylabel("recurring share of spatial-mean variance")
    ax.set_title("(a) Share of member spread that is a fixed member bias")
    ax.grid(True, lw=0.4, alpha=0.5)
    ax.legend(fontsize=8, ncol=2, frameon=False)
    ax = axes[1]
    z = mems["graphcast_all"]
    z = z[(z.variable == "geopotential") & (z.level == 500)].dropna(subset=["err"])
    bm = z.groupby(["lead", "member"]).err.mean().unstack()
    for m in bm.columns:
        ax.plot(bm.index, bm[m], color=color_for("graphcast_all"), lw=1.0, alpha=0.8)
    zt = mems["aifsens"]
    zt = zt[(zt.variable == "geopotential") & (zt.level == 500)].dropna(subset=["err"])
    bt = zt.groupby(["lead", "member"]).err.mean().unstack()
    for m in bt.columns:
        ax.plot(bt.index, bt[m], color=color_for("aifsens"), lw=1.0, alpha=0.8, ls="--")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Lead time (h)")
    ax.set_ylabel("init-mean global-mean bias (m$^2$ s$^{-2}$)")
    ax.set_title("(b) Geopotential 500 hPa: one line per member")
    ax.grid(True, lw=0.4, alpha=0.5)
    from matplotlib.lines import Line2D

    ax.legend(
        [
            Line2D([], [], color=color_for("graphcast_all")),
            Line2D([], [], color=color_for("aifsens"), ls="--"),
        ],
        ["graphcast_all members", "AIFS-ENS members"],
        fontsize=8,
        frameon=False,
    )
    fig.tight_layout()
    out = FIGURES / "member_bias.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"-> {out}")

    print("\nRecurring share P (12-channel mean) at 24/120/240/360 h:")
    for b in BASELINES:
        s = pm[pm.baseline == b].set_index("lead").P
        print(
            f"  {PRETTY[b]:16s} "
            + "  ".join(f"{s.get(L, np.nan):.2f}" for L in (24, 120, 240, 360))
        )
    print("\nStability:")
    print(st.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    write_stability_table(st)


def write_stability_table(st: pd.DataFrame) -> None:
    """LaTeX table of the rollout-stability diagnostics (appendix D)."""
    rows = []
    for _, r in st.iterrows():
        nf = "-" if np.isnan(r.n_nonfinite) else f"{int(r.n_nonfinite)}"
        last = int(r.last_lead_h)
        rows.append(
            f"    {PRETTY[r.baseline].replace('_', chr(92) + '_')} & {nf} & "
            f"{r['msl_abs_err_p95_hpa_24h']:.2f} & {r[f'msl_abs_err_p95_hpa_{last}h']:.2f} & "
            f"{r[f'ke_ratio_p50_{last}h']:.2f} & "
            f"{r[f'ke_ratio_p5_{last}h']:.2f}--{r[f'ke_ratio_p95_{last}h']:.2f} \\\\"
        )
    tex = [
        "% generated by tools/member_bias_and_stability.py -- do not edit by hand",
        r"\begin{table}[!htbp]",
        r"  \centering \small",
        r"  \setlength{\tabcolsep}{5pt}",
        r"  \renewcommand{\arraystretch}{1.12}",
        r"  \caption{Stability of every ensemble member over the 360\,h rollout on the"
        r" 112-init production grid. Non-finite: count of NaN or infinite values in all"
        r" scored fields of all members (IFS-ENS: archive gaps, not counted). Global-mean"
        r" mean sea-level pressure, a coarse check on mass drift, as the 95th percentile over"
        r" members and initialisations of its absolute deviation from ERA5. Kinetic energy:"
        r" ratio of the global-mean $\tfrac12(u^2+v^2)$ of each member to ERA5 at 500 and"
        r" 850\,hPa, median and 5th--95th percentile range at 360\,h.}",
        r"  \label{tab:stability}",
        r"  \begin{tabular}{@{}l r rr rr@{}}",
        r"    \toprule",
        r"    & & \multicolumn{2}{c}{\textbf{$|\Delta$MSL$|$, p95 (hPa)}} &"
        r" \multicolumn{2}{c}{\textbf{KE ratio, 360\,h}} \\",
        r"    \cmidrule(lr){3-4} \cmidrule(lr){5-6}",
        r"    \textbf{Baseline} & \textbf{Non-finite} & 24\,h & 360\,h & median & p5--p95 \\",
        r"    \midrule",
        *rows,
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    out = FIGURES / "stability_table.tex"
    out.write_text("\n".join(tex) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
