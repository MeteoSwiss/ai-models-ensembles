"""Weight versus initial-condition perturbation on the full production grid.

One column per backbone; top row variable-mean CRPSS, bottom row twelve-channel
spread/RMSE, against lead time to 240 h. Arms: the weight-only production
baseline, the unchanged IFS-ENS IC-only arm, the re-centred IFS-ENS and the
random-field IC-only arms at their selected amplitude (ablation_best.json, chosen on the 4
ablation inits),
and weight+IC. Every arm is scored on the initialisations common to all arms of
its backbone.

Output: figures/ic_vs_weight.pdf
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import ANALYSIS, FIGURES  # noqa: E402
from model_colors import color_for  # noqa: E402
from revision_scores import SCORES, crpss, load, spread_rmse, subset  # noqa: E402

BACKBONES = [
    ("aifs", "aifs_perturbed", "AIFS"),
    ("graphcast", "graphcast_all", "GraphCast"),
    ("aurora", "aurora_encoder", "Aurora"),
    ("sfno", "sfno_modes10", "SFNO"),
]
LEADS = [6, 12, 18, 24, 36, 48, 72, 96, 120, 168, 240]
STYLE = {
    "weight-only (SPW)": dict(ls="-", lw=2.0, alpha=1.0, marker=None),
    "IC-only, IFS-ENS unchanged": dict(ls=":", lw=1.6, alpha=0.9, marker=None),
    "IC-only, re-centred IFS-ENS": dict(ls="--", lw=1.6, alpha=0.9, marker=None),
    "IC-only, random field": dict(ls="-.", lw=1.6, alpha=0.9, marker=None),
    "weight+IC": dict(ls="-", lw=1.0, alpha=0.6, marker="o"),
}


def main() -> None:
    best = json.loads((ANALYSIS / "revision1" / "ablation_best.json").read_text())
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.8), sharex=True)
    summary = {}
    for j, (bb, prod, pretty) in enumerate(BACKBONES):
        names = {
            "weight-only (SPW)": prod,
            "IC-only, IFS-ENS unchanged": f"{bb}_ic_only",
            "IC-only, re-centred IFS-ENS": f"{bb}_ic_rc_a{best[bb]['rc']}",
            "IC-only, random field": f"{bb}_ic_rfp_a{best[bb]['rfp']}",
            "weight+IC": f"{prod}_ic",
        }
        data = {lab: load("ens", n, dirs=(SCORES,)) for lab, n in names.items()}
        common = set.intersection(*(set(d.init.unique()) for d in data.values()))
        common = sorted(common)
        for lab, d in data.items():
            d = subset(d, common)
            c = [crpss(d, L) for L in LEADS]
            r = [spread_rmse(d, L) for L in LEADS]
            col = color_for(prod)
            st = STYLE[lab]
            axes[0, j].plot(
                LEADS,
                c,
                color=col,
                ls=st["ls"],
                lw=st["lw"],
                alpha=st["alpha"],
                marker=st["marker"],
                ms=3,
                label=lab,
            )
            axes[1, j].plot(
                LEADS,
                r,
                color=col,
                ls=st["ls"],
                lw=st["lw"],
                alpha=st["alpha"],
                marker=st["marker"],
                ms=3,
                label=lab,
            )
            summary[(pretty, lab)] = (
                c[LEADS.index(6)],
                c[LEADS.index(24)],
                c[-1],
                r[LEADS.index(24)],
                r[-1],
                len(common),
            )
        axes[0, j].set_title(f"{pretty} (n={len(common)} inits)")
        axes[1, j].axhline(1, color="black", lw=0.7)
        axes[1, j].set_ylim(0, 2.0)
        axes[1, j].set_xlabel("Lead time (h)")
        axes[1, j].set_xticks([0, 48, 96, 144, 192, 240])
    axes[0, 0].set_ylabel("CRPSS (variable mean)")
    axes[1, 0].set_ylabel("spread / RMSE (12-channel mean)")
    for ax in axes.flat:
        ax.grid(True, lw=0.4, alpha=0.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles = [
        plt.Line2D(
            [],
            [],
            color="black",
            ls=STYLE[lab]["ls"],
            lw=STYLE[lab]["lw"],
            marker=STYLE[lab]["marker"],
            ms=3,
        )
        for lab in labels
    ]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = FIGURES / "ic_vs_weight.pdf"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"-> {out}")
    print("\nCRPSS 6h / 24h / 240h, spread/RMSE 24h / 240h, n:")
    for (pretty, lab), v in summary.items():
        print(f"  {pretty:9s} {lab:30s} " + " ".join(f"{x:.3f}" for x in v[:5]) + f"  n={v[5]}")


if __name__ == "__main__":
    main()
