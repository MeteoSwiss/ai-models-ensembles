"""Initial-condition amplitude sweep versus weight noise.

--grid ablation (main text, Table tab:ic-sweep): the 4 ablation initialisations on which sigma was chosen,
    with the weight-only production pick, the unchanged IFS-ENS IC-only arm, and the re-centred IFS-ENS and
    random-field IC-only arms at amplitude 1, 2, 4. The selection itself is tools/select_on_ablation_grid.py (ablation_best.json).
--grid sweep (not in the paper, kept for the record; tab:ic-sweep16): the same amplitudes on 16 production initialisations (00 UTC
    day 3 and 12 UTC day 6 of each month block), with the unchanged IFS-ENS IC-only and the weight+IC arms
    on the same inits; its best amplitudes go to ic_sweep16_best_alpha.json (robustness check).
Columns: variable-mean CRPSS at 6/24/120/240 h and the twelve-channel spread/RMSE at 24/240 h.

Output: figures/ic_sweep_table.tex (ablation) or figures/ic_sweep16_table.tex (sweep)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import ANALYSIS, FIGURES  # noqa: E402
from compute_per_init_scores import ABLATION_INITS, SWEEP_INITS  # noqa: E402
from revision_scores import SCORES, SCORES_ABL, SCORES_SWEEP, crpss, load, spread_rmse, subset  # noqa: E402

BACKBONES = {
    "aifs": ("aifs_perturbed", "AIFS"),
    "graphcast": ("graphcast_all", "GraphCast"),
    "aurora": ("aurora_encoder", "Aurora"),
    "sfno": ("sfno_modes10", "SFNO"),
}
AMPS = (1, 2, 4)
COMMON_CAPTION = (
    r" IC-only ensembles carry no weight noise; $\alpha$ multiplies the re-centred IFS-ENS"
    r" perturbation or the scaled random-field perturbation"
    r" (section~\sssref{sec:methods-framework}{sec:methods-ic-aug}). CRPSS is the"
    r" variable mean over the seven paper variables; spread/RMSE is the mean over the"
    r" twelve (variable, level) channels of the ensemble spread over the ensemble-mean"
    r" RMSE (1 = calibrated). \textbf{Bold}: best 240\,h CRPSS per backbone."
)
GRIDS = {
    "ablation": dict(
        inits=[t.isoformat() for t in ABLATION_INITS],
        dirs=(SCORES_ABL,),
        ic_only=True,
        weight_ic=False,
        out="ic_sweep_table.tex",
        label="tab:ic-sweep",
        best=None,
        caption=r"Initial-condition amplitude sweep against weight noise on the 4 initialisations"
        r" of the ablation grid (Table~\ref{tab:grids}), the grid on which $\sigma$ was"
        r" chosen, 10 members each, with the IFS-ENS perturbed analyses used unchanged for reference. The amplitude with the best 240\,h CRPSS, the criterion"
        r" used for $\sigma$, is then run on the production grid (Fig.~\ref{fig:ic-vs-weight})."
        + COMMON_CAPTION,
    ),
    "sweep": dict(
        inits=[t.isoformat() for t in SWEEP_INITS],
        dirs=(SCORES_SWEEP, SCORES),
        ic_only=True,
        weight_ic=True,
        out="ic_sweep16_table.tex",
        label="tab:ic-sweep16",
        best="ic_sweep16_best_alpha.json",
        caption=r"Robustness check of Table~\ref{tab:ic-sweep}: the same amplitude sweep on 16"
        r" initialisations of the production grid (00\,UTC on day 3 and 12\,UTC on day 6 of"
        r" each month block), with the unchanged IFS-ENS IC-only and the weight+IC ensembles on"
        r" the same initialisations, 10 members each." + COMMON_CAPTION,
    ),
}


def row(df) -> list[float]:
    return [
        crpss(df, 6),
        crpss(df, 24),
        crpss(df, 120),
        crpss(df, 240),
        spread_rmse(df, 24),
        spread_rmse(df, 240),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", choices=sorted(GRIDS), default="ablation")
    g = GRIDS[ap.parse_args().grid]
    inits, dirs = g["inits"], g["dirs"]
    best: dict[str, dict[str, int]] = {}
    lines = []
    for bb, (prod, pretty) in BACKBONES.items():
        arms = [("weight-only (production)", subset(load("ens", prod, dirs=dirs), inits))]
        if g["ic_only"]:
            arms.append(
                (
                    "IC-only, IFS-ENS unchanged",
                    subset(load("ens", f"{bb}_ic_only", dirs=dirs), inits),
                )
            )
        best[bb] = {}
        for method, tag, label in (
            ("rc", "ic_rc", "re-centred IFS-ENS"),
            ("rfp", "ic_rfp", "random field"),
        ):
            scores = {}
            for a in AMPS:
                df = subset(load("ens", f"{bb}_{tag}_a{a}", dirs=dirs), inits)
                scores[a] = df
                arms.append((f"IC-only, {label}, $\\alpha={a}$", df))
            best[bb][method] = max(scores, key=lambda a: crpss(scores[a], 240))
        if g["weight_ic"]:
            arms.append(("weight+IC", subset(load("ens", prod + "_ic", dirs=dirs), inits)))
        vals = [(lab, row(df), df.init.nunique()) for lab, df in arms]
        bad = [lab for lab, _, n in vals if n != len(inits)]
        if bad:
            raise SystemExit(f"{pretty}: incomplete initialisations for {bad}")
        top = np.nanmax([v[1][3] for v in vals])
        lines.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textbf{{{pretty}}}}} \\")
        for lab, v, n in vals:
            c240 = f"{v[3]:.3f}"
            if np.isclose(v[3], top):
                c240 = rf"\textbf{{{c240}}}"
            lines.append(
                rf"  & {lab} & {v[0]:.3f} & {v[1]:.3f} & {v[2]:.3f} & {c240} & {v[4]:.2f} & {v[5]:.2f} \\"
            )
            print(f"{pretty:10s} {lab:40s} n={n:3d} " + " ".join(f"{x:.3f}" for x in v))
        lines.append(r"\midrule")
    lines = lines[:-1]
    print(f"best alpha (240 h CRPSS): {best}")
    if g["best"]:
        (ANALYSIS / "revision1" / g["best"]).write_text(json.dumps(best, indent=2))

    tex = [
        "% generated by tools/ic_sweep_table.py -- do not edit by hand",
        r"\begin{table}[!htbp]",
        r"  \centering \small",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \renewcommand{\arraystretch}{1.12}",
        r"  \caption{" + g["caption"] + "}",
        r"  \label{" + g["label"] + "}",
        r"  \begin{tabular}{@{}l l rrrr rr@{}}",
        r"    \toprule",
        r"    & & \multicolumn{4}{c}{\textbf{CRPSS}} & \multicolumn{2}{c}{\textbf{spread/RMSE}} \\",
        r"    \cmidrule(lr){3-6} \cmidrule(lr){7-8}",
        r"    & \textbf{Configuration} & 6\,h & 24\,h & 120\,h & 240\,h & 24\,h & 240\,h \\",
        r"    \midrule",
        *["    " + ln for ln in lines],
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    (FIGURES / g["out"]).write_text("\n".join(tex) + "\n")
    print(f"-> {FIGURES / g['out']}")


if __name__ == "__main__":
    main()
