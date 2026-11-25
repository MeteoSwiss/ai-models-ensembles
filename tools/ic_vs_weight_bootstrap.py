"""Paired block-bootstrap CIs on the CRPSS gaps of the revision-1 arms.

1. Full production grid (112 inits), per backbone: weight-only production baseline minus the
   unchanged IFS-ENS, the re-centred IFS-ENS and the random-field IC-only arms (selected alpha,
   ic_sweep_best_alpha.json) and the weight+IC arm.
2. Sweep subset (16 inits, two per month block): AR(1) weight noise (tau = 4 and 12 steps) minus
   the frozen production baseline, for SFNO, Aurora and AIFS.
Same method as block_bootstrap_crpss.py: the 8 month blocks (14 inits each on the full grid,
2 on the sweep subset) are resampled with replacement, the same blocks for both arms, and the
climatology denominator is held at its all-init value. CRPSS conventions as in
revision_scores.py (3D variables average 500 and 850 hPa first, then the 7 variables).

Output: printed table and $STORE/analysis/revision1/ic_vs_weight_bootstrap.json
Usage: python tools/ic_vs_weight_bootstrap.py [--B 10000]
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from _env import ANALYSIS
from compute_per_init_scores import SWEEP_INITS
from revision_scores import SCORES, VARS_2D, VARS_3D, clim, crpss, load, subset

BACKBONES = {
    "aifs": "aifs_perturbed",
    "graphcast": "graphcast_all",
    "aurora": "aurora_encoder",
    "sfno": "sfno_modes10",
}
LEADS = (6, 24, 120, 240)
WEIGHTS = {(v, -1): 1 / 7 for v in VARS_2D} | {(v, p): 1 / 14 for v in VARS_3D for p in (500, 850)}


def per_init(df, lead: int, inits: list[str]) -> np.ndarray:
    """Per-init weighted CRPS/CRPS_clim; 1 - its mean over inits is the variable-mean CRPSS."""
    c = clim()
    d = df[df.lead == lead]
    out = np.zeros(len(inits))
    for (var, lvl), w in WEIGHTS.items():
        key = var if lvl == -1 else f"{var}_{lvl}"
        den = np.mean([c[key][str(lead)][i] for i in inits])
        g = d[(d.variable == var) & (d.level == lvl)].set_index("init").crps.reindex(inits)
        assert not g.isna().any(), (var, lvl, lead)
        out += w * g.to_numpy() / den
    return out


def block_draws(inits: list[str], rng, B: int) -> list[np.ndarray]:
    blocks = np.array([i[:7] for i in inits])
    idx = [np.flatnonzero(blocks == b) for b in sorted(set(blocks))]
    return [np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))]) for _ in range(B)]


def gap(diff: np.ndarray, draws: list[np.ndarray], n: int) -> dict:
    lo, hi = np.percentile([diff[s].mean() for s in draws], [2.5, 97.5])
    return dict(gap=float(diff.mean()), lo=float(lo), hi=float(hi), n_inits=n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    args = ap.parse_args()
    best = json.loads((ANALYSIS / "revision1" / "ic_sweep_best_alpha.json").read_text())
    rng = np.random.default_rng(0)
    result = {}
    for bb, prod in BACKBONES.items():
        arms = {
            "IFS-ENS unchanged": f"{bb}_ic_only",
            "re-centred IFS-ENS": f"{bb}_ic_rc_a{best[bb]['rc']}",
            "random field": f"{bb}_ic_rfp_a{best[bb]['rfp']}",
            "weight+IC": f"{prod}_ic",
        }
        ref = load("ens", prod, dirs=(SCORES,))
        data = {k: load("ens", n, dirs=(SCORES,)) for k, n in arms.items()}
        inits = sorted(set(ref.init).intersection(*(set(d.init) for d in data.values())))
        draws = block_draws(inits, rng, args.B)
        result[bb] = {}
        for lead in LEADS:
            a_ref = per_init(ref, lead, inits)
            assert np.isclose(1 - a_ref.mean(), crpss(ref, lead), atol=1e-6)
            for k, d in data.items():
                g = gap(
                    per_init(d, lead, inits) - a_ref, draws, len(inits)
                )  # > 0: weight-only better
                result[bb].setdefault(k, {})[lead] = g
                print(
                    f"{bb:9s} {lead:3d} h  weight-only minus {k:20s} {g['gap']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}]"
                    f"  n={len(inits)}"
                )
    inits = sorted(t.isoformat() for t in SWEEP_INITS)
    draws = block_draws(inits, rng, args.B)
    for bb in ("sfno", "aurora", "aifs"):
        ref = subset(load("ens", BACKBONES[bb], dirs=(SCORES,)), inits)
        for tau in (4, 12):
            d = load("ens", f"{bb}_ar1_t{tau}")
            for lead in LEADS:
                g = gap(
                    per_init(ref, lead, inits) - per_init(d, lead, inits), draws, len(inits)
                )  # > 0: AR(1) better
                result[bb].setdefault(f"ar1_t{tau}", {})[lead] = g
                print(
                    f"{bb:9s} {lead:3d} h  AR(1) tau={tau:2d} minus frozen {g['gap']:+.3f} "
                    f"[{g['lo']:+.3f}, {g['hi']:+.3f}]  n={len(inits)}"
                )
    out = ANALYSIS / "revision1" / "ic_vs_weight_bootstrap.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
