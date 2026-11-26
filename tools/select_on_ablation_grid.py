"""Select the IC amplitude and the AR(1) decorrelation time on the 4 ablation initialisations.

Same criterion and grid as the weight-noise sigma: best variable-mean CRPSS at 240 h over the 4 ablation
inits (2023-05-15, 2023-08-15, 2024-02-15, 2024-11-15, 00 UTC). Reads
analysis/revision1/scores_ablation/ens_<arm>.csv (compute_per_init_scores.py --inits ablation) and writes
analysis/revision1/ablation_best.json: {backbone: {"rc": A, "rfp": A, "ar1": TAU}}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import ANALYSIS  # noqa: E402
from revision_scores import SCORES_ABL, crpss, load  # noqa: E402

BACKBONES = ("aifs", "graphcast", "aurora", "sfno")
CHOICES = {"rc": ("ic_rc_a", (1, 2, 4)), "rfp": ("ic_rfp_a", (1, 2, 4)), "ar1": ("ar1_t", (4, 12))}


def main() -> None:
    best: dict[str, dict[str, int]] = {}
    for bb in BACKBONES:
        best[bb] = {}
        for key, (prefix, values) in CHOICES.items():
            if key == "ar1" and bb == "graphcast":
                continue
            scores = {
                v: crpss(load("ens", f"{bb}_{prefix}{v}", dirs=(SCORES_ABL,)), 240) for v in values
            }
            best[bb][key] = max(scores, key=scores.get)
            print(
                f"{bb:9s} {key:3s} "
                + "  ".join(f"{v}: {c:.3f}" for v, c in scores.items())
                + f"  -> {best[bb][key]}"
            )
    out = ANALYSIS / "revision1" / "ablation_best.json"
    out.write_text(json.dumps(best, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
