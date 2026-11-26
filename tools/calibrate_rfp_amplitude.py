"""Scale factor beta that gives random-field IC perturbations the IFS-EDA amplitude.

The random-field perturbation (RFP, Magnusson et al. 2009) of member m is the
difference of two ERA5 states drawn from other years in the same season
(ai_models_ensembles.e2s_data.rfp_pert). Raw differences carry roughly twice the
climatological variance, far more than an analysis uncertainty, so RFP runs use
amplitude * beta * (X_a - X_b). Following Magnusson et al. (2009), beta matches
the dry total energy of the RFP perturbations to that of the IFS-EDA
perturbations re-centred on their 50-member mean, both averaged over the same
inits and the same ten member draws the inference runs use:

    TE = sum_k dp_k <u'^2 + v'^2 + (cp/Tr) T'^2>  +  Rd Tr p_r <(p_s'/p_r)^2>

with <.> the cos(lat)-weighted global mean over the 13 model levels.
beta = sqrt(TE_EDA / TE_RFP). Per-channel RMS ratios are written alongside so
the variable balance of the two perturbation types can be compared.

Usage (CPU sbatch, ~30 min):
  python tools/calibrate_rfp_amplitude.py --inits 2023-01-03T00 ... --out <json>
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ai_models_ensembles.e2s_data import RFP_POOL, rfp_pert  # noqa: E402

IC_ZARR = "/capstor/store/cscs/swissai/ab016/IFS/ifs_analysis_perturbed_ic.zarr"
LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
CP, RD, TR, PR = 1004.0, 287.0, 270.0, 100000.0
CHANNELS_3D = [
    "u_component_of_wind",
    "v_component_of_wind",
    "temperature",
    "geopotential",
    "specific_humidity",
]
CHANNELS_2D = [
    "surface_pressure",
    "mean_sea_level_pressure",
    "2m_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "total_column_water_vapour",
]
SEED, M = 42, 10


def layer_thickness(levels: list[int]) -> dict[int, float]:
    """Pressure thickness (Pa) of the layer each level represents."""
    lv = sorted(levels)
    edges = [lv[0] / 2.0] + [(a + b) / 2.0 for a, b in zip(lv[:-1], lv[1:])] + [1013.25]
    return {p: (edges[i + 1] - edges[i]) * 100.0 for i, p in enumerate(lv)}


def wmean(field: np.ndarray, w: np.ndarray) -> float:
    return float((field * w[:, None]).sum() / (w.sum() * field.shape[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inits", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tr", type=float, default=TR, help="reference temperature (K)")
    ap.add_argument("--pr", type=float, default=PR, help="reference pressure (Pa)")
    ap.add_argument(
        "--ln-ps",
        action="store_true",
        help="ECMWF form R_d T_r p_r <(ln p_s)'^2>, (ln p_s)' ~ p_s'/mean p_s, instead of (p_s'/p_r)^2",
    )
    args = ap.parse_args()

    ic = xr.open_zarr(IC_ZARR)
    w = np.cos(np.deg2rad(ic["latitude"].values))
    dp = layer_thickness(LEVELS)
    n_ens = int(ic.sizes["ensemble"])
    idx = [(m * max(1, n_ens // M)) % n_ens for m in range(M)]

    ms_eda: dict[str, list[float]] = {}
    ms_rfp: dict[str, list[float]] = {}
    te_eda, te_rfp = [], []
    for s in args.inits:
        init = datetime.fromisoformat(s)
        t64 = np.datetime64(init, "ns")
        perts = [rfp_pert(init, m, SEED, 1.0, 1.0, RFP_POOL)[0] for m in range(M)]
        te_e = np.zeros(M)
        te_r = np.zeros(M)
        chans = [(v, lv) for v in CHANNELS_3D for lv in LEVELS] + [(v, None) for v in CHANNELS_2D]
        for var, lv in chans:
            da = ic[var] if lv is None else ic[var].sel(level=lv)
            ens = da.sel(init_time=t64).values.astype(np.float64)
            e = ens[idx] - ens.mean(axis=0)
            r = np.stack([p(t64, var, lv) for p in perts])
            key = var if lv is None else f"{var}_{lv}"
            ms_e = np.array([wmean(x**2, w) for x in e])
            ms_r = np.array([wmean(x**2, w) for x in r])
            ms_eda.setdefault(key, []).append(float(ms_e.mean()))
            ms_rfp.setdefault(key, []).append(float(ms_r.mean()))
            if var in ("u_component_of_wind", "v_component_of_wind"):
                te_e += dp[lv] * ms_e
                te_r += dp[lv] * ms_r
            elif var == "temperature":
                te_e += dp[lv] * (CP / args.tr) * ms_e
                te_r += dp[lv] * (CP / args.tr) * ms_r
            elif var == "surface_pressure" and args.ln_ps:
                psbar = ens.mean(axis=0)
                te_e += RD * args.tr * args.pr * np.array([wmean((x / psbar) ** 2, w) for x in e])
                te_r += RD * args.tr * args.pr * np.array([wmean((x / psbar) ** 2, w) for x in r])
            elif var == "surface_pressure":
                te_e += RD * args.tr * args.pr * ms_e / args.pr**2
                te_r += RD * args.tr * args.pr * ms_r / args.pr**2
        te_eda.append(float(te_e.mean()))
        te_rfp.append(float(te_r.mean()))
        print(
            f"{s}: TE_eda={te_eda[-1]:.4g} TE_rfp={te_rfp[-1]:.4g} "
            f"beta_init={np.sqrt(te_eda[-1] / te_rfp[-1]):.4f}",
            flush=True,
        )

    beta = float(np.sqrt(np.mean(te_eda) / np.mean(te_rfp)))
    ratios = {k: float(np.sqrt(np.mean(ms_eda[k]) / np.mean(ms_rfp[k]))) for k in ms_eda}
    out = {
        "beta_total_energy": beta,
        "beta_median_channel": float(np.median(list(ratios.values()))),
        "per_channel_rms_ratio_eda_over_rfp": ratios,
        "te_eda_mean": float(np.mean(te_eda)),
        "te_rfp_mean": float(np.mean(te_rfp)),
        "inits": args.inits,
        "members": M,
        "seed": SEED,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(
        f"beta (total energy) = {beta:.5f}; median channel ratio = "
        f"{out['beta_median_channel']:.5f} -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
