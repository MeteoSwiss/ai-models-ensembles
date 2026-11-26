"""Per-init ensemble scores and per-member diagnostics for any set of baselines.

One pass over the forecasts writes, per (baseline, init, variable, level, lead):
  ens_<baseline>.csv : fair CRPS, ensemble-mean MSE, ensemble variance (ddof=1),
                       member count, non-finite count, max |value| (stability)
  mem_<baseline>.csv : per-member cos(lat)-weighted global mean of every channel
                       and of the kinetic energy 0.5 (u^2 + v^2) at 500/850 hPa,
                       with the ERA5 value in the same row
All spatial means are cos(lat)-weighted and NaN-aware (IFS-ENS archive gaps);
the CRPS estimator, weights and ERA5 truth are those of
tools/compute_per_init_crps.py, so averaging `crps` over inits reproduces the
published CRPSS numerators. RMSE = sqrt(mean_init mse) and spread =
sqrt(mean_init var * (M+1)/M) give the spread-error curves; the per-member means
give the per-member bias and the global-mean drift of each member.

The ERA5 truth for one valid time is read once and shared by all baselines.

Usage (CPU sbatch):
  python tools/compute_per_init_scores.py --baselines aifs_perturbed aifsens ... \
      --leads 6 12 24 ... --inits all|sweep|ablation --out-dir $STORE/analysis/revision1/scores
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import xarray as xr

from _env import IFS_ENS, STORE
from compute_per_init_crps import (
    INIT_DATES,
    TRUTH_SRC,
    VARS,
    cos_lat_weights,
    gini_spread_term,
    nan_fair_crps_pixel,
    weighted_spatial_mean,
)

sys.stdout.reconfigure(line_buffering=True)

IFS_ENS_MEMBERS = list(range(0, 50, 5))
SWEEP_INITS = [
    datetime(y, m, d, h) for y in (2023, 2024) for m in (1, 4, 7, 10) for d, h in ((3, 0), (6, 12))
]
# The 4 initialisations of the weight-noise ablation (its selection grid); the production picks were run
# there by the ablation itself, so at these inits they are read from the ablation tree.
ABLATION_INITS = [
    datetime(2023, 5, 15),
    datetime(2023, 8, 15),
    datetime(2024, 2, 15),
    datetime(2024, 11, 15),
]
ABLATION_PICKS = {
    "aurora_encoder": "phase2b/aurora/{d}/mag_0.025_layer_encoder",
    "graphcast_all": "phase1/graphcast_operational/{d}/mag_0.01_layer_all",
    "sfno_modes10": "phase3/sfno/{d}/mag_0.25_modes10",
    "aifs_perturbed": "phase2/aifs/{d}/mag_0.027500_layer_decoder",
}


def baseline_path(name: str) -> str:
    return str(IFS_ENS) if name == "ifs_ens" else f"{STORE}/baselines/{name}"


def open_forecast(name: str, init: datetime, consolidated: xr.Dataset | None):
    if consolidated is not None:
        try:
            fc = consolidated.sel(init_time=np.datetime64(init, "ns"))
        except KeyError:
            return None
        return fc.isel(ensemble=IFS_ENS_MEMBERS)
    zp = Path(baseline_path(name)) / f"{init:%Y%m%d_%H%M}" / "forecast.zarr"
    if name in ABLATION_PICKS and init in ABLATION_INITS:
        zp = (
            Path(STORE)
            / "ablation"
            / ABLATION_PICKS[name].format(d=f"{init:%Y%m%d}")
            / "forecast.zarr"
        )
    if not zp.is_dir():
        return None
    for consolidated in (
        True,
        False,
    ):  # one ablation store was written without consolidated metadata
        try:
            return xr.open_zarr(zp, consolidated=consolidated, chunks={})
        except Exception as e:  # noqa: BLE001
            err = e
    print(f"  SKIP {name} {init:%Y%m%d_%H%M}: open failed {err}", flush=True)
    return None


def load_truth(valid: datetime) -> dict:
    """ERA5 truth of every channel at one valid time, on the native 721 x 1440 grid."""
    ds = xr.open_zarr(TRUTH_SRC[valid.year], consolidated=True, decode_timedelta=True)
    out = {}
    t = np.datetime64(valid, "ns")
    for var in sorted({v for v, _ in VARS}):
        levels = sorted({lv for v, lv in VARS if v == var and lv is not None})
        da = ds[var].sel(time=t)
        if levels:
            da = da.sel(level=levels)
        da = da.load()
        if levels:
            for lv in levels:
                out[(var, lv)] = da.sel(level=lv)
        else:
            out[(var, None)] = da
    return out


def truth_on(truth: dict, flat: np.ndarray, flon: np.ndarray) -> dict:
    """Subset the truth to a forecast grid (Aurora drops the south-pole row)."""
    return {
        k: da.sel(latitude=flat, longitude=flon, method="nearest", tolerance=1e-6).values.astype(
            np.float64
        )
        for k, da in truth.items()
    }


def score_init(args: tuple) -> dict[str, tuple[list[str], list[str]]]:
    init, baselines, leads = args
    out: dict[str, tuple[list[str], list[str]]] = {b: ([], []) for b in baselines}
    consolidated = {
        b: (xr.open_zarr(IFS_ENS, consolidated=True, chunks={}) if b == "ifs_ens" else None)
        for b in baselines
    }
    fcs = {b: open_forecast(b, init, consolidated[b]) for b in baselines}
    for lead in leads:
        valid = init + timedelta(hours=lead)
        truth_native = None
        for b, fc in fcs.items():
            if fc is None:
                continue
            try:
                sub = fc.sel(lead_time=np.timedelta64(lead, "h"))
            except KeyError:
                continue
            if "init_time" in sub.dims:
                sub = sub.isel(init_time=0)
            flat, flon = sub["latitude"].values, sub["longitude"].values
            wlat = cos_lat_weights(flat)
            if truth_native is None:
                truth_native = load_truth(valid)
            truth = truth_on(truth_native, flat, flon)
            ens_rows, mem_rows = out[b]
            uv = {}
            for var, level in VARS:
                da = sub[var] if level is None else sub[var].sel(level=level)
                x = da.values.astype(np.float64)  # (M, lat, lon)
                o = truth[(var, level)]
                finite = np.isfinite(x)
                n_bad = int((~finite).sum())
                if n_bad or b == "ifs_ens":
                    crps_pix = nan_fair_crps_pixel(x, o)
                    xm = np.nanmean(x, axis=0)
                    var_pix = np.nanvar(x, axis=0, ddof=1)
                    meff = int(np.nanmedian(finite.sum(axis=0)))
                else:
                    crps_pix = np.abs(x - o[None]).mean(axis=0) - gini_spread_term(x)
                    xm = x.mean(axis=0)
                    var_pix = x.var(axis=0, ddof=1)
                    meff = x.shape[0]
                crps = weighted_spatial_mean(crps_pix, wlat)
                mse = weighted_spatial_mean((xm - o) ** 2, wlat)
                var_e = weighted_spatial_mean(var_pix, wlat)
                max_abs = float(np.nanmax(np.abs(x))) if finite.any() else float("nan")
                lvl = "" if level is None else level
                ens_rows.append(
                    f"{b},{init.isoformat()},{var},{lvl},{lead},{crps:.8g},{mse:.8g},"
                    f"{var_e:.8g},{meff},{n_bad},{max_abs:.6g}"
                )
                phi_y = weighted_spatial_mean(o, wlat)
                for m in range(x.shape[0]):
                    phi = weighted_spatial_mean(x[m], wlat)
                    mem_rows.append(
                        f"{b},{init.isoformat()},{var},{lvl},{lead},{m},{phi:.8g},{phi_y:.8g}"
                    )
                if var in ("u_component_of_wind", "v_component_of_wind"):
                    uv[(var, level)] = (x, o)
            for level in (500, 850):
                if ("u_component_of_wind", level) not in uv:
                    continue
                xu, ou = uv[("u_component_of_wind", level)]
                xv, ov = uv[("v_component_of_wind", level)]
                ke_y = weighted_spatial_mean(0.5 * (ou**2 + ov**2), wlat)
                for m in range(xu.shape[0]):
                    ke = weighted_spatial_mean(0.5 * (xu[m] ** 2 + xv[m] ** 2), wlat)
                    mem_rows.append(
                        f"{b},{init.isoformat()},kinetic_energy,{level},{lead},{m},"
                        f"{ke:.8g},{ke_y:.8g}"
                    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", nargs="+", required=True)
    ap.add_argument("--leads", nargs="+", type=int, required=True)
    ap.add_argument("--inits", default="all", choices=["all", "sweep", "ablation"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit-inits", type=int, default=None)
    args = ap.parse_args()

    inits = {"all": INIT_DATES, "sweep": SWEEP_INITS, "ablation": ABLATION_INITS}[args.inits]
    if args.limit_inits:
        inits = inits[: args.limit_inits]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ens = {
        b: ["baseline,init,variable,level,lead,crps,mse,var,n_members,n_nonfinite,max_abs"]
        for b in args.baselines
    }
    mem = {
        b: ["baseline,init,variable,level,lead,member,spatial_mean,truth_spatial_mean"]
        for b in args.baselines
    }
    t0 = time.time()
    jobs = [(init, args.baselines, args.leads) for init in inits]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, res in enumerate(pool.map(score_init, jobs), 1):
            for b, (er, mr) in res.items():
                ens[b].extend(er)
                mem[b].extend(mr)
            print(f"  {i}/{len(jobs)} inits done ({time.time() - t0:.0f}s)", flush=True)
    for b in args.baselines:
        (out_dir / f"ens_{b}.csv").write_text("\n".join(ens[b]) + "\n")
        (out_dir / f"mem_{b}.csv").write_text("\n".join(mem[b]) + "\n")
        print(f"{b}: {len(ens[b]) - 1} ens rows, {len(mem[b]) - 1} member rows", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
