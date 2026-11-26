"""Shared aggregation of the per-init scores of tools/compute_per_init_scores.py.

All scores reproduce the paper's conventions:
  * CRPSS per (variable, level, lead) = 1 - mean_i CRPS / mean_i CRPS_clim over the
    same initialisations, with the per-init 1990-2019 WB2 probabilistic
    climatology (tools/data/crps_clim_eval_1990_2019_per_init.json); the 3D
    variables average their 500 and 850 hPa skill first, then the seven
    variables are averaged (headline_8way_table.py).
  * spread/RMSE = sqrt((M+1)/M mean_i var) / sqrt(mean_i mse), per channel, then
    averaged over the twelve channels.
  * spatial-mean SSR (SSR^sp of appendix B) from the per-member global means:
    sqrt(mean_i (M+1)/M var_m Phi_m) / sqrt(mean_i (mean_m Phi_m - Phi^y)^2),
    averaged over the twelve channels.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from _env import ANALYSIS

SCORES = ANALYSIS / "revision1" / "scores"
SCORES_SWEEP = ANALYSIS / "revision1" / "scores_sweep"
SCORES_ABL = ANALYSIS / "revision1" / "scores_ablation"
CLIM = Path(__file__).resolve().parent / "data" / "crps_clim_eval_1990_2019_per_init.json"
CLIM_ABLATION = Path(__file__).resolve().parent / "data" / "crps_clim_eval_ablation_1990_2019.json"
ABLATION_ISO = [
    "2023-05-15T00:00:00",
    "2023-08-15T00:00:00",
    "2024-02-15T00:00:00",
    "2024-11-15T00:00:00",
]
VARS_2D = ["2m_temperature", "mean_sea_level_pressure"]
VARS_3D = [
    "geopotential",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "specific_humidity",
]
_clim = None


def clim() -> dict:
    """Per-init climatology CRPS. For the 4 ablation inits only the 4-init mean is stored
    (crps_clim_eval_ablation_1990_2019.json, the denominator of the ablation tables); it is entered for
    each of them, which is exact for a CRPSS over all four together, the only way they are used."""
    global _clim
    if _clim is None:
        _clim = json.load(open(CLIM))
        abl = json.load(open(CLIM_ABLATION))
        for key, by_lead in abl.items():
            for lead, v in by_lead.items():
                _clim.setdefault(key, {}).setdefault(lead, {}).update({i: v for i in ABLATION_ISO})
    return _clim


def load(kind: str, name: str, dirs: tuple[Path, ...] = (SCORES_SWEEP, SCORES)) -> pd.DataFrame:
    """kind = 'ens' or 'mem'; the first directory holding the file wins."""
    for d in dirs:
        p = d / f"{kind}_{name}.csv"
        if p.exists():
            df = pd.read_csv(p)
            df["level"] = df["level"].fillna(-1).astype(int)
            return df
    raise FileNotFoundError(f"{kind}_{name}.csv")


def subset(df: pd.DataFrame, inits: list[str] | None) -> pd.DataFrame:
    return df if inits is None else df[df.init.isin(inits)]


def crpss(df: pd.DataFrame, lead: int) -> float:
    """Variable-mean CRPSS at one lead over the initialisations present in df."""
    c = clim()
    d = df[(df.lead == lead)].dropna(subset=["crps"])
    if d.empty:
        return float("nan")
    skills = {}
    for (var, lvl), g in d.groupby(["variable", "level"]):
        key = var if lvl == -1 else f"{var}_{lvl}"
        if key not in c:
            continue
        ref = [c[key][str(lead)].get(i) for i in g.init]
        ok = [r is not None for r in ref]
        num = g.crps[ok].mean()
        den = np.mean([r for r in ref if r is not None])
        skills[(var, lvl)] = 1.0 - num / den
    per_var = [skills[(v, -1)] for v in VARS_2D if (v, -1) in skills]
    for v in VARS_3D:
        lv = [skills[(v, p)] for p in (500, 850) if (v, p) in skills]
        if lv:
            per_var.append(float(np.mean(lv)))
    return float(np.mean(per_var)) if len(per_var) == 7 else float("nan")


def spread_rmse(df: pd.DataFrame, lead: int) -> float:
    """Twelve-channel mean of spread/RMSE (per-pixel spread, ensemble-mean RMSE)."""
    d = df[df.lead == lead].dropna(subset=["mse", "var"])
    if d.empty:
        return float("nan")
    g = d.groupby(["variable", "level"]).agg(
        mse=("mse", "mean"), var=("var", "mean"), m=("n_members", "max")
    )
    r = np.sqrt(g["var"] * (g.m + 1) / g.m) / np.sqrt(g.mse)
    return float(r.mean())


def ssr_spatial(mem: pd.DataFrame, lead: int) -> float:
    """Spatial-mean SSR from per-member global means, mean over the seven paper variables (levels 500 and
    850 averaged first), as the body-text values of Fig. tier1b."""
    d = mem[(mem.lead == lead) & (mem.variable != "kinetic_energy")].dropna(subset=["spatial_mean"])
    if d.empty:
        return float("nan")
    ssr = {}
    for (var, lvl), g in d.groupby(["variable", "level"]):
        per = g.groupby("init").agg(
            v=("spatial_mean", lambda x: x.var(ddof=1)),
            mu=("spatial_mean", "mean"),
            y=("truth_spatial_mean", "first"),
            m=("member", "nunique"),
        )
        spread2 = (per.v * (per.m + 1) / per.m).mean()
        err2 = ((per.mu - per.y) ** 2).mean()
        ssr[(var, lvl)] = np.sqrt(spread2 / err2)
    per_var = [ssr[(v, -1)] for v in VARS_2D if (v, -1) in ssr]
    for v in VARS_3D:
        lv = [ssr[(v, p)] for p in (500, 850) if (v, p) in ssr]
        if lv:
            per_var.append(float(np.mean(lv)))
    return float(np.mean(per_var)) if len(per_var) == 7 else float("nan")
