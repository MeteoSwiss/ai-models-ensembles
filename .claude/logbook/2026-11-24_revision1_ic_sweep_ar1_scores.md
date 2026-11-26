Revision 1 experiments: tuned IC-only arms (re-centred IFS-ENS, random fields), AR(1) weight noise, per-init scorer, calibration/member-bias/stability diagnostics, and the results.

# Revision 1: IC arms, AR(1) weight noise, diagnostics

> Superseded for the IC amplitude and the AR(1) decorrelation time: both are now selected on the 4 ablation
> inits, like sigma, and the 16-init sweep below is not in the paper. See
> `2026-11-26_revision1_ablation_grid_selection.md`. The code, diagnostics and the other results stand.

## Code
- `e2s_data.py`: `AdditivePerturbedSource` + `eda_recentred_pert` (IFS-ENS member 5m+1 minus 50-member
  mean, added to the ERA5 base analysis at both input times; the IC store keeps all 50 members in one
  chunk per (time, level), so the mean costs no extra read) and `rfp_pert` (Magnusson et al. 2009 random
  fields: two random 00/06/12/18 UTC ERA5 states, different years of 1990-2019, +-30 days of the init date,
  from the WB2 archive `weatherbench2_original`; seed mixes member and init hour). Gated by
  `IC_METHOD=eda_recentred|rfp`, `IC_AMPLITUDE`, `IC_RFP_BETA` in `e2s_inference._data_for_member`.
- The 2022-2025 WB2 stores are not usable as the random-field pool: the 2024-2025 store lacks
  surface_pressure and total_column_water_vapour, which would perturb different channel sets per member.
- AR(1) weight noise in the three refresh hooks: `<MODEL>_FRESH_AR1_TAU` (steps), xi_t = phi xi_{t-1} +
  sqrt(1-phi^2) eta_t; sigma budget-matched: sigma_frozen * T / sqrt(V_T(phi)), T = 40
  (factors 2.35 at tau = 4, 1.53 at tau = 12).
- `tools/compute_per_init_scores.py`: fair CRPS / ens-mean MSE / variance / per-member global means / KE /
  non-finite counts per (baseline, init, channel, lead). Reproduces `per_init_crps_production_v2.csv`
  exactly (rel. diff 0; IFS-ENS 1e-7). Aurora has 720 latitudes: truth is read on the native grid and
  subset per baseline.
- `tools/plot_headline_crpss_vs_lead_8way.py`: persistence no longer drawn by default (`--with-persistence`);
  values printed (6 h 0.26, 12 h -0.04, 240 h -0.88).
- Tables/figures: `ic_sweep_table.py` (CRPSS 6/24/120/240 h, spread/RMSE 24/240 h; writes
  `analysis/revision1/ic_sweep_best_alpha.json`), `ar1_refresh_table.py`, `plot_ic_vs_weight.py`,
  `plot_spread_rmse_vs_lead.py`, `member_bias_and_stability.py`; CIs `ic_vs_weight_bootstrap.py`.

## Runs (all 240 h, 10 members, seed 42)
- Sweep subset = 16 production inits (00 UTC day 3, 12 UTC day 6 of each month block).
- `<m>_ic_rc_a{1,2,4}`, `<m>_ic_rfp_a{1,2,4}` for aifs/graphcast/aurora/sfno; `<m>_ar1_t{4,12}` for
  sfno/aurora/aifs (`tools/submit_revision_runs.sh <model> <arm> sweep`). The best amplitude per method and
  backbone by 240 h CRPSS reruns on all 112 inits (`... full`).
- Random-field beta = 0.0829 (dry total energy match to the re-centred IFS-ENS perturbations, 16 inits x 10
  members; median channel RMS ratio 0.0833). `analysis/revision1/rfp_beta.json`.
- One sbatch per init (SFNO SIGSEGVs, exit -11, are intermittent; a failed init is simply resubmitted).
  Wall time per run at most 10/13/13/25 min (sfno/aifs/aurora/graphcast). On `preemptable` submit with
  `--requeue` (a preempted job is otherwise not requeued; inference has no resume and overwrites).
- A complete store has `"consolidated_metadata"` in the root `forecast.zarr/zarr.json` (written last by the
  merge); stores without it are partial and live under `<arm>/_archived/`.

## Findings
- Calibration (112 inits, 12-channel spread/RMSE): SPW 0.42-0.53 at 24 h, 0.94-0.98 at 240 h; TP 0.92-0.93
  and IFS-ENS 0.89 at 24 h. q850/q500 worst: SPW 0.27-0.43 at 24 h.
- Recurring member bias share of spatial-mean spread (24-360 h): aifs/graphcast/aurora 0.82-0.96, sfno
  0.35-0.56, AIFS-ENS 0.02-0.10, IFS-ENS 0.01-0.02; Atlas 0.95 -> 0.13 and FCN3 0.80 -> 0.28 (our runs seed
  every stochastic model with seed + member at every init, `_run_one_member`).
- Stability: no non-finite values in any member over 360 h; |global-mean MSL error| p95 at 360 h SPW
  0.4-2.6 hPa, TP 0.4-1.7, IFS-ENS 0.2; KE median 0.91-1.00 for SPW, p5 ~0.7 for Aurora/AIFS.
- Unchanged IFS-ENS IC-only (112 inits): CRPSS below weight-only at every lead to 240 h (GraphCast within the
  sampling uncertainty beyond 24 h); spread/RMSE 0.46-0.61 (24 h), 0.75-0.84 (240 h); 6 h CRPSS 0.06-0.11
  below weight-only.
- Re-centred amplitude 1 removes the 6 h penalty (6 h CRPSS 0.86-0.90 vs 0.85-0.90 weight-only): the penalty
  is the IFS-vs-ERA5 analysis offset. GraphCast re-centred alpha 1 is worse at 240 h than unchanged
  (0.110 vs 0.156): GraphCast_operational was fine-tuned on HRES 2016-2021 analyses.
- Selected amplitudes: re-centred IFS-ENS alpha 2 (SFNO 4), random field alpha 1 (SFNO 2).
- Tuned IC arms are the mirror image of weight noise: spread/RMSE 1.01-1.39 at 24 h (1.4-1.9 at 6 h),
  0.86-0.95 at 240 h (weight-only 0.42-0.53 / 0.94-0.98); spatial-mean SSR 0.36-0.66 at 240 h (no
  whole-field offset).
- CRPSS: re-centred beats weight-only between 12 and 36 h (AIFS, Aurora) / 48 h (GraphCast), by 0.008-0.021
  at 24 h; weight-only leads from 72 h for every backbone and both methods. 240 h gap 0.006-0.031 (re-centred)
  and 0.011-0.040 (random field). Paired 8-month-block bootstrap: zero excluded for 6 of 8 pairs, not for
  re-centred GraphCast and SFNO.
- Weight+IC vs weight-only: 0.005-0.022 lower at 24 h, within +-0.02 from 36 h on.
- AR(1) (16 inits): tau = 1 day -> 24 h spread/RMSE 1.00-1.04 (frozen 0.49-0.53), 24 h CRPSS +0.004..+0.019,
  240 h CRPSS -0.036..-0.054 and ensemble-mean RMSE +3-4 %; tau = 3 days -> 0.69-0.73, +0.001..+0.017 at
  24 h, 240 h SFNO +0.006 / AIFS -0.009 (both CIs include 0), Aurora -0.026. Spatial-mean SSR not repaired
  (Aurora 1.49 -> 1.29-1.32, AIFS 2.52 -> 2.83; SFNO 0.68 -> 0.74/0.78 vs refresh 0.83).
- SFNO refresh SIGK at 240 h on the fixed 1990-2019 channel scale (same pixels, seed 42, 112 inits):
  frozen 2.2 -> refresh -12.4 (`analysis/table_metrics_fixedscale/sigk_sfno_p6c_reseed_fixed_L240.csv`).
  The older 1.0 -> -13.2 used the truth-dependent standardisation and is superseded.

## Other corrections in the same release
- `tools/plot_refresh_ssr.py`: GraphCast all-weights refresh is in the figure by default
  (`--without-graphcast` = submitted version); 240 h spatial-mean SSR 3.20 -> 2.97, CRPSS 0.167 -> 0.150.
- Milton F3/F4 (`tools/milton/figures_milton.py`) and F8 (`tools/plot_milton_member_spread_maps.py`) saved at
  dpi 300; F9 uses the corrected IFS-ENS curve (all 10 members). Check embedded rasters on the PAGE with fitz
  `get_image_rects`; the Milton inputs default to purged scratch, run with `AIENS_SCRATCH=$STORE/analysis`.
- Overwriting a file on /capstor with shorter content left the old tail behind the new `%%EOF` (F8: 403 bytes,
  F9: 10); both cut at their first complete PDF. `figures/ens_anom/member_anomaly_qq_240h.pdf` and
  `member_shapiro_rate.pdf` carry 641/1757 such bytes (they load; not paper figures).
- Rival-validation caption: runner-ups are "the runner-up configurations", not "within +-0.02" (three are
  outside it at 240 h on the ablation grid). SIGK samples 128 pixels per init; VS uses 5000 pixel pairs.
