Revision 1: IC amplitude and AR(1) decorrelation time selected on the 4 ablation inits (as sigma), selected settings on the 112 production inits; results.

# Revision 1: selection on the ablation grid

## Design
- Grid and criterion as for sigma: 4 ablation inits (2023-05-15, 2023-08-15, 2024-02-15, 2024-11-15, 00 UTC),
  10 members, 240 h, best variable-mean CRPSS at 240 h (`tools/select_on_ablation_grid.py` ->
  `analysis/revision1/ablation_best.json`). Arms: unchanged IFS-ENS IC-only, re-centred IFS-ENS and random field
  at amplitude 1/2/4, AR(1) tau = 4 and 12 steps (SFNO, Aurora, AIFS). Scores `analysis/revision1/scores_ablation/`.
- IFS-ENS perturbed analyses of the ablation dates: `$STORE/inputs/ifs_analysis_perturbed_ic_ablation.zarr`
  (`tools/fetch_ic_ablation_dates.py`, MARS type=pf; all 13 levels are archived for these dates, so no 150/600 hPa
  fill). earthkit's cache db keeps counting GRIBs the downloader deletes; clear rows of missing files before a
  rerun, or every third request evicts the file just downloaded.
- Selected for every backbone: re-centred alpha = 2, random field alpha = 1, tau = 12 steps (3 days). The earlier
  16-init sweep (not in the paper) gave the same amplitudes except SFNO (re-centred 4, random field 2).

## Results (ablation grid, 240 h CRPSS)
- Weight-only / re-centred a2 / random field a1: AIFS 0.204 / 0.212 / 0.212; GraphCast 0.190 / 0.195 / 0.154;
  Aurora 0.151 / 0.106 / 0.103; SFNO 0.145 / 0.130 / 0.110.
- 6 h: re-centred a1 0.86-0.90, unchanged IFS-ENS 0.79-0.82, weight-only 0.85-0.90 (the unchanged-IC penalty is the
  IFS-ERA5 analysis offset).
- AR(1) tau = 1 day: 24 h spread/RMSE 1.00-1.04 (frozen 0.50-0.53), 24 h CRPSS +0.005..+0.020, 240 h CRPSS
  -0.023..-0.060, ensemble-mean RMSE +2-5 %. tau = 3 days better at 240 h for all three.

## Results (production grid, 112 inits)
- Weight-only leads every tuned IC arm at 240 h: re-centred by 0.006-0.031, random field by 0.011-0.040; paired
  block bootstrap (8 month blocks) excludes zero for 7 of 8 pairs (not GraphCast re-centred). The re-centred arms
  lead from 12 h to 36-48 h (0.008-0.021 at 24 h). IC arms: 24 h spread/RMSE 0.85-1.14, 240 h 0.86-0.93,
  SSR_sp(240 h) 0.36-0.66; weight-only 0.42-0.53 and 0.94-0.98.
- AR(1) tau = 3 days vs frozen: 24 h spread/RMSE 0.69-0.73 (0.49-0.53), 24 h CRPSS +0.001..+0.017; 240 h CRPSS
  SFNO +0.005 [-0.010, +0.020], Aurora -0.022 [-0.032, -0.013], AIFS -0.012 [-0.017, -0.006]; SSR_sp(240 h)
  Aurora 1.27 (frozen 1.46, refresh 1.26), AIFS 2.80 (2.51, 2.43), SFNO 0.81 (0.69, 0.85).

## Random-field beta
- Dry total-energy norm with the constants of Magnusson et al. (2009, eq. 1: T_r = 300 K, P_r = 800 hPa,
  (ln p_s)' term; `calibrate_rfp_amplitude.py --tr 300 --pr 80000 --ln-ps`) gives beta = 0.0830; the runs use
  0.0829 (270 K, 1000 hPa, (p_s'/p_r)^2 term). Both 0.083, as stated in appendix A.
