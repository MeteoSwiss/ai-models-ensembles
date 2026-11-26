# Experiments

What was run, why, and what came out of it. Paper: "Stochastically Perturbed Weights: Ensembles from
Deterministic Machine-Learning Weather Models" (Adamov, Fuhrer, Knutti, Schemm; submitted to AMS AIES,
preprint on arXiv physics.ao-ph). Where the data of each experiment lives: [DATA.md](DATA.md). How each
figure and table is made from it: [REPRODUCING.md](REPRODUCING.md).

## Method: SPW

Stochastically Perturbed Weights (SPW) turns a frozen deterministic checkpoint into an ensemble without
retraining. Each member gets multiplicative Gaussian noise on (a subset of) the weights,

    w' = w * (1 + sigma * xi),   xi ~ N(0, 1) i.i.d. per weight,

drawn once per member with seed `seed + member_id` (`seed = 42`), then the member is rolled out
autoregressively like the deterministic model. Optional initial-condition (IC) noise uses seed
`seed + member_id + 10000`. Normaliser statistics are never perturbed (SFNO `.npy` stats, AIFS
pre/post-processors, GraphCast config scalars). Implementation:
[ai_models_ensembles/e2s_perturbation.py](../ai_models_ensembles/e2s_perturbation.py) (checkpoint
perturbation, `_MODEL_LAYER_GROUPS`), the `*_fresh_perturbation.py` modules (noise redrawn during the
rollout, Phase 6) and [graphcast_coarse_perturbation.py](../ai_models_ensembles/graphcast_coarse_perturbation.py)
(Phase 3 GraphCast activation noise).

Backbones perturbed:

| Name in code | Model | Checkpoint tensors (audit `.claude/reference/checkpoint_perturbation_audit.md`) |
|---|---|---|
| `aurora` | Aurora 0.25 deg pretrained (Microsoft) | 644 float32 tensors: backbone 0:594, decoder 594:611, encoder 611:644 |
| `graphcast_operational` | GraphCast operational (DeepMind, JAX) | 264 NPZ params: g2m 0:36, m2g 36:66, m2m 66:264 |
| `sfno` | SFNO 73ch small (NVIDIA) | 87 tensors, 8 complex64 spectral filters (idx 0,10,...,70); groups encoder 3 / processor 80 / decoder 3 |
| `aifs` | AIFS single 1.1 (ECMWF) | 250 keys / 255 M params: encoder, processor, decoder |

Comparison models: AIFS-ENS 1.0, Atlas, FourCastNet 3 (all trained probabilistically from scratch) and
IFS-ENS (10 stratified members of the WB2 archive) as the physics reference.

## Grids

- Ablation: 4 inits (2023-05-15, 2023-08-15, 2024-02-15, 2024-11-15 00 UTC), 10 members, 0-240 h, pressure
  levels 500 + 850 hPa. Used to choose the recipe per backbone.
- Production: 112 inits (days 2-8 of Jan/Apr/Jul/Oct 2023-2024, 00/12 UTC), 10 members, 0-360 h (paper
  evaluates to 240 h). Disjoint from the ablation inits, so the production scores are out of sample.

## Ablation phases

| Phase | Store path | What is perturbed | Result |
|---|---|---|---|
| 1 | `ablation/phase1/` | all weights, sigma in {0.001, 0.003, 0.01, 0.03, 0.1} (+ unperturbed control) | spread grows with sigma; uniform noise also degrades extremes and injects small-scale noise. GraphCast pick: all @ 0.01 |
| 2 | `ablation/phase2/` | one layer group at `0.01 * sqrt(N_total / N_group)` (variance-matched to Phase 1 sigma = 0.01) | where you perturb matters. AIFS pick: decoder @ 0.0275 |
| 2b | `ablation/phase2b/` | finer sigma on the two best Phase 2 groups per model | Aurora pick: encoder @ 0.025 |
| 3 | `ablation/phase3/` | coarse scales only: SFNO spectral modes l < 10; Aurora U-Net bottleneck; GraphCast activation noise on the 42 coarsest mesh nodes | SFNO pick: modes10 @ 0.25 (the one model where scale-targeting beats layer-targeting) |
| 3b | `ablation/phase3b/` | alternative cut-offs (SFNO l < 20, Aurora enc_012, GraphCast 162/642 nodes) | under-dispersive, runner-up on FSS only |
| 4 | - | Fisher-information-weighted noise | deferred, not run |
| 5 | `baselines/*_ic`, `*_ic_only` | production picks + IFS-ENS perturbed analyses as ICs; IC-only arm | IC spread dominates days 0-3 and decays; weight spread carries the medium range (Tab. ic_decomp) |
| 6 | `ablation/phase3/sfno/*refresh*`, `ablation/phase6_family*`, `baselines/*_p6c_reseed` | noise redrawn every N steps instead of once per member | refresh helps only the under-dispersed SFNO; barely moves Aurora (1.56 -> 1.43) and AIFS (2.54 -> 2.50) spatial-mean SSR at 240 h |

Production picks (rerun on the 112-init grid as `baselines/<name>`):

| Experiment | Backbone | Recipe | Chosen in |
|---|---|---|---|
| `aurora_encoder` | Aurora | encoder group, sigma = 0.025 | Phase 2b |
| `graphcast_all` | GraphCast | all weights, sigma = 0.01 | Phase 1 |
| `sfno_modes10` | SFNO | spectral modes l < 10, sigma = 0.25 | Phase 3 |
| `aifs_perturbed` | AIFS | decoder group, sigma = 0.0275 | Phase 2 |

Selection rule: a multi-metric bundle applied the same way to every model (CRPSS at 240 h, SSR, SSIM, LSD,
FSS, ES/VS/SIGK; Tab. calibration = `figures/calibration_basis_table.tex`), not argmin CRPSS. GraphCast is
the one case where the bundle and argmin CRPSS disagree (Phase 1 all @ 0.01 preferred over Phase 2b
g2m @ 0.014, a CRPS gap inside the 4-init noise). Bold cells in the tables were decided at full precision,
before rounding. Background: `.claude/logbook/calibration_winners.md`.

Robustness checks behind the picks (all in the paper):

- Rival validation: the runner-up cells within about 0.02 CRPSS of each pick were rerun on the held-out
  production grid (`baselines/{aurora_enc_s044,graphcast_m2g,graphcast_g2m,sfno_enc_s054,sfno_enc_s035,aifs_all_s010}`,
  `figures/rival_validation_table.tex`).
- Second seed: the four picks rerun with seed 43 on the ablation grid (`ablation_seed43/`); winner margins move
  by at most 0.006, so cells within that band are treated as ties.
- Paired block bootstrap over the 8 seasonal weeks (`tools/block_bootstrap_crpss.py`): each of the four
  headline CRPSS gaps has the same sign in all 8 blocks (exact sign-test p = 0.0078).

## Metrics

All verification runs through SwissClim Evaluations (pinned commit, see [ENVIRONMENT.md](ENVIRONMENT.md))
against WeatherBench 2 ERA5 at 0.25 deg; variables 2t, msl, z/t/u/v/q at 500 and 850 hPa.

- CRPSS = 1 - CRPS / CRPS_clim, with a 1990-2019 ERA5 climatology (`tools/compute_climatology_1990_2019.py`,
  cached in `tools/data/crps_clim_eval_*.json`).
- SSR (spread-skill ratio) with the Fortin finite-ensemble factor, reported as spatial mean
  (`tools/spatial_mean_ssr.py`) and per pixel (`tools/per_pixel_ssr.py`).
- ES / VS / SIGK (energy, variogram, signature-kernel scores) on channels standardised by a fixed 1990-2019
  climatological scale (`tools/data/channel_scale_1990_2019.json`), which keeps them proper.
- LSD (log-spectral distance), SSIM, FSS, Wasserstein-1, bivariate histograms from the SwissClim modules.
- IFS-ENS has whole (init, lead) NaN slabs (~20%, msl ~30%). It is excluded from ES/VS/SIGK/W1; the
  IFS-ENS-valid common-sample CRPSS check changes the ranking by at most 0.0022.

## Milton case study

Hurricane Milton (October 2024), 14 inits 2024-10-02..08 00/12 UTC: TC tracks with TempestExtremes
(DetectNodes/StitchNodes) for SPW AIFS weight-only, weight+IC, IC-only, AIFS-ENS and IFS-ENS, verified against
the NHC best track (IBTrACS). Pipeline: [tools/milton/README.md](../tools/milton/README.md). The IFS-ENS
detection rate is 71% (a 14% figure seen in some notes was a double member-filter bug).

## Settled decisions (do not undo without a reason)

- Headline = weight-only SPW for four backbones; `aifs_perturbed_ic` is not added to the headline (IC lives in
  Phase 5 and Milton).
- Refresh clause `sigma_N <= 1.93` is correct (not 1.58; SFNO SSR CSVs in `$STORE/diagnostics/sfno_phase6_ssr/`).
- Geopotential is shown in m2 s-2, never converted to height.
- Aurora's spectral spikes are patch-grid harmonics amplified by the decoder group only; they are not "noise
  entering deeper".
- Phase 6 seeding: before 2026-07-10 the fresh hooks used `seed + step`, which collapsed draws across members
  and tensors and faked a "refresh pulls over-dispersed models to 1" result. Fixed with `_mix_seed`
  (splitmix64); all paper Phase 6 numbers come from the `_reseed` runs.

## Reproducibility

- Seeds as above; PyTorch runs use `cudnn.deterministic=True`, `benchmark=False`,
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- GraphCast (JAX/XLA) is not bit-reproducible run to run (GPU reductions are nondeterministic): two identical
  runs differ by ~0.02 K mean / 0.43 K max in 2t at 24 h, far below the ensemble spread. AIFS is not
  bit-reproducible on GPU either (found 2026-10-16).
- Release used for the paper: tag `v1.0.0` (= `69e3f9f`). Later commits only add post-submission material
  (talk figures, diagnostics, this handover).

## Revision 1 experiments (release v1.1.0)

- Inference: `tools/submit_revision_runs.sh <sfno|aurora|aifs|graphcast> <arm> [ablation|sweep|full]`, one job
  per init (`ONLY_INIT=<YYYYMMDD_HHMM>` for one), arms `ic_only`, `ic_rc_a<A>`, `ic_rfp_a<A>`, `ar1_t<TAU>`, on `normal` or `preemptable`, whichever `sbatch --test-only` expects to start first (`PARTITION=auto`;
  the normal partition's QOS caps all users together, preemptable has no cap; preemptable jobs get
  `--requeue`).
- IC arms, weight noise off (`IC_METHOD` env, `ai_models_ensembles/e2s_data.py`):
  `eda_recentred` adds `IC_AMPLITUDE * (IFS-ENS member 5m+1 - 50-member mean)` to the ERA5 analysis at both
  input times; `rfp` adds `IC_AMPLITUDE * IC_RFP_BETA * (X(t_a) - X(t_b))`, two random 00/06/12/18 UTC ERA5
  states from different years of 1990-2019 within +-30 days of the init date (WB2 archive), seeded by
  (member, init). `IC_RFP_BETA=0.0829` matches the dry total energy of the re-centred IFS-ENS
  perturbations (`tools/calibrate_rfp_amplitude.py`, `analysis/revision1/rfp_beta.json`; T_r = 270 K,
  surface term (p_s'/p_r)^2 with p_r = 1000 hPa). The paper (appendix A) states the norm with the constants
  of Magnusson et al. (2009), T_r = 300 K, p_r = 800 hPa and the (ln p_s)' term (`--tr 300 --pr 80000
  --ln-ps`): beta = 0.0830 (`rfp_beta_tr300_pr800_lnps.json`), the same 0.083 to the precision quoted.
- AR(1) weight noise (`<MODEL>_FRESH_AR1_TAU`, refresh hooks): tau = 4 and 12 steps, sigma =
  sigma_frozen * T / sqrt(V_T(phi)) with T = 40, SFNO/Aurora/AIFS.
- Selection, as for sigma: amplitudes 1, 2, 4 (re-centred, random field), tau 4 and 12 and the unchanged
  IFS-ENS IC-only arm on the 4 ablation inits (`ablation` mode, 240 h); `tools/select_on_ablation_grid.py`
  picks the best 240 h CRPSS per method and backbone -> `analysis/revision1/ablation_best.json`: re-centred
  amplitude 2, random-field amplitude 1, tau 12 for every backbone. The selected settings run on all 112
  inits (`full`). IFS-ENS ICs of the ablation dates: `inputs/ifs_analysis_perturbed_ic_ablation.zarr`
  (`tools/fetch_ic_ablation_dates.py`, MARS; `docs/DATA.md`). AIFS reads its ERA5 ICs from CDS: the first
  AIFS run of an uncached date needs `TIME_OVERRIDE=04:00:00` to fill the cache.
- Not in the paper: an earlier sweep of the same arms on 16 production inits (00 UTC day 3 and 12 UTC day 6
  of each month block; `sweep` mode, `analysis/revision1/scores_sweep/`, `ic_sweep_table.py --grid sweep`).
  Its runs share the `baselines/<arm>/` directories with the ablation and production inits.
- Scores: `tools/compute_per_init_scores.py` (fair CRPS, ensemble-mean MSE, variance, per-member global
  means, kinetic energy, non-finite counts; reproduces the published per-init CRPS exactly) ->
  `analysis/revision1/scores{,_ablation,_sweep}/` (`--inits all|ablation|sweep`). Figures/tables: `plot_spread_rmse_vs_lead.py`,
  `member_bias_and_stability.py`, `ic_sweep_table.py`, `ar1_refresh_table.py`, `plot_ic_vs_weight.py`,
  `ic_vs_weight_bootstrap.py` (block-bootstrap CIs of the quoted gaps; helpers in `revision_scores.py`). Headline figure without persistence: `plot_headline_crpss_vs_lead_8way.py`
  (`--with-persistence` restores the old curve).

## Known open issues (for the revision)

- Fixed in revision 1: the Whitaker et al. related-work sentence; the overstated "architecture
  excludes the weight-space refresh" claim (the GraphCast all-weights refresh, 3.20 -> 2.97, is now in the
  paper figure); the stale Milton F9 (IFS-ENS from 2 of 10 members); F3/F4/F8 now saved at 300 dpi; the
  Paper II items of the thesis `UPSTREAM_ISSUES.md` (rival-band wording, SFNO refresh SIGK on the fixed scale
  2.2 -> -12.4, citation wording, acronym table, WeatherBench~2 spelling).
- No cited source for sigma = 0.01-0.03; it is empirical (span of the Phase 1 winners).
- Code-level: `evaluate_ablation.sh` has no guard against evaluating with fewer than 4 inits present;
  `e2s_data.py` `MergedDataSource` silently falls back to CDS on `KeyError`.
