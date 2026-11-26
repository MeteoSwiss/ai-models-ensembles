#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Revision-1 inference arms (2026-11): tuned IC-only perturbations and AR(1)
# weight noise, one sbatch per init (process isolation, as for the refresh
# runs in tools/submit_p6c_reseed.sh).
#
# Arms (weight noise off unless stated):
#   ic_only      IFS-ENS perturbed analyses used unchanged (ablation grid; production runs exist).
#   ic_rc_a<A>   IFS-ENS perturbation re-centred on the ERA5 analysis
#                (pf_m - mean_50), scaled by amplitude A.
#   ic_rfp_a<A>  random-field perturbation (Magnusson et al. 2009): A * beta *
#                (X_a - X_b) of two random same-season ERA5 states, beta from
#                tools/calibrate_rfp_amplitude.py (IC_RFP_BETA env).
#   ar1_t<TAU>   weight noise on the production tensor group following an AR(1)
#                process with decorrelation time TAU steps, sigma budget-matched
#                to the frozen production sigma at T=40 steps (240 h).
#
# Writes $STORE/baselines/<model>_<arm>/<init_tag>/forecast.zarr, 10 members,
# 240 h, seed 42, the production output variables/levels.
#
# Usage: bash tools/submit_revision_runs.sh <sfno|aurora|aifs|graphcast> <arm> [ablation|sweep|full]
#   ablation (default) = the 4 ablation inits (00 UTC on 2023-05-15, 2023-08-15, 2024-02-15, 2024-11-15; the
#   selection grid of the weight-noise ablation, IC from inputs/ifs_analysis_perturbed_ic_ablation.zarr);
#   sweep = the 16-init subset (00 UTC day 3 and 12 UTC day 6 of each production month block; an
#   earlier selection grid, not in the paper); full = all 112 production inits.
#   MAX_CONCURRENT env (default 30) caps concurrent+pending rev1_<model>_ inference jobs; a
#   larger pending pool gives the backfill scheduler more candidates.
#   DRY_RUN=1 prints the jobs only.
#   ONLY_INIT=<YYYYMMDD_HHMM> restricts the run to one init.
#   TIME_OVERRIDE=<HH:MM:SS> replaces the per-model wall time (first AIFS run of an uncached CDS date).
# ---------------------------------------------------------------------------
set -uo pipefail

MODEL="${1:?usage: submit_revision_runs.sh <sfno|aurora|aifs|graphcast> <arm> [ablation|sweep|full]}"
ARM="${2:?arm: ic_only | ic_rc_a<A> | ic_rfp_a<A> | ar1_t<TAU>}"
MODE="${3:-ablation}"
MAX_CONCURRENT="${MAX_CONCURRENT:-30}"
DRY_RUN="${DRY_RUN:-0}"

STORE=${AIENS_STORE:-/capstor/store/cscs/mch/s83/sadamov/ai-models-ensembles}
SRC_DIR=${AIENS_REPO:-/users/sadamov/pyprojects/ai-models-ensembles}
LOG_DIR=$STORE/baseline_logs
WORKDIR=/workspace/ai-models-ensembles
PARTITION="${PARTITION:-auto}"
IC_ZARR=/capstor/store/cscs/swissai/ab016/IFS/ifs_analysis_perturbed_ic.zarr
[[ "$MODE" == ablation ]] && IC_ZARR=$STORE/inputs/ifs_analysis_perturbed_ic_ablation.zarr
WB2_DIR=/capstor/store/cscs/swissai/weatherbench
BETA_JSON=$STORE/analysis/revision1/rfp_beta.json
SCRATCH_CACHE=${AIENS_SCRATCH:-/iopsstor/scratch/cscs/$USER}/e2s_cache
PY=/capstor/store/cscs/mch/s83/sadamov/venvs/ai-models-ensembles/bin/python

# Production recipe per backbone: weight-noise CLI flags, frozen sigma, refresh
# env prefix and extra fresh-hook settings (verbatim from the production and
# p6c_reseed launches). TIME is ~1.5x the longest run seen on 2026-11-24 (SFNO
# 9.9, AIFS 12.7, Aurora 12.6, GraphCast 18.0 min; GraphCast random-field full-grid runs up to 25.4 min on
# 2026-11-25, so 35): short limits backfill sooner.
case "$MODEL" in
  sfno)      MODEL_ID=sfno; DSRC=arco; TIME=00:15:00; E2S_CACHE=$SCRATCH_CACHE; NEED_SSL=0
             SIGMA_F=0.25; FRESH=SFNO; FRESH_EXTRA="SFNO_FRESH_MODE_CUT=10"; FRESH_CLI="--coarse-mode-cut 10" ;;
  aurora)    MODEL_ID=aurora; DSRC=arco; TIME=00:20:00; E2S_CACHE=$SCRATCH_CACHE; NEED_SSL=0
             SIGMA_F=0.025; FRESH=AURORA; FRESH_EXTRA=""; FRESH_CLI="" ;;
  aifs)      MODEL_ID=aifs; DSRC=cds; TIME=00:20:00; E2S_CACHE=$STORE/e2s_cache_backup; NEED_SSL=1
             SIGMA_F=0.0275; FRESH=AIFS; FRESH_EXTRA=""; FRESH_CLI="" ;;
  graphcast) MODEL_ID=graphcast_operational; DSRC=arco; TIME=00:35:00; E2S_CACHE=$SCRATCH_CACHE; NEED_SSL=1
             SIGMA_F=0.01; FRESH=GRAPHCAST; FRESH_EXTRA=""; FRESH_CLI="" ;;
  *) echo "unknown model '$MODEL'"; exit 1 ;;
esac
TIME="${TIME_OVERRIDE:-$TIME}"   # e.g. a first run that has to fetch uncached CDS inputs

case "$ARM" in
  ic_only)
    # unchanged IFS-ENS perturbed analyses, no weight noise (as the production *_ic_only runs)
    RUN_ENV=""
    RUN_CLI="--weight-magnitude 0 --ic-zarr ${IC_ZARR}" ;;
  ic_rc_a*)
    AMP="${ARM#ic_rc_a}"
    RUN_ENV="IC_METHOD=eda_recentred IC_AMPLITUDE=${AMP}"
    RUN_CLI="--weight-magnitude 0 --ic-zarr ${IC_ZARR}" ;;
  ic_rfp_a*)
    AMP="${ARM#ic_rfp_a}"
    [[ -f "$BETA_JSON" ]] || { echo "missing $BETA_JSON (run tools/calibrate_rfp_amplitude.py)"; exit 1; }
    BETA=$($PY -c "import json;print(json.load(open('$BETA_JSON'))['beta_total_energy'])")
    RUN_ENV="IC_METHOD=rfp IC_AMPLITUDE=${AMP} IC_RFP_BETA=${BETA}"
    RUN_CLI="--weight-magnitude 0" ;;
  ar1_t*)
    TAU="${ARM#ar1_t}"
    [[ "$MODEL" == "graphcast" ]] && { echo "AR(1) runs cover sfno/aurora/aifs only"; exit 1; }
    SIGMA_AR=$($PY -c "
import math
T, tau, s = 40, float('$TAU'), float('$SIGMA_F')
phi = math.exp(-1 / tau)
var = T + 2 * sum((T - k) * phi**k for k in range(1, T))
print(f'{s * T / math.sqrt(var):.6g}')")
    RUN_ENV="${FRESH}_FRESH=1 ${FRESH}_FRESH_SIGMA=${SIGMA_AR} ${FRESH}_FRESH_REFRESH_EVERY=1 ${FRESH}_FRESH_AR1_TAU=${TAU} ${FRESH_EXTRA}"
    RUN_CLI="--weight-magnitude 0 ${FRESH_CLI}" ;;
  *) echo "unknown arm '$ARM'"; exit 1 ;;
esac

CONTAINER="$STORE/${MODEL}.sqsh"
[[ -f "$CONTAINER" ]] || { echo "container $CONTAINER not found"; exit 1; }
mkdir -p "$LOG_DIR" "$E2S_CACHE"
MOUNTS="${SRC_DIR}:${WORKDIR},${SRC_DIR}/ai_models_ensembles:/usr/local/lib/python3.12/dist-packages/ai_models_ensembles,${STORE}:${STORE},${E2S_CACHE}:/workspace/.cache/earth2studio"
MOUNTS+=",$(dirname "$IC_ZARR"):$(dirname "$IC_ZARR"),${WB2_DIR}:${WB2_DIR}"
for rc in ~/.cdsapirc ~/.ecmwfapirc; do
    [[ -f "$rc" ]] && MOUNTS+=",${rc}:${rc},${rc}:/root/$(basename "$rc")"
done

LEAD_HOURS=240; NUM_MEMBERS=10; SEED=42; OUTPUT_LEVELS="500,850"
OUTPUT_VARS="10m_u_component_of_wind,10m_v_component_of_wind,2m_temperature,geopotential,mean_sea_level_pressure,specific_humidity,temperature,u_component_of_wind,v_component_of_wind"

INITS=()
[[ "$MODE" == ablation ]] && INITS=(2023-05-15T00:00 2023-08-15T00:00 2024-02-15T00:00 2024-11-15T00:00)
[[ "$MODE" == ablation ]] || for ws in 2023-01-02 2023-04-02 2023-07-02 2023-10-02 2024-01-02 2024-04-02 2024-07-02 2024-10-02; do
    for off in 0 1 2 3 4 5 6; do
        d=$(date -d "${ws} + ${off} days" +%Y-%m-%d)
        for hh in "00:00" "12:00"; do
            if [[ "$MODE" == "full" ]] || [[ "$off" == 1 && "$hh" == "00:00" ]] || [[ "$off" == 4 && "$hh" == "12:00" ]]; then
                INITS+=("${d}T${hh}")
            fi
        done
    done
done

# Partition: $PARTITION, or "auto" (default) = whichever of normal / preemptable the scheduler expects
# to start this job first (sbatch --test-only, which counts the jobs already pending). The normal
# partition's QOS caps all users together at 350 nodes; preemptable has no such cap and is only
# preempted by the staff-only highprio partition; it is then requeued only with --requeue (docs.cscs.ch/
# clusters/clariden), so preemptable jobs get it and restart from scratch (inference has no resume logic).
pick_partition() {
    if [[ "$PARTITION" != auto ]]; then echo "$PARTITION"; return; fi
    local best=normal best_t="" p t
    for p in normal preemptable; do
        t=$(SLURM_TIME_FORMAT=%s sbatch --test-only --account="${AIENS_ACCOUNT:-ab016}" --partition=$p --nodes=1 \
            --ntasks=1 --cpus-per-task=32 --mem=800G --gres=gpu:4 --time=$TIME --wrap=true 2>&1 | grep -o "start at [0-9]*" | awk '{print $3}')
        if [[ -n "$t" && ( -z "$best_t" || "$t" -lt "$best_t" ) ]]; then best=$p; best_t=$t; fi
    done
    echo "$best"
}

SSL_EXPORT=""
[[ "$NEED_SSL" == "1" ]] && SSL_EXPORT='export SSL_CERT_FILE=$(python -c "import certifi;print(certifi.where())" 2>/dev/null || true); '
SWEEP="find /dev/shm -maxdepth 1 \( -name 'sem.mp-*' -o -name 'sem.pym-*' -o -name 'sem.tmp.*' \) -delete 2>/dev/null || true"

EXP="${MODEL}_${ARM}"
echo "$EXP: ${#INITS[@]} inits, env: ${RUN_ENV}, cli: ${RUN_CLI}"
count=0
for init_time in "${INITS[@]}"; do
    init_tag="${init_time%%T*}"; init_tag="${init_tag//-/}_${init_time##*T}"; init_tag="${init_tag//:/}"
    [[ -n "${ONLY_INIT:-}" && "$init_tag" != "$ONLY_INIT" ]] && continue
    out_dir="$STORE/baselines/${EXP}/${init_tag}"; out_zarr="$out_dir/forecast.zarr"
    job_tag="rev1_${EXP}_${init_tag}"
    skip_reason() {
        if [[ -d "$out_zarr" ]]; then echo exists; return; fi
        if squeue --me -h -o "%j" 2>/dev/null | grep -qx "$job_tag"; then echo queued; return; fi
    }
    why=$(skip_reason); if [[ -n "$why" ]]; then echo "SKIP $job_tag ($why)"; continue; fi
    if [[ "$DRY_RUN" == "1" ]]; then echo "DRY $job_tag"; count=$((count + 1)); continue; fi
    [[ -d "$out_dir/_e2s_work" ]] && rm -rf "$out_dir/_e2s_work"
    mkdir -p "$out_dir"
    WRAP="${SWEEP}; ${SSL_EXPORT}${RUN_ENV} \
            python -m ai_models_ensembles.cli infer --model $MODEL_ID --init '${init_time}' \
            --lead-hours $LEAD_HOURS --members $NUM_MEMBERS ${RUN_CLI} \
            --data-source $DSRC --output-levels '$OUTPUT_LEVELS' --output-vars '$OUTPUT_VARS' \
            --seed $SEED --output '${out_zarr}'; STATUS=\$?; ${SWEEP}; exit \$STATUS"
    while [[ $(squeue --me -h -o "%j" 2>/dev/null | grep -cE '^rev1_(sfno|aurora|aifs|graphcast)_') -ge $MAX_CONCURRENT ]]; do sleep 60; done
    # Another submitter may have taken this init while we waited for a slot: check again.
    why=$(skip_reason); if [[ -n "$why" ]]; then echo "SKIP $job_tag ($why, after the slot wait)"; continue; fi
    part=$(pick_partition); requeue=""; [[ "$part" == preemptable ]] && requeue="--requeue"
    jobid=$(sbatch --parsable \
        --job-name="$job_tag" --partition="$part" $requeue --account="${AIENS_ACCOUNT:-ab016}" \
        --nodes=1 --ntasks=1 --cpus-per-task=32 --mem=800G --gres=gpu:4 --time=$TIME \
        --output="$LOG_DIR/${job_tag}_%j.out" --error="$LOG_DIR/${job_tag}_%j.err" \
        --container-image="$CONTAINER" --container-mounts="$MOUNTS" --container-workdir="$WORKDIR" \
        --wrap="$WRAP")
    echo "  $job_tag -> $jobid ($part)"
    count=$((count + 1))
done
echo "Submitted $count ${EXP} jobs (MODE=$MODE, <=${MAX_CONCURRENT} concurrent rev1_ jobs)."
