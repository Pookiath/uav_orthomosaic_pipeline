#!/bin/bash
# Slurm job script for the Nibi cluster.
#
#   ./run_ort.sh                        process every dataset under data/
#   ./run_ort.sh --dataset test30       process one dataset
#   ./run_ort.sh --set compose.target_gsd_cm=1.0
#   ./run_ort.sh --set matching.use_roma=true      RoMa on, 4 h instead of 2 h
#   ORT_TIME=6:00:00 ./run_ort.sh                  explicit wall clock
#   ORT_GPU=h100:1 ./run_ort.sh                    full card, MIG nodes down
#   ORT_ARRAY_MAX=4 ./run_ort.sh                   4 datasets at a time
#   ORT_GPU= ./run_ort.sh --only preflight         CPU only, no GPU requested
#
# Run it directly. It creates the log directory, then re-submits itself with
# sbatch, so no manual setup is needed before the first run.

#SBATCH --account=YOUR_ALLOCATION_ACCOUNT
#SBATCH --job-name=ort
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --mail-type=END,FAIL
# Fallback only. The normal path re-submits with an explicit --output, which
# overrides this line; %u expands to the user name but Slurm will not create
# the directory, so this only works once the user has run the script before.
#SBATCH --output=/project/YOUR_PROJECT_ID/ort/outputs/%u/logs/ort-%j.out

set -euo pipefail

ORT_ROOT=/project/YOUR_PROJECT_ID/ort
CODE_DIR="$ORT_ROOT/ort_pkg"

# run.yaml expands ${USER} for the per-user output directory, and config.py
# raises if the variable is missing, so guarantee it is set on both sides.
export USER="${USER:-$(id -un)}"

# -----------------------------------------------------------------------------
# Submission side: runs on the login node, not inside a job.
#
# Slurm resolves --output when the job is submitted and will not create the
# parent directory, so a job whose log directory is missing dies before it can
# report anything. Creating it here is what makes the pipeline usable without
# any prior setup.
# -----------------------------------------------------------------------------
if [ -z "${SLURM_JOB_ID:-}" ]; then
    umask 002
    LOGDIR="$ORT_ROOT/outputs/$USER/logs"
    mkdir -p "$LOGDIR"

    # Wall clock: RoMa refinement dominates the matching stage, so a run that
    # turns it back on needs roughly twice the budget. ORT_TIME overrides both.
    if [ -z "${ORT_TIME:-}" ]; then
        case " ${*:-} " in
            *use_roma=true*|*use_roma=True*|*use_roma=1*) ORT_TIME=4:00:00 ;;
            *)                                           ORT_TIME=2:00:00 ;;
        esac
    fi

    # GPU flavour. A MIG slice is enough for this pipeline and costs far less
    # allocation than a whole card, so it is the default. Slurm cannot fall back
    # from one GRES type to another, though: g30-g37 are the only MIG nodes on
    # Nibi, and while they sit in INVAL state a slice can never be satisfied and
    # the job queues forever. Check with
    #   sinfo -p gpubase_bygpu_b1 -N -o "%.10N %.8t" | grep -E "g3[0-7]"
    # and fall back by hand with ORT_GPU=h100:1 when they are unavailable.
    #
    # ORT_GPU= (explicitly empty) asks for no GPU at all, which routes the job
    # to the CPU partitions. Only matching needs a GPU; every other stage is
    # CPU-only, so "ORT_GPU= ort --only preflight" screens datasets without
    # touching the GPU queue. Note the "-" rather than ":-" below: an empty
    # value has to stay empty instead of falling back to the default.
    ORT_GPU="${ORT_GPU-nvidia_h100_80gb_hbm3_3g.40gb:1}"
    if [ -n "$ORT_GPU" ]; then
        GPU_ARGS=(--gpus-per-node="$ORT_GPU")
    else
        GPU_ARGS=()
    fi

    # Array concurrency. Short jobs backfill well, but letting thirty tasks
    # start at once would monopolise the few healthy GPU nodes.
    ORT_ARRAY_MAX="${ORT_ARRAY_MAX:-2}"

    echo "time     $ORT_TIME"
    echo "gpu      ${ORT_GPU:-none (CPU partitions)}"

    # No dataset given: submit one array task per dataset found under data/.
    # An array beats a loop here - the tasks run in parallel, each gets its own
    # wall-clock limit, and one dataset failing does not abort the others.
    if [[ "${*:-}" != *--dataset* ]]; then
        LIST="$LOGDIR/datasets-$(date +%Y%m%d-%H%M%S).txt"
        ( cd "$ORT_ROOT/data" && ls -d */ 2>/dev/null | tr -d / ) > "$LIST"
        N=$(wc -l < "$LIST")
        if [ "$N" -eq 0 ]; then
            echo "no dataset directory found under $ORT_ROOT/data" >&2
            rm -f "$LIST"
            exit 1
        fi
        echo "found $N dataset(s):"
        sed 's/^/  /' "$LIST"
        # The list is timestamped so that a second submission cannot rewrite the
        # file a still-queued array is going to read.
        echo "running at most $ORT_ARRAY_MAX at a time"
        exec sbatch --array=0-$((N - 1))%"$ORT_ARRAY_MAX" \
                    --time="$ORT_TIME" "${GPU_ARGS[@]}" \
                    --export=ALL,ORT_LIST="$LIST" \
                    --output="$LOGDIR/ort-%A_%a.out" "$0" "$@"
    fi

    exec sbatch --time="$ORT_TIME" "${GPU_ARGS[@]}" \
                --output="$LOGDIR/ort-%j.out" "$0" "$@"
fi

# -----------------------------------------------------------------------------
# Job side: runs on the compute node.
# -----------------------------------------------------------------------------
umask 002

module purge
source "$ORT_ROOT/load_ort.sh"       # modules, venv, COLMAP_BIN, TORCH_HOME
export PYTHONUNBUFFERED=1

# Array task: pick this task's dataset out of the snapshot taken at submission.
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    DATASET=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$ORT_LIST")
    echo "dataset  $DATASET  (array task $SLURM_ARRAY_TASK_ID)"
    set -- --dataset "$DATASET" "$@"
fi

echo "job      ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID} on $(hostname)"
echo "scratch  ${SLURM_TMPDIR:-unset}"
echo "python   $(which python)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
df -h "${SLURM_TMPDIR:-/tmp}" | tail -1

cd "$CODE_DIR"
status=0
python -m ort.run --config run.yaml "$@" || status=$?

echo "exit code $status"
echo "check efficiency with:  seff ${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
exit $status
