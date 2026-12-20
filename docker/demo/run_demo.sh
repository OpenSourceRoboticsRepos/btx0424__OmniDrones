#!/usr/bin/env bash
# OmniDrones replication demo (headless, self-terminating).
#
# Stage 1 (throughput, paper Table III): run scripts/train.py on Track (Hummingbird, PPO policy)
#   for THROUGHPUT_ITERS iterations at 1024, 2048 and 4096 parallel envs and average the
#   collector's rollout_fps (frames/s during rollout collection) over iterations 2..N.
# Stage 2 (RL baseline, paper Fig. 3a): train PPO on Hover (Hummingbird, direct rotor control,
#   4096 envs) for TRAIN_FRAMES frames and report train/stats.return (episode return).
#
# Pass criteria (fixed before running):
#   - Track @4096 envs >= 1e5 FPS (paper: "over 10^5 FPS", 732k on an RTX 4090)
#   - 4096/1024 FPS ratio >= 2.5 (near-linear scaling; paper 3.73)
#   - Hover PPO final train/stats.return (mean of last 3 reports) >= HOVER_MIN_RETURN (default 350; paper PPO curve ~420-440)
#
# Environment variables: THROUGHPUT_ITERS (default 12), ENV_COUNTS (default "1024 2048 4096"),
#   TRAIN_TASK (Hover), TRAIN_FRAMES (default 50000000; 0 skips stage 2), HOVER_MIN_RETURN (350),
#   OUT_DIR (default: a new temporary directory).
set -uo pipefail

REPO_DIR="${REPO_DIR:-/workspace/OmniDrones}"
PY="${ISAACSIM_PYTHON:-/isaac-sim/python.sh}"
THROUGHPUT_ITERS="${THROUGHPUT_ITERS:-12}"
ENV_COUNTS="${ENV_COUNTS:-1024 2048 4096}"
TRAIN_TASK="${TRAIN_TASK:-Hover}"
TRAIN_FRAMES="${TRAIN_FRAMES:-50000000}"
HOVER_MIN_RETURN="${HOVER_MIN_RETURN:-350}"
OUT_DIR="${OUT_DIR:-$(mktemp -d -t omnidrones_demo.XXXXXX)}"
mkdir -p "$OUT_DIR"
export WANDB_DIR="$OUT_DIR"
export WANDB_SILENT=true
echo "[demo] outputs in $OUT_DIR"

cd "$REPO_DIR/scripts" || exit 1
fail=0
declare -A FPS

for n in $ENV_COUNTS; do
    log="$OUT_DIR/track_${n}.log"
    echo "[demo] throughput: Track, $n envs, $THROUGHPUT_ITERS iterations"
    "$PY" train.py task=Track algo=ppo headless=true wandb.mode=offline \
        task.env.num_envs="$n" max_iters="$THROUGHPUT_ITERS" total_frames=-1 \
        hydra.run.dir="$OUT_DIR/hydra_track_$n" > "$log" 2>&1
    fps=$("$PY" "$REPO_DIR/docker/demo/parse_log.py" fps "$log")
    FPS[$n]="$fps"
    echo "[demo] Track $n envs: rollout FPS = $fps"
done

f1="${FPS[1024]:-0}"; f4="${FPS[4096]:-0}"
verdict=$("$PY" "$REPO_DIR/docker/demo/parse_log.py" check_fps "$f1" "$f4")
echo "[demo] throughput check: $verdict"
case "$verdict" in PASS*) ;; *) fail=1 ;; esac

if [ "$TRAIN_FRAMES" != "0" ]; then
    log="$OUT_DIR/train_${TRAIN_TASK}.log"
    echo "[demo] training: PPO on $TRAIN_TASK, 4096 envs, $TRAIN_FRAMES frames"
    start=$(date +%s)
    "$PY" train.py task="$TRAIN_TASK" algo=ppo headless=true wandb.mode=offline \
        task.env.num_envs=4096 total_frames="$TRAIN_FRAMES" \
        hydra.run.dir="$OUT_DIR/hydra_train" > "$log" 2>&1
    # train.py's final evaluate() (video rendering) crashes on Isaac Sim 4.1.0 after training has
    # finished (PhysX "setGlobalPose ... eENABLE_DIRECT_GPU_API"), so a non-zero code is expected.
    echo "[demo] training exit code $?, wall time $(( $(date +%s) - start )) s"
    ret=$("$PY" "$REPO_DIR/docker/demo/parse_log.py" curve "$log" 131072)
    echo "$ret"
    final=$("$PY" "$REPO_DIR/docker/demo/parse_log.py" final_return "$log")
    echo "[demo] $TRAIN_TASK PPO final train/stats.return (mean of last 3 reports) = $final (threshold $HOVER_MIN_RETURN)"
    if ! "$PY" -c "import sys; sys.exit(0 if float('$final') >= float('$HOVER_MIN_RETURN') else 1)"; then
        fail=1
    fi
fi

if [ "$fail" = 0 ]; then
    echo "[demo] RESULT: PASS"
else
    echo "[demo] RESULT: FAIL"
fi
exit "$fail"
