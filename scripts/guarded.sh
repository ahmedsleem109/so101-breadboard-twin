#!/usr/bin/env bash
# Run any project script under a CPU/GPU temperature guard.
#
# Why this exists: a 3000-iteration training run saturates both the GPU and
# (via warp kernel launches and the PPO update) several CPU cores for an hour
# or more. Measured on this Legion 5 at 4096 envs: GPU 87 C at 66 W, CPU Tctl
# 96.6 C -- above the k10temp critical threshold of 87.8 C. This wrapper caps
# that by duty-cycling the job instead of letting it cook the laptop.
#
# Mechanism: the job is launched with `setsid`, so it leads its own process
# group, and the guard signals the WHOLE GROUP. That matters because the job
# is really three processes (bash -> uv -> python); SIGSTOP on just the parent
# would leave python running. When any monitored temperature reaches the
# limit the group gets SIGSTOP, and it gets SIGCONT once everything has
# cooled to the resume threshold. SIGSTOP freezes the process without
# touching its CUDA context, so training continues exactly where it paused --
# no lost iterations, no checkpoint reload.
#
# Usage:
#   ./scripts/guarded.sh scripts/train.py HumanoidUnitree-Walk-Flat-G1 \
#       --env.scene.num-envs 2048
#   ./scripts/guarded.sh scripts/record.py --mode all
#
# Tunables (environment variables):
#   HU_TEMP_LIMIT   pause at or above this, deg C          (default 78)
#   HU_TEMP_RESUME  resume once everything is at or below   (default 72)
#   HU_TEMP_POLL    seconds between checks                  (default 5)
#   HU_TEMP_LOG     CSV log of the temperature trace        (default results/thermal.csv)
#   HU_CPU_THREADS  cap on CPU worker threads               (default 4)
#   HU_NICE         scheduling niceness for the job         (default 5)
#
# HU_CPU_THREADS and HU_NICE attack the heat at the source rather than
# reacting to it. On this machine CPU Tctl idles around 60-66 C, so a 78 C cap
# leaves only ~12 C of headroom and a job that pegs all 16 threads will spend
# much of its life paused. Holding torch/OpenMP to a few threads keeps the CPU
# cool enough to stay under the cap, and this workload is GPU-bound anyway --
# the CPU is launching warp kernels, not doing the arithmetic.
#
# The gap between LIMIT and RESUME is hysteresis: without it the job would be
# stopped and started several times a second at the threshold, which is both
# useless and hard on the scheduler.
set -uo pipefail

LIMIT="${HU_TEMP_LIMIT:-83}"  # breadboard-twin: user OK 83 (12-12); k10temp crit 87.8
CPU_THREADS="${HU_CPU_THREADS:-4}"
NICE="${HU_NICE:-5}"
RESUME="${HU_TEMP_RESUME:-77}"
POLL="${HU_TEMP_POLL:-5}"
HU_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG="${HU_TEMP_LOG:-$HU_ROOT/results/thermal.csv}"

if [[ $# -eq 0 ]]; then
  echo "usage: $0 <script.py> [args...]" >&2
  exit 2
fi

if (( RESUME >= LIMIT )); then
  echo "error: HU_TEMP_RESUME ($RESUME) must be below HU_TEMP_LIMIT ($LIMIT)" >&2
  exit 2
fi

mkdir -p "$(dirname "$LOG")"

# --- Sensor discovery ------------------------------------------------------
# hwmon numbering is not stable across boots, so find the devices by name:
#   k10temp      -> Tctl, the AMD control temperature the CPU boosts against
#   legion_hwmon -> the EC's own CPU / GPU readings
# Both are read, and the HIGHEST of the available readings is what the guard
# acts on, which is the conservative choice.
K10_INPUT=""
LEGION_CPU=""
LEGION_GPU=""
for d in /sys/class/hwmon/hwmon*; do
  name="$(cat "$d/name" 2>/dev/null || true)"
  case "$name" in
    k10temp)
      for lbl in "$d"/temp*_label; do
        [[ -e "$lbl" ]] || continue
        [[ "$(cat "$lbl")" == "Tctl" ]] && K10_INPUT="${lbl%_label}_input"
      done
      ;;
    legion_hwmon)
      for lbl in "$d"/temp*_label; do
        [[ -e "$lbl" ]] || continue
        case "$(cat "$lbl")" in
          "CPU Temperature") LEGION_CPU="${lbl%_label}_input" ;;
          "GPU Temperature") LEGION_GPU="${lbl%_label}_input" ;;
        esac
      done
      ;;
  esac
done

read_milli() {  # path -> whole degrees C, or nothing
  [[ -n "$1" && -r "$1" ]] || return 0
  local v; v="$(cat "$1" 2>/dev/null)" || return 0
  [[ "$v" =~ ^[0-9]+$ ]] || return 0
  echo $((v / 1000))
}

cpu_temp() {
  local best=0 t
  for src in "$K10_INPUT" "$LEGION_CPU"; do
    t="$(read_milli "$src")"
    [[ -n "$t" ]] && (( t > best )) && best=$t
  done
  echo "$best"
}

gpu_temp() {
  local best=0 t
  # nvidia-smi is authoritative for the die; the EC reading is a sanity check.
  t="$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')"
  [[ "$t" =~ ^[0-9]+$ ]] && (( t > best )) && best=$t
  t="$(read_milli "$LEGION_GPU")"
  [[ -n "$t" ]] && (( t > best )) && best=$t
  echo "$best"
}

if [[ -z "$K10_INPUT" && -z "$LEGION_CPU" ]]; then
  echo "error: no CPU temperature sensor found; refusing to run unguarded" >&2
  exit 1
fi

# --- Launch the job in its own process group -------------------------------
cd "$HU_ROOT"
# Thread caps must be exported before the job starts; torch and OpenMP read
# them once at import time.
export OMP_NUM_THREADS="$CPU_THREADS"
export MKL_NUM_THREADS="$CPU_THREADS"
export OPENBLAS_NUM_THREADS="$CPU_THREADS"
export TORCH_NUM_THREADS="$CPU_THREADS"

setsid nice -n "$NICE" "$HU_ROOT/run.sh" "$@" &
JOB=$!
# With setsid the child is its own group leader, so PGID == PID. Signals sent
# to -PGID reach bash, uv and python alike.
PGID=$JOB

PAUSED=0
PAUSED_SECONDS=0
PAUSE_EVENTS=0

cleanup() {
  # Never leave a suspended orphan behind: continue it first, then ask it to
  # exit. A stopped process ignores SIGTERM until it is resumed.
  if kill -0 "$JOB" 2>/dev/null; then
    kill -CONT "-$PGID" 2>/dev/null || true
    kill -TERM "-$PGID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "[guard] pid $JOB (process group $PGID)"
echo "[guard] pause at >= ${LIMIT} C, resume at <= ${RESUME} C, polling every ${POLL}s"
echo "[guard] sensors: cpu=${K10_INPUT:-$LEGION_CPU} gpu=nvidia-smi"
echo "[guard] cpu threads capped at ${CPU_THREADS}, niceness ${NICE}"
echo "[guard] temperature log: $LOG"
echo "timestamp,cpu_c,gpu_c,state" >> "$LOG"

while kill -0 "$JOB" 2>/dev/null; do
  CPU="$(cpu_temp)"
  GPU="$(gpu_temp)"
  HOT=$CPU; (( GPU > HOT )) && HOT=$GPU

  if (( PAUSED == 0 )) && (( HOT >= LIMIT )); then
    kill -STOP "-$PGID" 2>/dev/null || true
    PAUSED=1
    PAUSE_EVENTS=$((PAUSE_EVENTS + 1))
    echo "[guard] PAUSE  cpu=${CPU}C gpu=${GPU}C (limit ${LIMIT}C)"
  elif (( PAUSED == 1 )) && (( HOT <= RESUME )); then
    kill -CONT "-$PGID" 2>/dev/null || true
    PAUSED=0
    echo "[guard] RESUME cpu=${CPU}C gpu=${GPU}C (after ${PAUSED_SECONDS}s paused in total)"
  fi

  (( PAUSED == 1 )) && PAUSED_SECONDS=$((PAUSED_SECONDS + POLL))
  state=$([[ $PAUSED -eq 1 ]] && echo paused || echo running)
  echo "$(date +%s),$CPU,$GPU,$state" >> "$LOG"

  sleep "$POLL"
done

wait "$JOB"
STATUS=$?
trap - EXIT INT TERM
echo "[guard] job exited with status $STATUS"
echo "[guard] throttled ${PAUSE_EVENTS} times, ${PAUSED_SECONDS}s paused in total"
exit "$STATUS"
