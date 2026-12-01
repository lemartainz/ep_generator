#!/bin/bash
# Local parallel generation, for checks before a farm run (e.g. the closure of
# new weight surfaces with reweight/closure_targets.py).
#
#   ./run_local.sh <card> <total accepted events> <n processes> <tag>
#
# Writes $OUTDIR/events_<tag>_<k>.lund and $OUTDIR/gen_truth_<tag>_<k>.root,
# k = 1..n (OUTDIR defaults to local_runs/). Like worker.sh, each process gets
# its own copy of the card with num_events, gen_plots 0 and its own
# truth_ntuple file (parallel processes would otherwise write one file), and
# the macro is compiled once up front so the processes only load the library.
# Each process seeds TRandom3 from a TUUID, so the outputs are independent.
#
# ROOT must be the one runEventGenerator_cpp.so was built with (the base
# anaconda ROOT 6.28 here, not the ppbar env's 6.36): set ROOT_EXE to pick it.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

CARD="${1:?usage: run_local.sh <card> <total events> <n processes> <tag>}"
N_TOTAL="${2:?usage: run_local.sh <card> <total events> <n processes> <tag>}"
N_PROC="${3:?usage: run_local.sh <card> <total events> <n processes> <tag>}"
TAG="${4:?usage: run_local.sh <card> <total events> <n processes> <tag>}"
ROOT_EXE="${ROOT_EXE:-root}"
OUTDIR="${OUTDIR:-local_runs}"
# Always the 13.1 SDK: the shell usually sets SDKROOT to the default (newest)
# SDK, which the conda ROOT's clang cannot parse (duplicate RtypesCore.h /
# kBitsPerByte errors in rootcling). GEN_SDKROOT overrides it.
export SDKROOT="${GEN_SDKROOT:-/Library/Developer/CommandLineTools/SDKs/MacOSX13.1.sdk}"

[ -f "$CARD" ] || { echo "ERROR: card $CARD not found in $(pwd)" >&2; exit 1; }
PER=$(( (N_TOTAL + N_PROC - 1) / N_PROC ))
mkdir -p "$OUTDIR"
echo "Card $CARD: $N_PROC processes x $PER accepted events -> $OUTDIR/*_${TAG}_<k>.*"
echo "ROOT: $($ROOT_EXE-config --version 2>/dev/null || echo "$ROOT_EXE")"

"$ROOT_EXE" -l -b -q -e 'gSystem->Exit(gSystem->CompileMacro("runEventGenerator.cpp", "k") ? 0 : 1);' \
    || { echo "ERROR: could not compile runEventGenerator.cpp" >&2; exit 1; }

STEP=$(( PER / 100 )); [ "$STEP" -lt 1 ] && STEP=1     # each process reports every 1%
TOTAL=$(( PER * N_PROC ))
START=$(date +%s)
PIDS=()
for k in $(seq 1 "$N_PROC"); do
    C="$OUTDIR/card_${TAG}_${k}.txt"
    {
        grep -v '^[[:space:]]*\(truth_ntuple\|num_events\|gen_plots\|progress_every\)' "$CARD"
        echo
        echo "num_events: $PER"
        echo "gen_plots: 0"
        echo "progress_every: $STEP"
        echo "truth_ntuple: $OUTDIR/gen_truth_${TAG}_${k}.root"
    } > "$C"
    "$ROOT_EXE" -l -b -q "runEventGenerator.cpp+(\"$OUTDIR/events_${TAG}_${k}.lund\",\"$C\")" \
        > "$OUTDIR/log_${TAG}_${k}.txt" 2>&1 &
    PIDS+=($!)
done

# Live progress: the sum of every process's latest "Progress: n / m" line,
# redrawn in place on a terminal, a plain line every 30 s otherwise.
mmss() { printf "%d:%02d" $(( $1 / 60 )) $(( $1 % 60 )); }
LAST_PRINT=0
while :; do
    RUNNING=0
    for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && RUNNING=$(( RUNNING + 1 )); done
    DONE=0
    for k in $(seq 1 "$N_PROC"); do
        n=$(grep -o 'Progress: [0-9]*' "$OUTDIR/log_${TAG}_${k}.txt" 2>/dev/null | tail -1 | awk '{print $2}')
        DONE=$(( DONE + ${n:-0} ))
    done
    EL=$(( $(date +%s) - START ))
    if [ "$DONE" -gt 0 ] && [ "$EL" -gt 0 ]; then
        LEFT=$(( (TOTAL - DONE) * EL / DONE ))
        RATE=$(awk -v d="$DONE" -v e="$EL" 'BEGIN { printf "%.0f", d / e }')
        TAIL="$RATE ev/s, $(mmss "$EL") elapsed, ~$(mmss "$LEFT") left"
    else
        TAIL="$(mmss "$EL") elapsed, starting..."
    fi
    FILL=$(( 30 * DONE / TOTAL ))
    BAR="$(printf '%*s' "$FILL" '' | tr ' ' '#')$(printf '%*s' $(( 30 - FILL )) '' | tr ' ' '.')"
    LINE="[run_local] [$BAR] $DONE / $TOTAL events ($(( 100 * DONE / TOTAL ))%), $RUNNING/$N_PROC running, $TAIL"
    if [ -t 1 ]; then
        printf "\r%s   " "$LINE"
    elif [ $(( EL - LAST_PRINT )) -ge 30 ] || [ "$RUNNING" -eq 0 ]; then
        echo "$LINE"; LAST_PRINT=$EL
    fi
    [ "$RUNNING" -eq 0 ] && break
    sleep 2
done
[ -t 1 ] && echo
N_FAIL=0
for p in "${PIDS[@]}"; do wait "$p" || N_FAIL=$(( N_FAIL + 1 )); done
echo "Done in $(mmss $(( $(date +%s) - START ))); $N_FAIL of $N_PROC processes failed:"
grep -H "Accepted events\|ERROR\|WARNING" "$OUTDIR"/log_"${TAG}"_*.txt | sed 's/^/  /'
