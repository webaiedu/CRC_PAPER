#!/usr/bin/env bash
# Control script:  ./run.sh setup | quick | start | stop | status | log
# Stops by itself at 16:20 (PC is switched off at 16:30). Other time: STOP_AT=18:00 ./run.sh start   No limit: STOP_AT= ./run.sh start
cd "$(dirname "$(readlink -f "$0")")" || exit 1
PY="${CRC_PY:-$HOME/crc-env/bin/python}"
STOP_AT="${STOP_AT-16:20}"
export CRC_HOME="${CRC_HOME:-$PWD}"
PIDF=run.pid; LOG=run.log

running() {   # the pid must exist AND be our script (pids are reused after a reboot)
  [ -f $PIDF ] && P=$(cat $PIDF) && [ -r "/proc/$P/cmdline" ] && tr '\0' ' ' < "/proc/$P/cmdline" | grep -q run_all.py \
    && ! grep -q '^State:[[:space:]]*Z' "/proc/$P/status"
}
launch() {
  if running; then echo "Already running (pid $P)."; exit 0; fi
  [ -x "$PY" ] || { echo "Python environment not found at $PY. Run: ./run.sh setup"; exit 1; }
  if [ -n "$STOP_AT" ] && [ "$(date +%H%M)" -ge "$(echo "$STOP_AT" | tr -d :)" ]; then
    echo "It is $(date +%H:%M), past the stop time $STOP_AT. Not started. To run anyway: STOP_AT= ./run.sh start"; exit 1; fi
  echo "===== start $(date '+%F %T') =====" >> $LOG
  CRC_STOP_AT="$STOP_AT" nohup setsid "$PY" -u run_all.py >> $LOG 2>&1 < /dev/null &
  echo $! > $PIDF; sleep 5
  if running; then echo "Started (pid $P). Stops by itself at: ${STOP_AT:-no limit}. Watch: ./run.sh log"
  else echo "It ended right away. Last lines:"; tail -n 15 $LOG; exit 1; fi
}
ARM="$2"   # optional extra arm: gray | stain | nonorm  (e.g. ./run.sh start gray)
if [ -n "$ARM" ]; then
  export OUT_DIR="$PWD/$([ "$1" = quick ] && echo quick || echo q1_results)_$ARM" CRC_MODELS="${CRC_MODELS:-resnet50,convnext_tiny,swin_t,vit_b_16}"
  case "$ARM" in gray|stain) export CRC_AUG=$ARM;; nonorm) export CRC_TRAIN_ROOT="$PWD/data_extra/nonorm/NCT-CRC-HE-100K-NONORM"
    [ -d "$CRC_TRAIN_ROOT" ] || { echo "NONORM is not downloaded and unpacked yet."; exit 1; };; *) echo "unknown arm $ARM"; exit 1;; esac
fi
case "$1" in
  setup)
    set -e
    [ -x "$HOME/crc-env/bin/python" ] || python3 -m venv "$HOME/crc-env"
    "$HOME/crc-env/bin/pip" install --upgrade pip
    "$HOME/crc-env/bin/pip" install torch torchvision --index-url https://download.pytorch.org/whl/cu130
    "$HOME/crc-env/bin/pip" install pandas scikit-learn scipy pillow
    "$HOME/crc-env/bin/python" -c "import torch; assert torch.cuda.is_available(), 'GPU not visible'; print('READY', torch.__version__, torch.cuda.get_device_name(0))";;
  quick) export CRC_QUICK=1; launch;;
  start) launch;;
  stop)
    if ! running; then echo "Not running."; exit 0; fi
    kill -TERM "$P"; echo "Stopping (pid $P) ..."
    for _ in $(seq 90); do running || break; sleep 1; done
    if running; then echo "No answer after 90 s: forcing it (saved files stay valid)."; kill -KILL -- "-$P" 2>/dev/null || kill -KILL "$P"; sleep 1; fi
    rm -f $PIDF; tail -n 3 $LOG; echo "Stopped. Safe to power off.";;
  status)
    if running; then echo "RUNNING (pid $P)"; else echo "NOT RUNNING"; fi
    n=$(ls q1_results/*_done.json 2>/dev/null | wc -l); echo "finished runs: $n / 33"
    q=$(ls quick_results/*_done.json 2>/dev/null | wc -l); [ "$q" -gt 0 ] && echo "quick test runs: $q / 11"
    [ -f q1_results/telemetry.csv ] && echo "last reading (time,gpu C,cpu C,memory GB): $(tail -n 1 q1_results/telemetry.csv)"
    [ -f $LOG ] && tail -n 6 $LOG;;
  log) tail -n 40 -f $LOG;;
  *) sed -n 2,3p "$0"; exit 1;;
esac
