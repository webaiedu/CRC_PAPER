#!/usr/bin/env bash
# Live progress bar (read-only). Ctrl+C closes it; the run keeps going.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
bar() {   # label done total text
  local p=$(( 100 * $2 / $3 )) f; [ $p -gt 100 ] && p=100; f=$(( p * 40 / 100 ))
  printf '\r\033[K%-12s [%s%s] %3d%%  %s' "$1" "$(printf '%*s' $f '' | tr ' ' '#')" "$(printf '%*s' $((40 - f)) '' | tr ' ' '-')" $p "$4"
}
Z=data/NCT-CRC-HE-100K.zip; T=11690284003; s0=0; t0=0
while :; do
  P=$(cat run.pid 2>/dev/null); state=""
  { [ -n "$P" ] && kill -0 "$P" 2>/dev/null; } || state="  NOT RUNNING"
  s=$(stat -c %s $Z 2>/dev/null)
  if [ -n "$s" ] && [ "$s" -lt $T ]; then
    info="$(( s / 1000000 )) / $(( T / 1000000 )) MB"
    [ $s0 -eq 0 ] && { s0=$s; t0=$SECONDS; }
    [ $((SECONDS - t0)) -ge 30 ] && [ "$s" -gt $s0 ] && info="$info, about $(( (T - s) * (SECONDS - t0) / (s - s0) / 60 )) min left"
    bar Download "$s" $T "$info$state"
  elif [ -n "$s" ] || [ ! -d data/NCT-CRC-HE-100K ]; then
    printf '\r\033[KDownload done; checking and unpacking the file ...%s' "$state"
  elif [ -z "$(ls q1_results/*_done.json 2>/dev/null)" ] && grep -q quick_results <(grep 'results folder' run.log | tail -n 1); then
    n=$(ls quick_results/*_done.json 2>/dev/null | wc -l); bar "Quick test" "$n" 10 "$n / 10 runs$state"
  else
    n=$(ls q1_results/*_done.json 2>/dev/null | wc -l); bar "Real run" "$n" 30 "$n / 30 runs$state"
  fi
  sleep 5
done
