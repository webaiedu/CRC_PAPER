#!/usr/bin/env bash
# How much of the extra datasets is downloaded (read-only).  Live: watch -n 5 ./downloads.sh
cd "$(dirname "$(readlink -f "$0")")/data_extra" || exit 1
while read -r f total; do
  s=$(stat -c %s "$f" 2>/dev/null || echo 0); p=$(( s * 100 / total )); n=$(( p * 30 / 100 ))
  printf '%-18s [%s%s] %3d%%  %5d / %5d MB\n' "$(case $f in *TCGA*) echo 'STARC TCGA';; *LARGE*) echo "Stanford large";; *STANFORD*) echo 'STARC Stanford';; *) echo NONORM;; esac)" \
    "$(printf '%*s' $n '' | tr ' ' '#')" "$(printf '%*s' $((30 - n)) '' | tr ' ' '-')" $p $((s / 1000000)) $((total / 1000000))
done <<'LIST'
starc9/CURATED-TCGA-CRC-HE-VAL-20K-NORMALIZED.zip 2199441439
starc9/STANFORD-CRC-HE-VAL-SMALL-NORMALIZED.zip 2149005637
starc9/STANFORD-CRC-HE-VAL-LARGE-NORMALIZED.zip 6318456530
nonorm/NCT-CRC-HE-100K-NONORM.zip 11726652899
LIST
