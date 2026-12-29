#!/usr/bin/env bash
# Finish the extra datasets (free, resumable; safe to run again and again).  Progress: ./downloads.sh
cd "$(dirname "$(readlink -f "$0")")/data_extra" || exit 1
mkdir -p starc9 nonorm
exec 9> .lock; flock -n 9 || { echo "Already downloading."; exit 0; }
get() {   # folder file url size
  [ -f "$1/$2.ok" ] && return 0
  for i in $(seq 100); do
    [ "$(stat -c %s "$1/$2" 2>/dev/null || echo 0)" -ge "$4" ] && return 0
    curl -sSL -C - --retry 5 -o "$1/$2" "$3"; sleep 10
  done
  return 1
}
S=STANFORD-CRC-HE-VAL-LARGE-NORMALIZED.zip
get starc9 $S "https://huggingface.co/datasets/Path2AI/STARC-9/resolve/main/Validation_data/$S" 6318456530 && [ ! -f starc9/$S.ok ] && {
  want=$(curl -s -m 60 https://huggingface.co/api/datasets/Path2AI/STARC-9/tree/main/Validation_data |
         python3 -I -c 'import json,sys;print(next(d["lfs"]["oid"] for d in json.load(sys.stdin) if "VAL-LARGE" in d["path"]))')
  echo "$want  starc9/$S" | sha256sum -c && touch starc9/$S.ok; }
N=NCT-CRC-HE-100K-NONORM.zip
get nonorm $N "https://zenodo.org/records/1214456/files/$N?download=1" 11726652899 && [ ! -f nonorm/$N.ok ] &&
  echo "035777cf327776a71a05c95da6d6325f  nonorm/$N" | md5sum -c && touch nonorm/$N.ok &&
  python3 -I -m zipfile -e nonorm/$N nonorm/
echo "get_data finished $(date '+%F %T')"
