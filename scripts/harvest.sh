#!/usr/bin/env bash
# Record training states: plain CG with RouteOpt EXACT (ng) pricing on the n=35 training
# instances; one shard per instance (8 RMP snapshots spread over the trajectory).
# The shipped bank data/states/x35_r3 was produced exactly this way.
#   NPROC=8 bash scripts/harvest.sh
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-python3}
NPROC=${NPROC:-8}
INST=${INST:-data/instances/xml35/train}
OUT=${OUT:-data/states/x35_r3_new}
mkdir -p "$OUT"
for ph in $(seq 0 $((NPROC-1))); do
  $PY scripts/ppp_harvest_xml.py --instances "$INST" --pricer routeopt_exact --out "$OUT" \
    --nproc "$NPROC" --phase "$ph" > "$OUT/harvest_$ph.log" 2>&1 &
done
wait
echo "harvest done: $(ls "$OUT/shards" | wc -l) shards in $OUT"
