#!/usr/bin/env bash
# Deploy a trained model inside column generation on the X instances (RouteOpt pricing,
# ng-16), next to plain CG. Arms:
#   naive   plain CG
#   centre  the SCDP as the centre of a du Merle box-penalized master (the main deployment):
#           eps0=0.1, recentred each iteration, eps halved after 10 non-improving iterations
#   query   Algorithm 1: price at the SCDP q; if no returned column has rc(lambda) < 0,
#           price at lambda (misprice schedule with backoff); every new column of a
#           successful q-pool enters the RMP
# Pricing configurations:
#   CONFIG=stock  RouteOpt's shipped ladder: LIGHT (30 columns) -> EXACT (1000 columns)
#   CONFIG=exact  EXACT on every call, column cap K (default 50)
#   CONFIG=stock NPROC=8 bash scripts/deploy.sh
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-python3}
CONFIG=${CONFIG:-stock}
K=${K:-50}
ARMS=${ARMS:-"naive centre query"}
CK=${CK:-models/r3raw_lr1.0_active.pt}
ALPHA=${ALPHA:-1.5}
INST=${INST:-data/instances/xset}
NPROC=${NPROC:-8}
CGT=${CGT:-1800}               # CG time cap per (instance, arm), seconds
OUT=${OUT:-results/${CONFIG}}
export NCP_BRIDGE_QUIET=${NCP_BRIDGE_QUIET:-1} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "$CONFIG" = stock ]; then
  export NCP_PRICER_LIGHT_UB=30; PRICER=routeopt_light; M=1000
else
  PRICER=routeopt_exact; M=$K
fi
for arm in $ARMS; do
  case $arm in
    naive)  sel="--alphas 1.0" ;;
    centre) sel="--no-naive --alphas 1.0 --baseline centre=guidebox:ckpt=${CK},eps0=0.1,recenter=1,stall=10,alpha=${ALPHA}" ;;
    query)  sel="--no-naive --ckpt ours=${CK} --alphas ${ALPHA}" ;;
    *) echo "unknown arm $arm"; exit 1 ;;
  esac
  mkdir -p "$OUT/$arm"
  for ph in $(seq 0 $((NPROC-1))); do
    $PY scripts/ppp_eval_xml.py --instances "$INST" --deploy proposal --accept all \
      --schedule misprice --M "$M" --no-ip --pricer "$PRICER" --ng-size 16 \
      --max-iter 100000 --pricing-time-limit 60 --cg-time-limit "$CGT" $sel \
      --out "$OUT/$arm" --nproc "$NPROC" --phase "$ph" > "$OUT/$arm/run_$ph.log" 2>&1 &
  done
  wait
  echo "arm $arm done: $(ls "$OUT/$arm/shards" | wc -l) instances"
done
$PY scripts/summarize.py "$OUT"
