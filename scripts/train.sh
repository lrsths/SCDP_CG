#!/usr/bin/env bash
# Train the SCDP predictor on RouteOpt EXACT (ng) pools -- the recipe of the shipped
# models/r3raw_lr1.0_active.pt: QP-free anchor (raw RMP dual), bipartite GNN on the active
# columns, tau=4, J=64 perturbations replayed in one L=50 pool, U=K=ceil(sum d / Q),
# proximal radius lam_rel (eta = lam_rel * mean|y|), early stopping on validation gain.
#   LAM_REL=1.0 OUT=models/my_r3.pt bash scripts/train.sh
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-python3}
STATES=${STATES:-data/states/x35_r3/shards}
LAM_REL=${LAM_REL:-1.0}
OUT=${OUT:-models/my_r3_lr${LAM_REL}.pt}
mkdir -p "$(dirname "$OUT")"
$PY scripts/ppp_train.py --states "$STATES" --max-states 600 --encoder bipartite \
  --col-filter active --tau 4 --J 64 --L 50 --K-mode lb --anchor raw \
  --epochs 150 --min-epochs 10 --patience 12 --seed 0 --lam-rel "$LAM_REL" \
  --pricer routeopt_exact --out "$OUT" 2>&1 | tee "${OUT%.pt}.log"
