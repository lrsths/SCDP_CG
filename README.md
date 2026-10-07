# SCDP for CVRP column generation, RouteOpt EXACT: training, models, deployment

This package holds the column-generation pipeline for the CVRP. A graph network, trained on n=35 instances, predicts a **self-consistent dual price (SCDP)**; column generation on the X benchmark (n=100–200) then uses that price to find columns, while pricing at the RMP dual still certifies LP optimality.

Pricing uses RouteOpt's labeling over ng-routes (the "R3" rung), with ng-16 at deployment. **RouteOpt itself is not included** (see Requirements).

```
ppp/  ncp/  cvrp_cg/          code (Python)
scripts/harvest.sh            1. record training states (plain CG + RouteOpt EXACT on n=35)
scripts/train.sh              2. train the SCDP predictor
scripts/deploy.sh             3. run CG on the X set: plain CG vs the SCDP (centre / query)
scripts/summarize.py             ratios to plain CG
models/r3raw_lr1.0_active.pt  the pretrained model used for every X-set result
models/variants/              the same recipe at other proximal radii lam_rel (eta sweep)
data/instances/xml35/         252 train + 126 test instances, n=35 (XML generator)
data/instances/xset/          the 22 X instances with 100-200 customers
data/states/x35_r3/           the training bank of the shipped model (252 shards, 8 states each)
```

## Requirements

- Python 3.10 with the packages in `requirements.txt`.
- Gurobi 12 and a licence. Set `GRB_LICENSE_FILE`, and `GUROBI_HOME` for the RouteOpt binary.
- **A RouteOpt build with the NCP pricing server.** Stock RouteOpt does not work.
  - `ppp/routeopt_bridge.py` starts `cvrp` with `NCP_PRICING_SERVER=1` and prices at arbitrary duals over a line protocol.
  - That protocol is added by our patch: `pricing_server.cpp`, plus the `NCP_*` switches it reads (`NCP_NG_SIZE`, `NCP_LIGHT_COL_UB`, `NCP_PRICING_MEM_SCALE`).
  - Point the code at the binary:

    ```
    export NCP_ROUTEOPT_BIN=/path/to/RouteOpt/packages/application/cvrp/bin/cvrp
    # optional; defaults to the directory two levels above the binary
    export NCP_ROUTEOPT_CWD=/path/to/RouteOpt/packages/application/cvrp
    ```
- Julia is **not** needed on this path.

## 1. Training states (optional: `data/states/x35_r3` is shipped)

```
NPROC=8 bash scripts/harvest.sh          # -> data/states/x35_r3_new/shards, one file per instance
```

Plain CG runs on each n=35 training instance with RouteOpt EXACT pricing, and 8 RMP snapshots are kept per instance. A state holds the RMP columns (incidence and costs), the RMP primal solution and its dual (`lam0_raw`), the coordinates and the demands. Re-harvesting one instance reproduced the shipped shard bit for bit.

## 2. Training

```
LAM_REL=1.0 OUT=models/my_r3.pt bash scripts/train.sh
```

This reproduces the recipe of `models/r3raw_lr1.0_active.pt`:

- **Anchor:** the raw RMP dual y; the method is QP-free.
- **Network and output:** a bipartite GNN on the rows and the active columns, with output q = y + mean|y| · g.
- **Loss:** −D_τ(q) + ‖q−y‖²/(2η), with η = lam_rel · mean|y| and U = ⌈Σd/Q⌉.
- **Gradient estimate:** J=64 uniform arc perturbations with τ=4, replayed inside one RouteOpt EXACT pool of L=50 columns at q.
- **Data and stopping:** 600 states split 80/20 by instance; early stopping on validation gain (patience 12, at most 150 epochs).
- **Cost:** ~15–20 s per epoch on one core; the shipped model stopped after ~60 epochs.

Note on U: ⌈Σd/Q⌉ is the fewest vehicles needed, a lower bound on the route count. It sets the scale of the training target only. Column generation and its certificate do not depend on it, but the loss is not guaranteed to satisfy D(q) ≤ P.

## 3. Deployment

```
CONFIG=stock NPROC=8 bash scripts/deploy.sh    # RouteOpt's shipped ladder: LIGHT(30) -> EXACT(1000)
CONFIG=exact K=50 NPROC=8 bash scripts/deploy.sh   # EXACT on every call, column cap K
python3 scripts/summarize.py results/stock
```

Arms (`ARMS="naive centre query"`):

| arm | what it does |
|---|---|
| `naive` | plain CG: price at the RMP dual. |
| `centre` | The SCDP is the centre of a du Merle box-penalized master (eps0 = 0.1, recentred every iteration, eps halved after 10 non-improving iterations, stabilization off below eps0/8). The pricer sees the penalized master's dual. |
| `query` | price at the SCDP q. If no returned column has rc(y) < 0, price at y this iteration (misprice schedule with backoff). Every new column of a successful q-pool enters the RMP. |

All arms use α = 1.5 (`ALPHA`): the deployed price is y + α(q_θ − y). Termination is always decided by exact pricing at the RMP dual, so every arm certifies the same LP value.

### Reference results

All 22 X instances; 20 are certified at the same LP by every arm. Ratios to plain CG, as sum / geometric mean:

| configuration | arm | iterations | CG seconds    |
|---|---|---|---------------|
| stock ladder | centre | 0.329 / 0.363 | 0.760 / 0.591 |
| stock ladder | query | 0.469 / 0.531 | 0.900 / 0.915 |
| EXACT, K=50 | centre | 0.267 / 0.294 | 0.515 / 0.552 |
| EXACT, K=50 | query | 0.486 / 0.588 | 0.920 / 0.910 |
| EXACT, K=1000 | centre | 0.333 / 0.394 | 0.361 / 0.509 |
| EXACT, K=1000 | query | 0.481 / 0.572 | 0.487 / 0.613 |

Plain CG under the stock ladder takes 6735 iterations and 732 CG s on these 20 instances.

- **Reproducibility check (this package vs the original runs):** on X-n101-k25 and X-n110-k13 the three arms reproduce the recorded iteration counts and LP values exactly, in both configurations.
- **Timing caveat:** CG seconds depend on the machine and on its load. Compare arms run at the same time.

## Variant models

`models/variants/r3raw_lr{0.03,0.1,0.3,0.5,2.0,3.0,10.0}_active.pt` use the same recipe at other proximal radii. On 9 fast X instances (α=1) the centre arm's iteration ratio is 0.58 at 0.03, falls to 0.33–0.36 for lam_rel 0.3–3, and rises to 0.39 at 10. lam_rel = 1 (the shipped model) sits in the flat optimum.
