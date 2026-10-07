"""Dual-stabilization baselines (plan: baselines/CG-Baseline.md).

    qp   price at the min-norm dual of the RMP optimal face (no network)
    b1   Pessoa et al. 2018  Wentges smoothing, adaptive alpha, mispricing schedule
    b2   Kraul et al. 2023   predicted dual center + du Merle box penalty
    b3   Wang & Khir 2026    RLSCG(S): a DQN picks the smoothing alpha every iteration

smoothing.py, stabilized.py and rlscg.py are shared VERBATIM between the CVRP repo
(NCP_CG_CVRP) and the cutting-stock repo (NCP_CG_CSP); the problem enters through the
`stab_*` adapter methods of each repo's ColumnGeneration. The dual predictors and the
min-norm strategy are problem-specific.
"""
