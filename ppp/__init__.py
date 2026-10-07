"""Proximal perturbed pricing (ppp): the pipeline of `perturb_columns.pdf`.

Self-contained on purpose. `ppp/cg` and `ppp/julia_src` are copies of the top-level
`cvrp_cg` / `julia_src` so that every pre-existing result stays reproducible bit-for-bit
while this line adds the two things Algorithm 1 needs and the originals cannot give:

  * an ENUMERATION-CAPABLE oracle (`ppp/julia_src/enumerate.jl`) that returns the L best
    columns at a price together with a VALID bound on everything it omitted, and
  * a CG loop that proposes columns by rescoring that pool under primitive perturbations
    instead of by pricing again.
"""
