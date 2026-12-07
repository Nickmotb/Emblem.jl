# Introduction

- What EMBLEM computes: the redox state of a mantle parcel and the split of O, C and H between solid, melt and a
  C-O-H fluid.
- Given: P, T, melt fraction, solid and melt compositions, budgets of excess O, C and H.
- Returned: fO2, Fe³⁺/ΣFe, graphite or carbonate, melt CO₂ and water, fluid amount and speciation, water capacities.
- The solid side: MAGEMin phase equilibria, live or through precomputed table sets.
- The melt, fluid, iron, carbon and hydrogen laws: calibrated against experiments (benchmark reports in `benchmark/`).
- Where it runs: one point, threaded CPU batches, GPUs, and geodynamic codes through libemblem (StagYY).
- Installation.
- A 30-second example:

```julia
using Emblem
src = TableSource(:default)
p   = Point(P = 3.0, T = 1600.0, phi = 0.05, Oex = 1e-4, C = 1e-3, H = 2e-2,
            solid = table_solid(0.2), melt = table_solid(1.0))
sol = solve_point(p, src)
report(sol)
```

- How to cite.
