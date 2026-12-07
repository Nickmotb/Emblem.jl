# Getting started

## Inputs

- A `Point`: fields, units, checks.
- Compositions: the oxide order, the em0-em1 line (`table_solid`, `HARZBURGITE`, `BASALT`), exotic compositions
  (`EXOTIC_PRESETS`, `solid_position`).
- Budgets: mass fractions of the point; ``O_\mathrm{ex}`` signed.
- `Settings`: the options that matter to a user.
- `Fix`: imposed fO2, a_C, fH2 or fluid amount.

```@docs
Point
Composition
table_solid
HARZBURGITE
BASALT
EXOTIC_PRESETS
solid_position
Settings
Fix
```

## Point-wise solve

- `solve_point(p, src)`: cold start.
- Seeded from a previous solve.
- `solve_at_fO2`: imposed fO2.
- What the returned `sol` contains.

```@docs
solve_point
solve_at_fO2
```

## Outputs

- The lean `Result`: status, fO2, O, C and H by host, water ceilings, extras.
- `Status` codes and what to do with each.
- `outputs` / `Outputs`: the full state; `select_outputs` for extras inside the solve.
- `report`: the printed summary.
- `delta_IW`: fO2 relative to IW.

```@docs
Emblem.Result
Status
outputs
Emblem.Outputs
select_outputs
report
delta_IW
delta_IW!
```
