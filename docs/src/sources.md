# Source types

## Live MAGEMin

- `LiveSource`: MAGEMin at the point itself; the exact reference.
- Needs MAGEMin_C (package extension); cost per point.
- `CurveSettings`: scan, activity nodes, databases, hand-overs, DHMS.

```@docs
LiveSource
Emblem.solve_live
CurveSettings
```

## Table sets

- `TableSource`: interpolated records from a set in `gen/`.
- Presets (`:coarse`, `:default`, `:fine`): axes, disk, generation time.
- Generating, listing and clearing sets.
- Domain and out-of-grid points.
- Interpolation error (composition and R axes).

```@docs
TableSource
Emblem.TableSet
Emblem.load_tables
generate_tables
list_tables
clear_tables
```

## Exotic compositions

- Compositions off the em0-em1 line: the simplex, vertex slices and edge rungs.
- Adding and removing slices and edges; scouting edge positions.

```@docs
exotic_names
add_slices
remove_slice
add_edges
remove_edges
scout_edges
```

## Water capacities

- `water_capacity`: the solid and melt ceilings without a full solve.
- `NAMModes`: choosing the NAM laws.

```@docs
water_capacity
NAMModes
```
