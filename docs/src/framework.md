# Mathematical framework

## Budgets and the reference state

- A point: P, T, melt fraction ``\phi``, solid and melt compositions, budgets ``O_\mathrm{ex}``, ``C``, ``H``.
- Masses per gram of rock (solid + silicate melt): ``\phi`` and the budgets leave the volatiles out of the rock's mass.
- Reference state: Fe as FeO, C elemental, H as H₂O; ``O_\mathrm{ex}`` is signed.
- Hosts of each budget (table: O, C, H against solid, melt, fluid).

## Potentials

- The unknown ``f = \log_{10} f_{\mathrm{O_2}}``; inner unknowns ``x = \ln a_\mathrm{C}``, ``y = \ln f_{\mathrm{H_2}}``,
  ``u = \ln n``.
- Fluid species formed from C, H₂ and O₂; ``\ln K_i(P,T)`` from HP98.
- ``\ln X_i`` linear in the potentials; ``S = \sum X_i = 1`` when a fluid exists.
- ZD09 fugacity coefficients, PS94 pure H₂O and CO₂; ideal pure water above `fluid_Pmax`.
- Water activity from the H₂O formation constant.

## Hosts and their laws

- Table: host, budget held, potentials it depends on, law and source.
- Melt iron (Hirschmann 2022, Deng et al. 2020).
- Melt CO₂ (reaction with the melt's non-bridging oxygens, to carbonate liquid) and CO, fitted in-house on EMBLEM's
  fugacities; the carbon saturation cap, EMOG(D).
- Melt H₂ (Hirschmann et al. 2012) and melt water (Sun & Yao 2026).
- Fluid holdings of C, H and excess O.

## Solid curves

- The Fe curve ``w(f)`` from the sb24 scan in ``R = \mathrm{Fe^{3+}}/\Sigma\mathrm{Fe}``: floor, cap, closed-form inverse.
- The water capacity ``C_s(a_{\mathrm{H_2O}})``: NAM laws, hydrous phases (ume, mbe), DHMS, hand-overs.
- Records versus curves.
- R-consistency: first pass at ``R_\mathrm{sol}``, rebuild at ``R^*``, `R_skip`; ceilings at ``R^*``.

## The equations

- Outer: ``F(f) = D_O(f) - O_\mathrm{ex} = 0``; shape of ``D_O`` (floor, corners, steps, cap).
- Inner: ``F_C = \ln(D_C/C)``, ``F_H = \ln(D_H/H)``, ``F_F = \ln S``; no-fluid case ``S \le 1``.
- Diagram of the solve.

## Solution method

- Outer: bracketed Newton, step cap, no ping-pong, implicit and secant slopes, iron-only or seeded start.
- Inner: trust-region dogleg with active set, warm starts and predictor.
- The ``\varphi`` loop: lagged, then coupled.
- Budgets beyond every host: `OVER_BUDGET`, `UNDER_BUDGET`.
- Derivatives: one Newton step at each root.

## Imposed conditions

- `Fix`: imposed intensives and the budgets they open (``f_{\mathrm{O_2}} \leftrightarrow O_\mathrm{ex}``,
  ``a_\mathrm{C} \leftrightarrow C``, ``f_{\mathrm{H_2}} \leftrightarrow H``, fluid amount).

## References

- Dasgupta & Hirschmann (2010); Deng et al. (2020); Hirschmann (2022); Hirschmann et al. (2012); Holland & Powell (1998);
  Pitzer & Sterner (1994); Riel et al. (2022); Sun & Yao (2026); Zhang & Duan (2009).
- Melt carbon data: Armstrong et al. (2015); Brey & Green (1976); Chi et al. (2014); Dasgupta et al. (2013); Dixon et al.
  (1995); Duncan et al. (2017); Li et al. (2015, 2016, 2017); Moussallam et al. (2015); Pan et al. (1991); Stagno & Frost
  (2010); Stanley et al. (2014); Thibault & Holloway (1994); Wetzel et al. (2013); Yoshioka et al. (2019).
