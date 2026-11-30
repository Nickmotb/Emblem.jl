# Robustness: random and extreme inputs on the synthetic table set. Valid inputs never throw past the API, the
# status is meaningful and the budgets close; invalid inputs are refused at construction.
using Emblem: solve_point, solve_at_fO2, outputs, Settings, Point, Composition, SVector, TableSource, table_solid,
              HARZBURGITE, BASALT, Status, CONVERGED, OVER_BUDGET, UNDER_BUDGET
@isdefined(synthetic_set) || include("synthetic_set.jl")

@testset "Robustness" begin

    ts  = synthetic_set(mktempdir()); src = TableSource(ts); s = Settings()
    rstate = Ref(0x2545f4914f6cdd1d)
    u() = (x = rstate[]; x ⊻= x << 13; x ⊻= x >> 7; x ⊻= x << 17; rstate[] = x; (x >> 11) * 2.0^-53)
    lg(lo, hi) = 10.0^(lo + (hi - lo) * u())                                  # log-uniform
    bas = Composition(BASALT)
    pt(; P = 10.0, T = 1600.0, phi = 0.05, Oex = 1e-4, C = 1e-4, H = 1e-2, x = 0.2) =
        Point(P = P, T = T, phi = phi, Oex = Oex, C = C, H = H, solid = table_solid(x), melt = bas)

    # --- Random points over (and beyond) the grid, budgets over many decades, zeros included
    pts = map(1:400) do _
        pt(P = 200u(), T = 300 + 4700u(), phi = u() < 0.4 ? 0.0 : 0.5u(),
           Oex = (u() < 0.1 ? 0.0 : lg(-12, -1.5)) * (u() < 0.5 ? -1 : 1),
           C = u() < 0.15 ? 0.0 : lg(-12, -1.5), H = u() < 0.15 ? 0.0 : lg(-12, -1), x = u() < 0.1 ? round(u()) : u())
    end
    # --- Edges: no budgets, no melt / almost all melt, grid and sector edges and beyond, pure end-members
    append!(pts, [pt(C = 0.0, H = 0.0), pt(C = 0.0), pt(H = 0.0), pt(Oex = 0.0), pt(phi = 0.0), pt(phi = 0.99),
                  pt(Oex = 0.5), pt(Oex = -0.5), pt(Oex = 1e-12, C = 1e-12, H = 1e-12),
                  (pt(P = P) for P in (0.0, 0.5, 7.0, 25.0, 125.0, 300.0))...,
                  (pt(T = T) for T in (298.15, 300.0, 1000.0, 3400.0, 6000.0))...,
                  pt(x = 0.0), pt(x = 1.0)])

    thrown = []; status = []; open_C = []; open_H = []; open_O = []; csat = []; hsolid = []; bound = []; report = []
    flag = []; conv_in = Bool[]
    clearly_in(p)  = 10 <= p.P <= 130 && 750 <= p.T <= 3900                   # well inside the sb24 sectors
    clearly_out(p) = p.P > 136 || p.T > 4100 || (p.P < 6 && p.T > 2100)
    for p in pts
        o = try solve_point(p, src, s) catch err; push!(thrown, (p, err)); continue end
        r = o.result
        r.status isa Status || push!(status, (p, r.status))
        rep = try outputs(p, o, s) catch err; push!(report, (p, err)); nothing end
        (clearly_in(p) && o.out_of_grid) || (clearly_out(p) && !o.out_of_grid) && push!(flag, (p, o.out_of_grid))
        rep === nothing || rep.out_of_grid == o.out_of_grid || push!(flag, (p, :report))
        o.out_of_grid || push!(conv_in, r.status in (CONVERGED, OVER_BUDGET, UNDER_BUDGET))   # a meaningful answer
        if r.status in (OVER_BUDGET, UNDER_BUDGET)
            r.logfO2 == (r.status == OVER_BUDGET ? s.logfO2_hi : s.logfO2_lo) || push!(bound, (p, r.logfO2))
        end
        r.status == CONVERGED || continue
        Cs = r.C_graphite + r.C_carbonate + r.C_melt + r.C_fluid
        Hs = r.H_solid + r.H_melt + r.H_meltH2 + r.H_fluid
        Os = r.O_solid + r.O_melt + r.O_meltCO2 + r.O_carbonate + r.O_fluid + r.O_meltH2
        isapprox(Cs, p.C; rtol = 1e-10, atol = 1e-14) || push!(open_C, (p, Cs))
        isapprox(Hs, p.H; rtol = 1e-10, atol = 1e-14) || push!(open_H, (p, Hs))
        # The outer root stops on the fO2 step (f_tol): O closes to f_tol × |dOex/dlogfO2|, the demand slope (steep
        # where H-rich melt and fluid hold much O, ~4 per log unit seen); measured at the root where 1e-8 is missed
        if !isapprox(Os, p.Oex; atol = 1e-8 + 1e-8abs(p.Oex))
            f, d = r.logfO2, 1e-6
            sl = abs(solve_at_fO2(p, src, s, f + d).Oex - solve_at_fO2(p, src, s, f - d).Oex) / 2d
            abs(Os - p.Oex) <= 1e-8 + 1e-8abs(p.Oex) + 2s.f_tol * sl || push!(open_O, (p, Os, sl))
        end
        (isfinite(r.Csat_solid) && r.Csat_solid > 0) || push!(csat, (p, r.Csat_solid))
        -1e-14 <= r.H_solid <= p.H * (1 + 1e-10) + 1e-14 || push!(hsolid, (p, r.H_solid))
    end
    for (name, v) in (("thrown", thrown), ("status", status), ("C open", open_C), ("H open", open_H),
                      ("O open", open_O), ("Csat", csat), ("H_solid", hsolid), ("budget bound", bound), ("outputs", report),
                      ("out_of_grid flag", flag))
        isempty(v) || @info "Robustness: $name ($(length(v)) of $(length(pts)))" first = first(v)
    end
    @test isempty(thrown) && isempty(status) && isempty(report) && isempty(flag)
    @test isempty(open_C) && isempty(open_H) && isempty(open_O)
    @test isempty(csat) && isempty(hsolid) && isempty(bound)
    # Inside the grid nearly every point gets an answer (converged or over/under budget); outside it only the
    # properties above are required
    @test length(conv_in) >= 150 && count(conv_in) >= 0.95length(conv_in)

    # --- Invalid inputs: refused at construction (non-finite anywhere, negative budgets, no solid fraction range)
    for (k, v) in ((:P, NaN), (:P, Inf), (:P, -1.0), (:T, NaN), (:T, 0.0), (:phi, NaN), (:phi, 1.5), (:Oex, NaN),
                   (:Oex, Inf), (:C, -1e-3), (:C, Inf), (:H, NaN), (:H, -1e-3))
        @test_throws ArgumentError pt(; (k => v,)...)
    end
    for w in ((NaN, 1, 1, 1, 1, 1, 1), (Inf, 1, 1, 1, 1, 1, 1), (-1, 1, 1, 1, 1, 1, 1), (0, 0, 0, 0, 0, 0, 0))
        @test_throws ArgumentError Composition(SVector{7,Float64}(w))
    end
end
