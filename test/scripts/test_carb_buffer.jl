using ForwardDiff
using Emblem: Point, Composition, SVector, SolidFeCurve, SolidCarbonTerm, point_constants, Settings, CurveSettings,
              table_solid, BASALT, logfO2_EMOG, solid_record, fe_curve, TableSource, load_tables, LiveSource,
              solve_at_fO2, outputs, CONVERGED

# The solid's carbonate-graphite buffer (Fe curve `emog`): oxide potentials of the assemblage, lowest carbonate
@testset "Carbonate-graphite buffer of the solid" begin

    pt(x, P, T; C = 1e-4) = Point(P = P, T = T, phi = 0.0, Oex = 0.0, C = C, H = 0.0, solid = table_solid(x),
                                  melt = Composition(BASALT))
    s  = Settings()
    w  = SVector{3}(-0.01, 0.0, 0.01); fv = SVector{3}(-10.0, -6.0, -2.0); m0 = zero(w)

    @testset "Term: default and per-solid buffer" begin
        p, pc = pt(0.0, 3.0, 1573.15), point_constants(3e4, 1573.15)
        t3 = SolidCarbonTerm(p, pc, s)
        @test SolidFeCurve(w, fv, m0, -0.02).emog === NaN && SolidFeCurve(w, fv, m0, -0.02, -7.0).emog === NaN
        @test SolidCarbonTerm(p, pc, s, SolidFeCurve(w, fv, m0, -0.02)) === t3              # no buffer: P-T EMOG
        t = SolidCarbonTerm(p, pc, s, SolidFeCurve(w, fv, m0, -0.02, NaN, -5.5))
        @test t.fE == -5.5 && t.NC == t3.NC && t.w == t3.w
        c32 = SolidFeCurve(Float32.(w), Float32.(fv), Float32.(m0), -0.02f0, NaN32, -5.5f0)
        p32 = Point(P = 3.0f0, T = 1573.15f0, phi = 0.0f0, Oex = 0.0f0, C = 1.0f-4, H = 0.0f0,
                    solid = Composition(Float32.(table_solid(0.0).w)), melt = Composition(Float32.(BASALT)))
        @test SolidCarbonTerm(p32, point_constants(3.0f4, 1573.15f0), Settings{Float32}(), c32).fE isa Float32
        @test isbits(t)
        al(a, b, c, d) = @allocated SolidCarbonTerm(a, b, c, d)
        cv = SolidFeCurve(w, fv, m0, -0.02, NaN, -5.5); al(p, pc, s, cv)
        @test al(p, pc, s, cv) == 0
        @static if RUN_JET
            JET.@test_opt SolidCarbonTerm(p, pc, s, cv)
        end
    end

    # MAGEMin and the coarse set with its carb table: run locally (the package test environment has neither)
    local_ok = Base.find_package("MAGEMin_C") !== nothing && isfile(joinpath(Emblem.GEN_DIR, "coarse", "set.toml")) &&
               get(Emblem._read_header(joinpath(Emblem.GEN_DIR, "coarse"))[2], :carb, 0) > 0
    local_ok || @info "carbonate buffer: MAGEMin / coarse-set tests skipped (run locally)"
    local_ok && @testset "Live records (MAGEMin)" begin
        cs = CurveSettings()
        e(x, P, T) = solid_record(pt(x, P, T), cs).scan.emog
        # Harzburgite: olivine + opx fix Γ_MgO, so EMOG/D (dolomite with cpx at low P), within 0.15
        for P in (3.0, 5.0, 8.0), T in (1373.15, 1573.15)
            @test abs(e(0.0, P, T) - logfO2_EMOG(1e4P, T)) < 0.15
        end
        # Silica-saturated basalt: the eclogitic buffer, ~1 log above EMOG at 6 GPa (Luth 1993)
        @test 0.7 < e(1.0, 6.0, 1573.15) - logfO2_EMOG(6e4, 1573.15) < 1.4
        # Continuous across the database hand-overs (ume -> sb24 at 5-6 GPa, mbe -> sb24 at 9.5-10 GPa): harzburgite
        # steps <= 0.02; basalt drops 0.1-0.13 log over the mbe blend (frame residual + coesite -> stishovite), spread
        # over the window (largest step 0.09 per 0.25 GPa)
        dE(x, P) = (e(x, P, 1573.15) - logfO2_EMOG(1e4P, 1573.15))
        for (x, Ps) in ((0.0, 4.75:0.25:6.25), (1.0, 9.25:0.25:10.25))
            d = [dE(x, P) for P in Ps]
            @test maximum(abs, diff(d)) < (x == 0 ? 0.05 : 0.15)
        end
    end

    local_ok && @testset "Tables: interpolation, older sets" begin
        ts = load_tables("coarse")
        @test !isempty(ts.emog) && all(isfinite, ts.emog)
        rl = solid_record(pt(0.5, 3.75, 1325.0), CurveSettings())          # near a node of the coarse set
        rt = Emblem.solid_record(pt(0.5, 3.75, 1325.0), ts)
        @test abs(rt.scan.emog - rl.scan.emog) < 0.1
        @test fe_curve(rt.scan).emog == rt.scan.emog
        old = Emblem.TableSet(ts.dir, ts.spec, ts.f, ts.metal, ts.qfm, ts.deep, ts.um)    # a set without the carb table
        @test isnan(Emblem.solid_record(pt(0.5, 3.75, 1325.0), old).scan.emog)
    end

    local_ok && @testset "Solve: graphite in eclogite where peridotite has carbonate" begin
        src = TableSource(:coarse)
        P, T = 6.0, 1573.15
        fE  = logfO2_EMOG(6e4, T)
        f   = fE + 0.5                                                    # above EMOG, below the eclogite buffer
        for (x, carb) in ((0.0, true), (1.0, false))
            sol = solve_at_fO2(pt(x, P, T; C = 5e-4), src, s, f)
            @test sol.result.status == CONVERGED
            @test (sol.result.C_carbonate > sol.result.C_graphite) == carb
            @test outputs(sol).carbonate == carb
        end
        # fO2 derivative of the carbonate share at the solid's own buffer (AD through the term)
        t = SolidCarbonTerm(pt(1.0, P, T), point_constants(6e4, T), s,
                            Emblem.fe_curve(Emblem.solid_record(pt(1.0, P, T), Emblem.load_tables("coarse")).scan))
        d = ForwardDiff.derivative(x -> Emblem.carbonate_share(t, x), t.fE)
        @test d ≈ 0.25 / s.carbonate_width
    end
end
