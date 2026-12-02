# Performance contract: every entry point inferred, allocation-free where it should be, and JET-clean (runtime
# dispatch), in each precision and profile it is used in. Cheap: no AD accuracy here (test_inner / test_outer).
using Emblem: point_constants, zd09, point_terms, oxygen, carbon, hydrogen, ln_aw, capacity, InnerTrial, solve_inner,
              solve_fO2, _solve_point, _solve_at_fO2, solve_at_fO2, workspace, solve_point, outputs, PointState, Settings, Point, Composition,
              SolidFeCurve, SolidWaterCurve, SVector, CPUDevice, GPUDevice, TableSource, select_outputs, Fix
@isdefined(synthetic_set) || include("synthetic_set.jl")

# --- Warm call, then: inferred return type; no allocation (function barrier); no runtime dispatch in EMBLEM code
_allocs(f::F, args...) where {F} = @allocated f(args...)
function contract(f::F, args...; alloc::Bool = true) where {F}
    f(args...)
    @test (Test.@inferred f(args...)) !== nothing
    alloc && @test _allocs(f, args...) == 0
    @static if RUN_JET
        JET.@test_opt target_modules = (Emblem,) f(args...)
    end
    return nothing
end

@testset "Performance contract" begin

    for F in (Float64, Float32)
        @testset "$F: constants, EoS, terms, inner, outer" begin
            c(v) = Composition(SVector{7,F}(v))
            harz = c((0.4347, 0.4597, 0.0835, 0.0090, 0.0100, 0.0001, 0.0030))
            bas  = c((0.5097, 0.0988, 0.0718, 0.1268, 0.1698, 0.0225, 0.0007))
            fe   = SolidFeCurve(F[-0.002, 0.0, 0.002], F[-12, -8, -4], F[0, 0, 0], F(-0.003))
            wc   = SolidWaterCurve(F[-6, -3, -1, 0], F[-5, -3, -2, -1.5])
            s    = Settings{F}()
            sx   = Settings{F}(extras = select_outputs(:FeR_solid, :aH2O, :H_solid, :carbon_regime))
            p    = Point(P = F(3), T = F(1600), phi = F(0.05), Oex = F(1e-4), C = F(1e-3), H = F(2e-2), solid = harz, melt = bas)
            pc   = point_constants(F(3e4), F(1600))
            tm   = point_terms(p, pc, s, fe, wc)
            f    = pc.logfO2_EMOG - 1

            contract(point_constants, F(3e4), F(1600))
            contract(zd09, SVector{7,F}(0.1, 0.5, 0.2, 0.1, 0.05, 0.0, 0.05), F(3e4), F(1600))
            contract(point_terms, p, pc, s, fe, wc)
            contract(oxygen, tm.iron_melt, f); contract(oxygen, tm.iron_solid, f)
            contract(carbon, tm.C_solid, F(-0.5), f); contract(carbon, tm.C_melt, F(-0.5), f)
            contract(hydrogen, tm.water_solid, F(-1)); contract(hydrogen, tm.water_melt, F(-1)); contract(hydrogen, tm.H2_melt, F(5))
            contract(ln_aw, tm.water, F(5), f)
            for dev in (F === Float64 ? (CPUDevice(), GPUDevice()) : (GPUDevice(),))   # Float32: GPU only
                tr = InnerTrial(p, pc, s, tm, f)
                contract(solve_inner, tr, tm, s, dev)
                o  = solve_fO2(p, pc, s, tm, dev)
                contract(solve_fO2, p, pc, s, tm, dev)                       # cold
                contract(solve_fO2, p, pc, s, tm, dev, o)                    # warm (R passes, seeded calls)
                contract(solve_fO2, p, pc, sx, point_terms(p, pc, sx, fe, wc), dev)   # extras carried
            end
        end
    end

    # Dual inputs are not in the contract: the nested-Dual path takes ~1 min to compile and analyse (its accuracy is
    # tested in test_outer.jl, locally); its return type is inferred, its internals are not (inference widens to Any
    # in the outer Newton loop on Dual values)

    # Table mode: the whole point with a workspace (0 B), and the public wrappers (inferred, dispatch-free)
    @testset "Table-mode point" begin
        ts  = synthetic_set(mktempdir()); src = TableSource(ts)
        pts, moved = synthetic_points(4)
        ws  = workspace(src)
        for s in (Settings(), Settings(extras = select_outputs(:dFMQ, :aH2O, :H_solid)))
            prev = PointState(_solve_point(ws, pts[1], src, s, CPUDevice()))
            contract((p, q) -> _solve_point(ws, p, src, s, CPUDevice(), q).result, moved[1], prev)
            contract(p -> _solve_point(ws, p, src, s, CPUDevice()).result, pts[2])
            contract(p -> solve_point(p, src, s).result, pts[3]; alloc = false)       # fresh workspace per call
            sol = solve_point(pts[3], src, s)
            contract(outputs, pts[3], sol, s; alloc = false)                        # CPU report
            # Imposed fO2: the same path without the outer root
            contract(p -> _solve_at_fO2(ws, p, src, s, -8.0, CPUDevice()).result, pts[2])
            contract(p -> solve_at_fO2(p, src, s, -8.0).result, pts[3]; alloc = false)
            # ... seeded from a previous solve of the point (curves at its R, inner state warm)
            pf = PointState(_solve_at_fO2(ws, pts[2], src, s, -8.0, CPUDevice()))
            contract((p, q, fx) -> _solve_point(ws, p, src, s, CPUDevice(), q; fix = fx).result, moved[2], pf,
                     Fix(fO2 = -8.1))
            # Open-system constraints (Fix): imposed a_C + fH2 with the outer root; fO2 from fluid saturation
            shallow = first(q for q in first(synthetic_points(40)) if q.P < s.fluid_Pmax)  # fH2 only below it
            for fx in (Fix(aC = :saturated, fH2 = 100.0), Fix(aC = :saturated, fH2 = 100.0, n = 1e-4, open = :O))
                contract(p -> _solve_point(ws, p, src, s, CPUDevice(); fix = fx).result, shallow)
                contract(p -> solve_point(p, src, s; fix = fx).result, shallow; alloc = false)
            end
        end
    end
end
