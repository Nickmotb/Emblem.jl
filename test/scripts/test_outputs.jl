using Emblem: logfO2_FMQ, logfO2_IW, reference_buffers, select_outputs, check_extras, Extra, Settings, CPUDevice,
              GPUDevice, Result, report, outputs, solve_point, TableSource
@isdefined(synthetic_set) || include("synthetic_set.jl")

@testset "Outputs: buffers and selection" begin

    @testset "SLB buffers vs TOex" begin
        # TOex.jl section 4c at (P [GPa], T [K]): FMQ, IW
        ref = ((1e-4, 1200.0, -12.3161520359432, -16.0762833490843), (3.0, 1500.0, -6.23594523328904, -10.3288933538809),
               (15.0, 1800.0, 1.23385981920486, -3.8341561543779), (25.0, 2000.0, 5.09520285219974, -0.191057736147895),
               (60.0, 2300.0, 12.7926136781792, 7.77345210850592), (120.0, 2800.0, 20.4159719034955, 16.4130750445078))
        for (P, T, fmq, iw) in ref
            @test logfO2_FMQ(1e4P, T) ≈ fmq atol = 1e-10
            @test logfO2_IW(1e4P, T) ≈ iw atol = 1e-10
        end
        # Frost (1991) within a log unit at low pressure; FMQ above IW everywhere
        for (P, T) in ((1e-4, 1200.0), (1.0, 1400.0), (3.0, 1500.0))
            Pb = 1e4P
            @test abs(logfO2_FMQ(Pb, T) - (-25096.3 / T + 8.735 + 0.110 * (Pb - 1) / T)) < 1
            @test abs(logfO2_IW(Pb, T)  - (-27489.0 / T + 6.702 + 0.055 * (Pb - 1) / T)) < 1
        end
        @test all(logfO2_FMQ(1e4P, T) > logfO2_IW(1e4P, T) for P in (1e-4, 5.0, 20.0, 60.0, 130.0), T in (1200.0, 2000.0, 3000.0)
                  if (P, T) != (1e-4, 3000.0))
        @test isnan(logfO2_FMQ(1.0, 3000.0))                     # fayalite: no stable volume at 1 bar, 3000 K
        @test isfinite(logfO2_IW(1.0, 3000.0))
        # MAGEMin QFM wins when available
        @test reference_buffers(3e4, 1500.0, -6.0).FMQ == -6.0 && reference_buffers(3e4, 1500.0).FMQ == logfO2_FMQ(3e4, 1500.0)
    end

    @testset "Selection and device rules" begin
        @test select_outputs(:aH2O, :X_H2O) === (Extra{:aH2O}(), Extra{:X_H2O}())
        @test Settings().extras === ()
        @test_throws ArgumentError select_outputs(:foo)
        @test_throws ArgumentError select_outputs(:X_fluid)                       # vector: by species
        @test_throws ArgumentError check_extras(Settings(extras = (:aH2O,)), CPUDevice())   # raw symbol
        cpu = Settings(extras = select_outputs(:dIW, :IW, :dFMQ))
        @test check_extras(cpu, CPUDevice()) === nothing
        @test_throws ArgumentError check_extras(cpu, GPUDevice())                  # SLB Gibbs: CPU only
        @test_logs (:warn,) check_extras(Settings(extras = select_outputs(:dFMQ)), GPUDevice())
        @test_logs check_extras(Settings(extras = select_outputs(:aH2O, :FeR_solid)), GPUDevice())
    end

    @testset "Report" begin
        src = TableSource(synthetic_set(mktempdir()))
        s   = Settings(extras = select_outputs(:dFMQ, :aH2O))
        pt(phi) = Point(P = 3.0, T = 1500.0, phi = phi, Oex = 1e-4, C = 1e-4, H = 1e-2, solid = table_solid(0.2),
                        melt = Composition(BASALT))
        p   = pt(0.05); sol = solve_point(p, src, s)
        full, lean = sprint(report, p, sol, s), sprint((io, a...) -> report(io, a...; extras = false), p, sol, s)
        heads = ("Point", "Budgets", "Redox", "Carbon", "Hydrogen (as H2O)", "Excess oxygen", "Water", "Selected")
        @test all(h -> occursin("\n" * h, full) && occursin("\n" * h, lean), heads)
        @test occursin("\nFluid", full) && !occursin("\nFluid", lean)                  # post-hoc only
        @test occursin("ΔFMQ", full) && !occursin("ΔFMQ", lean) && occursin("post-hoc fields", lean)
        @test occursin("dFMQ ", full) && occursin("aH2O ", full)                       # extras by name
        @test count("total", full) == 3 && !occursin("—", full)                        # three tables, melt present
        # No melt: melt rows and the melt water line marked
        p0 = pt(0.0); r0 = sprint(report, p0, solve_point(p0, src, s), s)
        @test occursin("—", r0) && occursin("no melt", r0)
        # No root: status and inputs only
        bad = sprint(report, p, (result = Result{Float64}(s), inner_iters = 0), s)
        @test occursin("NOT_SOLVED", bad) && occursin("Budgets", bad) && !occursin("Redox", bad)
        # show of Outputs: same sections without the inputs, extras unnamed
        shown = sprint(show, MIME"text/plain"(), outputs(p, sol, s))
        @test occursin("\nRedox", shown) && occursin("\nExcess oxygen", shown) && !occursin("Budgets", shown)
        @test occursin("extra 1", shown)
        # The solution alone (it carries p and s); a bulk entry with and without its point
        @test sprint(report, sol) == full && outputs(sol) == outputs(p, sol, s)
        rb = sprint(report, p, sol.result, s)
        @test occursin("Budgets", rb) && occursin("dFMQ ", rb) && !occursin("ΔFMQ", rb) && occursin("re-solve", rb)
        rr = sprint(report, sol.result)
        @test !occursin("Budgets", rr) && occursin("\nExcess oxygen", rr) && occursin("extra 1", rr)
    end
end
