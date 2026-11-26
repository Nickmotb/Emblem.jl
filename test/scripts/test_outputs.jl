using EMBLEM: logfO2_FMQ, logfO2_IW, reference_buffers, select_outputs, check_extras, Extra, Settings, CPUDevice,
              GPUDevice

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
end
