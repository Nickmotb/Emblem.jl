# Precompile workload: the calls a session makes first (table-mode point, cold and seeded, both profiles, bulk,
# report), on a tiny in-memory table set (no files, no MAGEMin). Compiled into the package image, so the first
# solve_point after `using Emblem` no longer pays the compilation of the solver.
# ======================================================================================================
# ======================================================================================================

using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    # --- A 2×2×2 set per sector: rising Fe curve, olivine-opx sb24 and buffered records with some hydrous water
    sp  = table_spec((nP = 2, nT = 2, nX = 2); fe = (nR = 6,), water = (na = 3, nRw = 2, nRu = 2))
    d   = _dims(sp)
    W   = SVector{N_NAM}(ntuple(k -> k == NAM_SLOT.ol ? 0.6 : k == NAM_SLOT.opx ? 0.4 : 0.0, N_NAM))
    rec = NAMRecord(W, W, 4.0, 0.0, 0.0, 0.01, 1.2 / 140.7 + 0.4 / 100.4, 0.6 / 140.7 + 0.4 / 100.4, 1.0)
    f   = Array{Float64}(undef, d.f)
    for i in CartesianIndices(Base.tail(d.f))
        f[:, i] .= -8 .+ 20 .* sp.R
    end
    deep = Array{Float32}(undef, d.deep); deep .= reshape(pack_deep(rec), :, ntuple(_ -> 1, 5)...)
    um   = Array{Float32}(undef, d.um);   um .= reshape(pack_um(rec), :, ntuple(_ -> 1, 5)...)
    ts  = TableSet("", sp, f, zeros(Float32, d.f), fill(-6.0, d.qfm), deep, um)
    src = TableSource(ts)
    pts = [Point(P = P, T = 1500.0, phi = phi, Oex = 1e-4, C = 1e-4, H = 1e-2, solid = table_solid(0.2),
                 melt = Composition(BASALT)) for (P, phi) in ((3.0, 0.05), (30.0, 0.0))]
    @compile_workload begin
        s = Settings()
        for p in pts
            o = solve_point(p, src, s)
            solve_point(p, src, s, CPUDevice(), o)
            solve_point(p, src, s, GPUDevice())
            solve_at_fO2(p, src, s, o.result.logfO2 - 1)
            p.P <= s.fluid_Pmax && solve_point(p, src, s; fix = Fix(aC = :saturated, fH2 = 100.0))
            outputs(p, o, s)
            report(devnull, o)
            report(devnull, o; extras = false)
            report(devnull, p, o.result, s)
        end
        st = [PointState{Float64}(s) for _ in pts]
        solve_points(pts, src, s; ntasks = 1)
        solve_points(pts, src, s; ntasks = 1, state = st)
    end
end
