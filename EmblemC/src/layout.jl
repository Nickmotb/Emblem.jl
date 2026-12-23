# The C boundary's data layout: the single source for the library, the generated C header and the Fortran module.
# Per cell, all Float64 (C double, Fortran real(c_double)); column-major in Fortran: in(NIN, n), out(NOUT, n),
# state(NSTATE, n).
# ======================================================================================================

# --- Input per cell: budgets as mass fractions of the cell; solid and melt as basalt fractions of the loaded table set's
#     harzburgite-basalt line (Earth's, or the set's scenario line). These NIN base rows are followed by the cell's
#     exotic fractions when the caller named K exotic slices (emblem_exotic_setup, before emblem_init): rows NIN+1..NIN+K
#     the solid's fractions in them, NIN+K+1..NIN+2K the melt's, in the caller's name order (stride NIN + 2K; K = 0:
#     the base rows only). A composition is (1 − Σy)·line(x) + Σ y_k·slice_k; each y ≥ 0, Σy ≤ 1 (else INVALID_INPUT)
const INPUT_NAMES = (:P,        # pressure [GPa]
                     :T,        # temperature [K]
                     :phi,      # melt mass fraction [-]: silicate melt / rock, dissolved volatiles not counted
                     :Oex,      # excess oxygen [-], signed
                     :C,        # carbon [-]
                     :H,        # hydrogen as H2O [-]
                     :x_solid,  # basalt fraction of the solid's line part [-], 0..1
                     :x_melt,   # basalt fraction of the melt's line part [-], 0..1
                     :Tdry)     # dry melting temperature of the cell at its melt fraction [K]; NaN or <= 0: EMBLEM's default dry solidus
const NEXO     = Emblem.MAX_EXOTIC        # most exotic slices a caller can name
const EXO_NLEN = 16                       # characters per slice name (emblem_exotic_setup; blank-padded)
const NOX      = Emblem.N_OXIDES          # oxides of a slice composition (emblem_exotic_oxides: SiO2 MgO FeO CaO Al2O3 Na2O Cr2O3)

# --- Output per cell: the Result fields after status and iters (fractions of the cell mass, Csat in wt%), the
#     extras below, then the cell's Oex (the input for closed solves, the implied budget for imposed-fO2 solves)
const CORE_NAMES  = (:logfO2, :O_solid, :O_melt, :O_meltCO2, :O_carbonate, :O_fluid, :O_meltH2,
                     :C_graphite, :C_carbonate, :C_melt, :C_fluid,
                     :H_solid, :H_melt, :H_meltH2, :H_fluid,
                     :Csat_solid, :Csat_melt)
const EXTRA_NAMES = (:FeR_solid, :FeR_melt, :metal_wt, :dFMQ, :n_fluid,
                     :X_CH4, :X_H2O, :X_CO2, :X_H2, :X_CO, :X_O2, :X_C2H6, :V_fluid,
                     :aH2O, :fH2, :S_H2O_melt, :S_OH_melt,
                     :has_fluid, :graphite, :carbonate, :redox_regime, :carbon_regime, :out_of_grid,
                     :FeM_solid, :FeR_bulk, :XCO2_melt, :XH2_melt,
                     :Cw_solid,   # solid water capacity at the solved a_H2O [wt%], with S_H2O_melt + S_OH_melt the D for Katz
                     :solve_us,   # wall time spent on the cell [µs]: its predicted cost at the next step
                     # Melting: the cell melts further where T > Tdry - dT; the melt fraction is the caller's to change
                     :dT,         # depression of the melting temperature by the volatiles in the melt [K] (no melt: the incipient one)
                     :ddT_dphi,   # its slope in the melt fraction at fixed budgets, T and Tdry [K] (setting slopes; else NaN; NaN too where S_eq > 0: start from S_eq)
                     :ddT_dT,     # its slope in temperature at fixed budgets and Tdry [-] (setting slopes; else NaN)
                     :S_eq,       # silicate the liquid of a melt-free cell holds beside the solid [g / g cell], at most 1 (0: no liquid, or melt present)
                     :w_silicate) # silicate mass fraction of that liquid [-] (0: none)
const OUTPUT_NAMES = (CORE_NAMES..., EXTRA_NAMES..., :Oex)

# --- Settings the caller may set (emblem_settings, before emblem_init); NaN keeps EMBLEM's default
const SETTING_NAMES = (:fluid_Pmax,   # GPa; above it the liquids hold water, carbonate and silicate alone
                       :silicate,     # 1: the free fluid holds silicate (default); 0: pure C-O-H fluid
                       :slopes)       # 1: ddT_dphi and ddT_dT are computed (two more seeded solves per cell, three without melt; CPU); 0 (default): NaN

# --- Capacity-only call (emblem_capacity_cells), per item, no solve: the solid's water capacity at a_H2O = 1 at Fe³⁺/ΣFe
#     FeR and the melt's water solubility at a_H2O = 1, wt% (as the outputs Csat_solid, Csat_melt of a solve at that FeR)
const CAP_INPUT_NAMES  = (:P,        # pressure [GPa]
                          :T,        # temperature [K]
                          :x_solid,  # basalt fraction of the solid's line part [-], 0..1
                          :x_melt,   # basalt fraction of the melt's line part [-], 0..1
                          :FeR)      # Fe³⁺/ΣFe of the solid [-], -2..1 (below 0: Fe metal)
#     ... then, with K exotic names, the solid's K fractions and the melt's K fractions (stride NCIN + 2K)
const CAP_OUTPUT_NAMES = (:Csat_solid, :Csat_melt)
const NCIN   = length(CAP_INPUT_NAMES)
const NCOUT  = length(CAP_OUTPUT_NAMES)

# --- Iron-wüstite buffer of solved cells (emblem_iw_cells), per item: the SLB IW buffer at (P, T) and log10 fO2 relative
#     to it (a solve's ΔIW from its output; not part of the solve's rows)
const IW_INPUT_NAMES  = (:P,        # pressure [GPa]
                         :T,        # temperature [K]
                         :logfO2)   # log10 fO2 of the cell (a solve's logfO2 output)
const IW_OUTPUT_NAMES = (:IW, :dIW)
const NIWIN  = length(IW_INPUT_NAMES)
const NIWOUT = length(IW_OUTPUT_NAMES)

const NIN    = length(INPUT_NAMES)
const NOUT   = length(OUTPUT_NAMES)
const NEXTRA = length(EXTRA_NAMES)
const NSET   = length(SETTING_NAMES)

# --- fO2 frame of the imposed-fO2 solve
const FRAME_ABS  = Cint(0)            # absolute log10 fO2
const FRAME_DFMQ = Cint(1)            # log10 fO2 − FMQ (EMBLEM's FMQ)
const FRAME_DIW  = Cint(2)            # log10 fO2 − IW (SLB)

# --- Device modes and device ids
const DEVICE_AUTO = Cint(0)
const DEVICE_CPU  = Cint(1)
const DEVICE_GPU  = Cint(2)

# --- Return codes of the entry points
const OK              = Cint(0)
const ERR_NOT_READY   = Cint(1)       # emblem_init not called (or failed)
const ERR_INIT        = Cint(2)       # tables could not be loaded
const ERR_ARGUMENT    = Cint(3)       # bad argument (n < 0, null pointer, unknown frame or mode)
const ERR_NO_GPU      = Cint(4)       # GPU required but unavailable (or a CPU-only build)
const ERR_INTERNAL    = Cint(5)       # an unexpected exception in the call
const ERR_EXOTIC      = Cint(6)       # an exotic slice named in emblem_exotic_setup is not in the loaded table set
const CELL_ERROR      = Cint(255)

# --- emblem_last_timing / emblem_device_info vectors (append only: Fortran indexes them)
#     n_redo: cells the GPU path handed back to the CPU (re-solved there in Float64); 0 on the CPU
#     precision: bits the solve runs in (64, 32)
const TIMING_NAMES = (:wall_s, :busy_max_s, :busy_min_s, :n_seeded, :n_cold, :n_retry, :mean_iters, :device, :n_redo)
const DEVICE_NAMES = (:device, :reason, :nthreads, :gpu_mem_gb, :n_star, :cpu_rate, :gpu_rate, :precision)
const NTIMING = length(TIMING_NAMES)
const NDEVICE = length(DEVICE_NAMES)

# --- Reasons for the device choice (emblem_device_info)
const REASON_REQUESTED  = 0.0         # the mode asked for it
const REASON_NO_GPU_LIB = 1.0         # CPU-only build
const REASON_NO_DEVICE  = 2.0         # GPU library but no functional device
const REASON_CALIBRATED = 3.0         # auto: CPU for n < n*, GPU at n ≥ n*
const REASON_GPU_FAILED = 4.0         # the device failed during a solve: that call re-run on the CPU, CPU from then on
