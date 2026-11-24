# Initialize constant isbits parameters for the solver (physical, unit conversions, and mms).
# ===============================================================================================
# ===============================================================================================

# --- Fundamental constants (CODATA 2018, exact SI values)
const R_GAS = 8.31446261815324   # [J mol⁻¹ K⁻¹]  (not `R`: R is the Fe³⁺ ratio in the solver)
const N_A   = 6.02214076e23      # [mol⁻¹]

# --- Unit conversions
const GPA_TO_BAR = 1.0e4         # [bar GPa⁻¹]
const BAR_TO_GPA = 1.0e-4        # [GPa bar⁻¹]
const KJ_TO_J    = 1.0e3         # [J kJ⁻¹]
const T_ZERO_C   = 273.15        # [K] at 0 °C
const LN10       = log(10.0)     # [ln 10]

# --- Standard atomic weights (rounded from IUPAC 2021) [g mol⁻¹]
const ATOMIC_MASS = (
    H  = 1.008,  C  = 12.011, O  = 15.999, Na = 22.990, Mg = 24.305,
    Al = 26.982, Si = 28.085, Ca = 40.078, Cr = 51.996, Fe = 55.845,
)

# --- Solid and Melt phase composition (ATOMIC_MASS branch) [g mol⁻¹]
const OXIDE_MASS = let A = ATOMIC_MASS
    (
         SiO2 = A.Si + 2A.O   ,    MgO = A.Mg + A.O   ,
          FeO = A.Fe + A.O    ,    CaO = A.Ca + A.O   ,
        Al2O3 = 2A.Al + 3A.O  ,   Na2O = 2A.Na + A.O  ,
        Cr2O3 = 2A.Cr + 3A.O  ,  Fe2O3 = 2A.Fe + 3A.O  ,
    )
end

# --- C-O-H fluid species (ATOMIC_MASS branch) [g mol⁻¹]
const SPECIES_MASS = let A = ATOMIC_MASS
    (
        CH4  = A.C + 4A.H  ,  H2O  = 2A.H + A.O,
        CO2  = A.C + 2A.O  ,   H2  = 2A.H,
        CO   = A.C + A.O   ,   O2  = 2A.O,
        C2H6 = 2A.C + 6A.H,
    )
end
