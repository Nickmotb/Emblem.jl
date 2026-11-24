# Ethane (C2H6, ideal gas) standard-state data in Holland & Powell (1998) form, for C2H6_DATA in src/thermo/gibbs.jl. 
#
# Source: NASA Glenn thermodynamic database, 7-coefficient polynomials (200-1000-6000 K):
#   B.J. McBride, S. Gordon, M.A. Reno (1993), "Coefficients for Calculating Thermodynamic and Transport
#   Properties of Individual Species", NASA TM-4513. https://ntrs.nasa.gov/citations/19940013151
#   Entry C2H6 (note "L 8/88"), as distributed in Cantera's nasa_gas.yaml:
#   https://github.com/Cantera/cantera/blob/main/data/nasa_gas.yaml
#
# Output: H = ΔfH°(298.15), S°(298.15) from the polynomials, and Cp refit to c1 + c2·T + c3·T⁻² + c5·T⁻½
# over 298.15-3000 K.
# Run: julia dev/fit_c2h6.jl   (no dependencies)

const R_NASA = 8.31451   # J/mol/K, the value the polynomials were fitted with

const A_LO = (4.29142492, -5.5015427e-03, 5.99438288e-05, -7.08466285e-08, 2.68685771e-11, -1.15222055e+04, 2.66682316)
const A_HI = (4.04666674, 0.0153538766, -5.47039321e-06, 8.77826228e-10, -5.23167305e-14, -1.24473512e+04, -0.968683607)

coefs(T) = T <= 1000 ? A_LO : A_HI
cp(T) = (a = coefs(T); R_NASA * (a[1] + a[2] * T + a[3] * T^2 + a[4] * T^3 + a[5] * T^4))
H(T)  = (a = coefs(T); R_NASA * T * (a[1] + a[2] * T / 2 + a[3] * T^2 / 3 + a[4] * T^3 / 4 + a[5] * T^4 / 5 + a[6] / T))
S(T)  = (a = coefs(T); R_NASA * (a[1] * log(T) + a[2] * T + a[3] * T^2 / 2 + a[4] * T^3 / 3 + a[5] * T^4 / 4 + a[7]))

# Standard-state values at 298.15 K
Tr = 298.15
println("H = ΔfH°(298.15) = ", H(Tr), " J/mol")
println("S°(298.15)       = ", S(Tr), " J/mol/K")

# Cp refit to the HP form (linear least squares in c1, c2, c3, c5)
T  = vcat(Tr, 300.0:10.0:3000.0)
Cp = cp.(T)
A  = hcat(ones(length(T)), T, T .^ -2, T .^ -0.5)
c  = A \ Cp
r  = A * c .- Cp
println("c1, c2, c3, c5 = ", c)
println("max |misfit| = ", maximum(abs.(r)), " J/mol/K at T = ", T[argmax(abs.(r))], " K")
println("rms misfit   = ", sqrt(sum(abs2, r) / length(r)), " J/mol/K")
