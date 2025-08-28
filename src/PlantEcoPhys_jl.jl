module PlantEcoPhys_jl

export InternalPhotosynParams, ExternalPhotosynParams, PhotosynEB, PhotosynEB_BB

const Boltz      = 5.67e-8   # w M-2 K-4
const Emissivity = 0.95      # -
const LatEvap    = 2.54      # MJ kg-1
const CPAIR      = 1010.0    # J kg-1 K-1
const H2OLV0     = 2.501e6   # J kg-1
const H2OMW      = 18e-3     # J kg-1
const AIRMA      = 29.e-3    # mol mass air (kg/mol)
const AIRDENS    = 1.204     # kg m-3
const UMOLPERJ   = 4.57
const DHEAT      = 21.5e-6   # molecular diffusivity for heat  
const RGas       = 8.314
const GCtoGW     = 1.57
const Rspecific  = 287.058   # Specific gas constant for dry air (J kg-1 K-1)

@kwdef mutable struct InternalPhotosynParams{T<:Real}
    Ap::T       = 1000. # plantecophys code?
    
    alpha::T    = 0.24  # Quantum yield of electron transport (mol mol-1)
    theta::T    = 0.85  # Shape of light response curve
    Jmax::T     = 100.  # Maximum rate of electron transport at 25 degrees C (mu mol m-2 s-1)
    Vcmax::T    = 50.   # Maximum carboxylation rate at 25 degrees C (mu mol m-2 s-1)
    
    # Day respiration rate params
    Tleaf::T    = 25.   # Leaf temperature (degrees C)
    Rd0::T      = 0.92  # Day respiration rate at reference temperature (TrefR). 
    Q10::T      = 1.92  # Temperature sensitivity of Rd.
    TrefR::T    = 25.   # Reference temperature for Rd (Celcius).
    Rdayfrac::T = 1.0   # Ratio of Rd in the light vs. in the dark.
    
    # Vcmax temperature response parameters
    EaV::T      = 58_550. # 72_000 J/mol ctsm
    EdVC::T     = 200_000. # 200_000 J/mol ctsm
    delsC::T    = 629.26
    
    # Jmax temperature response parameters
    EaJ::T      = 29_680. # 50_000 J/mol ctsm
    EdVJ::T     = 200_000. # 200_000 J/mol ctsm
    delsJ::T    = 631.88
    
    Wleaf::T    = 0.02      # leaf width (m) 
    StomatalRatio::T = 1.   # 2 for amphistomatous
    LeafAbs::T  = 0.86      # in shortwave range, much less than PAR
end

@kwdef struct EBParams{T<:Real} 
    Wleaf::T    = 0.02      # leaf width (m) 
    StomatalRatio::T = 1.   # 2 for amphistomatous
    LeafAbs::T  = 0.86      # in shortwave range, much less than PAR
end

@kwdef struct ExternalPhotosynParams{T<:Real} 
    VPD::T  = 1.5      # Vapour pressure deficit (kPa) (can be calulated from relative humidity)
    Ca::T   = 400.     # Atmospheric CO2 concentration (ppm)
    PPFD::T = 1500.    # Photosynthetic photon flux density ('PAR') (mu mol m-2 s-1)
    Patm::T = 100.     # Atmospheric pressure (kPa). Setting only Patm does not correct for atmospheric pressure effects on photosynthesis rates.
    Tair::T = 25.
    Wind::T = 2.    
end

function PhotosynEB(internal::InternalPhotosynParams, external::ExternalPhotosynParams, GS)
    a = internal.Tleaf = external.Tair - 15
    fa, _ = LeafEnergyBalance(internal, external, GS)
    @assert fa<0 "Lower bound insufficient"

    b = internal.Tleaf = external.Tair + 15
    fb, _ = LeafEnergyBalance(internal, external, GS)
    @assert fb>0 "Upper bound insufficient"

    c = internal.Tleaf = (a + b) / 2
    fc, E = LeafEnergyBalance(internal, external, GS)

    n = 0
    while !(fc≈0) && (b-a)/2 > 0.001
        n += 1
        @assert n < 100 "Root finding failed"

        if sign(fc) == sign(fa)
            a = c
            fa = fc
        else
            b = c
            fb = fc
        end

        c = internal.Tleaf = (a + b) / 2
        fc, E = LeafEnergyBalance(internal, external, GS)
    end
        
    Am = photosyn(internal, external, GS)

    return Am, E
end

function secant_method(f, x1, x2; delta_x = 1e-3)
    f1 = f(x1)
    f2 = f(x2)
    
    @assert sign(f1 * f2) < 0 "Both provided inputs evalutate to the same sign"

    x_lb = f1 < 0 ? x1 : x2
    x_ub = f1 < 0 ? x2 : x1

    while x_ub - x_lb > delta_x
        x_c = 0.5 * (x_lb + x_ub)
        f_c = f(x_c)

        if f_c == 0
            x_lb = x_ub = x_c
        elseif sign(f_c) < 0
            x_lb = x_c
        else
            x_ub = x_c
        end
    end

    return 0.5 * (x_lb + x_ub)
end

function PhotosynEB_BB(internal::InternalPhotosynParams, external::ExternalPhotosynParams, g1)
    a = internal.Tleaf = external.Tair - 15
    _, GS = photosyn_BB(internal, external, g1)
    fa, _ = LeafEnergyBalance(internal, external, GS)
    @assert fa<0 "Lower bound insufficient"

    b = internal.Tleaf = external.Tair + 15
    _, GS = photosyn_BB(internal, external, g1)
    fb, _ = LeafEnergyBalance(internal, external, GS)
    @assert fb>0 "Upper bound insufficient"

    c = internal.Tleaf = (a + b) / 2
    _, GS = photosyn_BB(internal, external, g1)
    fc, E = LeafEnergyBalance(internal, external, GS)

    n = 0
    while !(fc≈0) && (b-a)/2 > 0.001
        n += 1
        @assert n < 100 "Root finding failed"

        if sign(fc) == sign(fa)
            a = c
            fa = fc
        else
            b = c
            fb = fc
        end

        c = internal.Tleaf = (a + b) / 2
        _, GS = photosyn_BB(internal, external, g1)
        fc, E = LeafEnergyBalance(internal, external, GS)
    end
        
    Am = photosyn(internal, external, GS)

    return Am, E, GS
end

function LeafEnergyBalance(internal::InternalPhotosynParams, external::ExternalPhotosynParams, GS)
    (; Tleaf, Wleaf, StomatalRatio, LeafAbs) = internal
    (; VPD, PPFD, Patm, Tair, Wind) = external

    # Density of dry air
    AIRDENS = Patm * 1000 / (Rspecific * Tk(Tair)) # ideal gas law

    # Latent heat of water vapour at air temperature (J mol-1)
    LHV = (H2OLV0 - 2.365e3 * Tair) * H2OMW

    # Const s in Penman-Monteith equation  (Pa K-1)
    SLOPE = (esat(Tair + 0.1) - esat(Tair)) / 0.1

    # Radiation conductance (mol m-2 s-1)
    Gradiation = 4*Boltz*Tk(Tair)^3 * Emissivity / (CPAIR * AIRMA)

    # See Leuning et al (1995) PC&E 18:1183-1200 Appendix E
    # Boundary layer conductance for heat - single sided, forced convection
    CMOLAR = Patm*1000 / (RGas * Tk(Tair))
    Gbhforced = 0.003 * sqrt(Wind/Wleaf) * CMOLAR

    # Free convection
    GRASHOF = 1.6e8 * abs(Tleaf-Tair) * (Wleaf^3) # Grashof number
    Gbhfree = 0.5 * DHEAT * (GRASHOF^0.25) / Wleaf * CMOLAR

    # Total conductance to heat (both leaf sides)
    Gbh = 2 * (Gbhfree + Gbhforced)

    # Heat and radiative conductance
    Gbhr = Gbh + 2 * Gradiation

    # Boundary layer conductance for water (mol m-2 s-1)
    Gbw = StomatalRatio * 1.075 * Gbh  # Leuning 1995
    gw = GS * Gbw / (GS + Gbw)

    # Rnet
    Rsol = 2*PPFD/UMOLPERJ   # W m-2

    # Isothermal net radiation (Leuning et al. 1995, Appendix)
    ea = esat(Tair) - 1000*VPD
    ema = 0.642*(ea/Tk(Tair))^(1/7)
    Rnetiso = LeafAbs*Rsol - (1 - ema)*Boltz*Tk(Tair)^4 # isothermal net radiation

    # Isothermal version of the Penmon-Monteith equation
    GAMMA = CPAIR*AIRMA*Patm*1000/LHV
    ET = (1/LHV) * (SLOPE * Rnetiso + 1000*VPD * Gbh * CPAIR * AIRMA) / (SLOPE + GAMMA * Gbhr/gw)

    # Latent heat loss
    lambdaET = LHV * ET

    # Heat flux calculated using Gradiation (Leuning 1995, Eq. 11)
    H2 = (Rnetiso - lambdaET) / (1 + Gradiation/Gbh)

    # Leaf-air temperature difference recalculated from energy balance.
    # (same equation as above!)
    Tleaf2 = Tair + H2/(CPAIR * AIRDENS * (Gbh/CMOLAR))

    # Difference between input Tleaf and calculated, this will be minimized.
    EnergyBal = Tleaf - Tleaf2

    ELEAFeb = 1000*ET

    return EnergyBal, ELEAFeb
end

function photosyn(internal::InternalPhotosynParams, external::ExternalPhotosynParams, GS)
    (; Ap, alpha, theta, Tleaf, Rd0, Q10, TrefR, Rdayfrac) = internal
    (; VPD, Ca, PPFD, Patm, Tair, Wind) = external
    
    (GS <= 0) && return 0.0

    Vcmax, Jmax = correct_Vc_J(internal)

    Rd = get_Rd(Tleaf, Rd0, Q10, TrefR, Rdayfrac) # Day respiration rate (mu mol m-2 s-1)
    GammaStar = TGammaStar(Tleaf, Patm)
    GC = GS / GCtoGW

    Ac = rubisco_carbon(Tleaf, Patm, GC, Rd, Vcmax, Ca, GammaStar)
    Aj = electron_carbon(PPFD, alpha, Jmax, theta, GC, Rd, Ca, GammaStar)
    Am = final_carbon(Ac, Aj, Ap, Rd)

    return Am
end

function photosyn_BB(internal::InternalPhotosynParams, external::ExternalPhotosynParams, g1)
    (; Ap, alpha, theta, Tleaf, Rd0, Q10, TrefR, Rdayfrac) = internal
    (; VPD, Ca, PPFD, Patm, Tair, Wind) = external

    Vcmax, Jmax = correct_Vc_J(internal)

    Rd = get_Rd(Tleaf, Rd0, Q10, TrefR, Rdayfrac) # Day respiration rate (mu mol m-2 s-1)
    GammaStar = TGammaStar(Tleaf, Patm)
    VJ = Jfun(PPFD, alpha, Jmax, theta)/4 # Electron transport rate
    GSDIVA = (1 + g1/sqrt(VPD))/Ca

    Ac = rubisco_carbon_BB(GSDIVA, Vcmax, Rd, Ca, GammaStar, Tleaf, Patm, VJ, PPFD)
    Aj = electron_carbon_BB(GSDIVA, VJ, Rd, Ca, GammaStar, PPFD)
    Am = final_carbon(Ac, Aj, Ap, Rd)

    GS = max(0.0, GSDIVA * Am * GCtoGW)

    return Am, GS
end

function correct_Vc_J(internal::InternalPhotosynParams)
    function f_H(Tleaf, delta_S, delta_H_d)
        g(T) = 1 + exp((T * delta_S - delta_H_d) / (RGas * T))
        return g(Tk(25)) / g(Tk(Tleaf))
    end

    (; Tleaf, Vcmax, Jmax, Tleaf, EaV, delsC, EdVC, EaJ, delsJ, EdVJ) = internal

    Vcmax *= arrhenius_c(EaV, Tleaf) * f_H(Tleaf, delsC, EdVC)
    Jmax  *= arrhenius_c(EaJ, Tleaf) * f_H(Tleaf, delsJ, EdVJ)

    return Vcmax, Jmax
end

function rubisco_carbon_BB(GSDIVA, Vcmax, Rd, Ca, GammaStar, Tleaf, Patm, VJ, PPFD)
    Km = TKm(Tleaf, Patm)
    if iszero(VJ) || iszero(PPFD)
        CIC = Ca
    else
        A = GSDIVA * (Vcmax - Rd)
        B = (1. - Ca*GSDIVA) * (Vcmax - Rd) - GSDIVA * (Vcmax*GammaStar + Km*Rd)
        C = -(1. - Ca*GSDIVA) * (Vcmax*GammaStar + Km*Rd)
        CIC = QUADP(A,B,C)    
    end
    Ac = Vcmax * (CIC - GammaStar) / (CIC + Km)
    return Ac
end

function electron_carbon_BB(GSDIVA, VJ, Rd, Ca, GammaStar, PPFD)
    if iszero(VJ) || iszero(PPFD)
        CIJ = Ca
    else
        A = GSDIVA * (VJ - Rd)
        B = (1 - Ca*GSDIVA) * (VJ - Rd) - GSDIVA * (VJ*GammaStar + 2*GammaStar*Rd)
        C = -(1 - Ca*GSDIVA) * GammaStar * (VJ + 2*Rd)    
        CIJ = QUADP(A,B,C)
    end
    Aj = VJ * (CIJ - GammaStar)/(CIJ + 2*GammaStar)
    if Aj <= Rd + 1e-9
        CIJ = Ca
        Aj = VJ * (CIJ - GammaStar)/(CIJ + 2*GammaStar)
    end
    return Aj
end


function rubisco_carbon(Tleaf, Patm, GC, Rd, Vcmax, Ca, GammaStar)
    # Rubisco activity is limiting
    Km = TKm(Tleaf, Patm)
    Ac = QUADM(
        inv(GC),    
        (Rd - Vcmax)/GC - (Ca + Km),
        Vcmax * (Ca - GammaStar) - Rd * (Ca + Km)
    )
    Ac += Rd # net to gross
    return Ac
end

function electron_carbon(PPFD, alpha, Jmax, theta, GC, Rd, Ca, GammaStar)
    # Electron transport is limiting
    VJ = Jfun(PPFD, alpha, Jmax, theta)/4 # Electron transport rate
    Aj = QUADM(
        inv(GC),
        (Rd - VJ)/GC - (Ca + 2*GammaStar),
        VJ * (Ca - GammaStar) - Rd * (Ca + 2*GammaStar)
    ) 
    Aj += Rd # net to gross
    return Aj
end

function final_carbon(Ac, Aj, Ap, Rd)
    Am = -QUADP(1 - 1e-04, Ac+Aj, Ac*Aj)
    if Am > Ap
        Am = -QUADP(1 - 1e-07, Am+Ap, Am*Ap)
    end
    Am -= Rd # gross to net
    return Am
end


## === Various Utilities === ##
function Jfun(PPFD, alpha, Jmax, theta)
    temp = sqrt((alpha*PPFD + Jmax)^2 - 4 * alpha * theta * PPFD * Jmax)
    return (alpha * PPFD + Jmax - temp) / (2 * theta)
end

arrhenius_c(Ea, Tleaf, Tref = 25) = arrhenius(Ea, Tk(Tleaf), Tk(Tref))
arrhenius(Ea, Tleaf, Tref) = exp(Ea / RGas * (Tleaf - Tref) / (Tref * Tleaf))

function TGammaStar(Tleaf, Patm; Egamma=37830.0, value25=42.75)
    return value25 * arrhenius_c(Egamma, Tleaf) * Patm / 100
end

get_Rd(Tleaf, Rd0, Q10, TrefR, Rdayfrac) = Rdayfrac*Rd0*Q10^((Tleaf-TrefR)/10)

function TKm(Tleaf, Patm;
    Oi = 210,       # O2 concentration (mmol mol-1)
    Ec = 79430.0,   # activation energy for Kc 
    Eo = 36380.0,   # activation energy for Ko
    Kc25 = 404.9,   # Kc at 25C
    Ko25 = 278.4    # Ko at 25C
    )
  
    Oi = Oi * Patm / 100

    Ko = Ko25 * arrhenius_c(Eo, Tleaf)
    Kc = Kc25 * arrhenius_c(Ec, Tleaf)
    Km = Kc * (1 + Oi / Ko)
  
    return Km
end


# Arden Buck equation (old version - 1981)
# New Equations for Computing Vapor Pressure and Enhanceennt Factor
function esat(TdegC, Pa=101)
    # Pa [kPa]
    Pa_mb = 10 * Pa # [mbar]
    enhancement_factor = 1.0007 + 3.46e-6 * Pa_mb # [unitless]
    saturation_pressure = 6.1121 * exp(17.502 * TdegC / (240.97 + TdegC)) # [mbar]
    vapor_pressure = enhancement_factor * saturation_pressure # [mbar] 
    return 100 * vapor_pressure # [Pa]
end

QUADM(a,b,c) = quadratic(a,b,c)[1]
QUADP(a,b,c) = quadratic(a,b,c)[2]
function quadratic(a,b,c)
    @assert !(iszero(a) && iszero(b)) "No/inf soln"
    iszero(a) && return (-c/b, -c/b)
    disc = b^2 - 4*a*c
    @assert disc>=0 "Imaginary roots, A=$a, B=$b, C=$c"
    return (-b-sqrt(disc), -b+sqrt(disc)) ./ (2*a)
end

Tk(x::T) where T = float(x) + float(T)(273.15) # celcius to kelvin

function RHtoVPD(RH, TdegC, Pa=101)
    VPD = (1 - RH/100) * esat(TdegC, Pa) # [Pa]
    return VPD / 1000 # [MPa]
end

end
