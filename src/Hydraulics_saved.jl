module Hydraulics

# Based on "Capacitive effect of cavitation in xylem conduits: results from a 
# dynamic model" by Holtta et al.

using StaticArrays

export State
export initial_state
export TreeParams
export isdead

@kwdef struct State{T,N}
    P::SVector{N,T}
    PLC::SVector{N,T}
    soil_water_ratio::T
end

function Base.zero(::Type{State{T,N}}) where {N,T}
    z = zero(SVector{N,T})
    return State{N,T}(z, z, zero(T))
end

function Base.:+(x::S, y::S) where S<:State
    return S(
        P = x.P + y.P, 
        PLC = x.PLC + y.PLC, 
        soil_water_ratio = x.soil_water_ratio + y.soil_water_ratio
    )
end

Base.:*(x, s::State{T}) where T = convert(T, x) * s
function Base.:*(x::T, s::State{T}) where T
    return State(
        P = x * s.P, 
        PLC = x * s.PLC, 
        soil_water_ratio = x * s.soil_water_ratio
    )
end

const rho = 1000. # water density [kg / m^3]
const g = 9.81 # accel due to gravity [m / s^2]
const M_H2O = 0.018 # molar mass of water [kg / mol]

@kwdef struct TreeParams{T}
    height::T = 10. # [m]
    leaf_sap_ratio::T = 25. # [m2 leaf / m2 sapwood]
    alpha::T = 1. # saturation fraction [m3 water / m3 sapwood]
    K_leaf::T = 3e-3 # [kg / MPa / s / m]
    E::T = 1e3 # Elastic modulus of xylem conduits [MPa]
    a_PLC::T = 6.7 # [MPa]
    P50::T = -2. # [MPa]
    
    # soil / roots
    P_sat::T = -0.68e-3 # Soil water potential at saturation [MPa]
    R_d::T = 5. # Rooting depth [m]
    b_s::T = 4.14 #  []
    theta_sat::T = 0.62 # []
    LAI::T = 1. # [m2 leaf / m2 soil]
    k_s_init::T = 12e-3 # Initial root conductance [kg / MPa / s]
    k_s_sat::T = 42_163. # Saturation root conductance (large) [kg / MPa / s]
    drought::Bool = false # enables drawdown of soil water
end

function get_PLC(P, P50, a_PLC)
    PLC = @. inv(1 + exp(a_PLC * (P - P50)))
    dPLCdP = @. -a_PLC * PLC * (1 - PLC)
    return PLC, dPLCdP
end

function initial_state(params::TreeParams{T}, N::Integer=8) where T
    (; a_PLC, P50, b_s, theta_sat, P_sat, k_s_init, k_s_sat, drought) = params
  
    Phi_ratio_init = (k_s_init / k_s_sat) ^ inv(2 + 3/b_s) # phi_e / phi_s
    soil_water_ratio = Phi_ratio_init ^ inv(b_s)
    P_soil_init = drought ? P_sat / Phi_ratio_init : zero(T)

    P = @SVector fill(P_soil_init, N)
    PLC = get_PLC(P, P50, a_PLC)[1]

    return State{T, N}(; P, PLC, soil_water_ratio)
end

isdead(state::State) = state.soil_water_ratio <= 0 || any(>(0.8), state.PLC[end])

midpoint(v::SVector{N}) where N = SVector(ntuple(i->(1//2)*(v[i]+v[i+1]), Val(N-1)))

function dynamics(state::State{T,N}, Q_out::T, params::TreeParams{T}) where {T,N}
    isdead(state) && return zero(State{T,N})
    Q_in, soil_water_dot = root_Q(params, state)
    PLC_dot, P_dot = stem_dynamics(params, state, Q_in, Q_out)
    return State(P=P_dot, PLC=PLC_dot, soil_water_ratio=soil_water_dot)
end

function root_Q(params::TreeParams{T}, state::State{T,N}) where {T,N}
    (; theta_sat, b_s, P_sat, k_s_sat, R_d, LAI, drought) = params
    theta_ratio = state.soil_water_ratio
    k_s = k_s_sat * theta_ratio ^ (2b_s + 3)
    P_s = drought ? P_sat * theta_ratio ^ -b_s : zero(T)
    Q = k_s * (P_s - P_root_stem(params, P_s, k_s, state.P[1], N))
    ratio_dot = drought ? -Q * LAI / (rho * R_d * theta_sat) : zero(T)
    return Q, ratio_dot
end

function P_root_stem(params::TreeParams, P_s, k_s, P1, N)
    # P1 is P(x = dx/2)
    # Assume PLC(x = 0) = 0 <== maybe need to improve on that
    # use Q(x=0) = -K_max dP(x=0)/dt = k_s (P_s - P(x=0))
    # then taylor expand around P(x = 0)
    dx = params.height / N
    coeff = dx/2 * k_s / params.K_leaf
    return (P1 + coeff * P_s) / (1 + coeff)
end

function stem_dynamics(params::TreeParams{T}, state::State{T,N}, Q_in::T, Q_out::T) where {N,T}
    (; E, height, K_leaf, a_PLC, P50, alpha, leaf_sap_ratio) = params
    (; P, PLC) = state
    
    dx = height / N
    kappa = -leaf_sap_ratio * E / (rho * alpha * dx) # inverse capacitance
    
    f_PLC, f_dPLCdP = get_PLC(P, P50, a_PLC)
    dQ      = flow_dynamics(params, state, Q_in, Q_out)
    delta   = @. (dQdx > 0) & (f_PLC >= PLC)
    P_dot   = @. kappa * dQ / (1 - E * f_dPLCdP * delta)
    PLC_dot = @. delta * f_dPLCdP * P_dot

    return PLC_dot, P_dot
end

function flow_dynamics(params, state::State{T,N}, Q_in, Q_out) where {T,N}
    (; height, K_leaf) = params
    (; P, PLC) = state
   
    dx = height / N

    Q = [
        SA[Q_in]; 
        -K_leaf / dx * (1 .- midpoint(PLC)) .* diff(P); 
        SA[Q_out] 
    ]

    return diff(Q)
end

end
