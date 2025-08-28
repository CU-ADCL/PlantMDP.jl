module Hydraulics

# Based on "Capacitive effect of cavitation in xylem conduits: results from a 
# dynamic model" by Holtta et al.

using StaticArrays

export State
export initial_state
export TreeParams
export isdead
export dynamics

@kwdef struct State{T,N}
    P::SVector{N,T}
    PLC::SVector{N,T}
    soil_water_ratio::T
end

function Base.zero(::Type{State{T,N}}) where {T,N}
    z = zero(SVector{N,T})
    return State{T,N}(z, z, zero(T))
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

@kwdef struct TreeParams{T}
    height::T = 10. # [m]
    conductivity_leaf::T = 3e-3 # [kg / MPa / s / m]
    E::T = 1e3 # Elastic modulus of xylem conduits [MPa]
    a_PLC::T = 6.7 # [MPa]
    P50::T = -2. # [MPa]
    capacitance::T = 0.04 # leaf-area specific [kg / MPa / m^3]

    # soil / roots
    P_sat::T = -680e-6 # Soil water potential at saturation [MPa]
    theta_sat::T = 0.62 # water-to-soil volumetric ratio
    b_s::T = 4.14 # soil parameter
    root_conductance_sat::T = 42e3 # (large, leaf area specific) [kg / MPa / s / m2]
    root_conductance_init::T = 12e-3 # Initial root conductance [kg / MPa / s / m2]
    soil_depth::T = 5. # [m]
    LAI::T = 1. # leaf area to soil area ratio
    const_soil::Bool = true # enables drawdown of soil water
end

function initial_state(params::TreeParams{T}, N::Integer=8) where T
    (; a_PLC, P50, b_s, P_sat, root_conductance_init, root_conductance_sat, const_soil) = params
 
    conductance_ratio = root_conductance_init / root_conductance_sat
    Phi_ratio = conductance_ratio ^ inv(2 + 3/b_s) 
    soil_water_ratio = Phi_ratio ^ inv(b_s)
    P_soil_init = const_soil ? zero(T) : P_sat / Phi_ratio

    P = @SVector fill(P_soil_init, N)
    PLC, _ = get_PLC(P, P50, a_PLC)

    return State{T, N}(; P, PLC, soil_water_ratio)
end

isdead(state::State) = state.soil_water_ratio <= 0 || any(>(0.7), state.PLC[end])

midpoint(v::SVector{N}) where N = SVector(ntuple(i->(1//2)*(v[i]+v[i+1]), Val(N-1)))

function dynamics(state::State{T,N}, Q_out::T, params::TreeParams{T}) where {T,N}
    isdead(state) && return zero(State{T,N})
    
    k_s = root_conductance(params, state) 
    P_s = soil_potential(params, state)
    Q_in = water_to_plant(params, state, k_s, P_s)
    soil_water_dot = soil_water_ratio_change(params, state, Q_in)
    PLC_dot, P_dot = stem_dynamics(params, state, Q_in, Q_out)
    
    return State(P=P_dot, PLC=PLC_dot, soil_water_ratio=soil_water_dot)
end

function root_conductance(params::TreeParams{T}, state::State{T}) where T
    scale = state.soil_water_ratio ^ (2 * params.b_s + 3)
    return scale * params.root_conductance_sat 
end

function soil_potential(params::TreeParams{T}, state::State{T}) where T
    params.const_soil && return zero(T)
    return params.P_sat * state.soil_water_ratio ^ -params.b_s
end

function water_to_plant(params::TreeParams{T}, state::State{T,N}, k_s::T, P_s::T) where {T,N}
    dx = params.height / N
    coeff = dx/2 * k_s / params.conductivity_leaf
    P_root_stem = (state.P[1] + coeff * P_s) / (1 + coeff)
    Q = k_s * (P_s - P_root_stem)
    return Q
end

function soil_water_ratio_change(params::TreeParams{T}, state::State{T}, Q::T) where T
    vol_water_in_per_area = -Q * params.LAI / rho
    vol_water_in_per_volume = vol_water_in_per_area / params.soil_depth
    theta_dot = params.const_soil ? zero(T) : vol_water_in_per_volume
    ratio_dot = theta_dot / params.theta_sat
    return ratio_dot
end

function stem_dynamics(params::TreeParams{T}, state::State{T,N}, Q_in::T, Q_out::T) where {N,T}
    (; E, height, a_PLC, P50, capacitance) = params
    
    dx = height / N
    inv_C = inv(dx * capacitance)

    PLC, dPLC_dP = get_PLC(state.P, P50, a_PLC)
    dQ      = flow_dynamics(params, state, Q_in, Q_out)
    delta   = @. (PLC >= state.PLC) & (dQ > 0)
    P_dot   = @. -inv_C * dQ / (1 - E * dPLC_dP * delta)
    PLC_dot = @. dPLC_dP * delta * P_dot

    return PLC_dot, P_dot
end

function get_PLC(P, P50, a_PLC)
    PLC = @. inv(1 + exp(a_PLC * (P - P50)))
    dPLCdP = @. -a_PLC * PLC * (1 - PLC)
    return PLC, dPLCdP
end

function flow_dynamics(params::TreeParams{T}, state::State{T,N}, Q_in::T, Q_out::T) where {T,N}
    dx = params.height / N
    conductance = params.conductivity_leaf / dx

    Q = [
        SA[Q_in]; 
        -conductance * (1 .- midpoint(state.PLC)) .* diff(state.P); 
        SA[Q_out] 
    ]

    return diff(Q)
end

function replicate_paper()
    params = TreeParams()
    state = initial_state(params)
    state_hist = [state]
    dt = 0.01
    day = 24*60*60
    Q_max = 40 * 2/day

    for (i, t) in enumerate(0:dt:day)
        Q_out = Q_max * sin(pi/day * t)^2
        state += dt * dynamics(state, Q_out, params)
        iszero(mod(i, 6000)) && push!(state_hist, state)
    end

    #= 
    plt = plot(range(0, 24, length=1441), map(x->x.P[end], state_hist);
        label = "",
        xlim = (0, 24),
        xlabel = "Time [hours]",
        ylim = (-5, 0),
        ylabel = "Xylem Water Potential [MPa]",
    )
    display(plt)
    =#

    return state_hist
end

end
