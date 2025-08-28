module PlantEcoPhys_RL

using ..PlantEcoPhys_jl

using CommonRLInterface
using StaticArrays
using Statistics: mean, std

# using RLAlgorithms.Spaces: Box
# using RLAlgorithms.CommonRLExtensions

export PhotonsynEnv

const CRL = CommonRLInterface

struct PhotosynExt
    trajectory::Vector{ExternalPhotosynParams{Float64}}
    mean::SVector{3,Float64} = SVector{3,Float64}( mean(stack(struct2vec.(trajectory)); dims=2) )
    std::SVector{3,Float64} = SVector{3,Float64}( std(stack(struct2vec.(trajectory)); dims=2) )
end

Base.length(ext::PhotosynExt) = length(ext.trajectory)
Statistics.std(ext::PhotosynExt) = ext.std
Statistics.mean(ext::PhotosynExt) = ext.mean

@kwdef mutable struct PhotonsynEnv <: AbstractEnv
    internal::InternalPhotosynParams{Float64} = InternalPhotosynParams{Float64}()
    ext::PhotosynExt
    ext_index::Int = mod1(rand(Int), length(ext))
    step::Int = 0
    GS_max::Float64 = 0.5
    n_obs::Int = 1 # weather model is partially observable
    max_steps::Int = length(external_trajectory)
    Esoil_init::Float64 = 50.0
    Esoil::Float64 = Esoil_init
    temp_max::Float64 = 40.
end

struct2vec(s::ExternalPhotosynParams) = SA[s.VPD, s.PPFD, s.Tair]

function CRL.reset!(env::PhotonsynEnv)
    env.step = 0
    env.ext_index = mod1(rand(Int), length(env.ext))
    env.Esoil = env.Esoil_init # * clamp(10 * rand(), 0.5, 10.0)
    nothing
end

CRL.act!(env::PhotonsynEnv, a::AbstractArray) = act!(env, a[])
function CRL.act!(env::PhotonsynEnv, a::Real)
    # a_01 = (1 + clamp(a, -one(a), one(a)))/2
    # GS = env.GS_min + (env.GS_max - env.GS_min) * a_01
    
    # no squash, learn residual
    # a = a*env.GS_max/2
    # GS = clamp(env.nominal_action[env.idx] + a, 0.0, env.GS_max)

    GS = (a+1)/2 * env.GS_max

    A, E = PhotosynEB(env.internal, env.ext[env.ext_index], GS)
    A = max(zero(A), A)
    E = max(zero(E), E)

    env.Esoil -= E
    env.step += 1
    env.ext_index = mod1(env.ext_index + 1, length(env.ext))

    if env.Esoil <= 0 || env.internal.Tleaf >= env.temp_max
        # A = zero(A)
        A += 5.0 * (env.step - env.max_steps)
    end

    return A
end

CRL.terminated(env::PhotonsynEnv) = env.Esoil <= 0 || env.internal.Tleaf >= env.temp_max || env.step >= env.max_steps
# CommonRLExtensions.truncated(env::PhotonsynEnv) = false

function CRL.observe(env::PhotonsynEnv)
    o_E = env.Esoil/env.Esoil_init
    o_s = (env.max_steps - env.step) / env.max_steps
    o_hour = mod(env.ext_index, 24) / 23
    observation = Float32[o_E, o_s, o_hour]
    for i in 0:env.n_obs-1
        idx = mod1(env.ext_index - i, length(env.ext))
        y = struct2vec(env.ext.trajectory[idx])
        append!(observation, (y .- mean(env.ext)) ./ (1f-7 .+ std(env.ext)))
    end
    return observation
end

# CRL.observations(env::PhotonsynEnv) = Box(fill(-Inf32, 3+3*env.n_obs), fill(Inf32, 3+3*env.n_obs))
# CRL.actions(::PhotonsynEnv) = Box(SA[-1f0], SA[1f0])

end
