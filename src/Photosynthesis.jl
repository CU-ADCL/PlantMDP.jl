module Photosynthesis

using Reexport

include("PlantEcoPhys_jl.jl")
@reexport using .PlantEcoPhys_jl

include("Hydraulics.jl")
@reexport using .Hydraulics

# include("PlantEcoPhys_rl.jl")
# @reexport using .PlantEcoPhys_RL

@kwdef mutable struct Plant{T,N}
    leaf::InternalPhotosynParams{T} = InternalPhotosynParams()
    hydraulics::TreeParams{T} = TreeParams()
    hydraulic_state::Hydraulics.State{T,N} = initial_state(hydraulics)
end

export Plant, step, step_bb

function step_bb(plant::Plant, external, g1=4)
    internal = plant.leaf
    A, E, GS = PhotosynEB_BB(internal, external, g1)

    Q_out = E * 18e-6

    x = plant.hydraulic_state

    dt = 0.1
    dead = false
    # n_steps = 3600 / dt
    for t in 1:36_000
        x += dt * Hydraulics.dynamics(x, Q_out, plant.hydraulics)
        dead = isdead(x)
        dead && break
    end

    plant.hydraulic_state = x

    return A, dead, GS, E
end

function step(plant::Plant, external, GS)
    internal = plant.leaf
    A, E     = PhotosynEB(internal, external, GS)

    # [E] = mmol / s / m2
    # [Q_out] = kg / s / m2
    Q_out = E * 18e-6

    x = plant.hydraulic_state

    dt = 0.1
    dead = false
    # n_steps = 3600 / dt
    for t in 1:36_000
        x += dt * Hydraulics.dynamics(x, Q_out, plant.hydraulics)
        dead = isdead(x)
        dead && break
    end

    plant.hydraulic_state = x

    return A, dead
end


end # module Photosynthesis
