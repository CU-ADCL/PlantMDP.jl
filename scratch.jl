includet("Hydraulics.jl")
using .Hydraulics
using .Hydraulics: State, TreeSimParams, dynamics
using ProgressMeter
using UnicodePlots

function test_Q(Q_max; kwargs...)
    params = TreeSimParams(; kwargs...)
    state = initial_state(params)
    dt = 0.1
    history = [state]

    for (i,t) in enumerate(0:0.1:24*60*60)
        Q_out = Q_max * sin(pi/24 * t)^2
        delta = dt * dynamics(state, Q_out, params)
        state += delta

        if mod(i, 600) == 0
            push!(history, state)
        end
        
        if isdead(state)
            break
        end
    end

    return history
end

kg_to_mol(x) = x / 18e-3
mol_to_kg(x) = x * 18e-3

function test_Q_results(; n_x=200, kwargs...)
    mols = logrange(1e-3, 1, n_x)
    P_end = similar(mols)
    @showprogress for i in keys(mols)
        Q_max = mol_to_kg(mols[i])
        history = test_Q(Q_max; kwargs...)
        P_end[i] = history[end].P[end]
    end
    return mols, P_end
end
