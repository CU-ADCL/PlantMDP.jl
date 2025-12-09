using Photosynthesis
using Plots
using Statistics
using RLAlgorithms

CIplot(xdata, ydata; args...) = CIplot!(plot(), xdata, ydata; args...)
function CIplot!(p, xdata, ydata; Nx=500, z=1.96, k=5, c=1, label=false, plotargs...)
    dx = (maximum(xdata)-minimum(xdata))/Nx
    x = (minimum(xdata) + dx/2) .+ dx*(0:Nx-1)
    y = zeros(Nx)
    dy = zeros(Nx)
    for i in eachindex(x)
        y_tmp = ydata[(x[i]-dx*(1/2+k)) .≤ xdata .≤ (x[i]+dx*(1/2+k))]
        y[i] = mean(y_tmp)
        dy[i] = z*std(y_tmp)/sqrt(length(y_tmp))
    end
    plot!(p, x, y-dy; fillrange=y+dy, fillalpha=0.3, c, alpha=0, label=false)
    plot!(p, x, y; c, label, plotargs...)
    return p
end

function plotLoggingWrapper(env)
    hist = get_info(env)["LoggingWrapper"]
    p1 = CIplot(hist["steps"], hist["reward"], label="Undiscounted", c=1, title="Episodic Reward")
    CIplot!(p1, hist["steps"], hist["discounted_reward"], label="Discounted", c=2)
    p2 = CIplot(hist["steps"], hist["episode_length"]; title="Episode Length")
    plot(p1, p2; layout=(2,1))    
end

function f_ppfd(; t_start=6, t_end=20)
    y = zeros(24)
    t = t_start:t_end
    y[t_start+1:t_end+1] = @. sin((t-t_start)*pi/(t_end-t_start))
    return y
end

function f_tair(; t_mid=13, high=30, low=20)
    t = 0:23
    y = @. low + (high-low)*sin((t+12-t_mid)*pi/24)^2
    return y
end

function test_env(env, ac)
    reset!(env)
    env.Esoil = 41.
    t_vec = []
    s_vec = []
    a_vec = []
    r_vec = []
    for _ in 1:24
        push!(t_vec, env.idx)
        s = observe(env)
        a = ac(s)
        r = act!(env, a)
        push!(s_vec, s)
        push!(a_vec, a)
        push!(r_vec, r)
        terminated(env) && break
    end
    return stack.((t_vec, s_vec, a_vec, r_vec))
end

## RCall
# using RCall
# @rimport plantecophys
# 
# Tair = f_tair()
# PPFD = 1500*f_ppfd()
# data = [plantecophys.PhotosynEB(
#     VPD=nothing, RH=50, Tair=Tair[i], PPFD=PPFD[i]
# ) |> rcopy for i in 1:24]
# 
# df = vcat([rcopy(plantecophys.PhotosynEB(
#     VPD=nothing, RH=50, Tair=Tair[i], PPFD=PPFD[i]
# )) for i in 1:24]...)
# 
# plot(0:23, df.GS; label="Ball-Berry")
# 
# # Use GS to get better values
internal = InternalPhotosynParams()

external_trajectory = [
    ExternalPhotosynParams(
        Tair=Tair, 
        VPD=PlantEcoPhys_jl.RHtoVPD(50, Tair), 
        PPFD=1500*PPFD
    ) for (Tair, PPFD) in zip(f_tair(), f_ppfd())
]

A = [PhotosynEB(internal, external_trajectory[i], df.GS[i])[1] for i in 1:24]
E = [PhotosynEB(internal, external_trajectory[i], df.GS[i])[2] for i in 1:24]

sum(max.(0, A))
E_max = sum(E)


## NL

using Optimization, OptimizationOptimJL

const counter = Threads.Atomic{Int}(0)

f = OptimizationFunction() do gs, p
    Threads.atomic_add!(counter, 1)
    A,E = 0.0, 0.0
    for i in 1:24
        _A, _E = PhotosynEB(internal, external_trajectory[i], gs[i])
        _A = max(zero(_A,), _A)
        _E = max(zero(_E,), _E)
        (A,E) = (A,E) .+ (_A, _E)
    end

    A + min(0, 100*(E_max-E))
end
prob = Optimization.OptimizationProblem(f, zeros(24), lb=zeros(24), ub=0.5*ones(24), sense=MaxSense) 
solver = Optim.ParticleSwarm(lower = prob.lb, upper = prob.ub, n_particles = 100)
sol = Optimization.solve(prob, solver)

sol = Optimization.solve(prob, SAMIN())

plot(sol.u)
plot!(df.GS)


A = [PhotosynEB(internal, external_trajectory[i], sol.u[i])[1] for i in 1:24]
E = [PhotosynEB(internal, external_trajectory[i], sol.u[i])[2] for i in 1:24]
sum(max.(0, A))

function test_dAdE(gs; dg=0.005)
    dAdE = Float64[]
    for (_gs, _external) in zip(gs, external_trajectory)
        A1,E1 = PhotosynEB(internal, _external, _gs + 2*dg)
        A2,E2 = PhotosynEB(internal, _external, _gs + dg)
        A3,E3 = PhotosynEB(internal, _external, _gs - dg)
        A4,E4 = PhotosynEB(internal, _external, _gs - 2*dg)
        dA = -A1 + 8*A2 - 8*A3 + A4
        dE = -E1 + 8*E2 - 8*E3 + E4
        push!(dAdE, dA/dE)
    end
    return dAdE
end

# A : umol CO2 m-2 s-1
# E : mmol H20 m-2 s-1



external = ExternalPhotosynParams(Tair=40., VPD=PlantEcoPhys_jl.RHtoVPD(50, 40), PPFD=1500.)
@time PhotosynEB(internal, external, 0.2)

# # ZS: Commenting out for now. Is GS supposed to be a scalar?
# # not exactly great... fix later
# E = 0. # mmol m-2 s-1
# err = Inf
# Tleaf = 0.
# for T in external.Tair .+ (-15:0.1:15)
#     internal.Tleaf = T
#     (_err, _E) = LeafEnergyBalance(internal, external, GS)
#     if abs(_err) < err
#         Tleaf = T
#         err = abs(_err)
#         E = _E
#     end
# end
# internal.Tleaf = Tleaf
# 
# Am = photosyn(internal, external ,GS)






## RLAlgorithms


env_fun() = PhotonsynEnv(; 
    external_trajectory = [
        ExternalPhotosynParams(
            Tair=Tair, 
            VPD=PlantEcoPhys_jl.RHtoVPD(50, Tair), 
            PPFD=1500*PPFD
        ) for (Tair, PPFD) in zip(f_tair(), f_ppfd())
    ],
    Esoil_init = 41.
)

# solver = PPOSolver(; 
#     env=RewNorm(; env=LoggingWrapper(VecEnv(env_fun, n_envs=32))),
#     ac_kwargs = (; 
#         squash=true, 
#         actor_dims=[64, 64], 
#         critic_dims=[64, 64]
#     ),
#     discount=1f0, 
#     n_steps=5_000_000, 
#     lr_decay=true,
#     batch_size=128,
#     traj_len=32,
#     n_epochs = 1,
#     lr = 3e-4,
#     gae_lambda=0.95,
#     kl_targ = Inf32,
#     ent_coef = 0.0,
#     clipl2 = Inf32,
#     vf_coef = 1
# )

solver = PPOSolver(; 
    env=RewNorm(; env=LoggingWrapper(VecEnv(env_fun, n_envs=32))),
    ac_kwargs = (; 
        squash=true, 
        actor_dims=[64, 64], 
        critic_dims=[64, 64]
    ),
    discount=1f0, 
    n_steps=2_500_000, 
    lr_decay=true,
    batch_size=128,
    traj_len=32,
    n_epochs = 4,
    lr = 3e-4,
    gae_lambda=0.95,
    kl_targ = 0.02,
    ent_coef = 0.0,
    clipl2 = Inf32,
    vf_coef = 1
)

ac, solve_info = RLAlgorithms.solve(solver)

hist = get_info(solver.env)["LoggingWrapper"]
CIplot(
    hist["steps"], hist["reward"], 
    label=false, title="Episodic Reward",
)

plot!([0, 2.5e6], [139.04, 139.04]; label=false)
plot!(xlabel="Steps", ylims=(100,140))
savefig("learning curve.png")

plot([plot(x,y; label=false, title=key) for (key,(x,y)) in solve_info]...)


gs_vec = zeros(24, 100)
r_vec = zeros(100)
for i in 1:100
    t,s,a,r = test_env(env_fun(), solver.ac)
    for _t in t
        gs_vec[_t, i] = 0.5*((a[1,_t] .+ 1) ./ 2)
    end
    r_vec[i] = sum(r)
end


μ = mean(gs_vec; dims=2)
σ = std(gs_vec; dims=2)
plot(0:23, μ-σ; fillrange=μ+σ, fillalpha=0.3, c=1, alpha=0, label=false)
plot!(0:23, μ; c=1, label=false)



plot(xlims=(0,24), ylims=(0,0.3))
t,s,a,r = test_env(env_fun(), solver.ac)
plot!(t, 0.5*((a' .+ 1) ./ 2); label=false, linetype=:steppost)

plot(0:23, test_dAdE(gs; dg=0.001); ylims=(0,2.5))
plot!(0:23, test_dAdE(df.GS; dg=0.001); ylims=(0,2.5))



p = plot(
    layout=(2,2), size=(1280,720),
    left_margin=6Plots.mm, bottom_margin=5Plots.mm
)

# dA / dE Plots
sp = 2
plot!(p, 0:23, test_dAdE(sol.u); linetype=:steppost, label="NL Optimization", linewidth=2, subplot=sp)
plot!(p, 0:23, test_dAdE(df.GS); linetype=:steppost, label="Ball-Berry", linewidth=2, subplot=sp)
plot!(p, 0:23, test_dAdE(μ); linetype=:steppost, label="RL", linewidth=2, subplot=sp)
plot!(p; subplot=sp,
    xlabel="Time [hour]",
    ylabel="dA/dE [umol CO2 / mmol H20]",
    ylims=(0, 2),
    xlims=(0, 24)
)

# gs Plots
sp = 1
plot!(p, 0:23, sol.u; subplot=sp, linetype=:steppost, label="NL Optimization", linewidth=2)
plot!(p, 0:23, df.GS; subplot=sp, linetype=:steppost, label="Ball-Berry", linewidth=2)
plot!(p, 0:23, μ; subplot=sp, linetype=:steppost, label="RL", linewidth=2)
plot!(p; subplot=sp,
    xlabel="Time [hour]",
    ylabel="gs [mol / m2 / s]",
    xlims=(0, 24),
    ylims=(-0.05, 0.3)
)

# temp Plots
sp = 3
plot!(p, 0:23, f_tair(); subplot=sp, linetype=:steppost, label=false, linewidth=2)
plot!(p; subplot=sp,
    xlabel="Time [hour]",
    ylabel="Tair [C]",
    xlims=(0, 24),
    ylims=(15, 35)
)

# ppfd plots
sp=4
plot!(p, 0:23, 1500*f_ppfd(); subplot=sp, linetype=:steppost, label=false, linewidth=2)
plot!(p; subplot=sp,
    xlabel="Time [hour]",
    ylabel="PPFD [umol / m2 / s]",
    xlims=(0, 24),
    ylims=(-250, 1750)
)

savefig(p, "Sample_fit.png")
