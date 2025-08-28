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

function f_ppfd(; t_start=6, t_end=20, ppfd_max=1500)
    y = zeros(24)
    t = t_start:t_end
    y[t_start+1:t_end+1] = @. sin((t-t_start)*pi/(t_end-t_start))
    return y * ppfd_max
end

function f_tair(; t_mid=13, high=40, low=20)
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
using RCall
@rimport plantecophys

function rectified_PhotosynEB(int, ext, gs)
    A, E = PhotosynEB(int, ext, gs)        
    A = max(zero(A), A)
    E = max(zero(E), E)
    return A, E
end

function test_r()
    Tair = f_tair(high=40, low=30)
    PPFD = f_ppfd(ppfd_max=500)
    VPD = PlantEcoPhys_jl.RHtoVPD.(50, Tair)

    df = vcat([rcopy(plantecophys.PhotosynEB(
        VPD=nothing, RH=50, Tair=Tair[i], PPFD=PPFD[i]
    )) for i in 1:24]...)
    
    # Use GS to get better values
    internal = InternalPhotosynParams()

    external_trajectory = [
        ExternalPhotosynParams(
            Tair=Tair[i], 
            VPD=VPD[i], 
            PPFD=PPFD[i]
        )
        for i in 1:24
    ]

    A = [rectified_PhotosynEB(internal, external_trajectory[i], df.GS[i])[1] for i in 1:24]
    E = [rectified_PhotosynEB(internal, external_trajectory[i], df.GS[i])[2] for i in 1:24]

    A_nom = sum(A)
    E_nom = sum(E)

    return A_nom, E_nom, df.GS
end

test_r()




# Use GS to get better values
internal = InternalPhotosynParams()

p1 = plot(; xlabel="Air Temp [C]", title="Nominal (PPFD = 1500)", xlims=(20, 50), ylims=(-2,6.5))
for gs in 0:0.1:0.5
    T_vec = Float64[]
    for T in 20:1.0:50
        external = ExternalPhotosynParams(
            Tair=T, 
            VPD=PlantEcoPhys_jl.RHtoVPD(50, T), 
            PPFD=1500.
        )

        rectified_PhotosynEB(internal, external, gs)

        push!(T_vec, internal.Tleaf)
    end

    plot!(20:50, T_vec .- (20:50); label="gs = $gs", linewidth=2)
end
plot!([20,50], [0,0]; label=false, linecolor="black", legend=false)

p2 = plot(; xlabel="Air Temp [C]", title="Nominal (PPFD = 500)", xlims=(20, 50), ylims=(-4.5,2.5), ylabel="Leaf Delta T [C]")
for gs in 0:0.1:0.5
    T_vec = Float64[]
    for T in 20:1.0:50
        external = ExternalPhotosynParams(
            Tair=T, 
            VPD=PlantEcoPhys_jl.RHtoVPD(50, T), 
            PPFD=500.
        )

        rectified_PhotosynEB(internal, external, gs)

        push!(T_vec, internal.Tleaf)
    end

    plot!(20:50, T_vec .- (20:50); label="gs = $gs", linewidth=2)
end
plot!([20,50], [0,0]; label=false, linecolor="black")

plot(p2, p1; size=(800,600), left_margin = 3Plots.mm)

savefig("Nominal_ppfd_gs.png")




Tair = f_tair(high=40, low=30)
PPFD = f_ppfd(ppfd_max=500)
VPD = PlantEcoPhys_jl.RHtoVPD.(50, Tair)

df = vcat([rcopy(plantecophys.PhotosynEB(
    VPD=nothing, RH=50, Tair=Tair[i], PPFD=PPFD[i]
)) for i in 1:24]...)

cyclic(v) = [vec(v); v[1]]

p1 = plot(0:24, cyclic(df.Tleaf2 .- Tair); linetype=:steppost, label=false, xlabel="Time [hour]", ylabel="Leaf Delta T [C]",
xlims=(0,24), linewidth=2)

p2 = plot(0:24, cyclic(df.GS); 
label=false, linetype=:steppost, xlabel="Time [hour]", ylabel="Conductance [mol / m2 / s]",
xlims=(0,24), linewidth=2)

p3 = plot(0:24, cyclic(Tair); label="Air Temp", linetype=:steppost, xlabel="Time [hour]", ylabel="Temperature [C]", 
xlims=(0,24), linewidth=2)
plot!(0:24, cyclic(df.Tleaf2); label="Leaf Temp", linetype=:steppost, linewidth=2)

p4 = plot(0:24, cyclic(PPFD); label=false, linetype=:steppost, xlabel="Time [hour]", ylabel="PPFD [umol / m2 / s]", 
xlims=(0,24), linewidth=2)

plot(p1,p2,p3,p4; size=(960,700), margins=5Plots.mm)

savefig("nom_day_500.png")

# plot(0:23, df.GS; label="Ball-Berry", linetype=:steppost)


function (gs, external_trajectory)

    # sys inputs: air temp, ppfd
    # outputs: gs, leaf temp, delta T, gs, carbon gain, water loss, 

    # Tair
    # 

    PPFD = [x.PPFD for x in external_trajectory]
    Tair = [x.Tair for x in external_trajectory]
    PPFD = [x.PPFD for x in external_trajectory]

    for i in 1:24
        
    end


    common = (linetype=:steppost, xlabel="Time [hour]", xlims=(0,24), linewidth=2)

    plot_dict = Dict()

    plot_dict["PPFD"] = plot(0:24, cyclic(PPFD); label=false, ylabel="PPFD [umol / m2 / s]")

    plot_dict["T"] = plot(0:24, cyclic(Tair); label="Air", ylabel="Temperature [C]", common...)
    plot!(plot_dict["T"], 0:24, cyclic(Tleaf); label="Leaf", common...)

    plot_dict["deltaT"] = plot(0:24, cyclic(Tleaf .- Tair); label=false, ylabel="Leaf-Air Delta [C]", common...)

    plot_dict["gs"] = plot(0:24, cyclic(gs); label=false, ylabel="Conductance [mol / m2 / s]", common...)

    plot_dict["A"] = plot(0:24, cyclic(A); label=false, ylabel="umol / m2 / s", common...)

    plot_dict["E"] = plot(0:24, cyclic(E); label=false, ylabel="mmol / m2 / s", common...)
end



## NL

using Optimization, OptimizationOptimJL

u_vec = []
for scale in [2, 4, 8]
    _, E_max, gs_nom = test_r()
    E_max *= scale

    Tair = f_tair(high=40, low=30)
    PPFD = f_ppfd(ppfd_max=500)
    VPD = PlantEcoPhys_jl.RHtoVPD.(50, Tair)

    internal = InternalPhotosynParams()

    external_trajectory = [
        ExternalPhotosynParams(
            Tair=Tair[i], 
            VPD=VPD[i], 
            PPFD=PPFD[i]
        )
        for i in 1:24
    ]

    f = OptimizationFunction() do gs, p
        A,E = 0.0, 0.0
        cost = 0.0
        for i in 1:24
            (_A, _E) = rectified_PhotosynEB(internal, external_trajectory[i], gs[i])
            (A,E) = (A,E) .+ (_A, _E)
            cost += max(0, 100*(internal.Tleaf - 40))
        end
        cost += max(0, 100*(E - E_max))
        A - cost
    end
    prob = Optimization.OptimizationProblem(f, zeros(24), lb=zeros(24), ub=0.3*ones(24), sense=MaxSense, iterations=2000) 
    solver = Optim.ParticleSwarm(lower = prob.lb, upper = prob.ub, n_particles = 100)
    sol = Optimization.solve(prob, solver)
    # sol = Optimization.solve(prob, SAMIN())

    push!(u_vec, copy(sol.u))
end

_, _, gs_nom = test_r()
u_vec = [gs_nom, u_vec...]

p1 = plot(; xlabel="Time [hour]", ylabel="Conductance [mol / m2 / s]")
for (ii,u) in enumerate(u_vec)
    plot!(0:24, cyclic(u); label="Water Scale = $(2^(ii-1))", linetype=:steppost, xlims=(0,24), linewidth=2)
end
plot!(legend=:topleft)

p2 = plot(; xlabel="Time [hour]", ylabel="Leaf Temperature [C]")
for (ii,u) in enumerate(u_vec)
    Tleaf_vec = Float64[]
    for i in 1:24
        PhotosynEB(internal, external_trajectory[i], u[i])
        push!(Tleaf_vec, internal.Tleaf)
    end
    plot!(0:24, cyclic(Tleaf_vec), linetype=:steppost, xlims=(0,24), linewidth=2, label="Water Scale = $(2^(ii-1))")
end
plot!(legend=:topleft)

plot(p1, p2; layout=(2,1), size=(960,700), margins=5Plots.mm)
savefig("optimal_500.png")


Tleaf_vec = Float64[]
for i in 1:24
    PhotosynEB(internal, external_trajectory[i], sol.u[i])
    push!(Tleaf_vec, internal.Tleaf)
end
plot(0:23, Tleaf_vec)

A,E = 0.0, 0.0
for i in 1:24
    _A, _E = PhotosynEB(internal, external_trajectory[i], sol.u[i])        
    _A = max(zero(_A,), _A)
    _E = max(zero(_E,), _E)
    (A,E) = (A,E) .+ (_A, _E) # .* 0.99 ^ (i-1)
end
E
A




plot(sol.u)
plot!(df.GS)
savefig("temp.png")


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