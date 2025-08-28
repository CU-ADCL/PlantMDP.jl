using Photosynthesis
using Plots
using Statistics
using RLAlgorithms
using RCall
@rimport plantecophys

rcopy(plantecophys.PhotosynEB(
    VPD=nothing, RH=50, Tair=30, PPFD=1000
))





function get_mean(env, x, key="discounted_reward"; k=1)
    hist = get_info(env)["LoggingWrapper"]
    x_raw, y_raw = hist["steps"], hist[key]
    dx = x[2] - x[1]
    y = zeros(length(x))
    for i in eachindex(x)
        y_tmp = y_raw[(x[i]-dx*(1/2+k)) .≤ x_raw .≤ (x[i]+dx*(1/2+k))]
        y[i] = mean(y_tmp)
    end
    y
end

function f_tair(; t_mid=13, high=40, low1=20, low2=20)
    t1 = 0:11
    t2 = 12:23
    y1 = @. low1 + (high-low1)*sin((t1+12-t_mid)*pi/24)^2
    y2 = @. low2 + (high-low2)*sin((t2+12-t_mid)*pi/24)^2
    return [y1; y2]
end

function f_ppfd(; t_start=6, t_end=20, ppfd_max=1500)
    y = zeros(24)
    t = t_start:t_end
    y[t_start+1:t_end+1] = @. sin((t-t_start)*pi/(t_end-t_start))
    return y * ppfd_max
end

lows = [20, 25, 30, 30, 25, 20]
highs = [30, 35, 40, 35, 30]
ppfds = [500, 500, 500, 500, 500] # + 100*rand(5)
Tair = reduce(vcat, [f_tair(; high=highs[i], low1=lows[i], low2=lows[i+1]); for i in 1:length(highs)])
PPFD = reduce(vcat, [f_ppfd(; ppfd_max=x) for x in ppfds])
VPD = PlantEcoPhys_jl.RHtoVPD.(75, Tair)

external_trajectory = [
    ExternalPhotosynParams(
        Tair=Tair[i], 
        VPD=VPD[i], 
        PPFD=PPFD[i]
    )
    for i in 1:length(Tair)
]

external_trajectory = [
    ExternalPhotosynParams(
        Tair=30., 
        VPD=1., 
        PPFD=500.
    )
    for i in 1:100
]


internal = InternalPhotosynParams()

function test_dAdE(gs, internal, external_trajectory; dg=0.005)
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

GS = LinRange(0,0.3,100)
external = ExternalPhotosynParams(
    Tair=30., 
    VPD=1., 
    PPFD=500.
)
A = zeros(length(GS))
E = zeros(length(GS))
for i in eachindex(GS)
    A[i],E[i] = PhotosynEB(internal, external, GS[i])
end
dA = A[1:end-4] - 8*A[2:end-3] + 8*A[4:end-1] - A[5:end]
dE = E[1:end-4] - 8*E[2:end-3] + 8*E[4:end-1] - E[5:end]
plot(GS[3:end-2], dA./dE)


plot()
dade = test_dAdE(LinRange(0,0.3,100), internal, external_trajectory; dg=0.001)
plot!(max.(0, dade))



using CommonRLInterface
solver.env.env.envs[1].Esoil

df = vcat([rcopy(plantecophys.PhotosynEB(
    VPD=VPD[i], Tair=Tair[i], PPFD=PPFD[i]
)) for i in 1:length(Tair)]...)

discount = 1.0
solver = PPOSolver(; 
    env = LoggingWrapper(; discount, 
        env = VecEnv(n_envs=32) do 
            PhotonsynEnv(
                external_trajectory = external_trajectory,
                Esoil_init = 10*sum(df.ELEAF),
                GS_max = 0.3,
                nominal_action = copy(df.GS)
            )
        end
    ),
    discount, 
    n_steps = 1_000_000,
    traj_len = 128,
    batch_size = 512,
    n_epochs = 4,
    kl_targ = 0.02,
    clipl2 = 0.1,
    ent_coef = 0.05f0, # negative, something is wrong in ppo code
    lr_decay = false,
    lr = 3e-4,
    vf_coef = 0.5,
    gae_lambda = 0.9,
    ac_kwargs = (
        critic_dims = [64,64], 
        actor_dims  = [64,64], 
        squash = true,
        sde = true,
        critic_loss_transform = x -> x ./ (sum(max.(0, df.ALEAF))/2) .- 1,
        inv_critic_loss_transform = x -> (x .+ 1) .* (sum(max.(0, df.ALEAF))/2),
    )
)

ac, info_log = solve(solver)

plot(
    plot(info_log[:entropy]),
    plot(info_log[:total_loss])
)

x = range(0,1e6,250)
p1 = plot(x, get_mean(solver.env, x, "reward"); 
    ylabel="Reward", label=false, xlims=extrema(x))
plot!(p1, [0, maximum(x)], sum(max.(0, df.ALEAF))*[1, 1]; 
    label=false, linecolor=:black, linestyle=:dash)
p2 = plot(x, get_mean(solver.env, x, "episode_length"); 
    ylabel="Episode Length", label=false, xlims=extrema(x), ylims=(60,125))
plot!(p2, [0, maximum(x)], 120*[1, 1]; 
    label=false, linecolor=:black, linestyle=:dash)
plot(p1, p2; layout=(2,1), right_margin=5Plots.mm)



plot(info_log[:unexplained_variance]; yaxis=:log)
info_log

plot(info_log[:entropy]; label=false)
plot!([0,1e6], -1*[1,1]; label=false, linecolor=:black, linestyle=:dash)
plot!(title="Policy Entropy", xlims=(0,1e6), right_margin=5Plots.mm, xlabel="Steps")
savefig("1M_entropy.png")

using CommonRLInterface
import RLAlgorithms
action_mean(ac, obs) = tanh(ac.actor.actor_net(RLAlgorithms.Algorithms.get_shared(ac.actor.shared_net, obs))[])

test_env = PhotonsynEnv(
    external_trajectory = external_trajectory,
    Esoil_init = sum(df.ELEAF),
    GS_max = 0.3,
    nominal_action = copy(df.GS)
)

reset!(test_env)
test_env.idx = 62
act!(test_env, 6)



reset!(test_env)
test_env.idx = 1
test_env.Esoil = test_env.Esoil_init

a_vec = Float64[]
r_vec = Float64[]
Tleaf = Float64[]
E_vec = Float64[]
for i in 1:length(test_env.external_trajectory)
    a = action_mean(ac, observe(test_env))
    # push!(a_vec, clamp(test_env.nominal_action[test_env.idx] + a*test_env.GS_max/2, 0.0, test_env.GS_max))
    push!(a_vec, (a+1)/2 * test_env.GS_max)
    push!(r_vec, act!(test_env, a))
    push!(Tleaf, test_env.internal.Tleaf)
    push!(E_vec, test_env.Esoil)
    if terminated(test_env)
        println("Terminated after timestep $i")
    end
end

common = (linetype=:steppost, label=false, xlims=(0,120), margins=5Plots.mm)
E_plot = plot(E_vec / test_env.Esoil_init; ylabel="Fraction Water Remaining", ylims=(0,1), common...)
A_plot = plot(r_vec; ylabel="Carbon Gain [umol / m2 / s]", ylims=(0,8.5), common...)
gs_plot = plot(a_vec; ylabel="Conductance [mol / m2 / s]", ylims=(0,0.2), common...)
Tleaf_plot = plot(Tleaf; ylabel="Leaf Temperature [C]", ylims=(15,40), common...)
PPFD_plot = plot(PPFD; ylabel="PPFD [umol / m2 / s]", common...)
Tair_plot = plot(Tair; ylabel="Air Temperature [C]", ylims=(15,40), common...)
plot(PPFD_plot, Tair_plot, Tleaf_plot, gs_plot, E_plot, A_plot, layout=(2,3), size=(960,700))
savefig("traj_plot_10.png")

plot(r_vec)
plot!(max.(0, df.ALEAF))
sum(r_vec) / sum(max.(0, df.ALEAF))
1 - test_env.Esoil / test_env.Esoil_init

plot(a_vec; linetype=:steppost, label="RL")
plot!(df.GS; linetype=:steppost, label="'True'")
plot!(xlabel="Time [hours]", ylabel="Conductance", xlims=(0,120), ylims=(0,0.15))
savefig("gs_10.png")

plot(Tair; linetype=:steppost, label="Air")
plot!(xlims=(0,120), xlabel="Time [hours]", ylabel="Temperature [C]")
savefig("tair.png")
plot!(df.Tleaf2; linetype=:steppost, label="'True'")
savefig("Ttrue.png")
plot!(Tleaf; linetype=:steppost, label="RL")
savefig("tleaf.png")


# Look at all possible 5 day trajectories



# Check to see if it is possible (don't give to RL agent otherise)
# Make sure GS_max is sufficient



