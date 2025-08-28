using Photosynthesis
using Plots
using Statistics
using Interpolations
using RCall
@rimport plantecophys
using Photosynthesis.PlantEcoPhys_jl: LeafEnergyBalance, photosyn, RHtoVPD, TGammaStar, photosyn_BB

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

function dAdE(internal, external, gs::Real; delta=0.005)
    # if gs >= delta
    #     A1, E1 = PhotosynEB(internal, external, gs - delta)
    #     A2, E2 = PhotosynEB(internal, external, gs + delta)
    #     dA = A2 - A1
    #     dE = E2 - E1
    if gs >= 2*delta
        A1, E1 = PhotosynEB(internal, external, gs - 2*delta)
        A2, E2 = PhotosynEB(internal, external, gs - delta)
        A3, E3 = PhotosynEB(internal, external, gs + delta)
        A4, E4 = PhotosynEB(internal, external, gs + 2*delta)
        dA = A1 - 8*A2 + 8*A3 - A4
        dE = E1 - 8*E2 + 8*E3 - E4
    else
        A1,E1 = PhotosynEB(internal, external, gs)
        A2,E2 = PhotosynEB(internal, external, gs + delta)
        A3,E3 = PhotosynEB(internal, external, gs + 2*delta)
        dA = -3*A1 + 4*A2 - A3
        dE = -3*E1 + 4*E2 - E3
    end

    dade = dA/dE

    return max(zero(dade),dade)
end

function dAdE(internal, external, gs::AbstractVector; delta=0.005)
    A, E = zeros(length(gs)), zeros(length(gs))
    for i in 1:length(gs)
        A[i], E[i] = PhotosynEB(internal, external, gs[i])
    end

    dade = zeros(length(gs))
    @views dade[2:end-1] = (A[3:end] - A[1:end-2]) ./ (E[3:end] - E[1:end-2])
    dade[1] = (-3*A[1] + 4*A[2] - A[3]) / (-3*E[1] + 4*E[2] - E[3])
    dade[end] = (3*A[end-2] - 4*A[end-1] + A[end]) / (3*E[end-2] - 4*E[end-1] + E[end])

    dade[dade .< 0] .= 0
    return dade
end

function dAdE(internal, external::Vector, gs::Vector; delta=0.005)
    [dAdE(internal, _external, _gs; delta) for (_external, _gs) in zip(external, gs)]
end




lows = [20, 25, 30, 30, 25, 20]
highs = [30, 35, 40, 35, 30]
ppfds = [500, 500, 500, 500, 500] # + 100*rand(5)
Tair = reduce(vcat, [f_tair(; high=highs[i], low1=lows[i], low2=lows[i+1]); for i in 1:length(highs)])
PPFD = reduce(vcat, [f_ppfd(; ppfd_max=x) for x in ppfds])
VPD = PlantEcoPhys_jl.RHtoVPD.(50, Tair)

internal = InternalPhotosynParams()

external_trajectory = [
    ExternalPhotosynParams(
        Tair=Tair[i], 
        VPD=VPD[i], 
        PPFD=PPFD[i]
    )
    for i in 1:length(Tair)
]

df = vcat([rcopy(plantecophys.PhotosynEB(
    VPD=VPD[i], Tair=Tair[i], PPFD=PPFD[i]
)) for i in 1:length(Tair)]...)

A_df1 = sum(max.(0, df.ALEAF))
E_df2 = sum(max.(0, df.ELEAF))

A = zeros(length(df.GS))
E = zeros(length(df.GS))
for i in eachindex(df.GS)
    A[i],E[i] = PhotosynEB(internal, external_trajectory[i], df.GS[i])
end
A_df2 = sum(max.(0, A))
E_df2 = sum(max.(0, E))


gs_arr = LinRange(0,0.3,100)
dade_vec = [dAdE(internal, ext, gs_arr) for ext in external_trajectory]
dade_max = maximum.(dade_vec)

lambda = 2.071

gs_lambda = zeros(length(dade_max))
for i in 1:length(gs_lambda)
    if dade_max[i] < lambda
        gs_lambda[i] = 0
    else
        gs_lambda[i] = gs_arr[findlast(x->x≥lambda, dade_vec[i])]
    end
end

A = zeros(length(gs_lambda))
E = zeros(length(gs_lambda))
Tleaf_vec = zeros(length(gs_lambda))
for i in eachindex(gs_lambda)
    A[i],E[i] = PhotosynEB(internal, external_trajectory[i], gs_lambda[i])
    Tleaf_vec[i] = internal.Tleaf
end
A_lambda = sum(max.(0, A))
E_lambda = sum(max.(0, E))

plot(df.GS; linetype=:steppost)
plot!(gs_lambda; linetype=:steppost)

A_df2 / A_df1
A_lambda / A_df2

gs_Tlim = copy(gs_lambda)
Tleaf_vec2 = copy(Tleaf_vec)
for i in eachindex(gs_Tlim)
    Tleaf_vec2[i] <= 40 && continue

    for gs in LinRange(gs_Tlim[i], 10*gs_Tlim[i], 1000)
        PhotosynEB(internal, external_trajectory[i], gs)
        if internal.Tleaf <= 40
            gs_Tlim[i] = gs
            Tleaf_vec2[i] = internal.Tleaf
            break
        end
    end
end

plot!(gs_Tlim; linetype=:steppost)

# g1 = sqrt( 3 * GammaStar * Pa / lambda ) ? inverse of lambda?
# lambda = 3 * GammaStar * Pa / g1^2

# 3 * TGammaStar.(Tleaf_vec, Pa) * Pa / 4^2 / 1000
lambda = 3 * TGammaStar.(Tleaf_vec, 100) * 100 / 4^2 / 1000 # (da/de (umol / mmol) -> (umol / mol))
plot(lambda)

# fuuuck... lambda and tleaf relation

gs_arr = LinRange(0,0.3,100)
dade_vec = Float64[dAdE(internal, ext, gs_arr) for ext in external_trajectory]
Tleaf_vec = Vector{Float64}[]
for ext in external_trajectory
    temp = Float64[]
    for gs in gs_arr
        PhotosynEB(internal, ext, gs)
        push!(temp, internal.Tleaf)
    end
    push!(Tleaf_vec, temp)    
end
dade_max = maximum.(dade_vec)

3*TGammaStar.(Tleaf_vec[10], 100)*100/4^2/1000

gs_new = zeros(length(Tleaf_vec))
for i in eachindex(gs_new)
    v = dade_vec[i] - 3*TGammaStar.(Tleaf_vec[i], 100)*100/4^2/1000
    if maximum(v) < 0 || minimum(v) > 0
        gs_new[i] = 0
    else
        if v[1] < v[end]
            idx = findlast(x->x<0, v)
        else
            idx = findlast(x->x>0, v)
        end
        gs_new[i] = gs_arr[idx]
    end
end

plot!(gs_new; linetype=:steppost)



df = vcat([rcopy(plantecophys.PhotosynEB(
    VPD=VPD[i], PPFD=PPFD[i], Tair=Tair[i]
)) for i in 1:length(Tair)]...)

A = Float64[]
E = Float64[]
Tleaf = Float64[]
GS = Float64[]
for external in external_trajectory
    (_A, _E, _GS) = PlantEcoPhys_jl.PhotosynEB_BB(internal, external, 4.)
    push!(A, _A)
    push!(E, _E)
    push!(GS, _GS)
    push!(Tleaf, internal.Tleaf)
end
A = max.(0, A)
E = max.(0, E)
A_BB = sum(A)
E_BB = sum(E)

plot(GS; linetype=:steppost)
plot!(df.GS; linetype=:steppost)

lambda = 3*TGammaStar.(Tleaf, 100)*100/4^2/1000

dade = dAdE(internal, external_trajectory, GS)

plot( 3*TGammaStar.(Tleaf, 100)*100/4^2/1000; linetype=:steppost)
plot!(dAdE(internal, external_trajectory, GS; delta=0.0001); linetype=:steppost)

plot(GS; linetype=:steppost)

gs_arr = LinRange(0,0.3,100)
dade_vec = [dAdE(internal, ext, gs_arr) for ext in external_trajectory]

lambda = 1.277
gs_lambda = zeros(length(dade_max))
for i in 1:length(gs_lambda)
    if maximum(dade_vec[i]) < lambda
        gs_lambda[i] = 0
    else
        gs_lambda[i] = gs_arr[findlast(x->x≥lambda, dade_vec[i])]
    end
end

A = zeros(length(gs_lambda))
E = zeros(length(gs_lambda))
Tleaf_vec = zeros(length(gs_lambda))
for i in eachindex(gs_lambda)
    A[i],E[i] = PhotosynEB(internal, external_trajectory[i], gs_lambda[i])
    Tleaf_vec[i] = internal.Tleaf
end
A_lambda = sum(max.(0, A))
E_lambda = sum(max.(0, E))

plot(GS; linetype=:steppost, label="BB")
plot!(gs_lambda; linetype=:steppost, label="Constant Lambda")
plot!(; legend=:bottomright, xlabel="Time", ylabel="Conductance")
savefig("bb_vs_lambda.png")

(A_lambda / A_BB - 1) * 100
E_lambda / E_BB

plot(Tleaf; linetype=:steppost)
plot!(Tleaf_vec; linetype=:steppost)



plot(3 * TGammaStar.(Tleaf, 100) * 100 ./ (4^2 * 1000))
plot!([0, 120], 1.277*[1, 1])

plot(dAdE(internal, external_trajectory, GS); linetype=:steppost, label="dA/dE")
plot!(3 * TGammaStar.(Tleaf, 100) * 100 ./ (4^2 * 1000); linetype=:steppost, label="lambda (g1 relation)")
plot!([0, 120], 1.277*[1, 1]; linetype=:steppost, label="Constant dA/dE")
plot!(legend=:bottomright, xlabel="Time", ylabel="dA / dE")
savefig("dade_comparison.png")

x = 1.6 * A ./ (400 * sqrt.(VPD))
y = gs_lambda .- 1.6 * A / 400
scatter(x, y)


b1 = 2
3*TGammaStar.(20, 100)*100/b1^2/1000
3*TGammaStar.(30, 100)*100/b1^2/1000
3*TGammaStar.(40, 100)*100/b1^2/1000

b1 = 4
3*TGammaStar.(20, 100)*100/b1^2/1000
3*TGammaStar.(30, 100)*100/b1^2/1000
3*TGammaStar.(40, 100)*100/b1^2/1000

b1 = 6
3*TGammaStar.(20, 100)*100/b1^2/1000
3*TGammaStar.(30, 100)*100/b1^2/1000
3*TGammaStar.(40, 100)*100/b1^2/1000


# FLAT INVESTIGATION
gs_arr = LinRange(0,1,500)
dade_vec = [dAdE(internal, ext, gs_arr) for ext in external_trajectory]

A_vec = Float64[]
E_vec = Float64[]
for lambda in 0.5:0.05:1.7
    gs_lambda = zeros(length(dade_max))
    for i in 1:length(gs_lambda)
        if maximum(dade_vec[i]) < lambda
            gs_lambda[i] = 0
        else
            gs_lambda[i] = gs_arr[findlast(x->x≥lambda, dade_vec[i])]
        end
    end

    println(maximum(gs_lambda))

    A, E = 0.0, 0.0
    for i in eachindex(gs_lambda)
        _A, _E = PhotosynEB(internal, external_trajectory[i], gs_lambda[i])
        A += max(0, _A)
        E += max(0, _E)
    end
    push!(A_vec, A)
    push!(E_vec, E)
end

scatter(E_vec, A_vec; label="Optimal")


A_vec = Float64[]
E_vec = Float64[]
for lambda in 0.5:0.01:1.7
    gs_lambda = zeros(length(dade_max))
    for i in 1:length(gs_lambda)
        if maximum(dade_vec[i]) < lambda
            gs_lambda[i] = 0
        else
            gs_lambda[i] = gs_arr[findlast(x->x≥lambda, dade_vec[i])]
        end
    end

    gs_lambda += maximum(gs_lambda)/2 * randn(length(gs_lambda))
    gs_lambda = max.(0, gs_lambda)

    A, E = 0.0, 0.0
    for i in eachindex(gs_lambda)
        _A, _E = PhotosynEB(internal, external_trajectory[i], gs_lambda[i])
        A += max(0, _A)
        E += max(0, _E)
    end
    push!(A_vec, A)
    push!(E_vec, E)
end

scatter!(E_vec, A_vec; label="Additive Noise (max/2)")
plot!(; title="Constant Lambda", xlabel="Water Usage", ylabel="Carbon Gain", legend=:bottomright)
savefig("lambda_noise.png")








