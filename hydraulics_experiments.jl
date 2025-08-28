using Photosynthesis
using CairoMakie, SixelTerm
using CSV, DataFrames
using ProgressMeter

function f_tair(; t_mid=13, high=40, low1=20, low2=20)
    t1 = 0:11
    t2 = 12:23
    y1 = @. low1 + (high - low1) * sin(pi/24 * (t1 - (t_mid-12)))^2
    y2 = @. low2 + (high - low2) * sin(pi/24 * (t2 - (t_mid-12)))^2
    return [y1; y2]
end

function f_ppfd(; t_start=6, t_end=20, ppfd_max=1500)
    y = zeros(24)
    t = t_start:t_end
    y[t_start+1:t_end+1] = @. sin(pi * (t - t_start) / (t_end - t_start))
    return ppfd_max * y
end

function get_ext()
    t_pad = 7
    lows = [fill(10, t_pad)..., 15, 20, 25, 30, 30, 25, 20, 15, fill(10, t_pad)...]
    highs = [fill(20, t_pad)..., 25, 30, 35, 40, 35, 30, 25, fill(20, t_pad)...]
    ppfds = fill(1500, length(highs))

    humidity = 20

    Tair = Float64[]
    foreach(i->append!(Tair, f_tair(high=highs[i], low1=lows[i], low2=lows[i+1])), 1:length(highs))

    PPFD = reduce(vcat, [f_ppfd(; ppfd_max) for ppfd_max in ppfds])
    VPD = PlantEcoPhys_jl.RHtoVPD.(humidity, Tair)
    
    external_trajectory = [
        ExternalPhotosynParams(
            Tair = Tair[i],
            VPD = VPD[i],
            PPFD = PPFD[i]
        )
        for i in 1:length(Tair)
    ]
    return external_trajectory
end

@kwdef struct Trajectory
    VPD::Vector{Float64} = Float64[]
    Ca::Vector{Float64} = Float64[]
    PPFD::Vector{Float64} = Float64[]
    Patm::Vector{Float64} = Float64[]
    Tair::Vector{Float64} = Float64[]
    Wind::Vector{Float64} = Float64[]
    A::Vector{Float64} = Float64[]
    E::Vector{Float64} = Float64[]
    gs::Vector{Float64} = Float64[]
    Tleaf::Vector{Float64} = Float64[]
    P_end::Vector{Float64} = Float64[]
    PLC_end::Vector{Float64} = Float64[]
end

function DataFrames.DataFrame(traj::Trajectory)
    data = [x=>getproperty(traj, x) for x in propertynames(traj)]
    return DataFrame(data)
end

function save_data(traj::Trajectory, dir)
    info = [
        (symbol=:VPD, label="VPD", units="kPa"),
        (symbol=:Ca, label="Atmospheric CO2", units="ppm"),
        (symobl=:PPFD, label="PPFD", units="PAR"),
        (symbol=:Patm, label="Atmospheric Pressure", units="kPa"),
        (symbol=:Tair, label="Air Temperature", units="C"),
        (symbol=:Wind, label="Wind Speed", units="m / s"),
        (symbol=:A, label="A", units="umol / s / m2"),
        (symbol=:E, label="E", units="mmol / s / m2"),
        (symbol=:gs, label="gs", units="mmol / s / m2"),
        (symbol=:Tleaf, label="Leaf Temperature", units="C"),
        (symbol=:P_end, label="Potential (end)", units="MPa"),
        (symbol=:PLC_end, label="PLC", units=""),
    ]
    
    for (symbol, label, units) in info
        data = getproperty(traj, symbol)
        ylabel = isempty(units) ? label : label * " [" * units * "]"
        plt = plot(data; 
            ylabel,
            xlim = (0, length(data)),
            xlabel = "Time [hours]",
            linetype = :steppre,
            dpi = 500,
            label = "",
            thickness_scaling = 1.5,
            left_margin= -10 * Plots.px,
            bottom_margin = -10 * Plots.px,
            background_color = :transparent,
            foreground_color = :white,
        )
        savefig(plt, joinpath(dir, label * ".png"))
    end

    data = max.(0, traj.A ./ (1e-6 .+ traj.E))
    plt = plot(data; 
        ylabel = "A / E [umol CO2 / mmol H2O]",
        xlim = (0, length(data)),
        xlabel = "Time [hours]",
        linetype = :steppre,
        dpi = 500,
        thickness_scaling = 1.5,
        left_margin= -10 * Plots.px,
        bottom_margin = -10 * Plots.px,
        background_color = :transparent,
        foreground_color = :white,
        label = "",
    )
    savefig(plt, joinpath(dir, "A_E_ratio.png"))

    df = DataFrame(map(x->x=>getproperty(traj,x), propertynames(traj)))
    CSV.write(joinpath(dir, "data.csv"), df)

    return
end

function get_traj(path; kwargs...)
    internal = InternalPhotosynParams()
    hydraulic_params = TreeParams(; kwargs...)
    hydraulic_state = initial_state(hydraulic_params) 
    dt = 0.1

    traj = Trajectory()

    for external in get_ext()
        A, E, GS = PhotosynEB_BB(internal, external, 4)
        Q_out = E * 18e-6

        for _ in range(dt, 3600; step=dt)
            dxdt = Hydraulics.dynamics(hydraulic_state, Q_out, hydraulic_params)
            hydraulic_state += dt * dxdt
        end

        for x in propertynames(external)
            push!(getproperty(traj,x), getproperty(external, x))
        end
        
        push!(traj.A, A)
        push!(traj.E, E)
        push!(traj.gs, GS)
        push!(traj.Tleaf, internal.Tleaf)
        push!(traj.P_end, hydraulic_state.P[end])
        push!(traj.PLC_end, hydraulic_state.PLC[end])
    end

    mkpath(path)
    save_data(traj, path)
    # CSV.write(joinpath(path, "hydraulic_parameters.csv"), DataFrame(hydraulic_params))

    return traj
end

function DataFrames.DataFrame(params::TreeParams)
    df = DataFrame(
        "Height [m]" => params.height,
        "Leaf sap ratio [m2 / m2]" => params.leaf_sap_ratio,
        "Sapwood water density [m3 / m3]" => params.alpha,
        "K_leaf [kg / MPa / s / m]" => params.K_leaf,
        "Elastic Modulus [MPa]" => params.E,
        "PLC slope parameter [MPa^-1]" => params.a_PLC,
        "PLC 50 [MPa]" => params.P50,
        "Soil P sat [MPa]" => params.P_sat,
        "Rooting depth [m]" => params.R_d,
        "Soil b parameter" => params.b_s,
        "Theta sat [m3 / m3]" => params.theta_sat,
        "LAI [m2 / m2]" => params.LAI,
        "Leaf-specific soil conductance [kg / MPa / s / m]" => params.k_s_init,
        "Leaf-specific soil conductance at sat [kg / MPa / s / m]" => params.k_s_sat,
        "Constant soil potential" => !params.drought,
    )
    return df
end

function repeated_day(;
    tlow = 15,
    thigh = 25,
    tmid = 13,
    t_start = 6,
    t_end = 20,
    ppfd_max = 1000,
    humidity = 25,
    dt = 0.1,
    bb_param = 4,
    n_days = 5,
    const_gs = nothing,
    rand_gs_max = nothing,
    kwargs...
    )
    
    internal = InternalPhotosynParams()
    hydraulic_params = TreeParams(; kwargs...)
    hydraulic_state = initial_state(hydraulic_params) 
    mmol_to_kg = 18e-6
    sec_per_hr = 3600
    traj = Trajectory()
    
    for day in 1:n_days, t in 0:23
        Tair = tlow + (thigh-tlow) * sin(pi/24 * (t - (tmid - 12)))^2
        PPFD = ppfd_max * max(0., sin(pi * (t - t_start) / (t_end - t_start)))
        VPD = PlantEcoPhys_jl.RHtoVPD.(humidity, Tair)
        external = ExternalPhotosynParams(; Tair, VPD, PPFD)

        if !isnothing(rand_gs_max)
            GS = rand_gs_max * rand()
        elseif !isnothing(const_gs)
            GS = const_gs
        else
            _, _, GS = PhotosynEB_BB(internal, external, bb_param)
        end
        
        A, E = PhotosynEB(internal, external, GS)
        Q_out = E * mmol_to_kg

        for _ in range(dt, sec_per_hr; step=dt)
            dxdt = Hydraulics.dynamics(hydraulic_state, Q_out, hydraulic_params)
            hydraulic_state += dt * dxdt
        end
        
        for x in propertynames(external)
            push!(getproperty(traj,x), getproperty(external, x))
        end
        
        push!(traj.A, max(0.,A))
        push!(traj.E, E)
        push!(traj.gs, GS)
        push!(traj.Tleaf, internal.Tleaf)
        push!(traj.P_end, hydraulic_state.P[end])
        push!(traj.PLC_end, hydraulic_state.PLC[end])

        if isdead(hydraulic_state)
            break
        end
    end

    return traj
end

function gather_data()
    mkpath("data")
    const_gs_traj()
    bb_traj()
    return
end

function bb_traj()
    @assert in("data", readdir())
    @assert !in("bb_gs", readdir("data"))

    base_dir = mkdir(joinpath("data", "bb_gs"))
    g1_list = logrange(1e-1, 1e3, 121)
    p = Progress(length(g1_list))

    Threads.@threads for i in 1:length(g1_list)
        g1 = g1_list[i]
        traj = repeated_day(; bb_param=g1, n_days=90, const_soil=false)
        dir = joinpath(base_dir, string(i))
        mkdir(dir)
        CSV.write(joinpath(dir, "data.csv"), DataFrame(traj))
        open(io->println(io, "g1=$g1"), joinpath(dir, "info.txt"), "a")
        next!(p)
    end

    return
end

function const_gs_traj()
    @assert in("data", readdir())
    @assert !in("const_gs", readdir("data"))

    base_dir = mkdir(joinpath("data", "const_gs"))
    gs_list = logrange(1e-2, 1e1, 101)
    p = Progress(length(gs_list))

    Threads.@threads for i in 1:length(gs_list)
        gs = gs_list[i]
        traj = repeated_day(; const_gs=gs, n_days=90, const_soil=false)
        dir = joinpath(base_dir, string(i))
        mkdir(dir)
        CSV.write(joinpath(dir, "data.csv"), DataFrame(traj))
        open(io->println(io, "gs=$gs"), joinpath(dir, "info.txt"), "a")
        next!(p)
    end

    return
end

function rand_noise_traj()
    @assert in("data", readdir())
    @assert !in("rand_gs", readdir("data"))

    base_dir = mkdir(joinpath("data", "rand_gs"))
    gs_list = logrange(1e-2, 1e1, 91)
    p = Progress(length(gs_list))

    Threads.@threads for i in 1:length(gs_list)
        gs = gs_list[i]
        traj = repeated_day(; rand_gs_max=gs, n_days=90, const_soil=false)
        dir = joinpath(base_dir, string(i))
        mkdir(dir)
        CSV.write(joinpath(dir, "data.csv"), DataFrame(traj))
        open(io->println(io, "gs=$gs"), joinpath(dir, "info.txt"), "a")
        next!(p)
    end

    return
end

function load_data(path)
    data_dirs = filter(isdir, readdir(path, join=true))

    traj_list = [
        DataFrame(CSV.File(joinpath(dir, "data.csv"))) 
        for dir in data_dirs
    ]

    g1_list = [
        parse(Float64, split(readlines(joinpath(dir,"info.txt"))[1], "=")[2]) 
        for dir in data_dirs
    ]

    perm = sortperm(g1_list)
    g1_list = g1_list[perm]
    traj_list = traj_list[perm]

    survival = [length(traj.E)/24 for traj in traj_list]
    water = [3600*sum(traj.E)*18e-6 for traj in traj_list]
    carbon = [3600*sum(traj.A)*1e-6 for traj in traj_list]
    plc = [traj.PLC_end[end] for traj in traj_list]

    return (; x=g1_list, survival, water, carbon, plc)
end

function make_plots()
    theme = theme_transparent()

    save(
        joinpath("data", "const_plots.png"),
        with_theme(const_plots, theme);
        px_per_unit = 5,
    )

    save(
        joinpath("data", "bb_plots.png"),
        with_theme(bb_plots, theme);
        px_per_unit = 5,
    )

    save(
        joinpath("data", "a_e_comparison.png"),
        with_theme(compare_ae, theme);
        px_per_unit = 5
    )

    save(
        joinpath("data", "uniform_rand.png"),
        with_theme(rand_plots, theme);
        px_per_unit = 5,
    )

    save(
        joinpath("data", "discount_bb.png"),
        with_theme(bb_plots_discount, theme),
        px_per_unit = 5,
    )

    return
end

function theme_transparent()
    grid_color = RGBAf(1, 1, 1, 0.5)
    return Theme(
        backgroundcolor = :transparent,
        textcolor = :white,
        linecolor = :white,
        palette = Makie.generate_default_palette(:transparent),
        Axis = (
            backgroundcolor = :transparent,
            bottomspinecolor = :white,
            topspinecolor = :white,
            leftspinecolor = :white,
            rightspinecolor = :white,
            xgridcolor = grid_color,
            xminorgridcolor = grid_color,
            ygridcolor = grid_color,
            yminorgridcolor = grid_color,
            xtickcolor = :white,
            xminortickcolor = :white,
            ytickcolor = :white,
            yminortickcolor = :white,
        ),
        Legend = (
            framecolor = :white,
            backgroundcolor = :transparent,
        ),
        Axis3 = (
            xgridcolor = grid_color,
            ygridcolor = grid_color,
            zgridcolor = grid_color,
            xspinecolor_1 = :white,
            yspinecolor_1 = :white,
            zspinecolor_1 = :white,
            xspinecolor_2 = :white,
            yspinecolor_2 = :white,
            zspinecolor_2 = :white,
            xspinecolor_3 = :white,
            yspinecolor_3 = :white,
            zspinecolor_3 = :white,
            xspinecolor_4 = :white,
            yspinecolor_4 = :white,
            zspinecolor_4 = :white,
            xticklabelpad = 3,
            yticklabelpad = 3,
            zticklabelpad = 6,
            xtickcolor = :white,
            ytickcolor = :white,
            ztickcolor = :white,
        ),
        Colorbar = (
            tickcolor = :white,
            spinecolor = :white,
            topspinecolor = :white,
            bottomspinecolor = :white,
            leftspinecolor = :white,
            rightspinecolor = :white,
        )
    )
end

function compare_ae()
    f = Figure(size = 100 .* (5,3), fontsize=20)
    
    ax = Axis(f[1,1],
        title = "",
        xlabel = "Water usage [kg / m2]",
        ylabel = "Carbon gain [mol / m2]",
        limits = (0, 600, 0, 60),
        xticks = 0:150:600,
        yticks = 0:15:60,
    )
    
    base_dir = joinpath("data", "const_gs")
    dirs = filter(isdir, readdir(base_dir, join=true))
    traj_list = [joinpath(dir, "data.csv") |> CSV.File |> DataFrame for dir in dirs]
    water = [3600*sum(traj.E)*18e-6 for traj in traj_list]
    carbon = [3600*sum(traj.A)*1e-6 for traj in traj_list]
    const_series = CairoMakie.scatter!(ax, water, carbon)

    base_dir = joinpath("data", "bb_gs")
    dirs = filter(isdir, readdir(base_dir, join=true))
    traj_list = [joinpath(dir, "data.csv") |> CSV.File |> DataFrame for dir in dirs]
    water = [3600*sum(traj.E)*18e-6 for traj in traj_list]
    carbon = [3600*sum(traj.A)*1e-6 for traj in traj_list]
    bb_series = CairoMakie.scatter!(ax, water, carbon)
   
    base_dir = joinpath("data", "rand_gs")
    dirs = filter(isdir, readdir(base_dir, join=true))
    traj_list = [joinpath(dir, "data.csv") |> CSV.File |> DataFrame for dir in dirs]
    water = [3600*sum(traj.E)*18e-6 for traj in traj_list]
    carbon = [3600*sum(traj.A)*1e-6 for traj in traj_list]
    rand_series = CairoMakie.scatter!(ax, water, carbon)
   
    Legend(
        f[1,2], 
        [bb_series, const_series, rand_series], 
        ["Ball-Berry", "Constant gs", "Random gs"]
    )

    return f
end

function bb_plots_discount()
    f = Figure(size=(3,2).*130)
    
    shared = (;
        title = "Discount Comparison",
        xlabel = "g1",
        xscale = log10,
    ) 

    ax_carbon = Axis(f[1,1];
        ylabel = "Normalized Returns",
        limits = (1e-1, 1e3, 0, 1.1),
        shared...
    )

    data_dirs = filter(isdir, readdir("data/bb_gs", join=true))

    traj_list = [
        DataFrame(CSV.File(joinpath(dir, "data.csv"))) 
        for dir in data_dirs
    ]

    g1_list = [
        parse(Float64, split(readlines(joinpath(dir,"info.txt"))[1], "=")[2]) 
        for dir in data_dirs
    ]

    perm = sortperm(g1_list)
    g1_list = g1_list[perm]
    traj_list = traj_list[perm]

    discounts = (1.0, 0.999, 0.997, 0.99)
    series = []

    for discount in discounts
        returns = map(traj_list) do traj
            integrated = 3600 * traj.A
            units = integrated * 1e-6
            discounted_sum(units, discount)
        end
        norm_reward = returns / maximum(returns)
        push!(series, lines!(ax_carbon, g1_list, norm_reward; linewidth=2))
    end
    
    Legend(f[1,2], series, [string.(discounts)...])

    return f
end

function discounted_sum(v, discount=1)
    T = float(eltype(v))
    y = zero(T)
    discount = T(discount)

    for (i,x) in enumerate(v)
        y += discount ^ (i-1) * x
    end

    return y
end

function bb_plots()
    f = Figure()
    
    shared = (;
        title = "",
        xlabel = "g1",
        xscale = log10,
        xminorticks = IntervalsBetween(9),
        xminorgridvisible = true,
    ) 
    
    ax_survival = Axis(f[1,2];
        ylabel = "Survival [days]",
        limits = (1e-1, 1e3, 0, 100),
        shared...
    )

    ax_water = Axis(f[1,1];
        ylabel = "Water usage [kg / m2]",
        limits = (1e-1, 1e3, 0, 600),
        shared...
    )

    ax_carbon = Axis(f[2,1];
        ylabel = "Carbon gain [mol / m2]",
        limits = (1e-1, 1e3, 0, 60),
        shared...
    )

    ax_plc = Axis(f[2,2];
        ylabel = "End PLC",
        limits = (1e-1, 1e3, 0, 1),
        shared...
    )

    Label(f[0,:], "Ball-Berry Parameter Sweep", fontsize=30)

    data = load_data("data/bb_gs")
    lines!(ax_survival, data.x, data.survival; linewidth=2)
    lines!(ax_water, data.x, data.water; linewidth=2)
    lines!(ax_carbon, data.x, data.carbon; linewidth=2)
    lines!(ax_plc, data.x, data.plc; linewidth=2)

    return f
end

function const_plots()
    f = Figure()

    shared = (;
        title = "",
        xlabel = "gs [mol / s / m2]",
        xscale = log10,
        xminorticks = IntervalsBetween(9),
        xminorgridvisible = true,
    ) 
    
    ax_survival = Axis(f[1,2];
        ylabel = "Survival [days]",
        limits = (1e-2, 1e1, 0, 100),
        shared...
    )

    ax_water = Axis(f[1,1];
        ylabel = "Water usage [kg / m2]",
        limits = (1e-2, 1e1, 0, 600),
        shared...
    )

    ax_carbon = Axis(f[2,1];
        ylabel = "Carbon gain [mol / m2]",
        limits = (1e-2, 1e1, 0, 60),
        shared...
    )

    ax_plc = Axis(f[2,2];
        ylabel = "End PLC",
        limits = (1e-2, 1e1, 0, 1),
        shared...
    )

    Label(f[0,:], "Constant gs Sweep", fontsize=30)

    data = load_data("data/const_gs")
    lines!(ax_survival, data.x, data.survival; linewidth=2)
    lines!(ax_water, data.x, data.water; linewidth=2)
    lines!(ax_carbon, data.x, data.carbon; linewidth=2)
    lines!(ax_plc, data.x, data.plc; linewidth=2)

    return f
end

function rand_plots()
    f = Figure()

    shared = (;
        title = "",
        xlabel = "Max gs [mol / s / m2]",
        xscale = log10,
        xminorticks = IntervalsBetween(9),
        xminorgridvisible = true,
    ) 
    
    ax_survival = Axis(f[1,2];
        ylabel = "Survival [days]",
        limits = (1e-2, 1e1, 0, 100),
        shared...
    )

    ax_water = Axis(f[1,1];
        ylabel = "Water usage [kg / m2]",
        limits = (1e-2, 1e1, 0, 600),
        shared...
    )

    ax_carbon = Axis(f[2,1];
        ylabel = "Carbon gain [mol / m2]",
        limits = (1e-2, 1e1, 0, 60),
        shared...
    )

    ax_plc = Axis(f[2,2];
        ylabel = "End PLC",
        limits = (1e-2, 1e1, 0, 1),
        shared...
    )

    Label(f[0,:], "Uniform Random gs Sweep", fontsize=30)

    data = load_data("data/rand_gs")
    lines!(ax_survival, data.x, data.survival; linewidth=2)
    lines!(ax_water, data.x, data.water; linewidth=2)
    lines!(ax_carbon, data.x, data.carbon; linewidth=2)
    lines!(ax_plc, data.x, data.plc; linewidth=2)

    return f
end
