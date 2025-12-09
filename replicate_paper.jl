include("src/Hydraulics.jl")
using .Hydraulics
using Plots

state_hist = Hydraulics.replicate_paper()

times = range(0, 24, length=length(state_hist))
plt = plot(times, [s.P[end] for s in state_hist];
    label = "",
    xlim = (0, 24),
    xlabel = "Time [hours]",
    ylim = (-5, 0),
    ylabel = "Xylem Water Potential [MPa]",
    title = "Paper Replication"
)
savefig(plt, "replicate_paper.png")
println("Plot saved to replicate_paper.png")
