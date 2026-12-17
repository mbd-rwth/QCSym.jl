# Plots of the CSV files benchmark_kernel_mc.jl writes, saved next to them (or in --out). One
# panel per scenario and number of layers, the legend below the panels.
#   ours_runtime     our method's time per pair, warm, all threads on the batch of pairs, over
#                    the qubits, one line per reuse (how many random weights U(x')† shares with
#                    U(x); in the input scenarios x and x' are independent, reuse 0)
#   ours_setup       its one-time cost per case: lowering, the first evaluation of one pair, and
#                    what the first batch takes more than a warm one (both compile)
#   ours_chains      the gate chains it simulates; circles for the doubled circuit (2n qubits),
#                    squares for two copies (4n qubits), crosses for cases skipped as too large
#   difference       |ours − Monte Carlo| for one pair (--pair), every repetition pooled, and
#                    Monte Carlo's standard error (dotted): where ours is exact, the difference
#                    is Monte Carlo's error; where ours is approximate, a difference well above
#                    the standard error is ours
#   mc_convergence   Monte Carlo's RMS error over its wall time (all threads on one pair), one
#                    line per number of qubits (at most 6), for one reuse (--reuse)
#   time_to_error    the time to reach each error threshold (--thresholds): Monte Carlo against
#                    our method, both warm (without their one-time costs), for one pair and one
#                    reuse
#   mc_sigma         the σ sweep: Monte Carlo's time to one error threshold (--sigma-threshold)
#                    over σ, one line per number of qubits, and our warm time (dotted; it does not
#                    depend on σ)
# The Monte Carlo errors are relative to the value by default (--error): the kernel values fall
# fast with the qubits (about 0.1 at n = 2, 1e-3 at n = 3 for the first pair), so an absolute
# threshold is soon met by 0.
# Hollow markers: our method approximate (a variable conditioned on), or a Monte Carlo time
# extrapolated with error ∝ 1/√N because no repetition got that far.
#
# The Monte Carlo error is against our value where that is exact. Where ours is approximate it
# is against the pooled estimate of the other repetitions (dashed; needs 2 or more repetitions,
# and with r repetitions of equal length the error at the end is overstated by about
# √(1 + 1/(r-1))): that shows Monte Carlo's convergence only, and time_to_error leaves those
# cases out (mc_sigma keeps them, dashed). The tables behind the figures are written too:
# difference.csv, mc_error.csv, time_to_error.csv, mc_sigma_error.csv and sigma_sweep.csv (per
# case, σ and threshold: Monte Carlo's time and samples, and ours against Monte Carlo).
#
#   julia --project=. examples/distributions/plot_benchmark_kernel_mc.jl
#   julia --project=. examples/distributions/plot_benchmark_kernel_mc.jl --dir=path --reuse=0 --format=svg
# Options:
#   --dir=path         where the CSV files are, by default benchmark_kernel_mc/ next to this script
#   --out=dir          where to save the figures and tables, by default --dir
#   --format=ext       png (default), pdf or svg
#   --pair=p           the pair of the Monte Carlo figures (default 1)
#   --reuse=r          the reuse of the weight scenarios in the Monte Carlo figures: a number or
#                      all (default all)
#   --thresholds=a,b   error thresholds (default 1e-2,1e-3,1e-4)
#   --error=kind       relative (default) or absolute, for mc_convergence, time_to_error and
#                      mc_sigma
#   --sigma-threshold=ε
#                      the error threshold of mc_sigma (default 1e-3)
# From the REPL, include this file with PLOT_DEFINITIONS_ONLY = true and call e.g.
#   figs = plot_all(load_results(DIR)); display(figs.time_to_error)
haskey(ENV, "GKSwstype") || (ENV["GKSwstype"] = "100")   # GR without a window
import CSV
import DataFrames
import Plots
import Statistics

const DIR = joinpath(@__DIR__, "benchmark_kernel_mc")
const WEIGHT_SCENARIOS = ["independent", "per_qubit", "shared"]
const SCENARIO_ORDER = ["independent", "per_qubit", "shared", "input_one", "input_all"]

#################
# Style: the categorical slots in fixed order, one blue ramp for ordinal values (from step 250,
# which still clears 2:1 on white), recessive chrome
#################
const SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
const BLUE_RAMP = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96"]
const OURS = SLOTS[2]                 # our method: orange, apart from the blue ramp of Monte Carlo
const INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
const KEY = INK2                      # legend entries that explain a marker or a line style
const REUSE_ORDER = ["0", "1", "2", "4", "8", "16", "all"]   # the slots 1 to 7, any other reuse 8

# k ordered values on the blue ramp, light to dark
ramp(k) = k == 1 ? [BLUE_RAMP[5]] : BLUE_RAMP[round.(Int, range(1, length(BLUE_RAMP), length=k))]

reuse_color(label) = SLOTS[something(findfirst(==(label), REUSE_ORDER), 8)]
reuse_rank(label) = label == "all" ? typemax(Int) : something(tryparse(Int, label), typemax(Int) - 1)

panel_style() = (fontfamily="sans-serif", titlefontsize=10, guidefontsize=9, tickfontsize=8,
                 legendfontsize=8, titlefontcolor=INK, guidefontcolor=INK2, tickfontcolor=INK2,
                 legendfontcolor=INK, foreground_color_axis=AXIS, foreground_color_border=AXIS,
                 gridcolor=GRID, gridalpha=1.0, gridlinewidth=0.5, framestyle=:axes,
                 legend_foreground_color=nothing, legend_background_color=nothing,
                 background_color_legend=nothing)

marker_fill(color, filled) = filled ? color : "#ffffff"

# one line (or markers only), markers hollow where `filled` is false
function draw!(plt, x, y; color, line=true, style=:solid, shape=:circle, filled=true, label="")
    fill = filled isa AbstractVector ? [marker_fill(color, f) for f in filled] : marker_fill(color, filled)
    Plots.plot!(plt, x, y; label, color, seriestype=line ? :path : :scatter, linewidth=line ? 2 : 0,
                linestyle=style, markershape=shape, markersize=shape === :none ? 0 : 4.5,
                markerstrokecolor=color, markerstrokewidth=1.5, markercolor=fill)
end

entry(label, color; line=true, style=:solid, shape=:circle, filled=true) = (; label, color, line, style, shape, filled)

#################
# Axes: whole qubit numbers; log axes ticked at 1, 2, 5 or decades, not at fractional exponents
#################
function axis_data(plt, axis)
    v = Float64[]
    for s in plt.series_list, t in s[axis]
        t isa Real && isfinite(t) && push!(v, t)
    end
    return v
end

exponent(t) = floor(Int, log10(t) + 1e-9)

# plain numbers if all are from 0.01 to 9999, else all as powers of ten
function tick_labels(ticks)
    if all(t -> 1e-2 <= t < 1e4, ticks)
        return map(ticks) do t
            s = string(round(t; digits=max(0, -exponent(t))))
            endswith(s, ".0") ? s[1:end-2] : s
        end
    end
    return map(ticks) do t
        m = round(Int, t / 10.0^exponent(t))
        (m == 1 ? "" : "$(m)×") * "10^{$(exponent(t))}"
    end
end

function log_axis!(plt, axis)
    v = filter(>(0), axis_data(plt, axis))
    isempty(v) && return plt
    lo, hi = extrema(v)
    span = log10(hi / lo)
    pad = 10^max(0.04 * span, 0.06)
    lims = (lo / pad, hi * pad)
    decades = floor(Int, log10(lims[1])):ceil(Int, log10(lims[2]))
    # the x axes are narrower: their labels are side by side
    mults = span > (axis === :x ? 1.2 : 2.2) ? (1,) : span > 0.7 ? (1, 2, 5) : 1:9
    ticks = filter(t -> lims[1] <= t <= lims[2], [m * 10.0^k for k in decades for m in mults])
    length(ticks) > 7 && (ticks = ticks[1:cld(length(ticks), 7):end])
    labels = tick_labels(ticks)
    axis === :x ? Plots.plot!(plt; xlims=lims, xticks=(ticks, labels)) : Plots.plot!(plt; ylims=lims, yticks=(ticks, labels))
end

function qubit_axis!(plt)
    v = axis_data(plt, :x)
    isempty(v) && return plt
    lo, hi = extrema(round.(Int, v))
    Plots.plot!(plt; xticks=lo:max(1, cld(hi - lo + 1, 9)):hi, xlims=(lo - 0.4, hi + 0.4))
end

finish!(plt; xlog=false) = (xlog ? log_axis!(plt, :x) : qubit_axis!(plt); log_axis!(plt, :y); plt)

#################
# Data
#################
function load_results(dir=DIR)
    read(name) = (p = joinpath(dir, name * ".csv"); isfile(p) ? DataFrames.DataFrame(CSV.File(p; stringtype=String)) : nothing)
    cases = read("cases")
    cases === nothing && error("no cases.csv in $(dir); run benchmark_kernel_mc.jl first")
    cases.reuse_label = [!(r.scenario in WEIGHT_SCENARIOS) ? "0" : r.reuse == r.weights_random ? "all" : string(r.reuse)
                         for r in eachrow(cases)]
    cases.panel = [(r.scenario, r.layers) for r in eachrow(cases)]
    # the first batch's time beyond a warm batch's is compiling
    batch_compile(r) = max(coalesce(r.t_first_batch, NaN) - coalesce(r.t_batch_per_pair, NaN) * r.pairs, 0.0)
    cases.t_setup_ours = [coalesce(r.t_lower, NaN) + coalesce(r.t_first, NaN) + batch_compile(r) for r in eachrow(cases)]
    cases.is_exact = [coalesce(e, false) === true for e in cases.exact]
    return (; cases, values=read("values"), mc=read("mc"), sigma_values=read("sigma_values"),
            mc_sigma=read("mc_sigma"), dir)
end

exact_cases(res) = Set(r.case for r in eachrow(res.cases) if r.status in ("ok", "over_budget") && r.is_exact)

# our value per (case, pair) where it is exact
function exact_references(res)
    ref = Dict{Tuple{String, Int}, Float64}()
    res.values === nothing && return ref
    exact = exact_cases(res)
    for r in eachrow(res.values)
        r.case in exact && (ref[(r.case, r.pair)] = r.value)
    end
    return ref
end

# our value per (case, σ, pair) of the σ sweep where it is exact
function sigma_references(res)
    ref = Dict{Tuple{String, Float64, Int}, Float64}()
    res.sigma_values === nothing && return ref
    exact = exact_cases(res)
    for r in eachrow(res.sigma_values)
        r.case in exact && (ref[(r.case, Float64(r.sigma), r.pair)] = r.value)
    end
    return ref
end

# the estimate of repetitions pooled, weighted by their samples, and its standard error
function pooled(last_rows)
    N = sum(r.samples for r in last_rows)
    estimate = sum(r.estimate * r.samples for r in last_rows) / N
    stderr = sqrt(sum((r.samples * r.stderr)^2 for r in last_rows)) / N
    return (; estimate, stderr, samples=N)
end

last_rows(g) = [sub[argmax(sub.samples), :] for sub in DataFrames.groupby(g, :rep)]

# RMS error (absolute and relative) over the repetitions and mean wall time, per checkpoint and
# group of the Monte Carlo rows mc by the columns cols; ref: our exact value per group key
function mc_error(mc, cols, ref)
    (mc === nothing || DataFrames.nrow(mc) == 0) && return DataFrames.DataFrame()
    rows = NamedTuple[]
    for g in DataFrames.groupby(mc, cols)
        key = Tuple(first(g[!, c]) for c in cols)
        if haskey(ref, key)
            source, refs = "ours", Dict(rep => ref[key] for rep in unique(g.rep))
        else
            ends = last_rows(g)
            length(ends) >= 2 || continue
            source = "other_repetitions"
            refs = Dict(r.rep => pooled([q for q in ends if q.rep != r.rep]).estimate for r in ends)
        end
        for h in DataFrames.groupby(g, :samples)
            errs = [r.estimate - refs[r.rep] for r in eachrow(h)]
            rel = [(r.estimate - refs[r.rep]) / refs[r.rep] for r in eachrow(h)]
            push!(rows, merge(NamedTuple{Tuple(cols)}(key),
                              (samples=first(h.samples), reps=DataFrames.nrow(h),
                               rms_error=sqrt(Statistics.mean(errs .^ 2)), rel_rms_error=sqrt(Statistics.mean(rel .^ 2)),
                               reference_value=Statistics.mean(refs[r.rep] for r in eachrow(h)),
                               mean_stderr=Statistics.mean(h.stderr), seconds=Statistics.mean(h.seconds),
                               reference=source)))
        end
    end
    df = DataFrames.DataFrame(rows)
    return isempty(df) ? df : sort!(df, vcat(cols, :samples))
end

# our value against Monte Carlo (every repetition pooled), per case, for one pair
function difference_table(res; pair=1)
    (res.values === nothing || res.mc === nothing) && return DataFrames.DataFrame()
    rows = NamedTuple[]
    for g in DataFrames.groupby(res.mc[res.mc.pair .== pair, :], :case)
        case = first(g.case)
        c = res.cases[res.cases.case .== case, :]
        v = res.values.value[(res.values.case .== case) .& (res.values.pair .== pair)]
        (DataFrames.nrow(c) == 1 && length(v) == 1) || continue
        c, mc = c[1, :], pooled(last_rows(g))
        push!(rows, (case=case, scenario=c.scenario, layers=c.layers, qubits=c.qubits, reuse_label=c.reuse_label,
                     pair=pair, ours=v[1], exact=c.is_exact, mc_estimate=mc.estimate, mc_stderr=mc.stderr,
                     mc_samples=mc.samples, difference=abs(v[1] - mc.estimate)))
    end
    return DataFrames.DataFrame(rows)
end

error_column(kind) = kind == "relative" ? :rel_rms_error : kind == "absolute" ? :rms_error :
    throw(ArgumentError("--error takes relative or absolute, got $(kind)"))

# The first checkpoint whose RMS error (column col) is at most ε, or an extrapolation with error
# ∝ 1/√N from the last three checkpoints at the last rate (seconds per sample).
function time_to(err_rows, ε, col)
    i = findfirst(<=(ε), err_rows[!, col])
    i === nothing || return (seconds=err_rows.seconds[i], samples=err_rows.samples[i], extrapolated=false)
    tail = max(1, DataFrames.nrow(err_rows) - 2):DataFrames.nrow(err_rows)
    c = Statistics.median(err_rows[tail, col] .* sqrt.(err_rows.samples[tail]))
    N = (c / ε)^2
    rate = err_rows.seconds[end] / err_rows.samples[end]
    return (seconds=N * rate, samples=round(Int, N), extrapolated=true)
end

function time_to_error(res, err, thresholds; pair=1, error="relative")
    rows = NamedTuple[]
    isempty(err) && return DataFrames.DataFrame()
    for r in eachrow(res.cases)
        sub = err[(err.case .== r.case) .& (err.pair .== pair), :]
        (DataFrames.nrow(sub) == 0 || first(sub.reference) != "ours") && continue
        for ε in thresholds
            t = time_to(sub, ε, error_column(error))
            push!(rows, (case=r.case, scenario=r.scenario, layers=r.layers, qubits=r.qubits,
                         reuse_label=r.reuse_label, pair=pair, error=error, threshold=ε, mc_seconds=t.seconds,
                         mc_samples=t.samples, extrapolated=t.extrapolated, ours_seconds=r.t_batch_per_pair))
        end
    end
    return DataFrames.DataFrame(rows)
end

# The σ sweep per case, σ and threshold: Monte Carlo's time to the threshold (against ours where
# exact, else against the other repetitions), and ours against Monte Carlo pooled.
function sigma_table(res, err, thresholds; pair=1, error="relative")
    isempty(err) && return DataFrames.DataFrame()
    ours = res.sigma_values === nothing ? Dict{Tuple{String, Float64, Int}, Float64}() :
        Dict((r.case, Float64(r.sigma), r.pair) => r.value for r in eachrow(res.sigma_values))
    cases = Dict(r.case => r for r in eachrow(res.cases))
    mc = res.mc_sigma[res.mc_sigma.pair .== pair, :]
    rows = NamedTuple[]
    for g in DataFrames.groupby(err[err.pair .== pair, :], [:case, :sigma])
        c, σ = cases[first(g.case)], Float64(first(g.sigma))
        p = pooled(last_rows(mc[(mc.case .== c.case) .& (mc.sigma .== σ), :]))
        v = get(ours, (c.case, σ, pair), NaN)
        for ε in thresholds
            t = time_to(g, ε, error_column(error))
            push!(rows, (case=c.case, scenario=c.scenario, layers=c.layers, qubits=c.qubits,
                         reuse_label=c.reuse_label, pair=pair, sigma=σ, reference=first(g.reference), error=error,
                         threshold=ε, mc_seconds=t.seconds, mc_samples=t.samples, extrapolated=t.extrapolated,
                         ours_seconds=c.t_batch_per_pair, ours=v, exact=c.is_exact, mc_estimate=p.estimate,
                         mc_stderr=p.stderr, difference=abs(v - p.estimate)))
        end
    end
    return DataFrames.DataFrame(rows)
end

#################
# Figures
#################
panels_of(df) = sort(unique([(r.scenario, r.layers) for r in eachrow(df)]);
                     by=p -> (something(findfirst(==(p[1]), SCENARIO_ORDER), 99), p[2]))

panel_title(p) = "$(p[1]), L = $(p[2])"

# The legend entries in ncol columns, drawn by hand: GR's own legend cuts off what is wider
# than its columns.
function legend_panel(entries, ncol)
    nrows = cld(length(entries), ncol)
    plt = Plots.plot(; panel_style()..., framestyle=:none, grid=false, showaxis=false, ticks=false,
                     legend=false, xlims=(0, 1), ylims=(0, 1))
    for (i, e) in enumerate(entries)
        row, col = (i - 1) ÷ ncol + 1, (i - 1) % ncol + 1
        x0, y = (col - 1) / ncol, 1 - (row - 0.5) / nrows
        e.line && Plots.plot!(plt, [x0 + 0.01, x0 + 0.07], [y, y]; color=e.color, linewidth=2, linestyle=e.style, label="")
        e.shape === :none || draw!(plt, [x0 + 0.04], [y]; color=e.color, line=false, shape=e.shape, filled=e.filled)
        Plots.annotate!(plt, x0 + 0.085, y, Plots.text(e.label, 8, INK, :left))
    end
    return plt
end

# One panel per (scenario, layers), the scenarios in rows and the layers in columns, and the
# legend entries in a row below them.
function grid(panels, make, entries; size_per=(360, 270))
    layers = sort(unique(last.(panels)))
    scenarios = unique(first.(panels))
    plots = [(sc, L) in panels ? make((sc, L)) : Plots.plot(; framestyle=:none, grid=false)
             for sc in scenarios for L in layers]
    rows, cols = length(scenarios), length(layers)
    width = max(size_per[1] * cols, 600)
    # as many columns as the longest label fits (about 6.5 px per character at 8 pt)
    longest = maximum(length(e.label) for e in entries)
    fits(k) = (width / k - 0.085width) / 6.5 >= longest
    ncol = min(length(entries), width >= 1000 && fits(3) ? 3 : fits(2) ? 2 : 1)
    h_main, h_legend = size_per[2] * rows, 24 + 20 * cld(length(entries), ncol)
    legend = legend_panel(entries, ncol)
    main = Plots.plot(plots...; layout=(rows, cols))
    total = h_main + h_legend
    return Plots.plot(main, legend; layout=Plots.grid(2, 1; heights=[h_main / total, h_legend / total]),
                      size=(width, total), left_margin=4Plots.mm, bottom_margin=3Plots.mm)
end

# a per-case quantity over the qubits, one line per reuse
function per_reuse_figure(res, y, ylabel; chains=false)
    ran = in.(res.cases.status, Ref(("ok", "over_budget"))) .& .!ismissing.(res.cases[!, y]) .&
          .!isnan.(coalesce.(res.cases[!, y], NaN))
    skipped = chains ? (res.cases.status .== "skipped") .& .!ismissing.(res.cases.chains) : falses(length(ran))
    sel = res.cases[ran .| skipped, :]
    DataFrames.nrow(sel) == 0 && return nothing
    labels = sort(unique(sel.reuse_label); by=reuse_rank)
    function make(p)
        sub = sel[sel.panel .== Ref(p), :]
        plt = Plots.plot(; xlabel="qubits n", ylabel, yscale=:log10, title=panel_title(p), legend=false, panel_style()...)
        for l in labels
            s = sort(sub[sub.reuse_label .== l, :], :qubits)
            color = reuse_color(l)
            d = s[s.status .!= "skipped", :]
            DataFrames.nrow(d) > 0 &&
                draw!(plt, d.qubits, d[!, y]; color, filled=d.is_exact,
                      shape=chains ? [r.method == "split" ? :rect : :circle for r in eachrow(d)] : :circle)
            k = s[s.status .== "skipped", :]
            DataFrames.nrow(k) > 0 && draw!(plt, k.qubits, k.chains; color, line=false, shape=:xcross)
        end
        finish!(plt)
    end
    entries = [entry("reuse $(l)", reuse_color(l)) for l in labels]
    any(.!sel.is_exact) && push!(entries, entry("approximate", KEY; line=false, filled=false))
    chains && any(sel.method .== "split") && push!(entries, entry("two copies, 4n qubits", KEY; line=false, shape=:rect))
    any(sel.status .== "skipped") && push!(entries, entry("skipped, too large", KEY; line=false, shape=:xcross))
    return grid(panels_of(sel), make, entries)
end

function difference_figure(diff)
    DataFrames.nrow(diff) == 0 && return nothing
    labels = sort(unique(diff.reuse_label); by=reuse_rank)
    diff = copy(diff)                     # the panels are not part of the table
    diff.panel = [(r.scenario, r.layers) for r in eachrow(diff)]
    function make(p)
        sub = diff[diff.panel .== Ref(p), :]
        plt = Plots.plot(; xlabel="qubits n", ylabel="|ours − Monte Carlo|", yscale=:log10, title=panel_title(p),
                         legend=false, panel_style()...)
        for l in labels
            s = sort(sub[sub.reuse_label .== l, :], :qubits)
            DataFrames.nrow(s) == 0 && continue
            color = reuse_color(l)
            draw!(plt, s.qubits, s.mc_stderr; color, style=:dot, shape=:none)
            draw!(plt, s.qubits, s.difference; color, filled=s.exact)
        end
        finish!(plt)
    end
    entries = [entry("reuse $(l)", reuse_color(l)) for l in labels]
    push!(entries, entry("Monte Carlo standard error", KEY; style=:dot, shape=:none))
    any(.!diff.exact) && push!(entries, entry("ours approximate", KEY; line=false, filled=false))
    return grid(panels_of(diff), make, entries)
end

in_reuse(df, reuse) = (df.reuse_label .== reuse) .| .!in.(df.scenario, Ref(WEIGHT_SCENARIOS))
reuse_suffix(p, reuse) = p[1] in WEIGHT_SCENARIOS ? ", reuse $(reuse)" : ""

function mc_convergence_figure(res, err; pair=1, reuse="all", error="relative")
    isempty(err) && return nothing
    e_pair = err[err.pair .== pair, :]
    sel = res.cases[in_reuse(res.cases, reuse) .& in.(res.cases.case, Ref(Set(e_pair.case))), :]
    DataFrames.nrow(sel) == 0 && return nothing
    all_n = sort(unique(sel.qubits))
    ns = all_n[unique(round.(Int, range(1, length(all_n), length=min(6, length(all_n)))))]
    colors = Dict(zip(ns, ramp(length(ns))))
    sel = sel[in.(sel.qubits, Ref(ns)), :]
    others = Set(e_pair.case[e_pair.reference .!= "ours"])
    function make(p)
        sub = sort(sel[sel.panel .== Ref(p), :], :qubits)
        plt = Plots.plot(; xlabel="Monte Carlo wall time [s]", ylabel=error == "relative" ? "relative RMS error" : "RMS error",
                         xscale=:log10, yscale=:log10,
                         title=panel_title(p) * reuse_suffix(p, reuse), legend=false, panel_style()...)
        for r in eachrow(sub)
            e = e_pair[e_pair.case .== r.case, :]
            y = e[!, error_column(error)]
            good = (y .> 0) .& (e.seconds .> 0)
            draw!(plt, e.seconds[good], y[good]; color=colors[r.qubits], shape=:none,
                  style=r.case in others ? :dash : :solid)
        end
        finish!(plt; xlog=true)
    end
    entries = [entry("n = $(n)", colors[n]; shape=:none) for n in ns]
    any(in.(sel.case, Ref(others))) &&
        push!(entries, entry("against the other repetitions (ours approximate)", KEY; style=:dash, shape=:none))
    return grid(panels_of(sel), make, entries)
end

function time_to_error_figure(tte; reuse="all")
    isempty(tte) && return nothing
    sel = tte[in_reuse(tte, reuse), :]
    DataFrames.nrow(sel) == 0 && return nothing
    sel.panel = [(r.scenario, r.layers) for r in eachrow(sel)]
    thresholds = sort(unique(sel.threshold); rev=true)
    colors = Dict(zip(thresholds, ramp(length(thresholds))))
    function make(p)
        sub = sort(sel[sel.panel .== Ref(p), :], :qubits)
        plt = Plots.plot(; xlabel="qubits n", ylabel="time for one pair [s]", yscale=:log10,
                         title=panel_title(p) * reuse_suffix(p, reuse), legend=false, panel_style()...)
        for ε in thresholds
            s = sub[sub.threshold .== ε, :]
            draw!(plt, s.qubits, s.mc_seconds; color=colors[ε], filled=.!s.extrapolated)
        end
        ours = unique(sub[:, [:case, :qubits, :ours_seconds]])
        draw!(plt, ours.qubits, ours.ours_seconds; color=OURS)
        finish!(plt)
    end
    kind = first(sel.error) == "relative" ? "relative error" : "error"
    entries = [entry("Monte Carlo to $(kind) $(ε)", colors[ε]) for ε in thresholds]
    push!(entries, entry("ours", OURS))
    any(sel.extrapolated) && push!(entries, entry("extrapolated", KEY; line=false, filled=false))
    return grid(panels_of(sel), make, entries)
end

function mc_sigma_figure(tab; reuse="all", threshold=1e-3)
    isempty(tab) && return nothing
    sel = tab[in_reuse(tab, reuse) .& (tab.threshold .== threshold), :]
    DataFrames.nrow(sel) == 0 && return nothing
    sel.panel = [(r.scenario, r.layers) for r in eachrow(sel)]
    ns = sort(unique(sel.qubits))
    colors = Dict(zip(ns, ramp(length(ns))))
    σ_range = collect(extrema(sel.sigma))
    kind = first(sel.error) == "relative" ? "relative error" : "error"
    function make(p)
        sub = sel[sel.panel .== Ref(p), :]
        plt = Plots.plot(; xlabel="σ", ylabel="time to $(kind) $(threshold) [s]", xscale=:log10, yscale=:log10,
                         title=panel_title(p) * reuse_suffix(p, reuse), legend=false, panel_style()...)
        for n in ns
            s = sort(sub[sub.qubits .== n, :], :sigma)
            DataFrames.nrow(s) == 0 && continue
            draw!(plt, σ_range, fill(first(s.ours_seconds), 2); color=colors[n], style=:dot, shape=:none)
            draw!(plt, s.sigma, s.mc_seconds; color=colors[n], filled=.!s.extrapolated,
                  style=first(s.reference) == "ours" ? :solid : :dash)
        end
        finish!(plt; xlog=true)
    end
    entries = [entry("n = $(n), Monte Carlo", colors[n]) for n in ns]
    push!(entries, entry("ours (dotted), colour of its n", KEY; style=:dot, shape=:none))
    any(sel.extrapolated) && push!(entries, entry("extrapolated", KEY; line=false, filled=false))
    any(sel.reference .!= "ours") &&
        push!(entries, entry("against the other repetitions (ours approximate)", KEY; style=:dash, shape=:none))
    return grid(panels_of(sel), make, entries)
end

function plot_all(res; pair=1, reuse="all", thresholds=[1e-2, 1e-3, 1e-4], error="relative", sigma_threshold=1e-3)
    error_column(error)
    err = mc_error(res.mc, [:case, :pair], exact_references(res))
    err_sigma = mc_error(res.mc_sigma, [:case, :sigma, :pair], sigma_references(res))
    diff = difference_table(res; pair)
    tte = time_to_error(res, err, thresholds; pair, error)
    sweep = sigma_table(res, err_sigma, sort(unique(vcat(thresholds, sigma_threshold)); rev=true); pair, error)
    figs = (ours_runtime=per_reuse_figure(res, :t_batch_per_pair, "time per pair [s]"),
            ours_setup=per_reuse_figure(res, :t_setup_ours, "lowering and compiling [s]"),
            ours_chains=per_reuse_figure(res, :chains, "chains"; chains=true),
            difference=difference_figure(diff),
            mc_convergence=mc_convergence_figure(res, err; pair, reuse, error),
            time_to_error=time_to_error_figure(tte; reuse),
            mc_sigma=mc_sigma_figure(sweep; reuse, threshold=sigma_threshold))
    return (; figs..., difference_table=diff, mc_error=err, time_to_error_table=tte, mc_sigma_error=err_sigma,
            sigma_table=sweep)
end

const FIGURES = (:ours_runtime, :ours_setup, :ours_chains, :difference, :mc_convergence, :time_to_error, :mc_sigma)

function main(args)
    opts = Dict{String, String}()
    for a in args
        startswith(a, "--") || throw(ArgumentError("unknown argument $(a)"))
        key, value = occursin('=', a) ? split(a[3:end], '='; limit=2) : (a[3:end], "")
        key in ("dir", "out", "format", "pair", "reuse", "thresholds", "error", "sigma-threshold") ||
            throw(ArgumentError("unknown option --$(key)"))
        opts[key] = value
    end
    dir = get(opts, "dir", DIR)
    out = get(opts, "out", dir)
    fmt = get(opts, "format", "png")
    thresholds = haskey(opts, "thresholds") ? parse.(Float64, split(opts["thresholds"], ',')) : [1e-2, 1e-3, 1e-4]
    res = load_results(dir)
    r = plot_all(res; pair=parse(Int, get(opts, "pair", "1")), reuse=get(opts, "reuse", "all"), thresholds,
                 error=get(opts, "error", "relative"), sigma_threshold=parse(Float64, get(opts, "sigma-threshold", "1e-3")))
    mkpath(out)
    for name in FIGURES
        fig = getfield(r, name)
        fig === nothing && (println("no data for ", name); continue)
        path = joinpath(out, "$(name).$(fmt)")
        Plots.savefig(fig, path)
        println("saved ", path)
    end
    for (name, df) in (("difference", r.difference_table), ("mc_error", r.mc_error), ("time_to_error", r.time_to_error_table),
                       ("mc_sigma_error", r.mc_sigma_error), ("sigma_sweep", r.sigma_table))
        isempty(df) || CSV.write(joinpath(out, name * ".csv"), df)
    end
end

if !(@isdefined(PLOT_DEFINITIONS_ONLY) && PLOT_DEFINITIONS_ONLY)
    main(ARGS)
end
