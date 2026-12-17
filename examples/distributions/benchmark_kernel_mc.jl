# Benchmark of the expected fidelity kernel of the ZZ feature map with random variables:
# QCSym's averaging (lower_probability) against Monte Carlo, for growing numbers of qubits.
#
# The kernel circuit is U(x')†U(x) (add_circuit_zzfeaturemap! with for_back_config=(true, true)),
# and the quantity its probability of |0…0⟩, E|⟨ψ(x')|ψ(x)⟩|², averaged over the random
# variables, for pairs (x, x') of samples of the coffee-vs-nap data. A case is
#   scenario  what is random, and so how the random variables interact:
#     independent  every weight of a P gate its own Normal(1, σ_w): each in one gate of U(x)
#     per_qubit    one weight per qubit, shared by the qubit's single-qubit P gates of all L
#                  layers (in L gates of U(x)); the ZZ weights are 1
#     shared       one weight for all single-qubit P gates (in n L gates of U(x)); ZZ weights 1
#     input_one    the input of the middle qubit is uncertain, x_j ~ Normal(x_j, σ_x), and so is
#                  x'_j: each is in its P gate and the ZZ gates next to it; all weights are 1
#     input_all    every input is uncertain; neighbouring inputs meet in the ZZ gates
#   layers    L, 1 or 2
#   reuse     the weight scenarios only: how many of the m random weights of U(x) the half
#             U(x')† shares (the first `reuse` in the order vcat(vec(η_p), vec(η_zz)), qubit by
#             qubit, layer by layer); the others are independent copies with the same law. With
#             all of them shared, x and x' see the same draw of the weights.
#   qubits    n = 2, 3, … for every (scenario, layers, reuse), until our method exceeds the time
#             budget, fails, or would compile more than --max-values generated values
#
# Our method: lower_probability with method=:auto, which picks the doubled circuit (2n qubits)
# or two copies (4n qubits) and averages every random variable exactly where it can (see
# lower_mean: from its characteristic function, expanded, or the distinct-frequency rule) or
# conditions on it (Gauss nodes, approximate). Timed: lowering, the first evaluation of one pair
# (it compiles the generated functions), one warm evaluation of one pair (one thread), the first
# batch of all pairs on all threads (it compiles the batch path) and a second, warm batch (per
# pair). Its value for every pair is saved. A small case that is not recorded runs first, so the
# first recorded case does not pay for compiling what all cases share.
#
# Monte Carlo: per sample, the weights (or inputs) are drawn, ψ(x) and ψ(x') simulated on n
# qubits (the forward map, batches of samples on all threads) and |⟨ψ(x')|ψ(x)⟩|² averaged.
# Every repetition (its own random stream) records the estimate, its standard error and the
# wall time at N = 1, 2, 4, … samples, until --mc-samples or its share of --mc-budget. The
# one-time cost of the forward map (lowering and compiling) is saved apart.
#
# σ sweep, Monte Carlo only: for the cases with n in --sigma-qubits, Monte Carlo again for each
# standard deviation in --sigmas (of the random weights, or of the inputs in the input
# scenarios), --sigma-mc-budget per case, pair and σ. Our method's cost does not depend on σ (σ
# is a value of the lowered state's parameters), so it is not timed again; its value at each σ,
# one warm evaluation, is saved as the reference.
#
# Five CSV files in --dir, one row appended as soon as it is known, so an interrupted run keeps
# what it did and --resume continues it:
#   cases.csv         one row per case: our method's choice (doubled or split, chains, qubits,
#                     how every variable was averaged, exact or not), its timings and the status
#                     (ok, over_budget, failed, skipped)
#   values.csv        our method's value per case and pair
#   mc.csv            one row per case, pair, repetition and checkpoint N
#   sigma_values.csv  our method's value per case, σ and pair of the σ sweep
#   mc_sigma.csv      one row per case, σ, pair, repetition and checkpoint N of the σ sweep
# The errors are not computed here: plot_benchmark_kernel_mc.jl takes our value as the
# reference where it is exact.
#
#   julia --project=. -t 8 examples/distributions/benchmark_kernel_mc.jl
#   julia --project=. -t 8 examples/distributions/benchmark_kernel_mc.jl --scenarios=independent,shared --layers=1 --reuse=0,all
#   julia --project=. -t 8 examples/distributions/benchmark_kernel_mc.jl --list
#   julia --project=. -t 8 examples/distributions/benchmark_kernel_mc.jl --resume
# Options:
#   --scenarios, --layers, --reuse
#                     comma-separated values instead of the defaults below (reuse: numbers or all)
#   --qubits=a:b      the range of n (default 2:18; the data have 18 input dimensions)
#   --budget=s        time budget of our method per case in seconds: lowering, first and warm
#                     evaluations (default 600); the first case over it ends its series
#   --max-values=v    skip a case whose generated functions have more values than v, compiling
#                     them would take too long (default 50000, about 3 minutes)
#   --max-state-qubits=q
#                     skip a case whose state has more qubits than q (default 26: 1 GB per
#                     state, a batch holds one per thread)
#   --pairs=p         pairs (x, x') per case, samples (1, 2), (3, 4), … (default 8)
#   --mc-pairs=p      the first p pairs also get Monte Carlo (default 1, 0 for none)
#   --mc-reps=r       Monte Carlo repetitions per pair (default 4)
#   --mc-samples=N    the most samples per repetition (default 2^22)
#   --mc-budget=s     seconds of Monte Carlo per case and pair, split over the repetitions
#                     (default 120)
#   --sigma-w=s, --sigma-x=s
#                     standard deviations of the random weights (mean 1) and inputs (default
#                     0.05 and 0.1, inputs in [0, 4π))
#   --sigmas=a,b,…    the σ of the σ sweep (default 0.001,0.003,0.01,0.03,0.1,0.3,1)
#   --sigma-qubits=a,b,…
#                     the n of the σ sweep (default 2,4,8,12; empty for no sweep)
#   --sigma-mc-budget=s
#                     seconds of Monte Carlo per case, pair and σ, split over the repetitions
#                     (default 20)
#   --quadrature=q, --max-summands=s
#                     those of lower_probability (default 40 and 10000)
#   --dir=path        where the CSV files are (default benchmark_kernel_mc/ next to this script)
#   --resume          skip the cases and repetitions already in the CSV files
#   --list            print the series and exit
# From the REPL, set BENCHMARK_DEFINITIONS_ONLY = true, include this file and call e.g.
#   run_benchmark(settings(scenarios=["shared"], layers=[2], qubits=2:4))
import CSV
import DataFrames
import Dates
import Distributions
import LinearAlgebra
import QCSym
import Random
import Symbolics
import SymbolicUtils

include(joinpath(@__DIR__, "..", "zz_feature_map", "src", "src.jl"))

#################
# Settings
#################
const SCENARIOS = ["independent", "per_qubit", "shared", "input_one", "input_all"]
const WEIGHT_SCENARIOS = ["independent", "per_qubit", "shared"]
const LAYERS = [1, 2]
const REUSE = ["0", "1", "2", "4", "8", "16", "all"]
const DATA_CSV = "/Users/adam-1aeqn8vhvpjnv4u/git_repos/zz_tmp/ParCFD/coffe_vs_nap/power_nap_vs_coffee_effectiveness_dataset.csv"
const PERIODICITY_P = 4π
const DIR = joinpath(@__DIR__, "benchmark_kernel_mc")

const SIGMAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
const SIGMA_QUBITS = [2, 4, 8, 12]

settings(; scenarios=SCENARIOS, layers=LAYERS, reuse=REUSE, qubits=2:18, budget=600.0,
         max_values=50_000, max_state_qubits=26, pairs=8, mc_pairs=1, mc_reps=4, mc_samples=2^22,
         mc_budget=120.0, sigma_w=0.05, sigma_x=0.1, sigmas=SIGMAS, sigma_qubits=SIGMA_QUBITS,
         sigma_mc_budget=20.0, quadrature=40, max_summands=10_000, dir=DIR, resume=false) =
    (; scenarios, layers, reuse, qubits, budget=Float64(budget), max_values, max_state_qubits, pairs,
     mc_pairs, mc_reps, mc_samples, mc_budget=Float64(mc_budget), sigma_w=Float64(sigma_w),
     sigma_x=Float64(sigma_x), sigmas=Float64.(sigmas), sigma_qubits, sigma_mc_budget=Float64(sigma_mc_budget),
     quadrature, max_summands, dir, resume)

# the standard deviation of the case's random variables: of the weights or of the inputs
main_sigma(scenario, s) = scenario in WEIGHT_SCENARIOS ? s.sigma_w : s.sigma_x

#################
# Data: the inputs of the coffee-vs-nap data scaled to [0, 4π), one column per sample, the
# 9 features twice (as in GP_coffe_vs_nap.jl), so up to 18 qubits
#################
function load_inputs(path=DATA_CSV)
    df = DataFrames.DataFrame(CSV.File(path))
    scale(v) = (lo = minimum(v); hi = maximum(v); [(t - lo) * PERIODICITY_P / hi for t in v])
    # the listed values get 0, 1, …, every other value the next code; divided by the number of codes
    category(v, known) = [(something(findfirst(==(t), known), length(known) + 1) - 1) /
                          (length(known) + 1) * PERIODICITY_P for t in v]
    cols = [scale(df[!, "age"]),
            category(df[!, "occupation"], ["Student", "Working Professional"]),
            scale(df[!, "sleep_hours_previous_night"]), scale(df[!, "intervention_duration_minutes"]),
            scale(df[!, "alertness_score_before"]), scale(df[!, "alertness_score_after"]),
            scale(df[!, "productivity_rating"]), scale(df[!, "mood_rating"]),
            category(df[!, "side_effects"], ["None", "Grogginess", "Anxiety"])]
    X = permutedims(reduce(hcat, cols))
    return vcat(X, X)
end

#################
# Circuits
#################

# the weights in the order of the parameter vectors: η_p[i, l] is weight i + (l-1)n,
# η_zz[i, l] (the ZZ gate of qubits i, i+1) is weight nL + i + (l-1)(n-1)
num_weights(n, L) = n * L + (n - 1) * L

# The P gates' angles of the ZZ feature map: in layer l the single-qubit P gate on qubit i gets
# η_p[i, l] x_i, the one between the CX gates of qubits i-1, i gets η_zz[i-1, l](π - x_{i-1})(π - x_i).
function zz_angle(pg, steps_p, data, η_p, η_zz, l)
    i = pg.qubits_t[1].index_global
    return pg.step in steps_p ? phi_single(data[i], η_p[i, l]) : phi_double(data[i-1], data[i], η_zz[i-1, l])
end

weight_symbols(prefix, n, L) =
    ([Symbolics.variable(Symbol("$(prefix)_p$(i)_$(l)")) for i in 1:n, l in 1:L],
     [Symbolics.variable(Symbol("$(prefix)_zz$(i)_$(l)")) for i in 1:n-1, l in 1:L])

# ψ(x) = U(x)|0…0⟩ as a GateOn chain, parameters vcat(x, η): for Monte Carlo
function forward_map(n, L)
    x = [Symbolics.variable(Symbol("x$i")) for i in 1:n]
    η_p, η_zz = weight_symbols("η", n, L)
    qc = QCSym.Circuits.QuantumCircuit(name="ZZFeatureMap")
    qreg = QCSym.Circuits.add_qreg(qc, "q_reg_1", n)
    add_circuit_zzfeaturemap!(qc, qreg, L, 1; for_back_config=(true, false))
    steps_p, _ = get_steps_of_p_and_zz_gates(qc)
    gates = qc.gatecollection.collections[QCSym.Gates.P_Gate]
    qubit(pg) = pg.qubits_t[1].index_global
    angles = Dict()
    for pg in gates
        single = pg.step in steps_p
        l = count(g -> qubit(g) == qubit(pg) && (g.step in steps_p) == single && g.step <= pg.step, gates)
        angles[pg.parameters["λ"]["sym"]] = exp(1im * zz_angle(pg, steps_p, x, η_p, η_zz, l))
    end
    tree = SymbolicUtils.substitute(QCSym.Circuits.gcol2tree_chain_ket0(qc), angles)
    return (; tree, qc, x, η=vcat(vec(η_p), vec(η_zz)))
end

# U(x')†U(x)|0…0⟩ with its own weights in each half, ηf in U(x) and ηb in U(x')† (the backward
# half takes the weights of the forward layers in reverse)
function kernel_circuit(n, L)
    x = [Symbolics.variable(Symbol("x$i")) for i in 1:n]
    xp = [Symbolics.variable(Symbol("xp$i")) for i in 1:n]
    ηf_p, ηf_zz = weight_symbols("ηf", n, L)
    ηb_p, ηb_zz = weight_symbols("ηb", n, L)
    qc = QCSym.Circuits.QuantumCircuit(name="ZZFeatureMapKernel")
    qreg = QCSym.Circuits.add_qreg(qc, "q_reg_1", n)
    add_circuit_zzfeaturemap!(qc, qreg, L, 1; for_back_config=(true, true))
    steps_p, _ = get_steps_of_p_and_zz_gates(qc)
    last_forward = L * (3n - 1)                      # steps per layer: H, P, 3 per ZZ pair
    gates = qc.gatecollection.collections[QCSym.Gates.P_Gate]
    kind(pg) = (pg.qubits_t[1].index_global, pg.step in steps_p, pg.step <= last_forward)
    angles = Dict()
    for pg in gates
        forward = kind(pg)[3]
        rank = count(g -> kind(g) == kind(pg) && g.step <= pg.step, gates)
        l = forward ? rank : L - rank + 1
        angle = forward ? zz_angle(pg, steps_p, x, ηf_p, ηf_zz, l) : zz_angle(pg, steps_p, xp, ηb_p, ηb_zz, l)
        angles[pg.parameters["λ"]["sym"]] = exp((forward ? 1im : -1im) * angle)
    end
    tree = SymbolicUtils.substitute(QCSym.Circuits.gcol2tree_chain_ket0(qc), angles)
    return (; tree, qc, x, xp, ηf=vcat(vec(ηf_p), vec(ηf_zz)), ηb=vcat(vec(ηb_p), vec(ηb_zz)))
end

# The circuits of n qubits and L layers, built once per session: the kernel circuit, and the
# forward map lowered for Monte Carlo with the time that took (lowering and compiling).
const CIRCUITS = Dict{Tuple{Int, Int}, Any}()

function circuits(n, L)
    get!(CIRCUITS, (n, L)) do
        kernel = kernel_circuit(n, L)
        fwd = forward_map(n, L)
        t_setup = @elapsed begin
            plain = QCSym.Simulation.lower_state(fwd.tree, vcat(fwd.x, fwd.η); gcol=fwd.qc)
            Base.invokelatest(QCSym.Simulation.evolve!, zeros(ComplexF64, 2^n, 1), plain, ones(n + num_weights(n, L), 1))
        end
        check_circuits(kernel, plain, n, L)
        (; kernel, plain, t_setup)
    end
end

# The kernel circuit and the overlap of two forward states must agree: random inputs and
# different random weights in the two halves, no distributions.
function check_circuits(kernel, plain, n, L; rng=Random.Xoshiro(0))
    nw = num_weights(n, L)
    x, xp = PERIODICITY_P .* rand(rng, n), PERIODICITY_P .* rand(rng, n)
    wf, wb = 2 .* rand(rng, nw), 2 .* rand(rng, nw)
    ls = QCSym.Simulation.lower_state(kernel.tree, vcat(kernel.x, kernel.xp, kernel.ηf, kernel.ηb); gcol=kernel.qc)
    p0 = abs2(Base.invokelatest(QCSym.Simulation.evolve, ls, vcat(x, xp, wf, wb))[1])
    Ψ = Base.invokelatest(QCSym.Simulation.evolve!, zeros(ComplexF64, 2^n, 2), plain, [vcat(x, wf) vcat(xp, wb)])
    overlap = abs2(LinearAlgebra.dot(Ψ[:, 2], Ψ[:, 1]))
    abs(p0 - overlap) < 1e-10 ||
        error("n = $n, L = $L: the kernel circuit gives $p0, the overlap of the forward states $overlap")
end

#################
# Scenarios: which weights are random (and which random variable each is), or which inputs
#################

# assign[w] = the random variable of weight w (0: the weight is 1), m variables in U(x);
# inputs: the uncertain inputs
function scenario_layout(scenario, n, L)
    nw = num_weights(n, L)
    single(w) = w <= n * L
    qubit_of(w) = mod1(w, n)
    scenario == "independent" && return (; assign=collect(1:nw), m=nw, inputs=Int[])
    scenario == "per_qubit" && return (; assign=[single(w) ? qubit_of(w) : 0 for w in 1:nw], m=n, inputs=Int[])
    scenario == "shared" && return (; assign=[single(w) ? 1 : 0 for w in 1:nw], m=1, inputs=Int[])
    scenario == "input_one" && return (; assign=zeros(Int, nw), m=0, inputs=[cld(n, 2)])
    scenario == "input_all" && return (; assign=zeros(Int, nw), m=0, inputs=collect(1:n))
    throw(ArgumentError("unknown scenario $(scenario), use one of $(SCENARIOS)"))
end

# The kernel tree with the distributions in, its parameters, and their values but the inputs:
# a parameter vector is vcat(x, x', values). U(x)'s variable v is Normal(μf_v, σf_v); U(x')†
# shares the first k of them and has its own Normal(μb_v, σb_v) for the others (a distribution
# term is a random variable, so the copies need their own parameters).
function random_kernel(kernel, scenario, n, L, k, s)
    lay = scenario_layout(scenario, n, L)
    subs = Dict{Any, Any}()
    if scenario in WEIGHT_SCENARIOS
        μf = [Symbolics.variable(Symbol("μf$v")) for v in 1:lay.m]
        σf = [Symbolics.variable(Symbol("σf$v")) for v in 1:lay.m]
        μb = [Symbolics.variable(Symbol("μb$v")) for v in k+1:lay.m]
        σb = [Symbolics.variable(Symbol("σb$v")) for v in k+1:lay.m]
        Df = [Distributions.Normal(μ, σ) for (μ, σ) in zip(μf, σf)]
        Db = vcat(Df[1:k], [Distributions.Normal(μ, σ) for (μ, σ) in zip(μb, σb)])
        for (w, v) in enumerate(lay.assign)
            subs[kernel.ηf[w]] = v == 0 ? 1.0 : Df[v]
            subs[kernel.ηb[w]] = v == 0 ? 1.0 : Db[v]
        end
        params = vcat(μf, σf, μb, σb)
    else
        σx = Symbolics.variable(:σx)
        foreach(w -> (subs[kernel.ηf[w]] = 1.0; subs[kernel.ηb[w]] = 1.0), eachindex(kernel.ηf))
        for j in lay.inputs
            # substitute does not recurse into the distribution: its mean stays the input
            subs[kernel.x[j]] = Distributions.Normal(kernel.x[j], σx)
            subs[kernel.xp[j]] = Distributions.Normal(kernel.xp[j], σx)
        end
        params = [σx]
    end
    tree = Symbolics.substitute(kernel.tree, subs)
    return (; tree, params=vcat(kernel.x, kernel.xp, params), values=kernel_values(scenario, lay.m, k, main_sigma(scenario, s)),
            random_vars=scenario in WEIGHT_SCENARIOS ? 2lay.m - k : 2length(lay.inputs))
end

# the values of random_kernel's parameters but the inputs, for standard deviation σ
kernel_values(scenario, m, k, σ) = scenario in WEIGHT_SCENARIOS ?
    vcat(ones(m), fill(σ, m), ones(m - k), fill(σ, m - k)) : [σ]

# Fills the forward-map parameter vectors of b samples: Pf for x, Pb for x', drawn like the
# random variables of random_kernel with standard deviation σ.
function draw!(Pf, Pb, scenario, lay, x, xp, k, σ, rng)
    n, b = length(x), size(Pf, 2)
    Pf[1:n, :] .= x
    Pb[1:n, :] .= xp
    Pf[n+1:end, :] .= 1.0
    Pb[n+1:end, :] .= 1.0
    if scenario in WEIGHT_SCENARIOS
        uf = 1 .+ σ .* randn(rng, lay.m, b)
        ub = copy(uf)
        ub[k+1:end, :] .= 1 .+ σ .* randn(rng, lay.m - k, b)
        for (w, v) in enumerate(lay.assign)
            v == 0 && continue
            Pf[n+w, :] .= view(uf, v, :)
            Pb[n+w, :] .= view(ub, v, :)
        end
    else
        for j in lay.inputs
            Pf[j, :] .+= σ .* randn(rng, b)
            Pb[j, :] .+= σ .* randn(rng, b)
        end
    end
    return nothing
end

#################
# Our method
#################

# the number of values the generated functions of a lowered state compute
function generated_values(ls)
    nv = ls.nvalues >= 0 ? ls.nvalues : sum((ls.slot_dims[s]^2 for s in ls.param_slots); init=0)
    return nv + ls.ncoeffs
end

function averaged_summary(ls)
    hows = last.(ls.averaged)
    counts = [h => count(==(h), hows) for h in unique(hows)]
    return (how=join(("$(h):$(c)" for (h, c) in counts), " "),
            exact=!any(h -> h in (:conditioned, :quadrature), hows))
end

# Lowers and evaluates the case; returns its row, the values of the pairs, and the values at the
# σ of the sweep: (σ, Pσ) in sweep, Pσ the pairs with the parameter values of σ (not timed).
function run_ours(rk, qc, P, s; sweep=())
    row = Dict{Symbol, Any}(:status => "ok", :message => "", :method => "", :cut => missing,
                            :state_qubits => missing, :chains => missing, :how => "", :exact => missing,
                            :generated_values => missing, :t_lower => missing, :t_first => missing,
                            :t_eval => missing, :t_first_batch => missing, :t_batch_per_pair => missing)
    values = Float64[]
    sweep_values = NamedTuple[]
    try
        t_lower = @elapsed le = QCSym.Simulation.lower_probability(rk.tree, rk.params; gcol=qc,
                                    quadrature=s.quadrature, max_summands=s.max_summands)
        av = averaged_summary(le.state)
        gv = generated_values(le.state)
        merge!(row, Dict(:method => string(le.method), :cut => le.cut, :state_qubits => le.state.n,
                         :chains => length(le.state.summands), :how => av.how, :exact => av.exact,
                         :generated_values => gv, :t_lower => t_lower))
        if gv > s.max_values
            row[:status] = "skipped"
            row[:message] = "$(gv) generated values, more than --max-values=$(s.max_values)"
            return row, values, sweep_values
        end
        if le.state.n > s.max_state_qubits
            row[:status] = "skipped"
            row[:message] = "a state on $(le.state.n) qubits, more than --max-state-qubits=$(s.max_state_qubits)"
            return row, values, sweep_values
        end
        p1 = P[:, 1]
        # the first call compiles; invokelatest keeps that inside the clock
        row[:t_first] = @elapsed Base.invokelatest(QCSym.Simulation.expectation, le, p1)
        t_eval, t_spent = Inf, 0.0
        for _ in 1:3
            t = @elapsed Base.invokelatest(QCSym.Simulation.expectation, le, p1)
            t_eval, t_spent = min(t_eval, t), t_spent + t
            t_spent > 10 && break
        end
        row[:t_eval] = t_eval
        # the first batch compiles the batch path
        row[:t_first_batch] = @elapsed Base.invokelatest(QCSym.Simulation.expectation, le, P)
        t_batch = @elapsed values = Float64.(Base.invokelatest(QCSym.Simulation.expectation, le, P))
        row[:t_batch_per_pair] = t_batch / size(P, 2)
        total = t_lower + row[:t_first] + t_eval + row[:t_first_batch] + t_batch
        if total > s.budget
            row[:status] = "over_budget"
            row[:message] = "$(round(total, digits=1)) s, budget $(s.budget) s"
        end
        for (σ, Pσ) in sweep
            try
                v = Float64.(Base.invokelatest(QCSym.Simulation.expectation, le, Pσ))
                append!(sweep_values, [(sigma=σ, pair=j, value=v[j]) for j in eachindex(v)])
            catch err
                println("    our value at σ = $(σ) failed: ", first(sprint(showerror, err), 200))
            end
        end
        return row, values, sweep_values
    catch err
        msg = sprint(showerror, err)
        # lowering's own size limit (too many conditioned chains) is a skip, not a failure
        row[:status] = err isa ArgumentError && occursin("max_summands", msg) ? "skipped" : "failed"
        row[:message] = first(msg, 500)
        return row, values, sweep_values
    end
end

#################
# Monte Carlo
#################

# One repetition for one pair, standard deviation σ: rows (samples, estimate, stderr, seconds)
# at N = 1, 2, 4, …
function monte_carlo(plain, scenario, lay, x, xp, k, σ, rng; max_samples, budget)
    n = length(x)
    nparams = n + length(lay.assign)
    B = clamp((1 << 22) >> n, 16, 4096)                # at most 2^22 amplitudes per batch
    Pf, Pb = Matrix{Float64}(undef, nparams, B), Matrix{Float64}(undef, nparams, B)
    Ψf, Ψb = zeros(ComplexF64, 1 << n, B), zeros(ComplexF64, 1 << n, B)
    kvals = zeros(B)
    rows = NamedTuple[]
    sum1, sum2, done, next = 0.0, 0.0, 0, 1
    t0 = time()
    while done < max_samples
        b = min(B, next - done)
        draw!(view(Pf, :, 1:b), view(Pb, :, 1:b), scenario, lay, x, xp, k, σ, rng)
        QCSym.Simulation.evolve!(view(Ψf, :, 1:b), plain, view(Pf, :, 1:b))
        QCSym.Simulation.evolve!(view(Ψb, :, 1:b), plain, view(Pb, :, 1:b))
        Threads.@threads for c in 1:b
            kvals[c] = abs2(LinearAlgebra.dot(view(Ψb, :, c), view(Ψf, :, c)))
        end
        for c in 1:b
            sum1 += kvals[c]
            sum2 += kvals[c]^2
        end
        done += b
        if done == next
            seconds = time() - t0
            mean = sum1 / done
            var = done > 1 ? max(sum2 - done * mean^2, 0.0) / (done - 1) : NaN
            push!(rows, (samples=done, estimate=mean, stderr=sqrt(var / done), seconds=seconds))
            seconds > budget && break
            next *= 2
        end
    end
    return rows
end

#################
# CSV files
#################
csv_path(dir, name) = joinpath(dir, name * ".csv")

function append_rows(path, rows)
    isempty(rows) && return
    df = DataFrames.DataFrame(rows)
    if isfile(path) && filesize(path) > 0
        header = join(DataFrames.names(df), ",")
        open(readline, path) == header || error("$(path) has other columns than this benchmark writes; pass another --dir")
        CSV.write(path, df; append=true)
    else
        CSV.write(path, df)
    end
end

read_csv(path) = isfile(path) && filesize(path) > 0 ? DataFrames.DataFrame(CSV.File(path; stringtype=String)) : nothing

#################
# Cases
#################

# the series: (scenario, layers, reuse spec), the input scenarios without reuse
function series_list(s)
    out = []
    for scenario in s.scenarios, L in s.layers
        specs = scenario in WEIGHT_SCENARIOS ? s.reuse : ["0"]
        foreach(r -> push!(out, (; scenario, L, reuse=r)), specs)
    end
    return out
end

# the number of reused weights for a spec at n qubits, nothing if it does not apply
function reuse_count(spec, scenario, n, L)
    scenario in WEIGHT_SCENARIOS || return 0
    m = scenario_layout(scenario, n, L).m
    spec == "all" && return m
    k = parse(Int, spec)
    return k <= m ? k : nothing
end

case_name(scenario, L, n, k) = "$(scenario)_L$(L)_n$(n)_k$(k)"

format_duration(t) = isnan(t) ? "–" : t < 1 ? "$(round(1e3t, sigdigits=3)) ms" : t < 60 ? "$(round(t, digits=1)) s" :
    t < 3600 ? "$(round(t / 60, digits=1)) min" : "$(round(t / 3600, digits=2)) h"

# Compiles the code every case shares (lowering, the doubled and the split way, evaluating,
# Monte Carlo) on a small case that is not recorded, so the first recorded case does not pay it.
# Its layers are more than any case has: generated functions of the same code are compiled once,
# so a recorded case like it would not pay for compiling its own.
function warm_up(X, s)
    L = maximum(s.layers) + 1
    c = circuits(2, L)
    for k in (0, num_weights(2, L))
        rk = random_kernel(c.kernel, "independent", 2, L, k, s)
        P = reduce(hcat, [vcat(X[1:2, 2j-1], X[1:2, 2j], rk.values) for j in 1:2])
        le = QCSym.Simulation.lower_probability(rk.tree, rk.params; gcol=c.kernel.qc)
        Base.invokelatest(QCSym.Simulation.expectation, le, P[:, 1])
        Base.invokelatest(QCSym.Simulation.expectation, le, P)
    end
    monte_carlo(c.plain, "independent", scenario_layout("independent", 2, L), X[1:2, 1], X[1:2, 2], 0, s.sigma_w,
                Random.Xoshiro(0); max_samples=64, budget=1.0)
    delete!(CIRCUITS, (2, L))
    return nothing
end

function run_benchmark(s)
    mkpath(s.dir)
    LinearAlgebra.BLAS.set_num_threads(1)     # the matched rule's solve runs inside threaded evolutions
    X = load_inputs()
    paths = (cases=csv_path(s.dir, "cases"), values=csv_path(s.dir, "values"), mc=csv_path(s.dir, "mc"),
             sigma_values=csv_path(s.dir, "sigma_values"), mc_sigma=csv_path(s.dir, "mc_sigma"))
    previous = s.resume ? read_csv(paths.cases) : nothing
    previous_mc = s.resume ? read_csv(paths.mc) : nothing
    previous_sigma = s.resume ? read_csv(paths.mc_sigma) : nothing
    done_status = previous === nothing ? Dict{String, String}() : Dict(zip(previous.case, previous.status))
    done_mc = previous_mc === nothing ? Set{Tuple{String, Int, Int}}() :
        Set(zip(previous_mc.case, previous_mc.pair, previous_mc.rep))
    done_sigma = previous_sigma === nothing ? Set{Tuple{String, Float64, Int, Int}}() :
        Set(zip(previous_sigma.case, Float64.(previous_sigma.sigma), previous_sigma.pair, previous_sigma.rep))
    ran = Dict{String, String}()        # the cases of this run and their status
    println("Benchmark of the expected fidelity kernel, ", Threads.nthreads(), " threads, results in ", s.dir)
    t_start = time()
    t_warm = @elapsed warm_up(X, s)
    println("warmed up in ", format_duration(t_warm))
    for ser in series_list(s)
        println("series ", ser.scenario, ", L = ", ser.L, ser.scenario in WEIGHT_SCENARIOS ? ", reuse $(ser.reuse)" : "")
        for n in s.qubits
            k = reuse_count(ser.reuse, ser.scenario, n, ser.L)
            k === nothing && continue
            case = case_name(ser.scenario, ser.L, n, k)
            # a case two specs share (e.g. reuse all and a number) runs once; the other series
            # goes on past it only if it was within the budget
            if haskey(ran, case)
                if ran[case] == "ok"
                    println("  n = $n, reuse $k: the same case as in another series")
                    continue
                end
                println("  n = $n, reuse $k: $(ran[case]) in another series, the series ends")
                break
            end
            c = circuits(n, ser.L)
            rk = random_kernel(c.kernel, ser.scenario, n, ser.L, k, s)
            lay = scenario_layout(ser.scenario, n, ser.L)
            npairs = min(s.pairs, size(X, 2) ÷ 2)
            mc_pairs = min(s.mc_pairs, npairs)
            pairs_at(σ, np) = reduce(hcat, [vcat(X[1:n, 2j-1], X[1:n, 2j], kernel_values(ser.scenario, lay.m, k, σ))
                                            for j in 1:np])
            P = pairs_at(main_sigma(ser.scenario, s), npairs)
            sigmas = n in s.sigma_qubits && mc_pairs > 0 ? s.sigmas : Float64[]
            status = get(done_status, case, nothing)
            if status === nothing
                row, vals, sweep_vals = run_ours(rk, c.kernel.qc, P, s; sweep=[(σ, pairs_at(σ, mc_pairs)) for σ in sigmas])
                info = (case=case, scenario=ser.scenario, layers=ser.L, qubits=n, reuse=k,
                        weights_random=scenario_layout(ser.scenario, n, ser.L).m, random_vars=rk.random_vars,
                        sigma_w=s.sigma_w, sigma_x=s.sigma_x, quadrature=s.quadrature, pairs=npairs,
                        threads=Threads.nthreads(), timestamp=string(Dates.now()))
                fields = (:status, :message, :method, :cut, :state_qubits, :chains, :how, :exact,
                          :generated_values, :t_lower, :t_first, :t_eval, :t_first_batch, :t_batch_per_pair)
                append_rows(paths.cases, [merge(info, NamedTuple{fields}(Tuple(row[f] for f in fields)))])
                append_rows(paths.values, [(case=case, pair=j, sample_x=2j - 1, sample_xp=2j, value=v)
                                           for (j, v) in enumerate(vals)])
                append_rows(paths.sigma_values, [(case=case, sigma=v.sigma, pair=v.pair, value=v.value)
                                                 for v in sweep_vals])
                status = row[:status]
                println("  n = $n, reuse $k: ", status, ", ", row[:method], " on ", coalesce(row[:state_qubits], "?"),
                        " qubits, ", coalesce(row[:chains], "?"), " chains (", row[:how], "), lowering ",
                        format_duration(coalesce(row[:t_lower], NaN)), ", first evaluation ",
                        format_duration(coalesce(row[:t_first], NaN)), ", first batch ",
                        format_duration(coalesce(row[:t_first_batch], NaN)), ", then ",
                        format_duration(coalesce(row[:t_batch_per_pair], NaN)), " per pair",
                        isempty(row[:message]) ? "" : " ($(row[:message]))")
                flush(stdout)
            else
                println("  n = $n, reuse $k: $(status) in an earlier run")
            end
            ran[case] = status
            if status in ("ok", "over_budget")
                σ0 = main_sigma(ser.scenario, s)
                for j in 1:mc_pairs, rep in 1:s.mc_reps
                    (case, j, rep) in done_mc && continue
                    rng = Random.Xoshiro(hash((case, j, rep)))
                    rows = monte_carlo(c.plain, ser.scenario, lay, X[1:n, 2j-1], X[1:n, 2j], k, σ0, rng;
                                       max_samples=s.mc_samples, budget=s.mc_budget / s.mc_reps)
                    append_rows(paths.mc, [merge((case=case, sigma=σ0, pair=j, rep=rep, t_setup=c.t_setup,
                                                  threads=Threads.nthreads()), r) for r in rows])
                    last_row = last(rows)
                    println("    Monte Carlo pair $j, repetition $rep: ", last_row.samples, " samples in ",
                            format_duration(last_row.seconds), ", ", round(last_row.estimate, sigdigits=6),
                            " ± ", round(last_row.stderr, sigdigits=2))
                    flush(stdout)
                end
                # the σ sweep, Monte Carlo only
                for σ in sigmas
                    ends = NamedTuple[]
                    for j in 1:mc_pairs, rep in 1:s.mc_reps
                        (case, σ, j, rep) in done_sigma && continue
                        rng = Random.Xoshiro(hash((case, σ, j, rep)))
                        rows = monte_carlo(c.plain, ser.scenario, lay, X[1:n, 2j-1], X[1:n, 2j], k, σ, rng;
                                           max_samples=s.mc_samples, budget=s.sigma_mc_budget / s.mc_reps)
                        append_rows(paths.mc_sigma, [merge((case=case, sigma=σ, pair=j, rep=rep,
                                                            threads=Threads.nthreads()), r) for r in rows])
                        push!(ends, last(rows))
                    end
                    isempty(ends) && continue
                    println("    σ = $(σ): Monte Carlo, $(length(ends)) repetitions of up to ",
                            maximum(r.samples for r in ends), " samples in up to ",
                            format_duration(maximum(r.seconds for r in ends)), ", relative standard error up to ",
                            round(maximum(r.stderr / r.estimate for r in ends), sigdigits=2))
                    flush(stdout)
                end
            end
            status == "ok" || (println("  the series ends"); break)
        end
    end
    println("done in ", format_duration(time() - t_start))
end

#################
# Command line
#################
function parse_args(args)
    opts = Dict{String, String}()
    for a in args
        startswith(a, "--") || throw(ArgumentError("unknown argument $(a)"))
        key, value = occursin('=', a) ? split(a[3:end], '='; limit=2) : (a[3:end], "")
        opts[key] = value
    end
    known = ("scenarios", "layers", "reuse", "qubits", "budget", "max-values", "max-state-qubits", "pairs",
             "mc-pairs", "mc-reps", "mc-samples", "mc-budget", "sigma-w", "sigma-x", "sigmas", "sigma-qubits",
             "sigma-mc-budget", "quadrature", "max-summands", "dir", "resume", "list")
    for key in keys(opts)
        key in known || throw(ArgumentError("unknown option --$(key)"))
    end
    list(key, default) = haskey(opts, key) ? String.(split(opts[key], ',')) : default
    num(T, key, default) = haskey(opts, key) ? parse(T, opts[key]) : default
    qubits = haskey(opts, "qubits") ? (r = parse.(Int, split(opts["qubits"], ':')); r[1]:r[end]) : 2:18
    numbers(T, key, default) = haskey(opts, key) ? parse.(T, filter(!isempty, split(opts[key], ','))) : default
    s = settings(; scenarios=list("scenarios", SCENARIOS), layers=parse.(Int, list("layers", string.(LAYERS))),
                 reuse=list("reuse", REUSE), qubits, budget=num(Float64, "budget", 600.0),
                 max_values=num(Int, "max-values", 50_000),
                 max_state_qubits=num(Int, "max-state-qubits", 26), pairs=num(Int, "pairs", 8),
                 mc_pairs=num(Int, "mc-pairs", 1), mc_reps=num(Int, "mc-reps", 4),
                 mc_samples=num(Int, "mc-samples", 2^22), mc_budget=num(Float64, "mc-budget", 120.0),
                 sigma_w=num(Float64, "sigma-w", 0.05), sigma_x=num(Float64, "sigma-x", 0.1),
                 sigmas=numbers(Float64, "sigmas", SIGMAS), sigma_qubits=numbers(Int, "sigma-qubits", SIGMA_QUBITS),
                 sigma_mc_budget=num(Float64, "sigma-mc-budget", 20.0),
                 quadrature=num(Int, "quadrature", 40), max_summands=num(Int, "max-summands", 10_000),
                 dir=get(opts, "dir", DIR), resume=haskey(opts, "resume"))
    foreach(sc -> sc in SCENARIOS || throw(ArgumentError("unknown scenario $(sc), use one of $(SCENARIOS)")), s.scenarios)
    foreach(r -> r == "all" || tryparse(Int, r) !== nothing || throw(ArgumentError("--reuse takes numbers or all, got $(r)")), s.reuse)
    return s, haskey(opts, "list")
end

function main(args)
    s, list = parse_args(args)
    if list
        for (i, ser) in enumerate(series_list(s))
            println(i, ": ", ser.scenario, ", L = ", ser.L, ser.scenario in WEIGHT_SCENARIOS ? ", reuse $(ser.reuse)" : "",
                    ", n = ", first(s.qubits), ", … until the budget of ", s.budget, " s")
        end
        isempty(s.sigma_qubits) ||
            println("σ sweep (Monte Carlo only) at n = ", join(s.sigma_qubits, ", "), ": σ = ", join(s.sigmas, ", "))
        return
    end
    run_benchmark(s)
end

if !(@isdefined(BENCHMARK_DEFINITIONS_ONLY) && BENCHMARK_DEFINITIONS_ONLY)
    main(ARGS)
end
