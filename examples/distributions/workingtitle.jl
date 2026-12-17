# derivative_zz_feature_map.jl on the gate-level path: the circuit as a chain of GateOn
# factors (gcol2tree_chain_ket0), the same outer-parameter substitution, kron_derivative and
# two substitution loops, then lower_state and evolve! on LENS instead of build_function.
#
import Symbolics
import SymbolicUtils
import StaticArrays
import LinearAlgebra
import QCSym
import Distributions
import DataFrames
import CSV
import Optim
import Random

LinearAlgebra.BLAS.set_num_threads(1)


include("../zz_feature_map/src/src.jl")

df = DataFrames.DataFrame(CSV.File("/Users/adam-1aeqn8vhvpjnv4u/git_repos/zz_tmp/ParCFD/coffe_vs_nap/power_nap_vs_coffee_effectiveness_dataset.csv"))
DataFrames.names(df)
unique(df[!,"occupation"])
const PERIODICITY_P = 4*pi
function normalize_to_const(constant, data)
    mi, ma = extrema(data)
    return collect((x-mi)*constant/ma for x in data)
end

data_in = DataFrames.DataFrame("age" => normalize_to_const(PERIODICITY_P, df[!,"age"]), 
                                "occupation" => collect(ifelse(x=="Student", 0, ifelse(x=="Working Professional", 1, 2))/3*PERIODICITY_P for x in df[!,"occupation"]),
                                "sleep_hours_previous_night" => normalize_to_const(PERIODICITY_P, df[!,"sleep_hours_previous_night"]),
                                "intervention_duration_minutes" => normalize_to_const(PERIODICITY_P, df[!,"intervention_duration_minutes"]),
                                "alertness_score_before" => normalize_to_const(PERIODICITY_P, df[!,"alertness_score_before"]),
                                "alertness_score_after" => normalize_to_const(PERIODICITY_P, df[!,"alertness_score_after"]),
                                "productivity_rating" => normalize_to_const(PERIODICITY_P, df[!,"productivity_rating"]),
                                "mood_rating" => normalize_to_const(PERIODICITY_P, df[!,"mood_rating"]),
                                "side_effects" => collect(ifelse(x=="None", 0, ifelse(x=="Grogginess",1,ifelse(x=="Anxiety",2,3)))/4*PERIODICITY_P for x in df[!,"side_effects"]))
data_out = DataFrames.DataFrame("intervention_type" => collect(ifelse(x=="Coffee", 0, 1) for x in df[!,"intervention_type"]))
data_in = DataFrames.hcat(data_in, data_in; makeunique=true)


X = permutedims(Matrix{Float64}(data_in))
y = Float64.(data_out[!, "intervention_type"])


# U(x')† U(x)|0…0⟩ with the angles of zz_feature_map_tree; the weights are the same in both
# halves, the backward half takes them from the forward layers in reverse.
function zz_forward_backward_tree(num_qubits; num_layers)
    x = [Symbolics.variable(Symbol("x$i")) for i in 1:num_qubits]
    xp = [Symbolics.variable(Symbol("xp$i")) for i in 1:num_qubits]      # x'
    η_p = [Symbolics.variable(Symbol("η_p$(i)_$(l)")) for i in 1:num_qubits, l in 1:num_layers]
    η_zz = [Symbolics.variable(Symbol("η_zz$(i)_$(l)")) for i in 1:num_qubits-1, l in 1:num_layers]
    qc = QCSym.Circuits.QuantumCircuit(name="ZZFeatureMapKernel")
    qreg = QCSym.Circuits.add_qreg(qc, "q_reg_1", num_qubits)
    add_circuit_zzfeaturemap!(qc, qreg, num_layers, 1; for_back_config=(true, true))
    steps_p, _ = get_steps_of_p_and_zz_gates(qc)
    last_forward = num_layers * (3num_qubits - 1)        # steps per layer: H, P, 3 per ZZ pair
    param_gates_P = qc.gatecollection.collections[QCSym.Gates.P_Gate]
    qubit(pg) = pg.qubits_t[1].index_global
    kind(pg) = (qubit(pg), pg.step in steps_p, pg.step <= last_forward)
    angles = Dict()
    for pg in param_gates_P
        i, single, forward = kind(pg)
        rank = count(g -> kind(g) == kind(pg) && g.step <= pg.step, param_gates_P)
        l = forward ? rank : num_layers - rank + 1
        data = forward ? x : xp
        angle = single ? phi_single(data[i], η_p[i, l]) : phi_double(data[i-1], data[i], η_zz[i-1, l])
        angles[pg.parameters["λ"]["sym"]] = exp((forward ? 1im : -1im) * angle)
    end
    tree = SymbolicUtils.substitute(QCSym.Circuits.gcol2tree_chain_ket0(qc), angles; fold=Val(true))
    return tree, qc, x, xp, vcat(vec(η_p), vec(η_zz))
end



d, L = 2, 2

function main(d, L, data_in)

X = permutedims(Matrix{Float64}(data_in))
Xd = X[1:d, :]                     # one column per sample
x1 = Xd[:, 1]
x2 = Xd[:, 2]


#μ1, σ1 = fill(1.0, length(zz_η)), fill(0.05, length(zz_η))
#zz_tree_rw = Symbolics.substitute(zz_tree, Dict(zz_η .=> [Distributions.Normal(m, s) for (m, s) in zip(μ1, σ1)]))
# ψ(x, η) itself, for the Monte Carlo checks: parameter vectors vcat(x, η)
#zz_plain = QCSym.Simulation.lower_state(zz_tree, vcat(zz_x, zz_η); gcol=zz_qc)
# the states ψ for the parameter sets in the columns of P
#zz_states(P) = QCSym.Simulation.evolve!(zeros(ComplexF64, 2^d, size(P, 2)), zz_plain, P)
rng = Random.Xoshiro(42)
num_mc = 20_000                    # Monte Carlo samples


fx(mean, stddev, xw) = 1/(sqrt(2*pi*stddev^2)) * exp(-((xw-mean)^2)/2)
zz_tree, zz_qc, zz_x, zz_xp, zz_η = zz_forward_backward_tree(d; num_layers=L)
Symbolics.@variables μ_w[1:length(zz_η)] σ_w[1:length(zz_η)] x_w[1:length(zz_η)]
μ_w, σ_w, x_w = Symbolics.scalarize(μ_w), Symbolics.scalarize(σ_w), Symbolics.scalarize(x_w)
#zz_tree_rw = Symbolics.substitute(zz_tree, Dict(zz_η .=> [Distributions.Normal(m, s) for (m, s) in zip(μ_w, σ_w)]))
zz_tree_rw = Symbolics.substitute(zz_tree, Dict(zz_η .=> [fx(m, s, xw) for (m, s, xw) in zip(μ_w, σ_w, x_w)]); fold=Val(true))
#t_zz = @elapsed kernel_rw = QCSym.Simulation.lower_probability(zz_tree_rw, vcat(zz_x, zz_xp, μ_w, σ_w); gcol=zz_qc)
t_zz = @elapsed kernel_rw = QCSym.Simulation.lower_state(zz_tree_rw, vcat(zz_x, zz_xp, μ_w, σ_w, x_w); gcol=zz_qc)
#zz_states(P) = QCSym.Simulation.evolve!(zeros(ComplexF64, 2^d, size(P, 2)), kernel_rw, P)
println(kernel_rw)
println("lowering: ", round(t_zz, digits=1), " s")

#zz_states(vcat(zz_x, zz_xp, μ_w, σ_w))

state_symbolic = QCSym.Simulation.evolve(kernel_rw, vcat(zz_x, zz_xp, μ_w, σ_w, x_w); backend=QCSym.Simulation.SymbolicBackend())

return state_symbolic[1], x_w
end

tree, vars = main(2,2, data_in)

SymbolicIntegration.integrate(Symbolics.wrap(Symbolics.real(Symbolics.simplify(tree))), vars[1]; verbose=true)
tree

Symbolics.sympy_pythoncall_simplify(Symbolics.wrap(Symbolics.real(tree)))

typeof(tree)
Symbolics.iscall(tree)



vars[1]


state_symbolic[1]

cf(d)=t -> exp(1im * d.μ * t - 1/2 * d.σ^2 * t^2)


cf(Distributions.Normal(μ_w[1], σ_w[1]))(0)
a = Distributions.Normal(μ_w[1], σ_w[1])
Distributions.params(a)

a

kb_tree, kb_qc, kb_x, kb_xp, kb_η = zz_forward_backward_tree(d; num_layers=L)
Symbolics.@variables μ_w[1:length(kb_η)] σ_w[1:length(kb_η)]
μ_w, σ_w = Symbolics.scalarize(μ_w), Symbolics.scalarize(σ_w)
kb_tree_rw = Symbolics.substitute(kb_tree, Dict(kb_η .=> [Distributions.Normal(m, s) for (m, s) in zip(μ_w, σ_w)]))
















num_dists = 20
Symbolics.@variables mymeans[1:num_dists], mystddevs[1:num_dists]
mymeans = Symbolics.scalarize(mymeans)
mystddevs = Symbolics.scalarize(mystddevs)
Symbolics.getname(mymeans[1])
mydists = [Distributions.Normal(m,sd) for (m,sd) in zip(mymeans, mystddevs)]

zz_kernel, exprtree, dexprtrees, qc = ZZFeatureMapKernel2(size(X, 1); num_layers=3)

params = Symbolics.get_variables(exprtree)
params_sub = [p for p in params if startswith(string(Symbolics.getname(p)), "η")][1:num_dists]

exprtreedist = Symbolics.substitute(exprtree, zip(params_sub, mydists))
#lowered = QCSym.Simulation.lower_state(exprtreedist, params; gcol=qc)




vars_vals = Dict(v => get_val_for_sym(v, qc) for v in params)
vars_vals = Dict(k => v for (k,v) in vars_vals if !isnothing(v))

abcd2 = SymbolicUtils.substitute(exprtreedist, vars_vals)

params = Symbolics.get_variables(abcd2)
[pop!(params, p) for p in params if startswith(string(Symbolics.getname(p)), "my")]
phases = filter(p -> startswith(string(Symbolics.getname(p)), "P"), params)
etas = filter(p -> startswith(string(Symbolics.getname(p)), "η"), params)
xes = filter(p -> startswith(string(Symbolics.getname(p)), "x"), params)

x = rand(length(xes))
abcd3 = SymbolicUtils.substitute(abcd2, zip(xes,x))


state = ComplexF64.(rand(2^QCSym.Circuits.get_num_qubits(qc)))

Symbolics.isterm(Symbolics.unwrap(abcd3))

Symbolics.terms(abcd3)
Symbolics.arguments(abcd3)
Symbolics.operation(abcd3)
Symbolics.arguments(Symbolics.arguments(abcd3)[1])
Symbolics.operation(Symbolics.arguments(abcd3)[1])

lowered = QCSym.Simulation.lower_state(exprtreedist, vcat(collect(xes), collect(etas)); gcol=qc)
lowered.params

p = vcat(fill(1.0, length(xes)), fill(0.5, length(etas)))
ψ0 = zeros(ComplexF64, 2^QCSym.Circuits.get_num_qubits(qc)); ψ0[1] = 1
QCSym.Simulation.evolve(ψ0, lowered, p; backend=QCSym.Simulation.SymbolicBackend())

#################
# Example 0: the mean of the state above
#
# The same tree, with mymeans and mystddevs as parameters: lower_mean averages over the 20
# distributions (each in one gate, so from its characteristic function) and the result is
# numeric, E[ψ] for any parameters vcat(xes, etas, mymeans, mystddevs). The second moment would
# be a state on 36 qubits; Examples 2 and 4 use it on a smaller map.
# The random weights are params_sub, the first 20 weights in the order get_variables meets
# them, i.e. from the last gate backwards: the 17 ZZ weights and the P weights of qubits 16-18
# of layer 3.
#################

mean_full = QCSym.Simulation.lower_mean(exprtreedist, vcat(collect(xes), collect(etas), mymeans, mystddevs); gcol=qc)
μ0, σ0 = fill(0.5, num_dists), fill(0.1, num_dists)
Eψ_full = QCSym.Simulation.evolve(ψ0, mean_full, vcat(p, μ0, σ0))
println("Example 0, ‖E[ψ]‖ = ", LinearAlgebra.norm(Eψ_full))

# Monte Carlo: ψ for weights drawn from the 20 distributions, the others as in p, simulated with
# zz_kernel.lowered (the same circuit without distributions; parameter vectors
# vcat(x, vec(η_p), vec(η_zz))). A state has 2^18 amplitudes, so the samples are summed in
# batches. With E‖ψ‖² = 1, the error of the mean of N samples is about √((1 - ‖E[ψ]‖²) / N).
kernel_params = Symbolics.unwrap.(zz_kernel.lowered.params)
values_full = Dict(Symbolics.unwrap.(vcat(collect(xes), collect(etas))) .=> p)
p_kernel = [get(values_full, s, NaN) for s in kernel_params]
random_rows = [findfirst(isequal(Symbolics.unwrap(s)), kernel_params) for s in params_sub]
count(isnan, p_kernel) == num_dists && all(isnan, p_kernel[random_rows]) ||
    error("the kernel's parameters are not xes, etas and params_sub")
rng_full = Random.Xoshiro(0)
num_mc_full = 1_000               # about 35 s on 8 threads, 4–5 min on one
Ψ_batch = zeros(ComplexF64, length(ψ0), 8 * Threads.nthreads())
ψ_sum = zeros(ComplexF64, length(ψ0))
t_mc = @elapsed for cols in Iterators.partition(1:num_mc_full, size(Ψ_batch, 2))
    P_batch = repeat(p_kernel, 1, length(cols))
    P_batch[random_rows, :] .= μ0 .+ σ0 .* randn(rng_full, num_dists, length(cols))
    Ψ = view(Ψ_batch, :, 1:length(cols))
    Ψ .= ψ0
    QCSym.Simulation.evolve!(Ψ, zz_kernel.lowered, P_batch)
    ψ_sum .+= vec(sum(Ψ; dims=2))
end
println("Example 0, ‖E[ψ] - Monte Carlo‖ = ", LinearAlgebra.norm(Eψ_full .- ψ_sum ./ num_mc_full),
        ", expected about ", sqrt((1 - LinearAlgebra.norm(Eψ_full)^2) / num_mc_full),
        " ($num_mc_full samples in ", round(t_mc, digits=1), " s)")


#################
# Examples: random ZZ feature maps
#
# lower_mean and lower_second_moment take a tree with distributions in it and return the
# expected state E[ψ] and the expected density matrix E[ψψ†] as LoweredStates, evaluated with
# evolve like ψ itself. The examples use a small map, the first four features (age,
# occupation, sleep_hours_previous_night, intervention_duration_minutes), so that E[ψψ†]
# (a state on twice the qubits) and the Monte Carlo checks stay cheap.
#################

# ψ(x) = U(x)|0…0⟩ of the forward ZZ feature map as a GateOn chain, with the angles of
# ZZFeatureMapKernel2 (η_p[i, l] x_i and η_zz[i-1, l] (π - x_{i-1})(π - x_i)), but without the
# derivative trees.
function zz_feature_map_tree(num_qubits; num_layers)
    x = [Symbolics.variable(Symbol("x$i")) for i in 1:num_qubits]
    η_p = [Symbolics.variable(Symbol("η_p$(i)_$(l)")) for i in 1:num_qubits, l in 1:num_layers]
    η_zz = [Symbolics.variable(Symbol("η_zz$(i)_$(l)")) for i in 1:num_qubits-1, l in 1:num_layers]
    qc = QCSym.Circuits.QuantumCircuit(name="ZZFeatureMap")
    qreg = QCSym.Circuits.add_qreg(qc, "q_reg_1", num_qubits)
    add_circuit_zzfeaturemap!(qc, qreg, num_layers, 1; for_back_config=(true, false))
    steps_p, _ = get_steps_of_p_and_zz_gates(qc)
    param_gates_P = qc.gatecollection.collections[QCSym.Gates.P_Gate]
    qubit(pg) = pg.qubits_t[1].index_global
    angles = Dict()
    for pg in param_gates_P
        i = qubit(pg)
        single = pg.step in steps_p
        l = count(g -> qubit(g) == i && (g.step in steps_p) == single && g.step <= pg.step, param_gates_P)
        angle = single ? phi_single(x[i], η_p[i, l]) : phi_double(x[i-1], x[i], η_zz[i-1, l])
        angles[pg.parameters["λ"]["sym"]] = exp(1im * angle)
    end
    tree = SymbolicUtils.substitute(QCSym.Circuits.gcol2tree_chain_ket0(qc), angles)
    return tree, qc, x, vcat(vec(η_p), vec(η_zz))
end

d, L = 3, 2
zz_tree, zz_qc, zz_x, zz_η = zz_feature_map_tree(d; num_layers=L)
Xd = X[1:d, :]                     # one column per sample
# ψ(x, η) itself, for the Monte Carlo checks: parameter vectors vcat(x, η)
zz_plain = QCSym.Simulation.lower_state(zz_tree, vcat(zz_x, zz_η); gcol=zz_qc)
# the states ψ for the parameter sets in the columns of P
zz_states(P) = QCSym.Simulation.evolve!(zeros(ComplexF64, 2^d, size(P, 2)), zz_plain, P)
rng = Random.Xoshiro(42)
num_mc = 20_000                    # Monte Carlo samples


#################
# Example 1: random weights, the expected state E[ψ(x)]
#
# Every weight is its own random variable η_k ~ Normal(μ_k, σ_k). μ and σ stay symbols, so the
# lowered state is evaluated for any of them (parameter vectors vcat(x, μ, σ)), e.g. while
# fitting them. A weight enters its gate as exp(i η_k c(x)), so E[exp(i η_k c)] is the
# characteristic function of η_k at c: show reports (cf) for every weight.
#################

Symbolics.@variables μ_w[1:length(zz_η)] σ_w[1:length(zz_η)]
μ_w, σ_w = Symbolics.scalarize(μ_w), Symbolics.scalarize(σ_w)
random_weights = Dict(zz_η .=> [Distributions.Normal(m, s) for (m, s) in zip(μ_w, σ_w)])
zz_tree_rw = Symbolics.substitute(zz_tree, random_weights)
mean_rw = QCSym.Simulation.lower_mean(zz_tree_rw, vcat(zz_x, μ_w, σ_w); gcol=zz_qc)
println(mean_rw)

x1 = Xd[:, 1]
μ1, σ1 = fill(1.0, length(zz_η)), fill(0.05, length(zz_η))
Eψ = QCSym.Simulation.evolve(mean_rw, vcat(x1, μ1, σ1))
println("‖E[ψ]‖ = ", LinearAlgebra.norm(Eψ), " (< 1: the random phases average out)")

# Monte Carlo: ψ(x1, η) for η drawn from the same distributions
η_mc = μ1 .+ σ1 .* randn(rng, length(zz_η), num_mc)
ψ_mc = zz_states(vcat(repeat(x1, 1, num_mc), η_mc))
println("Example 1, max |E[ψ] - Monte Carlo| = ", maximum(abs.(Eψ .- vec(sum(ψ_mc; dims=2)) ./ num_mc)),
        " (Monte Carlo error ~ 1/√$num_mc = ", 1 / sqrt(num_mc), ")")


#################
# Example 1b: one random variable for several weights
#
# The same distribution term is the same random variable: here every single-qubit weight
# η_p[i, l] is one draw of Normal(μ_s, σ_s), e.g. a common drift of all P gates, while the
# ZZ weights stay fixed. That variable is in d L = 8 gates, too many to expand (2^8 chains),
# so it is conditioned on: one chain per Gauss node.
#################

Symbolics.@variables μ_s σ_s
shared_weight = Distributions.Normal(μ_s, σ_s)
η_single = zz_η[1:d*L]                 # vec(η_p)
zz_tree_sw = Symbolics.substitute(zz_tree, Dict(η_single .=> Ref(shared_weight)))
mean_sw = QCSym.Simulation.lower_mean(zz_tree_sw, vcat(zz_x, μ_s, σ_s, zz_η[d*L+1:end]); gcol=zz_qc)
println(mean_sw)

η_zz1 = ones(length(zz_η) - d * L)
Eψ_sw = QCSym.Simulation.evolve(mean_sw, vcat(x1, 1.0, 0.05, η_zz1))
η_s_mc = 1.0 .+ 0.05 .* randn(rng, 1, num_mc)        # one draw per sample for all eight weights
ψ_sw_mc = zz_states(vcat(repeat(x1, 1, num_mc), repeat(η_s_mc, d * L), repeat(η_zz1, 1, num_mc)))
println("Example 1b, max |E[ψ] - Monte Carlo| = ", maximum(abs.(Eψ_sw .- vec(sum(ψ_sw_mc; dims=2)) ./ num_mc)))


#################
# Example 2: random weights, the expected density matrix E[ψψ†]
#
# The same tree; the result is a state on 2d qubits, vec(E[ψψ†]). Its purity tr(ρ̄²) is 1
# for σ = 0 and decreases with σ towards 1/2^d (maximally mixed): random weights turn the
# feature map into a noisy channel. The ZZ angles are large ((π - x)(π - x') up to about 90),
# so a σ of a few percent of the weight already matters.
#################

moment_rw = QCSym.Simulation.lower_second_moment(zz_tree_rw, vcat(zz_x, μ_w, σ_w); gcol=zz_qc)
expected_density(state, p) = reshape(QCSym.Simulation.evolve(state, p), 2^d, 2^d)

ρ̄ = expected_density(moment_rw, vcat(x1, μ1, σ1))
println("Example 2, tr ρ̄ = ", real(LinearAlgebra.tr(ρ̄)),
        ", max |ρ̄ - Monte Carlo| = ", maximum(abs.(ρ̄ .- ψ_mc * ψ_mc' ./ num_mc)))
for σ in (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)
    ρσ = expected_density(moment_rw, vcat(x1, μ1, fill(σ, length(zz_η))))
    println("  σ = $σ: purity tr(ρ̄²) = ", real(LinearAlgebra.tr(ρσ * ρσ)))
end


#################
# Example 3: an uncertain input, propagated through the feature map
#
# The hours of sleep are self-reported: say the true value is Normal(x3, σ_x) around the
# reported x3, with σ_x half an hour in the scaled units. x3 enters 3L gates: the P gate on
# qubit 3 (η x3) and the ZZ gates next to it (η (π - x2)(π - x3) and η (π - x3)(π - x4)), so
# it is one random variable shared by several gates. Expanding it exactly takes 2^(3L) = 64
# chains for the mean: more than quadrature=40, so by default it is conditioned on (40 Gauss
# nodes); quadrature=64 expands it.
#################

Symbolics.@variables σ_x
σ_sleep = 0.5 * PERIODICITY_P / maximum(df[!, "sleep_hours_previous_night"])
# substitute replaces x3 by the distribution and does not recurse into it: its mean stays x3
zz_tree_ux = Symbolics.substitute(zz_tree, Dict(zz_x[3] => Distributions.Normal(zz_x[3], σ_x)))
params_ux = vcat(zz_x, σ_x, zz_η)
mean_ux = QCSym.Simulation.lower_mean(zz_tree_ux, params_ux; gcol=zz_qc)
mean_ux_exact = QCSym.Simulation.lower_mean(zz_tree_ux, params_ux; gcol=zz_qc, quadrature=64)
println(mean_ux)
println(mean_ux_exact)

η1 = ones(length(zz_η))
p_ux = vcat(x1, σ_sleep, η1)
Eψ_ux = QCSym.Simulation.evolve(mean_ux, p_ux)
x_mc = repeat(vcat(x1, η1), 1, num_mc)
x_mc[3, :] .+= σ_sleep .* randn(rng, num_mc)
ψ_ux_mc = zz_states(x_mc)
println("Example 3, conditioned vs expanded: ", maximum(abs.(Eψ_ux .- QCSym.Simulation.evolve(mean_ux_exact, p_ux))),
        ", vs Monte Carlo: ", maximum(abs.(Eψ_ux .- vec(sum(ψ_ux_mc; dims=2)) ./ num_mc)))


#################
# Example 4: the fidelity kernel with uncertain inputs
#
# With independent errors in two samples x and x', the expected fidelity is
#   E|⟨ψ(x̃)|ψ(x̃')⟩|² = tr(E[ρ(x̃)] E[ρ(x̃')]) = vec(ρ̄)' vec(ρ̄'),
# so the kernel matrix is V'V for the second-moment states V, one column per sample, as
# S0'S0 is for the states S0 without uncertainty. On the diagonal x̃ = x̃' is the same draw,
# and the fidelity is 1.
#################

moment_ux = QCSym.Simulation.lower_second_moment(zz_tree_ux, params_ux; gcol=zz_qc)
N = 50
P_ux = vcat(Xd[:, 1:N], fill(σ_sleep, 1, N), repeat(η1, 1, N))
V = QCSym.Simulation.evolve!(zeros(ComplexF64, 4^d, N), moment_ux, P_ux)
K_ux = real.(V' * V)
K_ux[LinearAlgebra.diagind(K_ux)] .= 1
S0 = zz_states(vcat(Xd[:, 1:N], repeat(η1, 1, N)))
K0 = abs2.(S0' * S0)
println("Example 4, kernel with vs without uncertain sleep hours: max |ΔK| = ", maximum(abs.(K_ux .- K0)),
        ", mean |ΔK| = ", sum(abs.(K_ux .- K0)) / N^2)

# Monte Carlo for the pair (1, 2): independent draws of x3 for both samples
x_mc2 = repeat(vcat(Xd[:, 2], η1), 1, num_mc)
x_mc2[3, :] .+= σ_sleep .* randn(rng, num_mc)
k12_mc = sum(abs2.(sum(conj.(ψ_ux_mc) .* zz_states(x_mc2); dims=1))) / num_mc
println("  K[1, 2] = ", K_ux[1, 2], ", Monte Carlo ", k12_mc, ", without uncertainty ", K0[1, 2])


#################
# Example 5: the fidelity kernel as a probability, with random weights
#
# The kernel circuit applies U(x) and then U(x')† (add_circuit_zzfeaturemap! with
# for_back_config=(true, true)), and the probability of |0…0⟩ is |⟨ψ(x')|ψ(x)⟩|². With random
# weights shared by both halves (the same distribution term in U(x) and in U(x')†),
# lower_probability gives E_η|⟨ψ(x';η)|ψ(x;η)⟩|². Every weight is in one gate of U(x) and one
# of U(x')†: cut in the middle, the circuit becomes two copies, U(x) on |0…0⟩ and U(x') on
# |0…0⟩⟨0…0|, and the two gates of a weight one gate of the copies, averaged from the
# characteristic function. That is one chain on 4d = 16 qubits; on the doubled circuit
# (8 qubits) each weight would be in two gates, 9^14 chains for the 14 weights.
#
# Unlike Example 4, x and x' see the same weights: the result is not tr(E[ρ(x)] E[ρ(x')])
# (independent draws), and on the diagonal it is exactly 1.
#################

# U(x')† U(x)|0…0⟩ with the angles of zz_feature_map_tree; the weights are the same in both
# halves, the backward half takes them from the forward layers in reverse.
function zz_forward_backward_tree(num_qubits; num_layers)
    x = [Symbolics.variable(Symbol("x$i")) for i in 1:num_qubits]
    xp = [Symbolics.variable(Symbol("xp$i")) for i in 1:num_qubits]      # x'
    η_p = [Symbolics.variable(Symbol("η_p$(i)_$(l)")) for i in 1:num_qubits, l in 1:num_layers]
    η_zz = [Symbolics.variable(Symbol("η_zz$(i)_$(l)")) for i in 1:num_qubits-1, l in 1:num_layers]
    qc = QCSym.Circuits.QuantumCircuit(name="ZZFeatureMapKernel")
    qreg = QCSym.Circuits.add_qreg(qc, "q_reg_1", num_qubits)
    add_circuit_zzfeaturemap!(qc, qreg, num_layers, 1; for_back_config=(true, true))
    steps_p, _ = get_steps_of_p_and_zz_gates(qc)
    last_forward = num_layers * (3num_qubits - 1)        # steps per layer: H, P, 3 per ZZ pair
    param_gates_P = qc.gatecollection.collections[QCSym.Gates.P_Gate]
    qubit(pg) = pg.qubits_t[1].index_global
    kind(pg) = (qubit(pg), pg.step in steps_p, pg.step <= last_forward)
    angles = Dict()
    for pg in param_gates_P
        i, single, forward = kind(pg)
        rank = count(g -> kind(g) == kind(pg) && g.step <= pg.step, param_gates_P)
        l = forward ? rank : num_layers - rank + 1
        data = forward ? x : xp
        angle = single ? phi_single(data[i], η_p[i, l]) : phi_double(data[i-1], data[i], η_zz[i-1, l])
        angles[pg.parameters["λ"]["sym"]] = exp((forward ? 1im : -1im) * angle)
    end
    tree = SymbolicUtils.substitute(QCSym.Circuits.gcol2tree_chain_ket0(qc), angles)
    return tree, qc, x, xp, vcat(vec(η_p), vec(η_zz))
end


d, L = 9, 2
X = permutedims(Matrix{Float64}(data_in))
zz_tree, zz_qc, zz_x, zz_η = zz_feature_map_tree(d; num_layers=L)
Xd = X[1:d, :]                     # one column per sample
x1 = Xd[:, 1]
μ1, σ1 = fill(1.0, length(zz_η)), fill(0.05, length(zz_η))
zz_tree_rw = Symbolics.substitute(zz_tree, Dict(zz_η .=> [Distributions.Normal(m, s) for (m, s) in zip(μ1, σ1)]))
# ψ(x, η) itself, for the Monte Carlo checks: parameter vectors vcat(x, η)
zz_plain = QCSym.Simulation.lower_state(zz_tree, vcat(zz_x, zz_η); gcol=zz_qc)
# the states ψ for the parameter sets in the columns of P
zz_states(P) = QCSym.Simulation.evolve!(zeros(ComplexF64, 2^d, size(P, 2)), zz_plain, P)
rng = Random.Xoshiro(42)
num_mc = 20_000                    # Monte Carlo samples


kb_tree, kb_qc, kb_x, kb_xp, kb_η = zz_forward_backward_tree(d; num_layers=L)
Symbolics.@variables μ_w[1:length(kb_η)] σ_w[1:length(kb_η)]
μ_w, σ_w = Symbolics.scalarize(μ_w), Symbolics.scalarize(σ_w)
kb_tree_rw = Symbolics.substitute(kb_tree, Dict(kb_η .=> [Distributions.Normal(m, s) for (m, s) in zip(μ_w, σ_w)]))
t_kb = @elapsed kernel_rw = QCSym.Simulation.lower_probability(kb_tree_rw, vcat(kb_x, kb_xp, μ_w, σ_w); gcol=kb_qc)
println(kernel_rw)
println("lowering: ", round(t_kb, digits=1), " s")

x2 = Xd[:, 2]
k12 = QCSym.Simulation.expectation(kernel_rw, vcat(x1, x2, μ1, σ1))

moment_rw = QCSym.Simulation.lower_second_moment(zz_tree_rw, vcat(zz_x, μ1, σ1); gcol=zz_qc)
expected_density(state, p) = reshape(QCSym.Simulation.evolve(state, p), 2^d, 2^d)
# Monte Carlo: one draw of the weights for both inputs
η_mc12 = μ1 .+ σ1 .* randn(rng, length(zz_η), num_mc)
ψ1_mc, ψ2_mc = zz_states(vcat(repeat(x1, 1, num_mc), η_mc12)), zz_states(vcat(repeat(x2, 1, num_mc), η_mc12))
k12_mc = sum(abs2.(sum(conj.(ψ2_mc) .* ψ1_mc; dims=1))) / num_mc
ρ̄1, ρ̄2 = expected_density(moment_rw, vcat(x1, μ1, σ1)), expected_density(moment_rw, vcat(x2, μ1, σ1))
ψ1_μ, ψ2_μ = zz_states(vcat(x1, μ1)[:, :]), zz_states(vcat(x2, μ1)[:, :])
println("Example 5, E|⟨ψ(x2)|ψ(x1)⟩|² = ", k12, ", Monte Carlo ", k12_mc,
        "; independent draws tr(ρ̄1 ρ̄2) = ", real(LinearAlgebra.tr(ρ̄1 * ρ̄2)),
        "; the weights at their means ", abs2(only(ψ2_μ' * ψ1_μ)))
println("  x' = x: ", QCSym.Simulation.expectation(kernel_rw, vcat(x1, x1, μ1, σ1)))

# the kernel matrix of the first N_kb samples, one probability per pair
N_kb = 20
kb_pairs = [(i, j) for j in 1:N_kb for i in 1:j-1]
P_kb = reduce(hcat, [vcat(Xd[:, i], Xd[:, j], μ1, σ1) for (i, j) in kb_pairs])
t_K = @elapsed k_kb = QCSym.Simulation.expectation(kernel_rw, P_kb)
K_rw = Matrix{Float64}(LinearAlgebra.I, N_kb, N_kb)
for ((i, j), v) in zip(kb_pairs, k_kb)
    K_rw[i, j] = K_rw[j, i] = v
end
S_μ = zz_states(vcat(Xd[:, 1:N_kb], repeat(μ1, 1, N_kb)))
println("  kernel matrix of $N_kb samples ($(length(kb_pairs)) pairs) in ", round(t_K, digits=1),
        " s; mean |K - K(weights at their means)| = ", sum(abs.(K_rw .- abs2.(S_μ' * S_μ))) / N_kb^2)