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

#################
# ZZ feature map kernel: the fidelity c(x, x') = |⟨ψ(x)|ψ(x')⟩|² of the states
# ψ(x) = U(x)|0…0⟩ of the forward ZZ feature map (add_circuit_zzfeaturemap!), one qubit per
# input dimension. Every P gate has its own weight: in layer l the P gate on qubit i gets the
# angle η_p[i, l] x_i, and the P gate on qubit i between the CX gates gets
# η_zz[i-1, l] (π - x_{i-1})(π - x_i). The weights η_p (num_qubits × num_layers) and η_zz
# ((num_qubits - 1) × num_layers) are the kernel parameters.
#################

struct ZZFeatureMapKernel{B<:QCSym.Simulation.AbstractStateBackend}
    num_qubits::Int
    num_layers::Int
    lowered::QCSym.Simulation.LoweredState                # ψ
    dlowered::Vector{QCSym.Simulation.LoweredState}       # ∂ψ/∂η for η in vcat(vec(η_p), vec(η_zz))
    backend::B

end


function ZZFeatureMapKernel2(num_qubits::Int; num_layers::Int,
                            backend=QCSym.Simulation.ReferenceBackend())
    num_qubits >= 2 || throw(ArgumentError("the ZZ feature map needs at least 2 qubits"))
    data_params = [Symbolics.variable(Symbol("x$i")) for i in 1:num_qubits]
    η_p = [Symbolics.variable(Symbol("η_p$(i)_$(l)")) for i in 1:num_qubits, l in 1:num_layers]
    η_zz = [Symbolics.variable(Symbol("η_zz$(i)_$(l)")) for i in 1:num_qubits-1, l in 1:num_layers]
    weight_params = vcat(vec(η_p), vec(η_zz))

    qc = QCSym.Circuits.QuantumCircuit(name="ZZFeatureMap")
    qreg = QCSym.Circuits.add_qreg(qc, "q_reg_1", num_qubits)
    add_circuit_zzfeaturemap!(qc, qreg, num_layers, 1; for_back_config=(true, false))
    steps_p, _ = get_steps_of_p_and_zz_gates(qc)

    param_gates_P = qc.gatecollection.collections[QCSym.Gates.P_Gate]
    qubit(pg) = pg.qubits_t[1].index_global
    dict_to_subs_outer_pars = Dict()
    for pg in param_gates_P
        i = qubit(pg)
        single = pg.step in steps_p
        # the layer is the rank of the gate's step among the P gates of its kind on its qubit
        l = count(g -> qubit(g) == i && (g.step in steps_p) == single && g.step <= pg.step, param_gates_P)
        angle = single ? phi_single(data_params[i], η_p[i, l]) :
                         phi_double(data_params[i-1], data_params[i], η_zz[i-1, l])
        dict_to_subs_outer_pars[pg.parameters["λ"]["sym"]] = exp(1im * angle)
    end
    dict_to_subsP_syms = Dict(pg.symbol => Symbolics.substitute(pg.symbol, dict_to_subs_outer_pars) for pg in param_gates_P)
    dict_to_subsP_mats = Dict(pg.symbol => Symbolics.substitute(pg.matrix_alt, dict_to_subs_outer_pars) for pg in param_gates_P)
    dict_to_subsP_remaining = Dict(v => dict_to_subsP_mats[k] for (k, v) in dict_to_subsP_syms)
    dict_to_subs_P_derv = Dict(Symbolics.Differential(v.args[1])(v) => StaticArrays.SMatrix{2,2}(Symbolics.derivative(dict_to_subsP_mats[k], v.args[1])) for (k,v) in dict_to_subsP_syms)

    exprtree = SymbolicUtils.substitute(QCSym.Circuits.gcol2tree_chain(qc), dict_to_subs_outer_pars)
    dexprtrees = []
    
    params = vcat(data_params, weight_params)
    lowered = QCSym.Simulation.lower_state(SymbolicUtils.substitute(exprtree, dict_to_subsP_remaining), params; gcol=qc)
    dlowered = QCSym.Simulation.LoweredState[]
    for η in weight_params
        dexprtree = QCSym.kron_derivative(exprtree, η)
        dexprtree = SymbolicUtils.substitute(dexprtree, dict_to_subs_P_derv)
        dexprtree = SymbolicUtils.substitute(dexprtree, dict_to_subsP_remaining)
        push!(dexprtrees, dexprtree)
        push!(dlowered, QCSym.Simulation.lower_state(dexprtree, params; gcol=qc))
    end
    return ZZFeatureMapKernel(num_qubits, num_layers, lowered, dlowered, backend), exprtree, dexprtrees, qc
    return ZZFeatureMapKernel(num_qubits, num_layers, lowered, dlowered, backend)
end



# writes the parameter sets vcat(x, η) of the lowered states, one per column x of X, into P
function zz_params!(P, k::ZZFeatureMapKernel, X, η)
    size(X, 1) == k.num_qubits || throw(DimensionMismatch(
        "the kernel has $(k.num_qubits) qubits, the inputs $(size(X, 1)) dimensions"))
    P[1:k.num_qubits, :] .= X
    P[k.num_qubits+1:end, :] .= η
    return P
end

# the weights in the order of the lowered states' parameter vectors
function zz_weights(k::ZZFeatureMapKernel, η_p, η_zz)
    size(η_p) == (k.num_qubits, k.num_layers) && size(η_zz) == (k.num_qubits - 1, k.num_layers) ||
        throw(DimensionMismatch("one weight per P gate: η_p must be $(k.num_qubits)×$(k.num_layers) " *
                                "and η_zz $(k.num_qubits - 1)×$(k.num_layers), got $(size(η_p)) and $(size(η_zz))"))
    return vcat(vec(η_p), vec(η_zz))
end

function get_val_for_sym(s, qc)
    _a = QCSym.Circuits.s2g(s, qc.gatecollection)
    if hasfield(typeof(_a), :symbol) && isequal(s, _a.symbol)
        _g = _a.matrix_numeric
        return _g
    end
    if !isnothing(_a)
        for (_, p) in _a.parameters
            if isequal(p["sym"], s)
                return nothing
            end
        end
        for p in Symbolics.get_variables(_a.symbol)
            if isequal(p, s)
                _g = _a.matrix_alt
                return nothing
            end
        end
    end
    if isequal(s.name, :I)
        return StaticArrays.SMatrix{2, 2}([1 0; 0 1])
    end
    return nothing
end


X = permutedims(Matrix{Float64}(data_in))
y = Float64.(data_out[!, "intervention_type"])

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