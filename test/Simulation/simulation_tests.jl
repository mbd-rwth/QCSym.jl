using Test

import Symbolics
import SymbolicUtils
import StaticArrays
import LinearAlgebra
import Distributions
import QCSym

isdefined(Main, :ZZHelpers) || include(joinpath(@__DIR__, "zz_helpers.jl"))
import .ZZHelpers

# outside the testset, so that @allocated measures the call and not the code around it
_allocated_fill(ws, l, p) = @allocated QCSym.Simulation._fill_values!(ws, l, p)

# The amplitudes of a SymbolicBackend result with numbers for what is still symbolic: `pairs`
# map symbols, or distributions, to values. Fails if anything symbolic is left.
function _numbers(ψ, pairs...)
    subs = Dict{Any, Any}(Symbolics.unwrap(k) => v for (k, v) in pairs)
    return map(ψ) do a
        a isa SymbolicUtils.BasicSymbolic || return ComplexF64(a)
        ComplexF64(QCSym.Simulation._entry(SymbolicUtils.substitute(a, subs; fold=Val(true))))
    end
end

# A tree with distributions (or expressions) substituted for symbols, without folding, so
# that a distribution with numbers for its parameters stays a term.
_subdist(t, pairs...) = SymbolicUtils.substitute(Symbolics.unwrap(t),
    Dict{Any, Any}(Symbolics.unwrap(k) => Symbolics.unwrap(v) for (k, v) in pairs); fold=Val(false))

# Gauss–Hermite nodes and weights for E over Normal(μ, σ)
function _hermite_nodes(μ, σ, m)
    t, V = LinearAlgebra.eigen(LinearAlgebra.SymTridiagonal(zeros(m), [sqrt(k / 2) for k in 1:m-1]))
    return μ .+ sqrt(2) * σ .* t, V[1, :] .^ 2
end

# The reference moments: the numeric state for every parameter set (column of P), averaged
# with the weights w.
function _averages(l, P, w; ψ0=nothing)
    Ψ = ψ0 === nothing ? QCSym.Simulation.evolve(l, P) : QCSym.Simulation.evolve(ψ0, l, P)
    return Ψ * w, (Ψ .* transpose(w)) * Ψ'
end

# H, then P(λ), on one qubit: the state is (1, λ)/√2, so E[ψ][2] √2 = E[λ].
function _one_gate(λ)
    qc = QCSym.Circuits.QuantumCircuit(name="one")
    qr = QCSym.Circuits.add_qreg(qc, "q", 1)
    QCSym.Circuits.add_gate(qc, QCSym.Gates.H_Gate, qubits_t=[qr[1]], step=1, is_treat_numeric_only=false)
    QCSym.Circuits.add_gate(qc, QCSym.Gates.P_Gate, qubits_t=[qr[1]], step=2, is_treat_numeric_only=false)
    sym = last(qc.gatecollection.collections[QCSym.Gates.P_Gate]).parameters["λ"]["sym"]
    return SymbolicUtils.substitute(QCSym.Circuits.gcol2tree_chain_ket0(qc), Dict(sym => λ)), qc
end

# How a moment state averaged over the distribution d.
_how(l, d) = only(h for (o, h) in l.averaged if isequal(o, Symbolics.unwrap(d)) ||
                  (SymbolicUtils.isconst(o) && SymbolicUtils.unwrap_const(o) == d))

# U(x')† U(x) on 2 qubits, U(x) = per layer H H, P(w x1) and P(w x2), CX P(w (π-x1)(π-x2)) CX,
# one gate per step and every P gate with its own weight w_k, the same in U(x) and U(x').
# Returns the circuit, x, x', w and the map of the P gates' λ to exp(± i angle).
function _forward_backward(layers)
    qc = QCSym.Circuits.QuantumCircuit(name="fb")
    qr = QCSym.Circuits.add_qreg(qc, "q", 2)
    x = [Symbolics.variable(Symbol("x", i)) for i in 1:2]
    xp = [Symbolics.variable(Symbol("xp", i)) for i in 1:2]
    w = [Symbolics.variable(Symbol("w", k)) for k in 1:3layers]
    layer(l) = [(:H, 1, 0), (:H, 2, 0), (:P, 1, 3l - 2), (:P, 2, 3l - 1), (:CX, 2, 0), (:P, 2, 3l), (:CX, 2, 0)]
    gates = reduce(vcat, layer.(1:layers))
    angle(k, d) = w[k] * (k % 3 == 1 ? d[1] : k % 3 == 2 ? d[2] : (π - d[1]) * (π - d[2]))
    outer = Dict()
    step = 0
    for (half, d, sign) in ((gates, x, 1), (reverse(gates), xp, -1)), (kind, q, k) in half
        step += 1
        if kind === :H
            QCSym.Circuits.add_gate(qc, QCSym.Gates.H_Gate, qubits_t=[qr[q]], step=step, is_treat_numeric_only=false)
        elseif kind === :CX
            QCSym.Circuits.add_gate(qc, QCSym.Gates.CX_Gate, qubits_t=[qr[2]], qubits_c=[qr[1]], step=step)
        else
            QCSym.Circuits.add_gate(qc, QCSym.Gates.P_Gate, qubits_t=[qr[q]], step=step, is_treat_numeric_only=false)
            λ = last(qc.gatecollection.collections[QCSym.Gates.P_Gate]).parameters["λ"]["sym"]
            outer[λ] = exp(sign * 1im * angle(k, d))
        end
    end
    return qc, x, xp, w, outer
end

@testset verbose=true "Simulation Tests" begin
    println("Running simulation tests...")
    C = QCSym.Circuits
    G = QCSym.Gates
    S = QCSym.Simulation

    # Independent dense reference: the product of the gates' dense embeddings (kron and a
    # qubit permutation, no QCSym kernel), in the gcol2tree_chain placement.
    function dense_unitary(qc)
        n = C.get_num_qubits(qc)
        U = Matrix{ComplexF64}(LinearAlgebra.I, 2^n, 2^n)
        stepwise = C._extract_gates_stepwise(qc.gatecollection)
        for s in sort(collect(keys(stepwise))), g in stepwise[s]
            U = ZZHelpers.dense_embed(g.matrix_numeric, C._chain_qubits(g), n) * U
        end
        return U
    end

    # H, CX in both directions, CZ, SWAP and CCX on non-adjacent qubits; qubit 3 idle
    function mixed_circuit()
        qc = C.QuantumCircuit(name="mixed")
        qr = C.add_qreg(qc, "q", 5)
        for q in [1, 2, 4, 5]
            C.add_gate(qc, G.H_Gate, qubits_t=[qr[q]], step=1, is_treat_numeric_only=false)
        end
        C.add_gate(qc, G.CX_Gate, qubits_t=[qr[5]], qubits_c=[qr[1]], step=2)
        C.add_gate(qc, G.CX_Gate, qubits_t=[qr[2]], qubits_c=[qr[4]], step=2)
        C.add_gate(qc, G.CZ_Gate, qubits_t=[qr[1]], qubits_c=[qr[5]], step=3, is_treat_numeric_only=false)
        C.add_gate(qc, G.SWAP_Gate, qubits_t=[qr[2], qr[5]], step=4, is_treat_numeric_only=false)
        C.add_gate(qc, G.CCX_Gate, qubits_t=[qr[1]], qubits_c=[qr[5], qr[2]], step=5)
        C.add_gate(qc, G.H_Gate, qubits_t=[qr[4]], step=5, is_treat_numeric_only=false)
        return qc
    end

    @testset "a constant circuit from |0…0⟩" begin
        qc = mixed_circuit()
        l = S.lower_state(C.gcol2tree_chain_ket0(qc), []; gcol=qc)
        @test length(l.summands) == 1
        @test l.summands[1].start != 0
        @test !S._reads_input(l)
        @test isempty(l.param_slots)
        @test S.evolve(l, Float64[]) ≈ dense_unitary(qc)[:, 1]
        # a matrix of parameter sets: here every column is the same state
        @test S.evolve(l, zeros(0, 3)) ≈ repeat(dense_unitary(qc)[:, 1], 1, 3)
    end

    @testset "an operator applied to given states" begin
        qc = mixed_circuit()
        U = dense_unitary(qc)
        l = S.lower_state(C.gcol2tree_chain(qc), []; gcol=qc)
        @test S._reads_input(l)
        ψ0 = LinearAlgebra.normalize!(rand(ComplexF64, 32))
        ψ = copy(ψ0)
        @test S.evolve!(ψ, l, Float64[]) === ψ
        @test ψ ≈ U * ψ0
        @test S.evolve(ψ0, l, Float64[]) ≈ U * ψ0
        # every column starts from its own state
        Ψ0 = rand(ComplexF64, 32, 7)
        @test S.evolve!(copy(Ψ0), l, zeros(0, 7); ntasks=3) ≈ U * Ψ0
        @test S.evolve(ψ0, l, zeros(0, 4)) ≈ repeat(U * ψ0, 1, 4)
        # without an initial state there is nothing to evolve
        @test_throws ArgumentError S.evolve(l, Float64[])
        @test_throws DimensionMismatch S.evolve!(zeros(ComplexF64, 16), l, Float64[])
    end

    @testset "derivative of a zz map, $(nq) qubits, $(nl) layers" for (nq, nl) in [(2, 1), (3, 1), (3, 2)]
        qc, x, η, outer = ZZHelpers.zz_circuit(nq, nl)
        params = vcat(x, η)
        ψ, dψ = ZZHelpers.derivative_two_loops(C.gcol2tree_chain_ket0(qc), qc, outer, η[1])
        lψ = S.lower_state(ψ, params; gcol=qc)
        ldψ = S.lower_state(dψ, params; gcol=qc)
        # one summand per gate that depends on η1: the P layer, nq gates per layer
        @test length(ldψ.summands) == nq * nl
        @test length(lψ.summands) == 1

        p = rand(length(params))
        @test LinearAlgebra.norm(S.evolve(lψ, p)) ≈ 1
        # against finite differences of the state
        h = 1e-6
        e = zeros(length(params)); e[nq + 1] = 1
        fd = (S.evolve(lψ, p .+ h .* e) - S.evolve(lψ, p .- h .* e)) / (2h)
        @test isapprox(S.evolve(ldψ, p), fd; atol=1e-8)

        # the leftover P leaves of the second loop are filled in from the gate collection and
        # give what a single substitution pass gives, evaluated as a whole tree
        ψ1, dψ1 = ZZHelpers.derivative_one_pass(C.gcol2tree_chain_ket0(qc), qc, outer, η[1])
        vals = Dict(Symbolics.unwrap.(params) .=> p)
        @test S.evolve(ldψ, p) ≈ QCSym.eval_numeric(SymbolicUtils.substitute(dψ1, vals))
        @test S.evolve(ldψ, p) ≈ S.evolve(S.lower_state(dψ1, params), p)

        # the gate matrices are evaluated in place, without allocating
        for l in (lψ, ldψ)
            @test l.nvalues == 4 * length(l.param_slots)
            ws = S._Workspace(l)
            S._fill_values!(ws, l, p)
            @test _allocated_fill(ws, l, p) == 0
        end

        # parameter sets as columns, split over tasks
        P = rand(length(params), 6)
        out = S.evolve(ldψ, P; ntasks=4)
        @test out ≈ S.evolve(ldψ, P; ntasks=1)
        @test out[:, 5] ≈ S.evolve(ldψ, P[:, 5])
    end

    @testset "leftover gate leaves" begin
        qc, x, η, outer = ZZHelpers.zz_circuit(2, 1)
        params = vcat(x, η)
        _, dψ = ZZHelpers.derivative_two_loops(C.gcol2tree_chain_ket0(qc), qc, outer, η[1])
        dψ = SymbolicUtils.substitute(dψ, ZZHelpers.numeric_gate_values(dψ, qc))
        # the second loop missed the P gate that does not depend on η1 ...
        err = try S.lower_state(dψ, params); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("P_s", sprint(showerror, err))
        # ... which only the gate collection can fill in
        @test S.lower_state(dψ, params; gcol=qc) isa S.LoweredState
        # a symbol that is not a parameter is left for SymbolicBackend, the numeric backends
        # refuse the state
        lx = S.lower_state(dψ, x; gcol=qc)
        @test !S._is_numeric(lx)
        @test isequal(lx.free, Symbolics.unwrap.(η))
        err = try S.evolve(lx, rand(length(x))); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("η1", sprint(showerror, err)) && occursin("SymbolicBackend", sprint(showerror, err))
        q = rand(length(params))
        @test _numbers(S.evolve(lx, q[1:2]; backend=S.SymbolicBackend()), (η .=> q[3:4])...) ≈
              S.evolve(S.lower_state(dψ, params; gcol=qc), q)
        # an unsubstituted derivative cannot be filled in
        dψraw = QCSym.kron_derivative(SymbolicUtils.substitute(C.gcol2tree_chain_ket0(qc), outer), η[1])
        @test_throws ArgumentError S.lower_state(dψraw, params; gcol=qc)
    end

    @testset "coefficients" begin
        # SymbolicUtils' `*` cannot multiply a state term, so coefficients come in as explicit
        # terms, e.g. from rewriting
        qc = mixed_circuit()
        ψ = C.gcol2tree_chain_ket0(qc)
        α = Symbolics.variable(:α)
        mul(c, t) = SymbolicUtils.term(*, c, t; type=SymbolicUtils.SymReal, shape=(1:2, 1:2))
        t = SymbolicUtils.term(+, mul(Symbolics.unwrap(α), ψ), mul(2, ψ),
                               SymbolicUtils.term(/, ψ, Symbolics.unwrap(α); type=SymbolicUtils.SymReal,
                                                  shape=(1:2, 1:2));
                               type=SymbolicUtils.SymReal, shape=(1:2, 1:2))
        l = S.lower_state(t, [α]; gcol=qc)
        @test length(l.summands) == 3
        @test S.evolve(l, [0.5]) ≈ (0.5 + 2 + 2) * dense_unitary(qc)[:, 1]
        # a symbolic coefficient
        ψα = S.evolve(l, [α]; backend=S.SymbolicBackend())
        @test _numbers(ψα, α => 0.5) ≈ (0.5 + 2 + 2) * dense_unitary(qc)[:, 1]
    end

    @testset "what cannot be lowered" begin
        qc = mixed_circuit()
        # a gcol2tree2 tree has no GateOn factors
        qc2, _, _, _ = ZZHelpers.zz_circuit(2, 1)
        @test_throws ArgumentError S.lower_state(C.gcol2tree2(qc2.gatecollection; distribute=false), [])
        # a symbol that is not a parameter
        θ = Symbolics.variable(:θ)
        t = QCSym.:⊙(QCSym.GateOn(2, (1,))(θ), QCSym.ket0(2))
        @test_throws ArgumentError S.lower_state(t, [])
        @test S.lower_state(t, [θ]) isa S.LoweredState
        # a state as the left factor of ⊙
        ψ = C.gcol2tree_chain_ket0(qc)
        @test_throws ArgumentError S.lower_state(QCSym.:⊙(ψ, ψ), []; gcol=qc)
        # gates of different register sizes
        mixed = QCSym.:⊙(QCSym.GateOn(3, (1,))(θ), QCSym.ket0(2))
        @test_throws ArgumentError S.lower_state(mixed, [θ])
    end

    @testset "fold_constants keeps the gates" begin
        qc = mixed_circuit()
        ψ = C.gcol2tree_chain_ket0(qc)
        ψn = SymbolicUtils.substitute(ψ, ZZHelpers.numeric_gate_values(ψ, qc))
        folded = QCSym.fold_constants(ψn)
        @test QCSym.count_nodes(folded) == QCSym.count_nodes(ψn)
        @test S.evolve(S.lower_state(folded, []), Float64[]) ≈ dense_unitary(qc)[:, 1]
        @test_throws ArgumentError QCSym.Codegen.build_function_loops(ψn, [])
    end

    @testset "gate matrices in place and out of place" begin
        # Matrices that do not scalarize to their entries (here: a wrong entry count) are
        # evaluated out of place, nvalues == -1; both give the same state.
        θ = Symbolics.variable(:θ)
        M = [cos(θ) -sin(θ); sin(θ) cos(θ)]
        ket = QCSym.BasisKet(1, 0)
        for (nentries, nvalues) in ((4, 4), (3, -1))
            f, nv = S._build_matrix_values(Any[M], nentries, [θ])
            @test nv == nvalues
            l = S.LoweredState(1, Any[θ], [S.Summand(0, [S.GateRef([1], 1)], 1)], [ket], [2],
                               Union{Nothing, Matrix{ComplexF64}}[nothing], [1], f, nv, nothing, 0,
                               Any[S._matrix_entries(M, 2)], Any[], Any[], Any[], Any[],
                               Pair{Any, Symbol}[])
            @test S.evolve(l, [0.3]) ≈ [cos(0.3), sin(0.3)]
            ψθ = S.evolve(l, [θ]; backend=S.SymbolicBackend())
            @test isequal(ψθ, Any[Symbolics.unwrap(cos(θ)), Symbolics.unwrap(sin(θ))])
        end
    end

    @testset "SymbolicBackend: numbers and symbols" begin
        B = S.SymbolicBackend()
        qc = mixed_circuit()
        U = dense_unitary(qc)
        # all numeric: the reference results, as ComplexF64 entries of a Vector{Any}
        l0 = S.lower_state(C.gcol2tree_chain_ket0(qc), []; gcol=qc)
        ψ = S.evolve(l0, Float64[]; backend=B)
        @test ψ isa Vector{Any} && all(a -> a isa ComplexF64, ψ)
        @test ComplexF64.(ψ) ≈ U[:, 1]
        l = S.lower_state(C.gcol2tree_chain(qc), []; gcol=qc)
        v = rand(ComplexF64, 32)
        @test ComplexF64.(S.evolve(v, l, Float64[]; backend=B)) ≈ U * v
        V = rand(ComplexF64, 32, 3)
        @test ComplexF64.(S.evolve!(Matrix{Any}(V), l, zeros(0, 3); backend=B, ntasks=2)) ≈ U * V

        # a symbolic state, and one that is symbolic in two amplitudes only
        a = [Symbolics.variable(:a, k) for k in 1:32]
        @test _numbers(S.evolve(a, l, Float64[]; backend=B), (a .=> v)...) ≈ U * v
        mixed = Any[k <= 2 ? a[k] : v[k] for k in 1:32]
        ψm = S.evolve(mixed, l, Float64[]; backend=B)
        @test any(x -> x isa ComplexF64, ψm) && any(x -> x isa SymbolicUtils.BasicSymbolic, ψm)
        @test _numbers(ψm, (a[1:2] .=> v[1:2])...) ≈ U * v

        # gates that are not symmetric, one of them on qubits out of order, each with a
        # symbolic entry, against the dense embedding
        θ = Symbolics.variable(:θ)
        A, Bm = rand(ComplexF64, 4, 4), rand(ComplexF64, 2, 2)
        As, Bs = Matrix{Any}(A), Matrix{Any}(Bm)
        As[2, 3] = θ
        Bs[1, 2] = 2θ
        tg = QCSym.:⊙(QCSym.GateOn(3, (2,))(Bs), QCSym.:⊙(QCSym.GateOn(3, (3, 1))(As), QCSym.ket0(3)))
        lg = S.lower_state(tg, [θ])
        ψg = S.evolve(lg, [θ]; backend=B)
        A[2, 3], Bm[1, 2] = 0.7, 1.4
        @test _numbers(ψg, θ => 0.7) ≈
              ZZHelpers.dense_embed(Bm, (2,), 3) * ZZHelpers.dense_embed(A, (3, 1), 3)[:, 1]

        # symbolic parameters, in a state and in its derivative (a sum of chains)
        qc, x, η, outer = ZZHelpers.zz_circuit(3, 1)
        params = vcat(x, η)
        ψt, dψt = ZZHelpers.derivative_two_loops(C.gcol2tree_chain_ket0(qc), qc, outer, η[1])
        p = rand(length(params))
        for lt in (S.lower_state(ψt, params; gcol=qc), S.lower_state(dψt, params; gcol=qc))
            @test ComplexF64.(S.evolve(lt, p; backend=B)) ≈ S.evolve(lt, p)
            # a parameter's own symbol keeps it symbolic
            ps = Any[p...]
            ps[4] = η[1]
            ψs = S.evolve(lt, ps; backend=B)
            @test any(x -> x isa SymbolicUtils.BasicSymbolic, ψs)
            @test _numbers(ψs, η[1] => p[4]) ≈ S.evolve(lt, p)
        end
        # parameter sets as columns
        lψ = S.lower_state(ψt, params; gcol=qc)
        P = Matrix{Any}(rand(length(params), 3))
        P[4, 2] = η[1]
        Ψ = S.evolve(lψ, P; backend=B, ntasks=3)
        @test ComplexF64.(Ψ[:, 1]) ≈ S.evolve(lψ, Float64.(P[:, 1]))
        @test _numbers(Ψ[:, 2], η[1] => 0.3) ≈ S.evolve(lψ, Float64[P[1:3, 2]; 0.3; P[5:end, 2]])

        # what the backends refuse
        @test_throws ArgumentError S.evolve!(zeros(ComplexF64, 8), lψ, P[:, 2]; backend=B)
        err = try S.evolve(lψ, P[:, 2]); nothing catch e; e end
        @test err isa ArgumentError && occursin("η1", sprint(showerror, err))
        @test_throws ArgumentError S.evolve!(Vector{Any}(undef, 8), lψ, p)
        @test_throws DimensionMismatch S.evolve(lψ, p[1:end-1]; backend=B)
    end

    @testset "SymbolicBackend: distributions" begin
        B = S.SymbolicBackend()
        Symbolics.@variables μ σ μ2 σ2
        N = Distributions.Normal(μ, σ)
        N2 = Distributions.Normal(μ2, σ2)
        qc, x, η, outer = ZZHelpers.zz_circuit(3, 1)
        params = vcat(x, η)
        ψt = SymbolicUtils.substitute(C.gcol2tree_chain_ket0(qc), outer)
        lψ = S.lower_state(ψt, params; gcol=qc)
        q = rand(length(params))
        t = 0.37
        # the state for the weights w, as a reference
        ref(w...) = S.evolve(lψ, [q[1:3]; w...])

        # As in examples/distributions: a distribution substituted for η1 in the tree. η1 is
        # the weight of the P gate on every qubit, so all three share one random variable.
        ld = S.lower_state(SymbolicUtils.substitute(ψt, Dict(Symbolics.unwrap(η[1]) => N)),
                           params[[1, 2, 3, 5, 6]]; gcol=qc)
        @test !S._is_numeric(ld)
        @test isequal(ld.free, Symbolics.unwrap.([μ, σ]))
        @test isequal(ld.opaque, Any[N])
        @test occursin("symbolic only", sprint(show, ld))
        err = try S.evolve(ld, q[[1, 2, 3, 5, 6]]); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("Normal", sprint(showerror, err)) && occursin("SymbolicBackend", sprint(showerror, err))
        ψd = S.evolve(ld, q[[1, 2, 3, 5, 6]]; backend=B)
        # the distribution is in the result, and a draw t of it gives the state for η1 = t
        @test any(a -> a isa SymbolicUtils.BasicSymbolic && S._has_opaque(a), ψd)
        @test _numbers(ψd, N => t) ≈ ref(t, q[5], q[6])

        # the same through p, without touching the tree
        ψp = S.evolve(lψ, Any[q[1:3]; N; q[5:6]]; backend=B)
        @test _numbers(ψp, N => t) ≈ ref(t, q[5], q[6])
        # one distribution for two parameters is one variable, two distributions are two
        @test _numbers(S.evolve(lψ, Any[q[1:3]; t; N; N]; backend=B), N => 0.8) ≈ ref(t, 0.8, 0.8)
        @test _numbers(S.evolve(lψ, Any[q[1:3]; t; N; N2]; backend=B), N => 0.8, N2 => -0.4) ≈
              ref(t, 0.8, -0.4)
        # also between the tree and p
        @test _numbers(S.evolve(ld, Any[q[1:3]; N; q[6]]; backend=B), N => 0.8) ≈ ref(0.8, 0.8, q[6])

        # numbers for the distribution's own parameters: it stays a term, it is not folded
        # into an evaluated distribution
        ldμ = S.lower_state(SymbolicUtils.substitute(ψt, Dict(Symbolics.unwrap(η[1]) => N)),
                            [params[[1, 2, 3, 5, 6]]; μ; σ]; gcol=qc)
        @test isempty(ldμ.free) && !S._is_numeric(ldμ)
        ψμ = S.evolve(ldμ, [q[[1, 2, 3, 5, 6]]; 0.5; 0.1]; backend=B)
        Nnum = SymbolicUtils.substitute(N, Dict(Symbolics.unwrap(μ) => 0.5, Symbolics.unwrap(σ) => 0.1))
        @test _numbers(ψμ, Nnum => t) ≈ ref(t, q[5], q[6])
        # a distribution object passed in p
        ψo = S.evolve(lψ, Any[q[1:3]; Distributions.Normal(0.5, 0.1); q[5:6]]; backend=B)
        @test any(a -> a isa SymbolicUtils.BasicSymbolic && S._has_opaque(a), ψo)

        # elements of symbolic arrays are parameters of their own, not the array
        Symbolics.@variables ms[1:2] ss[1:2]
        ms, ss = Symbolics.scalarize(ms), Symbolics.scalarize(ss)
        la = S.lower_state(SymbolicUtils.substitute(ψt, Dict(Symbolics.unwrap(η[1]) => ms[2])),
                           [x; ms[2]; η[2:3]]; gcol=qc)
        @test S._is_numeric(la)
        @test S.evolve(la, q) ≈ S.evolve(lψ, q)
        lm = S.lower_state(SymbolicUtils.substitute(ψt, Dict(Symbolics.unwrap(η[1]) =>
                                                             Distributions.Normal(ms[1], ss[1]))),
                           [x; η[2:3]; ms[1]; ss[1]]; gcol=qc)
        @test isempty(lm.free)
        # ... and free symbols of their own when they are not parameters
        lf = S.lower_state(SymbolicUtils.substitute(ψt, Dict(Symbolics.unwrap(η[1]) =>
                                                             Distributions.Normal(ms[1], ss[1]))),
                           [x; η[2:3]]; gcol=qc)
        @test isequal(lf.free, Symbolics.unwrap.([ms[1], ss[1]]))
        @test _numbers(S.evolve(lf, q[[1, 2, 3, 5, 6]]; backend=B),
                       Distributions.Normal(ms[1], ss[1]) => t) ≈ ref(t, q[5], q[6])
        ψa = S.evolve(lm, [q[[1, 2, 3, 5, 6]]; 0.5; 0.1]; backend=B)
        Na = SymbolicUtils.substitute(Distributions.Normal(ms[1], ss[1]),
                                      Dict(Symbolics.unwrap(ms[1]) => 0.5, Symbolics.unwrap(ss[1]) => 0.1))
        @test _numbers(ψa, Na => t) ≈ ref(t, q[5], q[6])
    end

    @testset "moments: a variable in several gates" begin
        qc, x, η, outer = ZZHelpers.zz_circuit(3, 1)
        ψt = SymbolicUtils.substitute(C.gcol2tree_chain_ket0(qc), outer)
        lψ = S.lower_state(ψt, vcat(x, η); gcol=qc)
        Symbolics.@variables μ σ
        N = Distributions.Normal(μ, σ)
        # η1 is the weight of the P gate on every qubit: one variable in three gates
        td = _subdist(ψt, η[1] => N)
        params = vcat(x, η[2:3], [μ, σ])
        q, μv, σv = rand(5), 0.3, 0.35
        p = vcat(q, μv, σv)
        ts, ws = _hermite_nodes(μv, σv, 60)
        rψ, rρ = _averages(lψ, reduce(hcat, [vcat(q[1:3], t, q[4:5]) for t in ts]), ws)
        # A P gate has the phases 0 and x_q η1, so E[ψ] expands into 2^3 chains; E[ψψ†] into
        # 3^3 (phases -x_q, 0, x_q), or with fewer nodes than that it is conditioned on η1.
        for (m, how1, n1, how2, n2) in [(40, :expanded, 8, :expanded, 27), (20, :expanded, 8, :conditioned, 20)]
            lm = S.lower_mean(td, params; gcol=qc, quadrature=m)
            l2 = S.lower_second_moment(td, params; gcol=qc, quadrature=m)
            @test S._is_numeric(lm) && S._is_numeric(l2)
            @test _how(lm, N) === how1 && length(lm.summands) == n1
            @test _how(l2, N) === how2 && length(l2.summands) == n2
            @test l2.n == 6
            @test isapprox(S.evolve(lm, p), rψ; atol=1e-12)
            Eρ = reshape(S.evolve(l2, p), 8, 8)
            @test isapprox(Eρ, rρ; atol=1e-12)
            @test LinearAlgebra.tr(Eρ) ≈ 1 && Eρ ≈ Eρ'
        end
        @test occursin("averaged over", sprint(show, S.lower_mean(td, params; gcol=qc)))
        # few nodes: conditioned, and approximate
        l6 = S.lower_mean(td, params; gcol=qc, quadrature=6)
        @test _how(l6, N) === :conditioned && length(l6.summands) == 6
        @test isapprox(S.evolve(l6, p), rψ; atol=1e-6)
        # parameter sets as columns, each with its own data and distribution parameters
        lm = S.lower_mean(td, params; gcol=qc)
        P = [rand(5, 3); 0.3 .+ 0.1 .* rand(1, 3); 0.2 .+ 0.1 .* rand(1, 3)]
        EP = S.evolve(lm, P)
        for k in 1:3
            tk, wk = _hermite_nodes(P[6, k], P[7, k], 60)
            rk, _ = _averages(lψ, reduce(hcat, [vcat(P[1:3, k], t, P[4:5, k]) for t in tk]), wk)
            @test isapprox(EP[:, k], rk; atol=1e-12)
        end
        # an operator applied to an input state; the second moment reads vec(ρ0)
        Ut = SymbolicUtils.substitute(C.gcol2tree_chain(qc), outer)
        lU = S.lower_state(Ut, vcat(x, η); gcol=qc)
        ψ0 = LinearAlgebra.normalize(rand(ComplexF64, 8))
        rψ0, rρ0 = _averages(lU, reduce(hcat, [vcat(q[1:3], t, q[4:5]) for t in ts]), ws; ψ0=ψ0)
        @test isapprox(S.evolve(ψ0, S.lower_mean(_subdist(Ut, η[1] => N), params; gcol=qc), p), rψ0; atol=1e-12)
        l2U = S.lower_second_moment(_subdist(Ut, η[1] => N), params; gcol=qc)
        @test isapprox(reshape(S.evolve(vec(ψ0 * ψ0'), l2U, p), 8, 8), rρ0; atol=1e-12)
        # limits
        @test_throws ArgumentError S.lower_mean(td, params; gcol=qc, max_summands=5)
        @test_throws ArgumentError S.lower_mean(td, params; gcol=qc, quadrature=0)
    end

    @testset "moments: distributions through expressions" begin
        qc, x, η, outer = ZZHelpers.zz_circuit(3, 1)
        ψt = SymbolicUtils.substitute(C.gcol2tree_chain_ket0(qc), outer)
        lψ = S.lower_state(ψt, vcat(x, η); gcol=qc)
        Symbolics.@variables θ σb ζa ζb ζc
        # distributions whose parameters are expressions in the data and in θ ...
        Na = Distributions.Normal(0.5 * x[1] + θ, 0.3)
        Nb = Distributions.Normal(θ^2, σb)
        Nc = Distributions.Normal(0.2, 0.4)
        # ... entering the gates through expressions: written with real stand-ins ζ, as a
        # distribution takes no arithmetic, and substituted
        hz = SymbolicUtils.substitute(ψt, Dict(Symbolics.unwrap.(η) .=>
                                               Symbolics.unwrap.([sin(ζc), ζa^2, 2ζb + x[2]])))
        td = _subdist(hz, ζa => Na, ζb => Nb, ζc => Nc)
        params = vcat(x, [θ, σb])
        lm = S.lower_mean(td, params; gcol=qc)
        l2 = S.lower_second_moment(td, params; gcol=qc)
        @test S._is_numeric(lm) && S._is_numeric(l2)
        # D_a^2 of a Normal: exact; 2 D_b + x2: the cf; sin(D_c) in three gates: conditioned
        for l in (lm, l2)
            @test _how(l, Na) === :gaussian && _how(l, Nb) === :cf && _how(l, Nc) === :conditioned
        end
        for (θv, σbv) in ((0.4, 0.25), (-0.2, 0.4))
            # the brute-force reference converges slowly for large phases such as
            # D_a^2 (π - x1)(π - x2), so the data stay in [1, 2]
            xv = 1 .+ rand(3)
            ta, wa = _hermite_nodes(0.5 * xv[1] + θv, 0.3, 80)
            tb, wb = _hermite_nodes(θv^2, σbv, 40)
            tc, wc = _hermite_nodes(0.2, 0.4, 40)
            grid = vec(collect(Iterators.product(1:80, 1:40, 1:40)))
            P = reduce(hcat, [[xv; sin(tc[k]); ta[i]^2; 2tb[j] + xv[2]] for (i, j, k) in grid])
            rψ, rρ = _averages(lψ, P, [wa[i] * wb[j] * wc[k] for (i, j, k) in grid])
            @test isapprox(S.evolve(lm, [xv; θv; σbv]), rψ; atol=1e-10)
            @test isapprox(reshape(S.evolve(l2, [xv; θv; σbv]), 8, 8), rρ; atol=1e-10)
        end
        # with θ and σb not parameters, the moments are expressions in them
        ls = S.lower_mean(td, x; gcol=qc)
        @test !S._is_numeric(ls) && isequal(Set(ls.free), Set(Symbolics.unwrap.([θ, σb])))
        xv = rand(3)
        @test _numbers(S.evolve(ls, xv; backend=S.SymbolicBackend()), θ => 0.4, σb => 0.25) ≈
              S.evolve(lm, [xv; 0.4; 0.25])
    end

    @testset "moments: a derivative" begin
        qc, x, η, outer = ZZHelpers.zz_circuit(3, 1)
        Symbolics.@variables μ σ
        N = Distributions.Normal(μ, σ)
        ψ, dψ = ZZHelpers.derivative_two_loops(C.gcol2tree_chain_ket0(qc), qc, outer, η[1])
        params = vcat(x, η[1], η[3], [μ, σ])
        # η2 random, η1 not: E[dψ/dη1] = dE[ψ]/dη1, one summand per gate that depends on η1
        ld = S.lower_mean(_subdist(dψ, η[2] => N), params; gcol=qc)
        lm = S.lower_mean(_subdist(ψ, η[2] => N), params; gcol=qc)
        @test length(ld.summands) == 3
        p = vcat(rand(5), 0.4, 0.3)
        h = 1e-6
        e = zeros(7); e[4] = 1
        @test isapprox(S.evolve(ld, p), (S.evolve(lm, p .+ h .* e) - S.evolve(lm, p .- h .* e)) / 2h;
                       atol=1e-8)
        @test_throws ArgumentError S.lower_second_moment(_subdist(dψ, η[2] => N), params; gcol=qc)
    end

    @testset "moments: characteristic functions and Gauss rules" begin
        Dist = Distributions
        Symbolics.@variables c ζ a b
        Eλ(l, p) = S.evolve(l, p)[2] * sqrt(2)
        # E[exp(i c D)] = cf(c), also for c = 0, where the closed forms of Uniform and
        # Logistic are 0/0 (their cf comes from Distributions.cf at run time)
        tcf, qcf = _one_gate(exp(1im * c * ζ))
        for d in [Dist.Normal(0.3, 0.7), Dist.Laplace(0.3, 0.7), Dist.Cauchy(0.3, 0.7), Dist.Exponential(0.7),
                  Dist.Gamma(2.5, 0.7), Dist.Chisq(3.0), Dist.Uniform(-0.4, 0.9), Dist.Logistic(0.3, 0.7),
                  Dist.TDist(4.0)]
            l = S.lower_mean(_subdist(tcf, ζ => d), [c]; gcol=qcf)
            @test _how(l, d) === :cf
            @test all(cv -> isapprox(Eλ(l, [cv]), Dist.cf(d, cv); atol=1e-14), (1.3, -0.6, 0.0))
        end
        # symbolic parameters, which Distributions.jl builds for Normal and Uniform
        for (d, dv) in [(Dist.Normal(a, b), Dist.Normal(-0.4, 0.9)), (Dist.Uniform(a, b), Dist.Uniform(-0.4, 0.9))]
            l = S.lower_mean(_subdist(tcf, ζ => d), [c, a, b]; gcol=qcf)
            @test S._is_numeric(l)
            @test all(cv -> isapprox(Eλ(l, [cv, -0.4, 0.9]), Dist.cf(dv, cv); atol=1e-14), (1.3, 0.0))
        end
        # a quadratic phase of a Normal: exact
        tq, qq = _one_gate(exp(1im * (c * ζ^2 + ζ)))
        l = S.lower_mean(_subdist(tq, ζ => Dist.Normal(a, b)), [c, a, b]; gcol=qq)
        @test _how(l, Dist.Normal(a, b)) === :gaussian
        @test isapprox(Eλ(l, [1.3, 0.3, 0.7]), Dist.expectation(t -> cis(1.3t^2 + t), Dist.Normal(0.3, 0.7));
                       atol=1e-9)
        # The Gauss rules integrate polynomials exactly: λ = c D is not a phase, so it is
        # integrated by the rule, E[λ] = c E[D], and the second moment holds |λ|^2 = c^2 D^2.
        # As an explicit matrix diag(1, λ): P's leaf, a symbolic function of a number, refuses
        # the argument c * Normal(0.3, 0.7), which is not a number.
        H = SymbolicUtils.Const{SymbolicUtils.SymReal}(ComplexF64[1 1; 1 -1] / sqrt(2))
        hp(λ) = QCSym.:⊙(QCSym.GateOn(1, (1,))(Any[1 0; 0 Symbolics.unwrap(λ)]),
                         QCSym.:⊙(QCSym.GateOn(1, (1,))(H), QCSym.ket0(1)))
        for d in [Dist.Normal(0.3, 0.7), Dist.Uniform(-0.4, 0.9), Dist.Exponential(0.7), Dist.Laplace(0.3, 0.7),
                  Dist.Gamma(2.5, 0.7), Dist.Gamma(0.6, 0.7), Dist.Chisq(3.0), Dist.Beta(2.0, 3.0),
                  Dist.Beta(0.5, 0.5)]
            tlin = hp(_subdist(c * ζ, ζ => d))
            l = S.lower_mean(tlin, [c]; quadrature=5)
            l2 = S.lower_second_moment(tlin, [c]; quadrature=5)
            @test _how(l, d) === :quadrature && _how(l2, d) === :quadrature
            @test Eλ(l, [1.3]) ≈ 1.3 * Dist.mean(d)
            @test 2 * reshape(S.evolve(l2, [1.3]), 2, 2)[2, 2] ≈ 1.3^2 * (Dist.var(d) + Dist.mean(d)^2)
        end
        # and converge for a smooth function, slower for long tails
        tsin, qsin = _one_gate(exp(1im * c * sin(ζ)))
        for (d, tol) in [(Dist.Normal(0.3, 0.7), 1e-10), (Dist.Uniform(-0.4, 0.9), 1e-10),
                         (Dist.Beta(2.0, 3.0), 1e-10), (Dist.Exponential(0.7), 1e-6),
                         (Dist.Laplace(0.3, 0.7), 1e-6), (Dist.Gamma(0.6, 0.7), 1e-6)]
            l = S.lower_mean(_subdist(tsin, ζ => d), [c]; gcol=qsin)
            @test _how(l, d) === :quadrature
            @test isapprox(Eλ(l, [1.3]), Dist.expectation(t -> cis(1.3 * sin(t)), d); atol=tol)
        end
        # no closed form and no Gauss rule
        err = try S.lower_mean(_subdist(tsin, ζ => Dist.TDist(4.0)), [c]; gcol=qsin); nothing catch e; e end
        @test err isa ArgumentError && occursin("Gauss rule", sprint(showerror, err))
        # a random coefficient
        mul = SymbolicUtils.term(*, Symbolics.unwrap(Dist.Normal(a, b)), _subdist(tcf, ζ => 0.3);
                                 type=SymbolicUtils.SymReal, shape=(1:2, 1:2))
        err = try S.lower_mean(mul, [c, a, b]; gcol=qcf); nothing catch e; e end
        @test err isa ArgumentError && occursin("coefficients", sprint(showerror, err))
    end

    @testset "moments: random variables are those lower_state found" begin
        qc, x, η, outer = ZZHelpers.zz_circuit(3, 1)
        ψt = SymbolicUtils.substitute(C.gcol2tree_chain_ket0(qc), outer)
        lψ = S.lower_state(ψt, vcat(x, η); gcol=qc)
        Symbolics.@variables ma mc
        td = _subdist(ψt, η[2] => Distributions.Normal(ma, 0.3), η[3] => Distributions.Normal(mc, 0.3))
        params = vcat(x, η[1], [ma, mc])
        q = rand(4)
        # equal means for the two: still two independent variables
        ts, ws = _hermite_nodes(0.5, 0.3, 30)
        grid = vec(collect(Iterators.product(1:30, 1:30)))
        _, rρ = _averages(lψ, reduce(hcat, [[q; ts[i]; ts[j]] for (i, j) in grid]), [ws[i] * ws[j] for (i, j) in grid])
        l2 = S.lower_second_moment(td, params; gcol=qc)
        @test isapprox(reshape(S.evolve(l2, [q; 0.5; 0.5]), 8, 8), rρ; atol=1e-12)
        # SymbolicBackend shows both as Normal(0.5, 0.3) and warns about it
        ld = S.lower_state(td, params; gcol=qc)
        @test_logs (:warn, r"Distinct random variables") S.evolve(ld, [q; 0.5; 0.5]; backend=S.SymbolicBackend())
        @test_logs S.evolve(ld, [q; 0.5; 0.6]; backend=S.SymbolicBackend())
    end

    @testset "moments: the distinct-frequency rule" begin
        # does a state solve for matched weights at run time?
        solves(l) = any(l.coeff_exprs) do c
            walk(x) = x isa SymbolicUtils.BasicSymbolic && SymbolicUtils.iscall(x) &&
                (SymbolicUtils.operation(x) isa S._MatchedWeights || any(walk, SymbolicUtils.arguments(x)))
            walk(c)
        end
        Symbolics.@variables μ σ
        N = Distributions.Normal(μ, σ)
        # Two layers: η1 is in the P gates of both, x_q η1 on qubit q, 2nq gates. E[ψ] expands
        # into 4^nq chains, but its phases add up to Σ k_q x_q, k_q = 0, 1, 2: 3^nq of them.
        # E[ψψ†]: 9^nq chains, 5^nq sums (k_q = -2 … 2).
        qc, x, η, outer = ZZHelpers.zz_circuit(2, 2)
        ψt = SymbolicUtils.substitute(C.gcol2tree_chain_ket0(qc), outer)
        td = _subdist(ψt, η[1] => N)
        params = vcat(x, η[2], [μ, σ])
        lm = S.lower_mean(td, params; gcol=qc)
        l2 = S.lower_second_moment(td, params; gcol=qc)
        @test _how(lm, N) === :matched && length(lm.summands) == 9
        @test _how(l2, N) === :matched && length(l2.summands) == 25
        @test occursin("(matched)", sprint(show, lm))
        @test solves(lm) && solves(l2) && S._is_numeric(lm)
        # off: what the expansion and the Gauss rule alone make, and nothing solved
        lmoff = S.lower_mean(td, params; gcol=qc, frequency_rule=false)
        l2off = S.lower_second_moment(td, params; gcol=qc, frequency_rule=false, quadrature=81)
        @test _how(lmoff, N) === :expanded && length(lmoff.summands) == 16
        @test _how(l2off, N) === :expanded && length(l2off.summands) == 81
        @test !solves(lmoff) && !solves(l2off)
        l2c = S.lower_second_moment(td, params; gcol=qc, frequency_rule=false)
        @test _how(l2c, N) === :conditioned && length(l2c.summands) == 40
        # exact, as the expansion is: also for a wide distribution, where a Gauss rule with as
        # many nodes is far off. Rounding errors grow with Σ|w_j|, which is O(1) here, but for
        # some data and wide distributions reaches 1e5 (errors near 1e-10), so the data are fixed.
        q, ηv = [5.3, 11.2], 0.4
        for (μv, σv) in ((0.3, 0.35), (1.0, 0.05), (0.5, 1.5))
            p = [q; ηv; μv; σv]
            @test isapprox(S.evolve(lm, p), S.evolve(lmoff, p); atol=1e-12)
            @test isapprox(S.evolve(l2, p), S.evolve(l2off, p); atol=1e-12)
        end
        qrand = 4π .* rand(2)
        @test isapprox(S.evolve(lm, [qrand; ηv; 0.3; 0.35]), S.evolve(lmoff, [qrand; ηv; 0.3; 0.35]); atol=1e-12)
        ts, ws = _hermite_nodes(0.3, 0.35, 200)
        lψ = S.lower_state(ψt, vcat(x, η); gcol=qc)
        rψ, rρ = _averages(lψ, reduce(hcat, [[q; t; ηv] for t in ts]), ws)
        @test isapprox(S.evolve(lm, [q; ηv; 0.3; 0.35]), rψ; atol=1e-12)
        @test isapprox(reshape(S.evolve(l2, [q; ηv; 0.3; 0.35]), 4, 4), rρ; atol=1e-12)
        # data that make sums of phases equal (x1 = x2) or nearly so: singular systems
        for qq in ([1.3, 1.3], [1.3, 1.3 + 1e-9], [2.0, 4.0])
            p = [qq; ηv; 0.4; 0.6]
            @test isapprox(S.evolve(lm, p), S.evolve(lmoff, p); atol=1e-12)
            @test isapprox(S.evolve(l2, p), S.evolve(l2off, p); atol=1e-12)
        end
        # columns on several tasks, each with its own data and law: each solves for its own
        # (random data with σ up to 1.1: at most 3e-12 off in 1200 draws)
        P = [4π .* rand(2, 12); rand(1, 12); 0.2 .+ rand(1, 12); 0.1 .+ rand(1, 12)]
        EP = S.evolve(lm, P; ntasks=4)
        @test isapprox(EP, reduce(hcat, [S.evolve(lm, P[:, k]) for k in 1:12]); atol=1e-14)
        @test isapprox(EP, S.evolve(lmoff, P); atol=1e-10)
        # numbers for the data and the law: the weights are numbers, computed when lowering
        Nn = Distributions.Normal(0.4, 0.3)
        ln = S.lower_mean(_subdist(SymbolicUtils.substitute(ψt, Dict(Symbolics.unwrap.(x) .=> q)),
                                   η[1] => Nn), [η[2]]; gcol=qc)
        @test _how(ln, Nn) === :matched && !solves(ln)
        @test isapprox(S.evolve(ln, [ηv]), S.evolve(lm, [q; ηv; 0.4; 0.3]); atol=1e-14)
        # SymbolicBackend: with numbers, and with μ and σ left symbolic, substituted afterwards
        p = [q; ηv; 0.4; 0.3]
        @test isapprox(_numbers(S.evolve(lm, p; backend=S.SymbolicBackend())), S.evolve(lm, p); atol=1e-14)
        lf = S.lower_mean(td, vcat(x, η[2]); gcol=qc)
        @test _how(lf, N) === :matched && !S._is_numeric(lf)
        @test isapprox(_numbers(S.evolve(lf, [q; ηv]; backend=S.SymbolicBackend()), μ => 0.4, σ => 0.3),
                       S.evolve(lm, p); atol=1e-14)
        # max_summands counts the nodes; fewer nodes than sums: conditioned after all
        @test_throws ArgumentError S.lower_mean(td, params; gcol=qc, max_summands=8)
        l8 = S.lower_mean(td, params; gcol=qc, quadrature=8)
        @test _how(l8, N) === :conditioned && length(l8.summands) == 8

        # three qubits: 64 choices, 27 sums, so with quadrature=40 exact instead of conditioned
        qc3, x3, η3, outer3 = ZZHelpers.zz_circuit(3, 2)
        t3 = _subdist(SymbolicUtils.substitute(C.gcol2tree_chain_ket0(qc3), outer3), η3[1] => N)
        p3s = vcat(x3, η3[2:3], [μ, σ])
        l3 = S.lower_mean(t3, p3s; gcol=qc3)
        l3c = S.lower_mean(t3, p3s; gcol=qc3, frequency_rule=false)
        l3e = S.lower_mean(t3, p3s; gcol=qc3, frequency_rule=false, quadrature=64)
        @test _how(l3, N) === :matched && length(l3.summands) == 27
        @test _how(l3c, N) === :conditioned && _how(l3e, N) === :expanded
        p3 = [2.1, 7.4, 11.0, 0.3, 0.8, 0.5, 1.5]
        @test isapprox(S.evolve(l3, p3), S.evolve(l3e, p3); atol=1e-11)
        @test !isapprox(S.evolve(l3c, p3), S.evolve(l3e, p3); atol=1e-3)

        # quadratic phases of a Normal: the same phase exp(i(a D² + c D)) in three gates, 8
        # choices but the 4 sums k (a, c), k = 0 … 3 (7 for E[ψψ†], k = -3 … 3)
        Symbolics.@variables a c ζ m s
        Hm = SymbolicUtils.Const{SymbolicUtils.SymReal}(ComplexF64[1 1; 1 -1] / sqrt(2))
        Pm = Any[1 0; 0 Symbolics.unwrap(exp(1im * (a * ζ^2 + c * ζ)))]
        on1(M, t) = QCSym.:⊙(QCSym.GateOn(1, (1,))(M), t)
        tq = on1(Pm, on1(Hm, on1(Pm, on1(Hm, on1(Pm, on1(Hm, QCSym.ket0(1)))))))
        Nq = Distributions.Normal(m, s)
        tqd = _subdist(tq, ζ => Nq)
        lq = S.lower_mean(tqd, [a, c, m, s])
        lq2 = S.lower_second_moment(tqd, [a, c, m, s])
        @test _how(lq, Nq) === :matched && length(lq.summands) == 4
        @test _how(lq2, Nq) === :matched && length(lq2.summands) == 7
        pq = [0.7, 1.9, 0.3, 0.6]
        @test isapprox(S.evolve(lq, pq), S.evolve(S.lower_mean(tqd, [a, c, m, s]; frequency_rule=false), pq); atol=1e-12)
        @test isapprox(S.evolve(lq2, pq), S.evolve(S.lower_second_moment(tqd, [a, c, m, s]; frequency_rule=false), pq);
                       atol=1e-12)

        # other laws: Laplace's rule has pairs of nodes, 10 for 9 sums; Uniform's cf comes from
        # Distributions.cf at run time
        for (d, extra, pv) in [(Distributions.Laplace(0.3, 0.4), [], Float64[]),
                               (Distributions.Exponential(0.6), [], Float64[]),
                               (Distributions.Uniform(μ, σ), [μ, σ], [-0.2, 0.9])]
            tl = _subdist(ψt, η[1] => d)
            l = S.lower_mean(tl, vcat(x, η[2], extra); gcol=qc)
            loff = S.lower_mean(tl, vcat(x, η[2], extra); gcol=qc, frequency_rule=false)
            @test _how(l, d) === :matched && length(l.summands) == (d isa Distributions.Laplace ? 10 : 9)
            @test isapprox(S.evolve(l, [q; ηv; pv]), S.evolve(loff, [q; ηv; pv]); atol=1e-12)
        end

        # lower_probability and lower_expectation pass it on: P(|00⟩) from the doubled circuit
        pp = [q; ηv; 0.4; 0.6]
        ref = real(S.evolve(l2off, pp)[1])
        lp = S.lower_probability(td, params; gcol=qc, method=:doubled)
        lpoff = S.lower_probability(td, params; gcol=qc, method=:doubled, frequency_rule=false)
        @test _how(lp.state, N) === :matched && length(lp.state.summands) == 25
        @test _how(lpoff.state, N) === :conditioned && !solves(lpoff.state)
        @test S.expectation(lp, pp) ≈ ref atol=1e-12
        @test S.lower_probability(td, params; gcol=qc).method === :doubled
        O = LinearAlgebra.Diagonal([1.0, -1.0, 0.5, 2.0])
        le = S.lower_expectation(td, params, O; gcol=qc, method=:doubled)
        @test _how(le.state, N) === :matched
        @test S.expectation(le, pp) ≈ real(LinearAlgebra.tr(O * reshape(S.evolve(l2off, pp), 4, 4))) atol=1e-12

        # the distinct sums of phase keys, up to a bound
        keys3 = [Any[(0, 0), (0, 2.0)] for _ in 1:3]
        @test length(S._distinct_frequencies(keys3, 10, 0.0)) == 4
        @test S._distinct_frequencies(keys3, 3, 0.0) === nothing
        @test S._distinct_frequencies(keys3, 0, 0.0) === nothing
        @test length(S._distinct_frequencies([Any[(0, 0), (0, Symbolics.unwrap(x[1]))],
                                              Any[(0, 0), (0, Symbolics.unwrap(x[2]))],
                                              Any[(0, 0), (0, Symbolics.unwrap(x[1] + x[2]))]], 10, 0.0)) == 7
    end

    @testset "moments: the tolerance for equal sums of phases" begin
        U = Symbolics.unwrap
        Symbolics.@variables c ζ m s y1 y2 w
        # linear forms: the same value written two ways is one form; rounding stays rounding
        f1 = S._linear_form(U((π - y1) * (π - y2) * w))
        f2 = S._linear_form(U(w * (π^2 - π * y1 - π * y2 + y1 * y2)))
        @test length(f1) == 4 && all(isapprox(f1[t], get(f2, t, NaN); rtol=1e-15) for t in keys(f1))
        @test S._linear_form(U(0.1y1 + 0.2y1))[U(y1)] == 0.1 + 0.2
        @test S._linear_form(0) == Dict() && S._linear_form(2.5) == Dict(1 => 2.5)
        @test S._linear_form(U(y2 / w + 3)) == Dict(1 => 3.0, U(y2 / w) => 1.0)
        # numbers and symbols that differ by rounding: 0.1 + 0.2 is 0.3 up to the tolerance
        num = [Any[(0, 0), (0, a)] for a in (0.1, 0.2, 0.3)]
        sym = [Any[(0, 0), (0, U(a * y1))] for a in (0.1, 0.2, 0.3)]
        for keys in (num, sym)
            @test length(S._distinct_frequencies(keys, 100, 0.0)) == 8
            @test length(S._distinct_frequencies(keys, 100, 1e-12)) == 7
        end
        # two ways of writing one value are one sum, also at tolerance 0
        two = [Any[(0, 0), (0, U((π - y1) * (π - y2)))], Any[(0, 0), (0, U(π^2 - π * y1 - π * y2 + y1 * y2))]]
        @test length(S._distinct_frequencies(two, 100, 0.0)) == 3
        # close but different: merged only with a tolerance that large, relative to the
        # largest sum (3.003): 0, ≈1, ≈2, ≈3
        near = [Any[(0, 0), (0, a)] for a in (1.0, 1.001, 1.002)]
        @test length(S._distinct_frequencies(near, 100, 1e-12)) == 8
        @test length(S._distinct_frequencies(near, 100, 1e-2)) == 4
        # a monomial that only one of two sums has keeps them apart (unless tol >= 1): how far
        # apart they are depends on the data
        @test length(S._distinct_frequencies([Any[(0, 0), (0, U(y1))], Any[(0, 0), (0, U(1.0000001y1 + 1e-9y2))]],
                                             100, 1e-12)) == 4

        # end to end: H and P(exp(i a_k c ζ)) three times on one qubit, ζ ~ Normal(m, s)
        Hm = SymbolicUtils.Const{SymbolicUtils.SymReal}(ComplexF64[1 1; 1 -1] / sqrt(2))
        on1(M, t) = QCSym.:⊙(QCSym.GateOn(1, (1,))(M), t)
        Pa(a) = Any[1 0; 0 U(exp(1im * a * c * ζ))]
        chain(a) = on1(Pa(a[3]), on1(Hm, on1(Pa(a[2]), on1(Hm, on1(Pa(a[1]), on1(Hm, QCSym.ket0(1)))))))
        N = Distributions.Normal(m, s)
        ps = ([1.3, 0.4, 0.5], [7.0, 1.0, 0.3], [20.0, 0.2, 0.1])
        t123 = _subdist(chain((0.1, 0.2, 0.3)), ζ => N)
        exact = S.lower_mean(t123, [c, m, s]; frequency_rule=false)
        l0 = S.lower_mean(t123, [c, m, s]; frequency_tol=0)
        ld = S.lower_mean(t123, [c, m, s])
        @test _how(exact, N) === :expanded && length(exact.summands) == 8
        @test _how(l0, N) === :expanded && length(l0.summands) == 8
        @test _how(ld, N) === :matched && length(ld.summands) == 7
        @test all(p -> isapprox(S.evolve(ld, p), S.evolve(exact, p); atol=1e-14), ps)
        l2 = S.lower_second_moment(t123, [c, m, s])
        l2e = S.lower_second_moment(t123, [c, m, s]; frequency_rule=false)
        # differences of 0.1, 0.2, 0.3 in three gates: -0.6 … 0.6 in steps of 0.1, 13 sums of 27
        @test _how(l2, N) === :matched && length(l2.summands) == 13
        @test all(p -> isapprox(S.evolve(l2, p), S.evolve(l2e, p); atol=1e-14), ps)
        # close angles: a large tolerance merges them, approximately; the default does not
        tnear = _subdist(chain((1.0, 1.001, 1.002)), ζ => N)
        exactn = S.lower_mean(tnear, [c, m, s]; frequency_rule=false)
        @test length(S.lower_mean(tnear, [c, m, s]).summands) == 8
        lt = S.lower_mean(tnear, [c, m, s]; frequency_tol=1e-2)
        @test _how(lt, N) === :matched && length(lt.summands) == 4
        errs = [maximum(abs, S.evolve(lt, p) - S.evolve(exactn, p)) for p in ps]
        @test 1e-6 < maximum(errs) < 2e-2
        # through lower_probability (at tolerance 0 only sums equal as floats are one), and its check
        @test 13 < length(S.lower_probability(t123, [c, m, s]; frequency_tol=0, method=:doubled).state.summands) < 27
        @test length(S.lower_probability(t123, [c, m, s]; method=:doubled).state.summands) == 13
        @test_throws ArgumentError S.lower_mean(t123, [c, m, s]; frequency_tol=-1)
        @test_throws ArgumentError S.lower_mean(t123, [c, m, s]; frequency_tol=Inf)
    end

    @testset "expectation values: a forward-backward circuit" begin
        qc, x, xp, w, outer = _forward_backward(2)
        ψt = SymbolicUtils.substitute(C.gcol2tree_chain_ket0(qc), outer)
        lψ = S.lower_state(ψt, vcat(x, xp, w); gcol=qc)
        q, qp, wv = rand(2), rand(2), 0.5 .+ rand(6)
        # without random variables: |⟨00|ψ⟩|², and 1 for x = x'
        l0 = S.lower_probability(ψt, vcat(x, xp, w); gcol=qc)
        @test l0.method === :doubled && l0.state.n == 4
        @test S.expectation(l0, vcat(q, qp, wv)) ≈ abs2(S.evolve(lψ, vcat(q, qp, wv))[1])
        @test S.expectation(l0, vcat(q, q, wv)) ≈ 1
        # three weights random, each in a gate of both halves
        Symbolics.@variables μ[1:3] σ[1:3]
        μ, σ = Symbolics.scalarize(μ), Symbolics.scalarize(σ)
        pick = [1, 3, 5]
        Ns = [Distributions.Normal(m, s) for (m, s) in zip(μ, σ)]
        td = _subdist(ψt, (w[pick] .=> Ns)...)
        rest = setdiff(1:6, pick)
        params = vcat(x, xp, w[rest], μ, σ)
        μv, σv = wv[pick], [0.3, 0.2, 0.25]
        p = vcat(q, qp, wv[rest], μv, σv)
        ls = S.lower_probability(td, params; gcol=qc)
        ld = S.lower_probability(td, params; gcol=qc, method=:doubled)
        # the cut is in the middle, every weight in one fused gate, one chain of 4n qubits
        @test ls.method === :split && ls.cut == 14 && ls.state.n == 8
        @test length(ls.state.summands) == 1 && all(_how(ls.state, N) === :cf for N in Ns)
        @test occursin("two copies, cut after gate 14 of 28", sprint(show, ls))
        # the doubled circuit expands each weight: 3 terms per gate, 3² per weight
        @test ld.method === :doubled && length(ld.state.summands) == 9^3
        @test all(_how(ld.state, N) === :expanded for N in Ns)
        vs = S.expectation(ls, p)
        @test vs isa Float64
        @test vs ≈ S.expectation(ld, p) atol=1e-12
        # Gauss–Hermite over the three weights
        nodes = [_hermite_nodes(μv[k], σv[k], 30) for k in 1:3]
        cols, ws = Vector{Float64}[], Float64[]
        for i in 1:30, j in 1:30, k in 1:30
            wk = copy(wv)
            wk[pick] .= (nodes[1][1][i], nodes[2][1][j], nodes[3][1][k])
            push!(cols, vcat(q, qp, wk))
            push!(ws, nodes[1][2][i] * nodes[2][2][j] * nodes[3][2][k])
        end
        @test vs ≈ sum(ws .* abs2.(S.evolve(lψ, reduce(hcat, cols))[1, :])) atol=1e-10
        @test S.expectation(ls, vcat(q, q, wv[rest], μv, σv)) ≈ 1
        # the probabilities of all outcomes add up to 1
        @test sum(S.expectation(S.lower_probability(td, params; gcol=qc, outcome=k), p) for k in 0:3) ≈ 1
        # an observable, both ways, and against the second moment
        A = rand(ComplexF64, 4, 4)
        O = A + A'
        es = S.lower_expectation(td, params, O; gcol=qc)
        ed = S.lower_expectation(td, params, O; gcol=qc, method=:doubled)
        @test es.method === :split && occursin("⟨O⟩", sprint(show, es))
        Eρ = reshape(S.evolve(S.lower_second_moment(td, params; gcol=qc), p), 4, 4)
        @test S.expectation(es, p) ≈ real(LinearAlgebra.tr(O * Eρ)) atol=1e-12
        @test S.expectation(ed, p) ≈ real(LinearAlgebra.tr(O * Eρ)) atol=1e-12
        @test S.expectation(S.lower_expectation(td, params, A; gcol=qc), p) ≈ LinearAlgebra.tr(A * Eρ) atol=1e-12
        # parameter sets as columns
        P = repeat(p, 1, 4)
        P[end-2:end, :] .= [0.0 0.1 0.5 2.0; 0.0 0.2 0.5 2.0; 0.0 0.3 0.5 2.0]
        @test S.expectation(ls, P) ≈ [S.expectation(ld, P[:, k]) for k in 1:4] atol=1e-12
        @test S.expectation(ls, P[:, 1]) ≈ abs2(S.evolve(lψ, vcat(q, qp, wv))[1])
        # every weight random: only the two copies stay one chain
        Symbolics.@variables μa[1:6] σa[1:6]
        μa, σa = Symbolics.scalarize(μa), Symbolics.scalarize(σa)
        tall = _subdist(ψt, (w .=> [Distributions.Normal(m, s) for (m, s) in zip(μa, σa)])...)
        la = S.lower_probability(tall, vcat(x, xp, μa, σa); gcol=qc)
        @test la.method === :split && length(la.state.summands) == 1
        @test_throws ArgumentError S.lower_probability(tall, vcat(x, xp, μa, σa); gcol=qc, method=:doubled)
        @test S.expectation(la, vcat(q, qp, wv, zeros(6))) ≈ abs2(S.evolve(lψ, vcat(q, qp, wv))[1])
        # an operator applied to an input state
        Ut = _subdist(SymbolicUtils.substitute(C.gcol2tree_chain(qc), outer), (w[pick] .=> Ns)...)
        ψ0 = LinearAlgebra.normalize(rand(ComplexF64, 4))
        us = S.lower_probability(Ut, params; gcol=qc, ψ0=ψ0, outcome=2)
        ud = S.lower_probability(Ut, params; gcol=qc, ψ0=ψ0, outcome=2, method=:doubled)
        @test us.method === :split && us.input !== nothing
        @test S.expectation(us, p) ≈ S.expectation(ud, p) atol=1e-12
        # what it does not take
        @test_throws ArgumentError S.lower_probability(Ut, params; gcol=qc)
        @test_throws ArgumentError S.lower_probability(td, params; gcol=qc, ψ0=ψ0)
        @test_throws ArgumentError S.lower_probability(td, params; gcol=qc, outcome=4)
        @test_throws ArgumentError S.lower_probability(td, params; gcol=qc, method=:other)
        @test_throws DimensionMismatch S.lower_expectation(td, params, rand(2, 2); gcol=qc)
        zq, zx, zη, zouter = ZZHelpers.zz_circuit(3, 1)
        _, dψ = ZZHelpers.derivative_two_loops(C.gcol2tree_chain_ket0(zq), zq, zouter, zη[1])
        @test_throws ArgumentError S.lower_probability(dψ, vcat(zx, zη); gcol=zq)
    end

    @testset "LENSBackend without LENS" begin
        if Base.get_extension(QCSym, :QCSymLENSExt) === nothing
            qc = mixed_circuit()
            l = S.lower_state(C.gcol2tree_chain_ket0(qc), []; gcol=qc)
            err = try S.evolve(l, Float64[]; backend=S.LENSBackend()); nothing catch e; e end
            @test occursin("using LENS", sprint(showerror, err))
        else
            @test_skip "LENS is loaded"
        end
    end
end
