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
                               Any[S._matrix_entries(M, 2)], Any[], Any[], Any[], Any[])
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
