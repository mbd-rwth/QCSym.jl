# --- expectation values: E[⟨ψ|O|ψ⟩] and probabilities E[|⟨k|ψ⟩|²] --------------------------
#
# Both are linear in E[ψψ†]: tr(O E[ψψ†]), read from the doubled circuit of
# lower_second_moment. That is cheap if every random variable is in one gate. In a circuit
# W = W₂W₁ whose variables are each in one gate of W₁ and one of W₂, like the weights of a
# forward-backward circuit U(x')†U(x), the doubled circuit has every variable in two gates far
# apart, and averaging them takes a number of chains exponential in their number. But
#   ⟨ψ|O|ψ⟩ = tr(W₁ρ₀W₁† ⋅ W₂†OW₂)
# is the overlap of two copies, W₁ applied to ρ₀ and W₂† to O. The two gates of a variable act
# on different copies, so they can be moved next to each other and fused into one gate, where
# the variable is averaged exactly. The price is the second moment of two copies: 4n qubits.

"""
    LoweredExpectation

An expectation value E[⟨ψ|O|ψ⟩] or a probability E[|⟨k|ψ⟩|²] of a random state, prepared by
[`lower_expectation`](@ref) or [`lower_probability`](@ref) and evaluated by
[`expectation`](@ref). `state` is the circuit whose evolved state holds it: the doubled circuit
on 2n qubits (`method == :doubled`), or the second moment of two copies on 4n qubits
(`method == :split`), the first `cut` gates of the tree in the first copy.
"""
struct LoweredExpectation{S<:LoweredState}
    state::S
    n::Int
    method::Symbol
    cut::Int
    ngates::Int
    # the initial state of `state`, if it has none of its own
    input::Union{Nothing, Vector{ComplexF64}}
    # the value is Σ weight[k] * v[index[k]] for the evolved state v
    index::Vector{Int}
    weight::Vector{ComplexF64}
    hermitian::Bool
    what::String
end

function Base.show(io::IO, le::LoweredExpectation)
    how = le.method === :doubled ? "doubled circuit" :
        "two copies, cut after gate $(le.cut) of $(le.ngates)"
    print(io, "LoweredExpectation(", le.what, " of ", le.n, " qubits, ", how, ": ", le.state, ")")
end

"""
    lower_expectation(tree, params, O; gcol=nothing, ψ0=nothing, method=:auto,
                      quadrature=40, max_summands=10_000, frequency_rule=true,
                      frequency_tol=1e-12) -> LoweredExpectation
    lower_expectation(lowered::LoweredState, O; ψ0=nothing, method=:auto, quadrature=40,
                      max_summands=10_000, frequency_rule=true, frequency_tol=1e-12) -> LoweredExpectation

The expectation value E[⟨ψ|O|ψ⟩] of the numeric 2^n × 2^n matrix `O` in the random state ψ of
`tree`, averaged over its random variables as in [`lower_mean`](@ref). The tree must have one
summand; if it is applied to an input state rather than containing its own, pass that as `ψ0`.
[`expectation`](@ref) evaluates the result for parameter vectors.

There are two ways to compute it, both exact where `lower_mean` is:

* `:doubled`: tr(O E[ψψ†]) from the doubled circuit of [`lower_second_moment`](@ref), on 2n
  qubits. Cheap if every random variable is in one gate.
* `:split`: the gate chain is cut in two, ψ = W₂W₁ψ0, and ⟨ψ|O|ψ⟩ = tr(W₁ρ₀W₁† ⋅ W₂†OW₂)
  comes from the second moment of two copies, W₁ applied to ρ₀ = ψ0ψ0† and W₂† to O, on 4n
  qubits. A random variable in one gate of W₁ and one of W₂, like a weight in both halves of a
  forward-backward circuit U(x')†U(x), is in one gate of the two copies, the two gates fused,
  but in two gates of the doubled circuit, where it is expanded or conditioned on: for many
  such variables, more chains than there are amplitudes in the two copies.

`method=:auto` cuts where the fewest random variables stay in several gates and takes the way
with fewer amplitudes to simulate (chains × 2^qubits, the chains as `lower_mean` would make
them, with the matched rule if `frequency_rule`; the run-time solve of its weights is not
counted). `show` reports the choice, and how every random variable was averaged.
`quadrature`, `max_summands`, `frequency_rule` and `frequency_tol` are those of
[`lower_mean`](@ref). The
matched rule does not help a weight of a forward-backward circuit in the doubled circuit: its
two gates there have the phases 0, ±c(x) and 0, ±c(x'), and the 9 sums of these are
distinct (unless x and x' are the same symbols); that is what `:split` is for.
"""
lower_expectation(tree, params, O; gcol=nothing, kwargs...) =
    lower_expectation(lower_state(tree, params; gcol=gcol), O; kwargs...)

function lower_expectation(ls::LoweredState, O::AbstractMatrix; kwargs...)
    N = 1 << ls.n
    size(O) == (N, N) || throw(DimensionMismatch(
        "a state on $(ls.n) qubits needs a $(N)×$(N) matrix O, got $(join(size(O), "×"))"))
    all(_isnumeric, O) || throw(ArgumentError("O must be a matrix of numbers"))
    return _lower_expectation(ls, Matrix{ComplexF64}(O); kwargs...)
end

"""
    lower_probability(tree, params; outcome=0, gcol=nothing, ψ0=nothing, method=:auto,
                      quadrature=40, max_summands=10_000, frequency_rule=true,
                      frequency_tol=1e-12) -> LoweredExpectation
    lower_probability(lowered::LoweredState; outcome=0, ψ0=nothing, method=:auto,
                      quadrature=40, max_summands=10_000, frequency_rule=true,
                      frequency_tol=1e-12) -> LoweredExpectation

The probability E[|⟨outcome|ψ⟩|²] of measuring the basis state `outcome` in the random state
ψ of `tree`: an index in `0:2^n-1`, qubit 1 the most significant bit, so 0 is |0…0⟩. For a
forward-backward circuit ψ = U(x')†U(x)|0…0⟩ with the same random weights in U(x) and U(x'),
the probability of |0…0⟩ is the expected fidelity kernel E|⟨ψ(x')|ψ(x)⟩|². The other keywords
are those of [`lower_expectation`](@ref); [`expectation`](@ref) evaluates the result.
"""
lower_probability(tree, params; gcol=nothing, kwargs...) =
    lower_probability(lower_state(tree, params; gcol=gcol); kwargs...)

function lower_probability(ls::LoweredState; outcome::Integer=0, kwargs...)
    0 <= outcome < (1 << ls.n) || throw(ArgumentError(
        "outcome must be a basis index in 0:$((1 << ls.n) - 1), got $(outcome)"))
    return _lower_expectation(ls, Int(outcome); kwargs...)
end

"""
    expectation(lowered::LoweredExpectation, p; backend=ReferenceBackend()) -> value
    expectation(lowered::LoweredExpectation, P::AbstractMatrix; backend=ReferenceBackend(),
                ntasks=Threads.nthreads()) -> Vector

The expectation value or probability `lowered` stands for, for the parameter vector `p`
(ordered like the `params` of the tree), or one for every column of `P`. It is real for a
probability or a Hermitian `O`. The columns of `P` are simulated in batches of at most
2^24 amplitudes (256 MB) more than `ntasks` states.
"""
function expectation(le::LoweredExpectation, p::AbstractVector;
                     backend::AbstractStateBackend=ReferenceBackend())
    v = le.input === nothing ? evolve(le.state, p; backend) : evolve(le.input, le.state, p; backend)
    return _readout(le, v)
end

function expectation(le::LoweredExpectation, P::AbstractMatrix;
                     backend::AbstractStateBackend=ReferenceBackend(),
                     ntasks::Integer=Threads.nthreads())
    ncols = size(P, 2)
    ncols == 0 && return Float64[]
    D = 1 << le.state.n
    batch = min(ncols, max(ntasks, (1 << 24) ÷ D, 1))
    Ψ = _state_array(backend, zeros(ComplexF64, D, batch))
    out = Vector{Any}(undef, ncols)
    for cols in Iterators.partition(1:ncols, batch)
        Ψb = view(Ψ, :, 1:length(cols))
        le.input === nothing || (Ψb .= le.input)
        evolve!(Ψb, le.state, view(P, :, cols); backend, ntasks)
        for (k, j) in enumerate(cols)
            out[j] = _readout(le, view(Ψb, :, k))
        end
    end
    return identity.(out)
end

function _readout(le::LoweredExpectation, v)
    acc = sum(isone(w) ? v[i] : w * v[i] for (i, w) in zip(le.index, le.weight))
    return le.hermitian && acc isa Number ? real(acc) : acc
end

# `target` is the outcome of a probability (an Int) or the matrix O.
function _lower_expectation(ls::LoweredState, target; ψ0=nothing, method::Symbol=:auto,
                            quadrature::Integer=40, max_summands::Integer=10_000,
                            frequency_rule::Bool=true, frequency_tol::Real=1e-12)
    method in (:auto, :doubled, :split) || throw(ArgumentError(
        "method must be :auto, :doubled or :split, got :$(method)"))
    length(ls.summands) == 1 || throw(ArgumentError(
        "expectation values need a state with one summand, got $(length(ls.summands))"))
    s, n = only(ls.summands), ls.n
    N = 1 << n
    # the initial state: a basis state s0 of the tree, or ρ0 from ψ0
    if s.start == 0
        ψ0 === nothing && throw(ArgumentError(
            "this tree is applied to an initial state; pass it as ψ0"))
        length(ψ0) == N || throw(DimensionMismatch(
            "a state on $(n) qubits has length $(N), got ψ0 of length $(length(ψ0))"))
        s0, ρ0 = nothing, (u = Vector{ComplexF64}(ψ0); u * u')
    else
        ψ0 === nothing || throw(ArgumentError(
            "this tree starts in a state of its own, so it takes no ψ0"))
        s0, ρ0 = ls.kets[s.start].index, nothing
    end

    av = _Averaging(ls, quadrature, max_summands; frequency_rule, frequency_tol)
    chain = _chain_factors(av, s, "lower_expectation")
    coeff = _abs2_coeff(ls, s)
    vars = [_random_vars(av, f.matrix) for f in chain]
    doubled = method === :split ? nothing : _doubled(av, chain, n)
    cut, copies = 0, nothing
    if method === :split || (method === :auto && _any_shared(vars))
        cut = _best_cut(chain, vars)
        copies = _doubled(av, _two_copies(chain, vars, cut, n), 2n)
        if method === :auto && _cost(av, doubled, 2n) <= _cost(av, copies, 4n)
            copies = nothing
        end
    end
    hermitian = target isa Int || LinearAlgebra.ishermitian(target)
    what = target isa Int ? "P(|$(string(target; base=2, pad=n))⟩)" : "⟨O⟩"

    if copies === nothing
        # tr(O E[ψψ†]) with v[i + jN + 1] = E[ψψ†][i+1, j+1]
        start = s0 === nothing ? nothing : QCSym.BasisKet(2n, (s0 << n) | s0)
        input = s0 === nothing ? vec(ρ0) : nothing
        index, weight = target isa Int ? ([target + target * N + 1], [one(ComplexF64)]) :
            _matrix_readout(target, N)
        state = _lower_averaged(av, _average_chain!(_Term[], av, doubled, coeff, start, 2n))
        return LoweredExpectation(state, n, :doubled, 0, length(chain), input, index, weight,
                                  hermitian, what)
    end
    # The two copies start in ρ0 ⊗ O (copy 1 in the high bits); the value is the trace of their
    # second moment with the swap: Σ_{z,z'} v[(zN + z') + (z'N + z)N² + 1].
    if s0 !== nothing && target isa Int
        ket = s0 * N + target
        start, input = QCSym.BasisKet(4n, (ket << 2n) | ket), nothing
    else
        ρ1 = s0 === nothing ? ρ0 : (B = zeros(ComplexF64, N, N); B[s0 + 1, s0 + 1] = 1; B)
        O = target isa Int ? (B = zeros(ComplexF64, N, N); B[target + 1, target + 1] = 1; B) : target
        start, input = nothing, vec(kron(ρ1, O))
    end
    index = [(z * N + zp) + (zp * N + z) * N^2 + 1 for z in 0:N-1 for zp in 0:N-1]
    weight = ones(ComplexF64, N^2)
    state = _lower_averaged(av, _average_chain!(_Term[], av, copies, coeff, start, 4n))
    return LoweredExpectation(state, n, :split, cut, length(chain), input, index, weight,
                              hermitian, what)
end

function _matrix_readout(O, N)
    index, weight = Int[], ComplexF64[]
    for i in 0:N-1, j in 0:N-1
        w = O[j + 1, i + 1]
        iszero(w) && continue
        push!(index, i + j * N + 1)
        push!(weight, w)
    end
    return index, weight
end

function _any_shared(vars)
    seen = Set{Any}()
    for vs in vars, v in vs
        v in seen && return true
        push!(seen, v)
    end
    return false
end

# The number of amplitudes to simulate for the chain of factors on nout qubits; Inf if it
# cannot be averaged (a variable with neither an expansion nor a Gauss rule). _plan counts the
# nodes of matched rules without making their weights, so this compiles nothing.
function _cost(av::_Averaging, factors, nout)
    plan = try
        _plan(av, factors)
    catch e
        e isa ArgumentError || rethrow()
        return Inf
    end
    return plan.nchains * 2.0^nout
end

# --- two copies -------------------------------------------------------------------------

# For the cut after gate c of the chain: copy 1 applies gates 1:c in order, copy 2 the
# adjoints of gates G, G-1, …, c+1 (W₂†). preds[g] are the gates that must come before g: the
# previous gate of its copy on each of its qubits.
function _copy_preds(chain, c)
    G = length(chain)
    preds = [Int[] for _ in 1:G]
    for gates in (1:c, G:-1:c+1)
        last = Dict{Int, Int}()
        for g in gates, q in chain[g].qubits
            haskey(last, q) && push!(preds[g], last[q])
            last[q] = g
        end
    end
    return preds
end

# The gates in an order that respects preds, with every gate g next to partner[g] (if not 0),
# or nothing if there is none. Of the gates that are free to go, the one furthest behind in
# its copy goes first, so the copies advance together.
function _merged_order(preds, partner, c)
    G = length(preds)
    node(g) = partner[g] == 0 ? g : min(g, partner[g])
    progress(g) = g <= c ? g / max(c, 1) : (G - g + 1) / max(G - c, 1)
    priority(u) = partner[u] == 0 ? progress(u) : min(progress(u), progress(partner[u]))
    indeg = zeros(Int, G)
    succ = [Int[] for _ in 1:G]
    for g in 1:G, p in preds[g]
        push!(succ[node(p)], node(g))
        indeg[node(g)] += 1
    end
    ready = [u for u in 1:G if node(u) == u && indeg[u] == 0]
    order = Int[]
    while !isempty(ready)
        k = argmin(priority.(ready))
        u = ready[k]
        deleteat!(ready, k)
        push!(order, u)
        for w in succ[u]
            indeg[w] -= 1
            indeg[w] == 0 && push!(ready, w)
        end
    end
    return length(order) == count(g -> node(g) == g, 1:G) ? order : nothing
end

# Which gate of the other copy every gate is fused with (0: none) for the cut c. A variable
# used by exactly one gate of each copy pairs the two, if neither gate pairs with another
# gate, and as long as the copies can still be interleaved with every pair next to each other.
function _pairs(chain, vars, c)
    G = length(chain)
    count1, count2 = Dict{Any, Int}(), Dict{Any, Int}()
    at1, at2 = Dict{Any, Int}(), Dict{Any, Int}()
    for g in 1:G, v in vars[g]
        counts, at = g <= c ? (count1, at1) : (count2, at2)
        counts[v] = get(counts, v, 0) + 1
        at[v] = g
    end
    pairable(v) = get(count1, v, 0) == 1 && get(count2, v, 0) == 1
    partners(g, at) = unique(at[v] for v in vars[g] if pairable(v))
    preds = _copy_preds(chain, c)
    partner = zeros(Int, G)
    for g in 1:c
        p = partners(g, at2)
        length(p) == 1 || continue
        h = only(p)
        partners(h, at1) == [g] || continue
        partner[g], partner[h] = h, g
        if _merged_order(preds, partner, c) === nothing
            partner[g], partner[h] = 0, 0
        end
    end
    return partner, preds
end

# How many random variables are in more than one gate of the two copies.
function _nonlocal(vars, partner)
    uses = Dict{Any, Int}()
    for g in eachindex(vars)
        partner[g] != 0 && partner[g] < g && continue        # counted with its partner
        for v in (partner[g] == 0 ? vars[g] : union(vars[g], vars[partner[g]]))
            uses[v] = get(uses, v, 0) + 1
        end
    end
    return count(>(1), values(uses))
end

# The cut that leaves the fewest variables in several gates, the most even one of those.
function _best_cut(chain, vars)
    G = length(chain)
    best, score = 0, (typemax(Int), typemax(Int))
    for c in 0:G
        partner, _ = _pairs(chain, vars, c)
        sc = (_nonlocal(vars, partner), abs(2c - G))
        if sc < score
            best, score = c, sc
        end
    end
    return best
end

# The factors of the two copies on 2n qubits, copy 1 on qubits 1:n and copy 2 on n+1:2n, for
# the cut c: fused pairs kron(G₁, G₂†) and single gates, in the merged order.
function _two_copies(chain, vars, c, n)
    partner, preds = _pairs(chain, vars, c)
    order = _merged_order(preds, partner, c)
    adjoints = IdDict{Any, Any}()
    copy2(g) = _Factor(chain[g].qubits .+ n,
                       get!(() -> _adjoint_matrix(chain[g].matrix), adjoints, chain[g].matrix))
    factors = _Factor[]
    for u in order
        if partner[u] == 0
            push!(factors, u <= c ? chain[u] : copy2(u))
        else
            g, h = u, partner[u]                 # g in copy 1, h in copy 2
            F = copy2(h)
            push!(factors, _Factor(vcat(chain[g].qubits, F.qubits), _kron(chain[g].matrix, F.matrix)))
        end
    end
    return factors
end
