"""
    AbstractStateBackend

A simulator that [`evolve!`](@ref) runs the summands of a [`LoweredState`](@ref) on. A backend
implements `_run_gates!(ψ, backend, n, gates, matrices)`: apply `gates` (a vector of
[`GateRef`](@ref)s, in application order) to the `n`-qubit state `ψ` in place, each with
the matrix `matrices[gate.slot]`.

A backend that keeps state between parameter sets, e.g. compiled programs, returns it from
`_backend_buffers(backend, lowered)` and implements `_run_summand!(ψ, backend, lowered, j, ws)`
instead, which runs summand `j` with the buffers `ws.backend`. Every task of `evolve!` makes
its own buffers and reuses them for all its parameter sets.
"""
abstract type AbstractStateBackend end

"""
    ReferenceBackend()

Applies the gates one by one with QCSym's own kernel (`QCSym._apply_gate!`): no
dependencies, no fusion, no specialised kernels. Meant for tests and small registers, and as
the reference the other backends are checked against.
"""
struct ReferenceBackend <: AbstractStateBackend end

"""
    LENSBackend(; fuse=true, atol=0.0, threads=1)

Simulates with LENS.jl. Every task of [`evolve!`](@ref) compiles a `LENS.MutableProgram` per
summand for its first parameter set (passing `fuse` and `atol` on) and recompiles it in place
for the next ones, so that these allocate nothing; it `simulate!`s with `threads` kernel
threads. It is implemented in the package extension `QCSymLENSExt`, which `using LENS` loads.
"""
Base.@kwdef struct LENSBackend <: AbstractStateBackend
    fuse::Bool = true
    atol::Float64 = 0.0
    threads::Int = 1
end

"""
    SymbolicBackend()

Evolves states whose amplitudes, gate matrices and parameters may each be numbers, symbolic
expressions or a mix of both, and returns the state as expressions in whatever is still
symbolic. Entries of the parameter vector `p` may be numbers, symbols or expressions (a
parameter's own symbol keeps it symbolic) or values that are not numbers, such as a
distribution from Distributions.jl, and so may the gate matrices left in the tree: e.g.
`Distributions.Normal(μ, σ)` substituted for a parameter, with symbols `μ` and `σ` that are
not parameters. Such a value is one random variable: the same value is the same variable
wherever it occurs, in the tree, in `p` or in the state. The variables of the tree are those
[`lower_state`](@ref) found, and the result shows them with the parameters' values
substituted. Two of them that become equal that way (`Normal(m1, σ)` and `Normal(m2, σ)`
for `m1 == m2`) look like one in the result, which warns about it;
[`lower_mean`](@ref) and [`lower_second_moment`](@ref) keep them apart.

It evaluates the gates from the expressions [`lower_state`](@ref) keeps, not from the
generated functions, so it runs every `LoweredState`, also those the numeric backends
reject. Gates that are numeric for `p` are applied numerically, and amplitudes that no
symbolic gate reaches stay `ComplexF64`; the others become SymbolicUtils expressions
(unwrapped, not `Num`). The state buffer must hold both, so `evolve!` takes a `Vector{Any}`
(a `Matrix{Any}` for several parameter sets); `evolve` allocates one.

Symbolic arithmetic is slow and the expressions grow with every symbolic gate they pass, so
this is meant for small registers with a few symbolic parameters, e.g. a 9-qubit feature
map with one random weight.
"""
struct SymbolicBackend <: AbstractStateBackend end

function _run_gates!(ψ, backend::AbstractStateBackend, n, gates, matrices)
    backend isa LENSBackend &&
        error("LENSBackend needs LENS.jl: run `using LENS`, which loads QCSym's LENS extension")
    error("$(typeof(backend)) does not implement QCSym.Simulation._run_gates!")
end

function _run_gates!(ψ, ::ReferenceBackend, n, gates, matrices)
    for g in gates
        QCSym._apply_gate!(ψ, matrices[g.slot], g.qubits, n)
    end
    return ψ
end

# Runs summand `j` of `ls` on ψ: by default `_run_gates!`, see AbstractStateBackend.
_run_summand!(ψ, backend::AbstractStateBackend, ls::LoweredState, j::Int, ws) =
    _run_gates!(ψ, backend, ls.n, ls.summands[j].gates, ws.matrices)

_backend_buffers(::AbstractStateBackend, ::LoweredState) = nothing

# Buffers of one task: the slot matrices (constant ones shared with the LoweredState,
# parametric ones overwritten per parameter set), the coefficients, for trees with more
# than one summand the initial state, a work state and an accumulator, the entries of the
# parametric slots as the in-place `matrix_values` writes them, and the backend's own.
struct _Workspace{B}
    matrices::Vector{Matrix{ComplexF64}}
    coeffs::Vector{ComplexF64}
    input::Vector{ComplexF64}
    work::Vector{ComplexF64}
    acc::Vector{ComplexF64}
    values::Vector{ComplexF64}
    backend::B
end

_runs_in_place(ls::LoweredState) = length(ls.summands) == 1 && ls.summands[1].coeff == 0

function _Workspace(ls::LoweredState, backend::AbstractStateBackend=ReferenceBackend())
    matrices = [A === nothing ? zeros(ComplexF64, d, d) : A
                for (A, d) in zip(ls.const_matrices, ls.slot_dims)]
    N = _runs_in_place(ls) ? 0 : 1 << ls.n
    input = _reads_input(ls) ? zeros(ComplexF64, N) : ComplexF64[]
    return _Workspace(matrices, zeros(ComplexF64, ls.ncoeffs), input, zeros(ComplexF64, N),
                      zeros(ComplexF64, N), zeros(ComplexF64, max(ls.nvalues, 0)),
                      _backend_buffers(backend, ls))
end

function _fill_values!(ws::_Workspace, ls::LoweredState, p)
    if ls.matrix_values !== nothing && ls.nvalues >= 0
        ls.matrix_values(ws.values, p)
        offset = 0
        for slot in ls.param_slots
            A = ws.matrices[slot]
            copyto!(A, 1, ws.values, offset + 1, length(A))
            offset += length(A)
        end
    elseif ls.matrix_values !== nothing
        for (A, slot) in zip(ls.matrix_values(p), ls.param_slots)
            size(A) == size(ws.matrices[slot]) || throw(DimensionMismatch(
                "a gate matrix evaluated to size $(size(A)), its gate needs $(size(ws.matrices[slot]))"))
            copyto!(ws.matrices[slot], A)
        end
    end
    ls.coeff_values === nothing || ls.coeff_values(ws.coeffs, p)
    return ws
end

function _set_basis!(ψ, k::QCSym.BasisKet)
    fill!(ψ, 0)
    ψ[k.index + 1] = 1
    return ψ
end

function _evolve_one!(ψ, ls::LoweredState, p, ws::_Workspace, backend)
    _fill_values!(ws, ls, p)
    if _runs_in_place(ls)
        s = only(ls.summands)
        s.start == 0 || _set_basis!(ψ, ls.kets[s.start])
        return _run_summand!(ψ, backend, ls, 1, ws)
    end
    # every summand starts from the same state, so keep the input before ψ is overwritten
    _reads_input(ls) && copyto!(ws.input, ψ)
    fill!(ws.acc, 0)
    for (j, s) in enumerate(ls.summands)
        s.start == 0 ? copyto!(ws.work, ws.input) : _set_basis!(ws.work, ls.kets[s.start])
        _run_summand!(ws.work, backend, ls, j, ws)
        LinearAlgebra.axpy!(s.coeff == 0 ? one(ComplexF64) : ws.coeffs[s.coeff], ws.work, ws.acc)
    end
    return copyto!(ψ, ws.acc)
end

"""
    evolve!(ψ, lowered::LoweredState, p; backend=ReferenceBackend()) -> ψ
    evolve!(Ψ, lowered::LoweredState, P; backend=ReferenceBackend(), ntasks=Threads.nthreads()) -> Ψ

Evolve the state `ψ` in place under `lowered` for the parameter vector `p` (ordered like the
`params` given to [`lower_state`](@ref)): `ψ` holds the initial state on entry and the final
state on return. A tree that already contains its initial state, e.g. one built with
`Circuits.gcol2tree_chain_ket0`, does not read `ψ` and only writes the result into it.

For a matrix `Ψ`, column `k` is evolved with the parameter set `P[:, k]`, so every column may
start from its own state. The columns are split over `ntasks` tasks, each simulating its
columns one after another with its own buffers.

A tree with several summands, e.g. a derivative, runs one simulation per summand from the
same initial state and sums the results. `backend` chooses the simulator: `ReferenceBackend()`
or, after `using LENS`, `LENSBackend()` evolve `ComplexF64` states for numeric parameters;
[`SymbolicBackend()`](@ref SymbolicBackend) evolves states, gates and parameters that may be
symbolic, in a `Vector{Any}` (`Matrix{Any}`).
"""
function evolve!(ψ::AbstractVector, ls::LoweredState, p::AbstractVector;
                 backend::AbstractStateBackend=ReferenceBackend())
    length(ψ) == 1 << ls.n || throw(DimensionMismatch(
        "a state on $(ls.n) qubits has length $(1 << ls.n), got $(length(ψ))"))
    _check_inputs(ψ, ls, p, backend)
    return _evolve_one!(ψ, ls, p, _workspace(ls, backend), backend)
end

function evolve!(Ψ::AbstractMatrix, ls::LoweredState, P::AbstractMatrix;
                 backend::AbstractStateBackend=ReferenceBackend(),
                 ntasks::Integer=Threads.nthreads())
    size(Ψ, 1) == 1 << ls.n || throw(DimensionMismatch(
        "states on $(ls.n) qubits have length $(1 << ls.n), got $(size(Ψ, 1))"))
    size(Ψ, 2) == size(P, 2) || throw(DimensionMismatch(
        "$(size(Ψ, 2)) states but $(size(P, 2)) parameter sets"))
    _check_inputs(Ψ, ls, P, backend)
    ncols = size(Ψ, 2)
    ncols == 0 && return Ψ
    chunks = Iterators.partition(1:ncols, cld(ncols, clamp(ntasks, 1, ncols)))
    tasks = map(chunks) do cols
        Threads.@spawn begin
            ws = _workspace(ls, backend)
            for k in cols
                _evolve_one!(view(Ψ, :, k), ls, view(P, :, k), ws, backend)
            end
        end
    end
    foreach(fetch, tasks)
    return Ψ
end

"""
    evolve(ψ0, lowered::LoweredState, p_or_P; kwargs...)
    evolve(lowered::LoweredState, p_or_P; kwargs...)

Like [`evolve!`](@ref), on a copy: the state(s) evolved from `ψ0` for the parameter vector
`p`, or one column per parameter set of the matrix `P`, all starting from `ψ0`. Without
`ψ0`, for trees that contain their initial state (`Circuits.gcol2tree_chain_ket0`). The copy
is a `ComplexF64` array, or for `SymbolicBackend` an array of `Any`.
"""
evolve(ψ0::AbstractVector, ls::LoweredState, p::AbstractVector;
       backend::AbstractStateBackend=ReferenceBackend(), kwargs...) =
    evolve!(_state_array(backend, ψ0), ls, p; backend, kwargs...)

evolve(ψ0::AbstractVector, ls::LoweredState, P::AbstractMatrix;
       backend::AbstractStateBackend=ReferenceBackend(), kwargs...) =
    evolve!(repeat(_state_array(backend, ψ0), 1, size(P, 2)), ls, P; backend, kwargs...)

function evolve(ls::LoweredState, p_or_P::AbstractVecOrMat;
                backend::AbstractStateBackend=ReferenceBackend(), kwargs...)
    _reads_input(ls) && throw(ArgumentError(
        "this tree is applied to an initial state; pass one: evolve(ψ0, lowered, p)"))
    N = 1 << ls.n
    out = p_or_P isa AbstractMatrix ? zeros(ComplexF64, N, size(p_or_P, 2)) : zeros(ComplexF64, N)
    return evolve!(_state_array(backend, out), ls, p_or_P; backend, kwargs...)
end

# A copy of the state(s) that `backend` can evolve in place.
_state_array(::AbstractStateBackend, ψ) = Array{ComplexF64}(ψ)
_state_array(::SymbolicBackend, ψ) = Array{Any}(ψ)

# --- checks -------------------------------------------------------------------------

# Numbers only: not Num, not BasicSymbolic, not a distribution. Arrays of numbers also pass,
# for parameters that stand for a whole gate matrix.
_isnumeric(x) = (x isa Number && !(x isa Symbolics.Num) && !(x isa Complex{Symbolics.Num})) ||
                (x isa AbstractArray && all(_isnumeric, x))
_numeric_params(P) = eltype(P) <: QCSym._NumericEntry || all(_isnumeric, P)

function _check_inputs(Ψ, ls::LoweredState, P, backend::AbstractStateBackend)
    name = nameof(typeof(backend))
    eltype(Ψ) === ComplexF64 || throw(ArgumentError(
        "$(name) evolves ComplexF64 states, got element type $(eltype(Ψ)); evolve " *
        "symbolic amplitudes with backend=SymbolicBackend()"))
    if !_is_numeric(ls)
        what = String[]
        isempty(ls.free) || push!(what, "$(join(string.(ls.free), ", ")), which are not parameters")
        isempty(ls.opaque) || push!(what, "$(join(string.(ls.opaque), ", ")), which are not numbers")
        throw(ArgumentError(
            "$(name) cannot evolve this state: its gate matrices or coefficients contain " *
            "$(join(what, ", and ")). Substitute them or pass them as parameters to " *
            "lower_state, or evolve with backend=SymbolicBackend()"))
    end
    if !_numeric_params(P)
        bad = unique(string(x) for x in P if !_isnumeric(x))
        throw(ArgumentError(
            "$(name) needs numeric parameters, got $(join(first(bad, 3), ", "))" *
            "$(length(bad) > 3 ? ", …" : ""); evolve with backend=SymbolicBackend()"))
    end
    return nothing
end

function _check_inputs(Ψ, ::LoweredState, _, ::SymbolicBackend)
    T = eltype(Ψ)
    ComplexF64 <: T && SymbolicUtils.BasicSymbolic{SymbolicUtils.SymReal} <: T ||
        throw(ArgumentError(
            "SymbolicBackend writes numbers and symbolic expressions into the state, which " *
            "an array of $(T) cannot hold: pass a Vector{Any} (Matrix{Any} for several " *
            "parameter sets), or use evolve, which allocates one"))
    return nothing
end

# --- SymbolicBackend ----------------------------------------------------------------

_workspace(ls::LoweredState, backend::AbstractStateBackend) = _Workspace(ls, backend)
_workspace(ls::LoweredState, ::SymbolicBackend) = _SymbolicWorkspace(ls)

# The slot matrices (the constant ones shared with the LoweredState, the parametric ones
# replaced per parameter set, ComplexF64 if numeric, else Any) and the coefficients.
struct _SymbolicWorkspace
    matrices::Vector{AbstractMatrix}
    coeffs::Vector{Any}
end

_SymbolicWorkspace(ls::LoweredState) = _SymbolicWorkspace(
    AbstractMatrix[A === nothing ? zeros(ComplexF64, 0, 0) : A for A in ls.const_matrices],
    Vector{Any}(undef, ls.ncoeffs))

function _evolve_one!(ψ, ls::LoweredState, p, ws::_SymbolicWorkspace, ::SymbolicBackend)
    length(p) == length(ls.params) || throw(DimensionMismatch(
        "the state was lowered for $(length(ls.params)) parameters, got $(length(p)) values"))
    hidden = _OpaqueTable()
    subs = _parameter_substitutions(ls, p, hidden)
    for (k, slot) in enumerate(ls.param_slots)
        ws.matrices[slot] = _evaluate_matrix(ls.param_entries[k], subs, ls.slot_dims[slot])
    end
    for k in 1:ls.ncoeffs
        ws.coeffs[k] = _evaluate(ls.coeff_exprs[k], subs)
    end
    input = _reads_input(ls) ?
        Any[_amplitude(_hide_opaque(_symbolic_value(x), hidden)) for x in ψ] : nothing
    acc = nothing
    for s in ls.summands
        work = s.start == 0 ? copy(input) : _basis_state(ls.kets[s.start])
        for g in s.gates
            _apply_gate_symbolic!(work, ws.matrices[g.slot], g.qubits, ls.n)
        end
        if acc === nothing && s.coeff == 0
            acc = work
        else
            acc === nothing && (acc = Any[zero(ComplexF64) for _ in work])
            c = s.coeff == 0 ? one(ComplexF64) : ws.coeffs[s.coeff]
            for k in eachindex(acc)
                acc[k] = _amplitude(_muladd(c, work[k], acc[k]))
            end
        end
    end
    # put the values that are not numbers back in place of their placeholders
    restore = hidden.restore
    _warn_merged(restore)
    for (k, a) in zip(eachindex(ψ), acc)
        ψ[k] = a isa SymbolicUtils.BasicSymbolic && !isempty(restore) ?
            _amplitude(SymbolicUtils.substitute(a, restore; fold=Val(false))) : a
    end
    return ψ
end

# A parameter value or amplitude as given: Num unwrapped, anything that is neither a number
# nor an expression (e.g. a Distributions.Normal(0, 1)) wrapped as a constant.
_symbolic_value(v::Union{Symbolics.Num, Complex{Symbolics.Num}}) = Symbolics.unwrap(v)
_symbolic_value(v::Union{Number, AbstractArray, SymbolicUtils.BasicSymbolic}) = v
_symbolic_value(v) = SymbolicUtils.Const{SymbolicUtils.SymReal}(v)

# A number as ComplexF64, an expression as it is.
function _amplitude(x)
    x = _entry(x)
    return x isa Number ? ComplexF64(x) : x
end

# What to substitute into the slot entries and coefficients for the parameter vector p: the
# parameters' values, with every value that is not a number hidden behind a placeholder.
# The hidden values of the LoweredState keep their placeholders, so they stay the variables
# lower_state found, and are put back with the parameters substituted. A value in p is the
# variable of an equal value of the LoweredState (as lowered), or a new one.
function _parameter_substitutions(ls::LoweredState, p, hidden::_OpaqueTable)
    values = Dict{Any, Any}()
    for (s, v) in zip(ls.params, p)
        s = Symbolics.unwrap(s)
        v = _symbolic_value(v)
        isequal(s, v) || (values[s] = v)
    end
    for (o, ph) in zip(ls.opaque, ls.placeholders)
        # without folding, a distribution with numbers for its parameters stays a term
        _placeholder!(hidden, o, ph;
                      value=isempty(values) ? o : SymbolicUtils.substitute(o, values; fold=Val(false)))
    end
    return Dict{Any, Any}(s => _hide_opaque(v, hidden) for (s, v) in values)
end

# Distinct random variables that the parameters made equal cannot be told apart in the result.
function _warn_merged(restore)
    length(restore) > 1 || return nothing
    seen = Dict{Any, Int}()
    for v in values(restore)
        seen[v] = get(seen, v, 0) + 1
    end
    merged = [v for (v, k) in seen if k > 1]
    isempty(merged) || @warn("Distinct random variables became equal for these parameters: " *
        "$(join(string.(merged), ", ")). The symbolic state cannot tell them apart; " *
        "lower_mean and lower_second_moment keep them apart.", maxlog=1)
    return nothing
end

_evaluate(e, subs) = e isa SymbolicUtils.BasicSymbolic ?
    _amplitude(SymbolicUtils.substitute(e, subs; fold=Val(true))) : _amplitude(e)

function _evaluate_matrix(E, subs, dim)
    if !(E isa AbstractMatrix)
        # a matrix that only has entries once the parameters are in
        F = _matrix_entries(SymbolicUtils.substitute(E, subs; fold=Val(true)), dim)
        F === nothing && throw(DimensionMismatch(
            "a gate on $(trailing_zeros(dim)) qubit(s) needs a $(dim)x$(dim) matrix, " *
            "got $(E) for these parameters"))
        E, subs = F, Dict{Any, Any}()
    end
    A = Matrix{Any}(undef, dim, dim)
    for i in eachindex(A, E)
        A[i] = _evaluate(E[i], subs)
    end
    return all(x -> x isa ComplexF64, A) ? Matrix{ComplexF64}(A) : A
end

function _basis_state(k::QCSym.BasisKet)
    ψ = Any[zero(ComplexF64) for _ in 1:(1 << k.n)]
    ψ[k.index + 1] = one(ComplexF64)
    return ψ
end

_isexactzero(x) = x isa Number && iszero(x)
_isexactone(x) = x isa Number && isone(x)

# acc + m * x, without building terms for exact zeros and ones
function _muladd(m, x, acc)
    (_isexactzero(m) || _isexactzero(x)) && return acc
    t = _isexactone(m) ? x : _isexactone(x) ? m : m * x
    return _isexactzero(acc) ? t : acc + t
end

# QCSym._apply_gate! for amplitudes and matrix entries that may be expressions. A group of
# amplitudes that are all numbers, under a numeric gate, is done in ComplexF64.
function _apply_gate_symbolic!(ψ::AbstractVector, M::AbstractMatrix, qubits, n::Integer)
    k = length(qubits)
    D = 1 << k
    size(M) == (D, D) || throw(DimensionMismatch(
        "a gate on $(k) qubit(s) needs a $(D)x$(D) matrix, got $(join(size(M), 'x'))"))
    offsets = Vector{Int}(undef, D)
    for s in 0:D-1
        o = 0
        for (j, q) in enumerate(qubits)
            ((s >> (k - j)) & 1) == 1 && (o |= QCSym._qubit_bit(n, q))
        end
        offsets[s+1] = o
    end
    mask = offsets[D]
    tmp = Vector{Any}(undef, D)
    numeric_gate = M isa AbstractMatrix{ComplexF64}
    for base in 0:length(ψ)-1
        (base & mask) == 0 || continue
        for s in 1:D
            tmp[s] = ψ[base + offsets[s] + 1]
        end
        if numeric_gate && all(x -> x isa ComplexF64, tmp)
            for r in 1:D
                acc = zero(ComplexF64)
                for s in 1:D
                    acc += M[r, s] * (tmp[s]::ComplexF64)
                end
                ψ[base + offsets[r] + 1] = acc
            end
        else
            for r in 1:D
                acc = zero(ComplexF64)
                for s in 1:D
                    acc = _muladd(M[r, s], tmp[s], acc)
                end
                ψ[base + offsets[r] + 1] = _amplitude(acc)
            end
        end
    end
    return ψ
end
