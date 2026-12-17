# --- moments: averaging over random variables ---------------------------------------
#
# A random variable is a distribution in the tree, which lower_state hides behind a
# placeholder symbol D in the gate matrices. The expectation goes into the gates instead of
# into the amplitudes: for independent variables that each sit in one gate,
#   E[G_m ⋯ G_1 ψ0] = E[G_m] ⋯ E[G_1] ψ0,
# and E[ψψ†] is the same for the doubled circuit, with E[G ⊗ conj(G)] for a random gate G.
# E[G] is exact when G's entries are sums of c exp(i(αD² + βD)) with c, α, β free of D:
# from the characteristic function φ(β) = E[exp(iβD)] if every α is 0, and for a Normal D
# also otherwise (a Gaussian integral). Else it is a Gauss rule over D. A variable in several
# gates is expanded into such terms (one chain per combination of terms), matched (one chain
# per distinct total phase, see below) or conditioned on (one chain per quadrature node).
#
# The distinct-frequency rule ("matched"): with gates G_i(D) = Σ_k M_ik exp(i(α_k D² + β_k D)),
# the chain is a sum over the choices of one term per gate, k_1 ⋯ k_r of them, but as a
# function of D it is Σ_{f ∈ F} A_f exp(i(α_f D² + β_f D)) with the frequencies F the distinct
# sums of one phase per gate. Evaluating the whole chain at |F| nodes x_j with weights that
# integrate every exp(i(α_f D² + β_f D)) exactly, Σ_j w_j exp(i(α_f x_j² + β_f x_j)) =
# E[exp(i(α_f D² + β_f D))], gives E[chain] exactly with |F| chains. E.g. a weight in m gates
# exp(iDc) has 2^m choices but m + 1 frequencies 0, c, …, mc. The frequencies, and so the
# weights, usually depend on the parameters: then the weights are solved at run time. Which
# sums are distinct is decided when lowering, from their expanded coefficients: equal up to
# frequency_tol (relative), so that sums that differ by rounding, or by more if the user
# allows it, are one frequency. Parameter values cannot change the number of chains.

"""
    lower_mean(tree, params; gcol=nothing, quadrature=40, max_summands=10_000,
               frequency_rule=true, frequency_tol=1e-12) -> LoweredState
    lower_mean(lowered::LoweredState; quadrature=40, max_summands=10_000,
               frequency_rule=true, frequency_tol=1e-12) -> LoweredState

The expected state E[ψ] of a statevector-like `tree` with random variables, prepared for
[`evolve!`](@ref) as [`lower_state`](@ref) prepares ψ itself: it takes the same `tree`,
`params` and `gcol`, or what `lower_state` returned for them.

The random variables are the distributions in the tree, as `lower_state` finds them (e.g.
`Distributions.Normal(μ, σ)` substituted for a weight), independent of each other. One may
enter a gate through any expression, e.g. a weight `2D + x`, `D^2` or `sin(D)`, and its
parameters may be expressions, e.g. `Normal(0.5x + θ, σ)`. If these depend on nothing but
`params`, the result is numeric: every backend evolves it for numeric parameter vectors.
(With symbols for its parameters Distributions.jl only builds `Normal` and `Uniform`; the
other families need numbers.)

The expectation is taken gate by gate, not over the amplitudes:

* A variable in one gate replaces that gate by its expected matrix. That is exact if the
  gate's entries are trigonometric polynomials in the variable with phases affine in it
  (`cos`, `sin`, `exp(i…)` of `a D + b`): `:cf`, from the characteristic function; and for
  a `Normal` also with phases quadratic in it: `:gaussian`. Otherwise it is a Gauss rule with
  `quadrature` nodes: `:quadrature`.
* A variable in several gates makes the chain of gates a sum of terms, one per choice of a
  term `M exp(i(α D² + β D))` in each of its gates, each with the sum of their phases. If the
  expectations of these phases are exact as above, so is either of two ways to average it:
  expanding the chain into its terms, one chain per choice (`:expanded`), or, with
  `frequency_rule`, evaluating the whole chain at one node per *distinct* sum of phases,
  with weights that make every such phase's expectation exact (`:matched`). The one with
  fewer chains is taken if it makes at most `quadrature` of them. Otherwise the result is a
  weighted sum of one chain per Gauss node, `quadrature` of them (`:conditioned`), which is
  approximate.

The matched rule pays off when sums of phases coincide: a weight `D` in `m` gates
`exp(i D c)` has 2^m choices but only the m + 1 sums 0, c, …, mc, and a weight in the P gates
of `d` features `x_q`, each in two layers, 4^d choices but 3^d sums `Σ k_q x_q` (k_q = 0, 1,
2).

Which sums are equal is decided when lowering, by their coefficients: each sum, expanded, is
a sum of numeric coefficients times monomials in the symbols (`(π - x1) * x2` is
`π x2 - x1 x2`), and two sums are one if every coefficient differs by at most
`frequency_tol` times the largest magnitude of that monomial's coefficient among the sums.
The default `1e-12` makes one only of sums that differ by rounding (`0.1 + 0.2` and `0.3`)
or are the same value written in two ways. A larger value also merges sums that are close
but not equal, e.g. the angles `1.0 c D` and `1.001 c D`: fewer chains, but no longer exact,
with an error of about `frequency_tol` times the largest phase (in radians, where the
distribution has its mass). `0` merges only equal coefficients. Closeness that depends on
the values of the parameters cannot reduce the chains, which are fixed when lowering: `x1`
and `x2`, or `x1` and `1.0001 x1 + 1e-9 x2`, stay two sums however close the data make
them (a monomial that only one of two sums has keeps them apart unless `frequency_tol >= 1`).
Data that make sums equal or nearly so are still exact (see below). To merge sums that only
the data make close, lower with the data as numbers.

The matched rule's nodes are those of the law's Gauss rule with as many nodes as there are
sums (for `Laplace`, whose rules come in pairs, the next even number), and its weights are
the Gauss weights plus the least-norm correction that makes them exact, from a pivoted QR.
That is exact also where sums of phases coincide or nearly do for some
parameters, and where a Gauss rule with as many nodes is far off (wide distributions, high
frequencies), up to rounding errors amplified by Σ_j |w_j|. That is about 1 for narrow
distributions and grows with the phases times the distribution's width: for P gates with
data in [0, 4π) and σ = 1.5, unlucky data gave Σ_j |w_j| up to 1e6 and errors up to 1e-10,
where the expansion stays at 1e-15. Laws without a Gauss rule (see below) are not matched.

If the phases and the law's parameters are numbers, the weights are computed here.
Usually they depend on the parameters, and are solved when the coefficients are evaluated
(by the generated `coeff_values` or by `SymbolicBackend`), once per parameter vector: a
pivoted QR of an |F|×|F| complex matrix per matched variable, |F| the number of distinct
sums, which takes tens of µs for |F| ≈ 10 and about a millisecond for |F| ≈ 80. For a small
circuit that can cost more than the chains it saves. `frequency_rule=false` turns the rule
off completely: no sums are counted (`frequency_tol` is not used), nothing is solved at run
time, and every variable in several gates is expanded or conditioned on as if the rule did
not exist.

Characteristic functions are written out for `Normal`, `Laplace`, `Cauchy`, `Exponential`,
`Gamma` and `Chisq`; for any other family with a `Distributions.cf` method, it is called at
run time. Gauss rules: Hermite for `Normal`, Legendre for `Uniform`, Laguerre for
`Exponential` and `Laplace`, generalized Laguerre for `Gamma` and `Chisq` with a numeric
shape, Jacobi for `Beta` with numeric shapes. Quadrature is approximate: it converges fast
for smooth functions of the variable such as `sin(D)`, slowly for phases that oscillate ever
faster in a long tail (`exp(i c D^2)` for an `Exponential` D); compare with twice the nodes
to estimate its error. `show` lists how every variable was averaged.

The result has one summand per chain, at most `max_summands`. Coefficients of the tree must
not be random, and the distributions must be univariate, with parameters that are not
random themselves.
"""
lower_mean(tree, params; gcol=nothing, kwargs...) =
    lower_mean(lower_state(tree, params; gcol=gcol); kwargs...)

"""
    lower_second_moment(tree, params; gcol=nothing, quadrature=40, max_summands=10_000,
                        frequency_rule=true, frequency_tol=1e-12) -> LoweredState
    lower_second_moment(lowered::LoweredState; quadrature=40, max_summands=10_000,
                        frequency_rule=true, frequency_tol=1e-12) -> LoweredState

The second moment E[ψψ†] of a statevector-like `tree` with random variables, as a state on
twice the qubits: evolving it gives `v = vec(E[ψψ†])`, and `reshape(v, 2^n, 2^n)` is the
matrix. It is the doubled circuit, ψ on qubits `n+1:2n` and conj(ψ) on qubits `1:n`, so a
tree applied to an input state reads `vec(ρ0)` (e.g. `vec(ψ0 * ψ0')`) and returns
`vec(E[U ρ0 U†])`.

Random variables, expectations and keywords are those of [`lower_mean`](@ref), with
`E[G ⊗ conj(G)]` in place of a random gate `G`. The tree must have one summand. A phase of
`G ⊗ conj(G)` is the difference of two of `G`'s, so a variable in `r` gates with phases 0
and `c_i` has 3^r choices, while the distinct sums `Σ k_i c_i` (k_i = -1, 0, 1) may be fewer:
5^d instead of 9^d for a weight in the gates of `d` features, each in two layers.
"""
lower_second_moment(tree, params; gcol=nothing, kwargs...) =
    lower_second_moment(lower_state(tree, params; gcol=gcol); kwargs...)

function lower_mean(ls::LoweredState; quadrature::Integer=40, max_summands::Integer=10_000,
                    frequency_rule::Bool=true, frequency_tol::Real=1e-12)
    av = _Averaging(ls, quadrature, max_summands; frequency_rule, frequency_tol)
    terms = _Term[]
    for s in ls.summands
        factors = [_Factor(g.qubits, av.slot_matrices[g.slot]) for g in s.gates]
        coeff = s.coeff == 0 ? 1 : ls.coeff_exprs[s.coeff]
        _average_chain!(terms, av, factors, coeff, s.start == 0 ? nothing : ls.kets[s.start], ls.n)
    end
    return _lower_averaged(av, terms)
end

function lower_second_moment(ls::LoweredState; quadrature::Integer=40, max_summands::Integer=10_000,
                             frequency_rule::Bool=true, frequency_tol::Real=1e-12)
    length(ls.summands) == 1 || throw(ArgumentError(
        "lower_second_moment needs a state with one summand, got $(length(ls.summands))"))
    av = _Averaging(ls, quadrature, max_summands; frequency_rule, frequency_tol)
    s, n = only(ls.summands), ls.n
    factors = _doubled(av, _chain_factors(av, s, "lower_second_moment"), n)
    # |k⟩⟨k|, with the bra's index in the high bits
    start = s.start == 0 ? nothing :
        QCSym.BasisKet(2n, (ls.kets[s.start].index << n) | ls.kets[s.start].index)
    return _lower_averaged(av, _average_chain!(_Term[], av, factors, _abs2_coeff(ls, s), start, 2n))
end

# --- the random variables -----------------------------------------------------------

# A distribution in the tree: as lower_state found it, its family (e.g.
# Distributions.Normal) and its parameters, numbers or expressions in the constructor's order.
struct _Law
    term::Any
    family::Any
    params::Vector{Any}
end

function _law(o)
    if SymbolicUtils.iscall(o) && SymbolicUtils.operation(o) isa Type &&
       SymbolicUtils.operation(o) <: Distributions.Distribution
        family, params = SymbolicUtils.operation(o), Any[_entry(a) for a in SymbolicUtils.arguments(o)]
    elseif SymbolicUtils.isconst(o) && SymbolicUtils.unwrap_const(o) isa Distributions.Distribution
        d = SymbolicUtils.unwrap_const(o)
        family, params = typeof(d).name.wrapper, Any[_entry(p) for p in Distributions.params(d)]
    else
        throw(ArgumentError("cannot average over $(o): it is not a distribution"))
    end
    family <: Distributions.UnivariateDistribution || throw(ArgumentError(
        "cannot average over $(o): only univariate distributions are supported"))
    any(_has_opaque, params) && throw(ArgumentError(
        "cannot average over $(o): its parameters are random themselves"))
    return _Law(o, family, params)
end

# What averaging one LoweredState works with: the distribution behind every placeholder,
# the placeholders' order, every slot's matrix (constant, or with placeholders), the
# keywords, and the report for `averaged`. With `frequency_rule` false, _plan never counts
# distinct frequencies and nothing matches (`frequency_tol` is then unused); `matched` keeps the matched rules made so far,
# by variable and frequencies, for the summands of a sum (e.g. a derivative) that need the
# same one, as a rule that is solved at run time comes with a compiled function.
struct _Averaging
    ls::LoweredState
    laws::Dict{Any, _Law}
    rank::Dict{Any, Int}
    slot_matrices::Vector{Any}
    m::Int
    max_summands::Int
    frequency_rule::Bool
    frequency_tol::Float64
    matched::Dict{Any, Any}
    report::Vector{Pair{Any, Symbol}}
end

function _Averaging(ls::LoweredState, m::Integer, max_summands::Integer; frequency_rule::Bool=true,
                    frequency_tol::Real=1e-12)
    m >= 1 || throw(ArgumentError("quadrature needs at least one node, got $(m)"))
    0 <= frequency_tol < Inf || throw(ArgumentError(
        "frequency_tol must be a finite number >= 0, got $(frequency_tol)"))
    laws = Dict{Any, _Law}(ph => _law(o) for (o, ph) in zip(ls.opaque, ls.placeholders))
    rank = Dict{Any, Int}(ph => k for (k, ph) in enumerate(ls.placeholders))
    mats = Vector{Any}(undef, length(ls.slot_dims))
    for (slot, A) in enumerate(ls.const_matrices)
        A === nothing || (mats[slot] = A)
    end
    for (k, slot) in enumerate(ls.param_slots)
        mats[slot] = ls.param_entries[k]
    end
    return _Averaging(ls, laws, rank, mats, Int(m), Int(max_summands), frequency_rule,
                      Float64(frequency_tol), Dict{Any, Any}(), Pair{Any, Symbol}[])
end

function _report!(av::_Averaging, v, how::Symbol)
    entry = av.laws[v].term => how
    any(e -> isequal(e, entry), av.report) || push!(av.report, entry)
    return nothing
end

# The random variables x depends on, in the order lower_state found them.
function _random_vars(av::_Averaging, x)
    x isa AbstractArray{<:Number} && return Any[]
    found = Any[v for v in _free_symbols!(Set{Any}(), x, IdDict()) if haskey(av.laws, v)]
    return sort!(found; by=v -> av.rank[v])
end

function _lower_averaged(av::_Averaging, terms)
    isempty(terms) && throw(ArgumentError("the averaged state is zero"))
    out = _lower(terms, av.ls.params, nothing; averaged=av.report)
    any(v -> haskey(av.laws, v), out.free) &&
        error("internal error: a random variable is left in the averaged state")
    return out
end

# --- averaging one chain ------------------------------------------------------------

# A gate of the chain being averaged: its qubits and matrix.
struct _Factor
    qubits::Vector{Int}
    matrix::Any
end

# One term of a gate expanded in shared variables: `matrix * exp(i Σ_v (α_v v² + β_v v))`,
# with `phases[v] = (α_v, β_v)`.
struct _Component
    phases::Dict{Any, Any}
    matrix::Any
end

# The gates of the summand s as factors, each with its matrix (which must have entries).
function _chain_factors(av::_Averaging, s::Summand, caller)
    return map(s.gates) do g
        M = av.slot_matrices[g.slot]
        M isa AbstractMatrix || throw(ArgumentError(
            "$(caller) needs gate matrices with entries, got $(M)"))
        _Factor(collect(g.qubits), M)
    end
end

# |c|² for the coefficient c of the summand s
_abs2_coeff(ls::LoweredState, s::Summand) =
    s.coeff == 0 ? 1 : _mul(ls.coeff_exprs[s.coeff], _conj(ls.coeff_exprs[s.coeff]))

# The factors of the chain on n qubits as factors of its doubled circuit on 2n: ψ on qubits
# n+1:2n, conj(ψ) on 1:n. A deterministic G becomes G and conj(G) on either half, a random
# one kron(G, conj(G)) on both, to be averaged as a whole.
function _doubled(av::_Averaging, factors, n)
    out = _Factor[]
    memo = IdDict{Any, Any}()
    for f in factors
        M = f.matrix
        if isempty(_random_vars(av, M))
            push!(out, _Factor(f.qubits .+ n, M))
            push!(out, _Factor(f.qubits, get!(() -> _conj_matrix(M), memo, M)))
        else
            push!(out, _Factor(vcat(f.qubits .+ n, f.qubits), get!(() -> _kron_conj(M), memo, M)))
        end
    end
    return out
end

# How a chain of factors is averaged: the random variables of every factor (`vars`) and how
# many factors use each (`uses`), the factors' components once the shared variables (those
# in several factors) are expanded (`comps`), and how every shared variable is averaged
# (`how`): :expanded; :matched or :conditioned, both conditioned on (`conditioned`), with
# their rules (`rules`, in the same order). A conditioned variable's rule is a Gauss rule
# `(nodes, weights)`, a matched one's `(nodes, gauss_weights, frequencies)`, whose weights
# _matched_rule makes only when the chain is averaged, as they may need a compiled function
# and a cost estimate (expectations.jl) plans chains it never averages. `nchains` is the
# number of chains, a Float64 as it can be astronomically large.
#
# Per shared variable: if the phases of its gates and the law allow an exact expansion, the
# matched rule is taken if it is enabled and makes fewer chains than the expansion and at most
# av.m; else the expansion, if it makes at most av.m chains; else a Gauss rule. With
# av.frequency_rule false, the frequencies are never counted, and that is the decision of the
# expansion against the Gauss rule alone.
function _plan(av::_Averaging, factors)
    vars = [_random_vars(av, f.matrix) for f in factors]
    for (f, vs) in zip(factors, vars)
        isempty(vs) || f.matrix isa AbstractMatrix || throw(ArgumentError(
            "a random gate matrix needs entries to be averaged, got $(f.matrix)"))
    end
    uses = Dict{Any, Int}()
    for vs in vars, v in vs
        uses[v] = get(uses, v, 0) + 1
    end
    shared = sort!([v for (v, k) in uses if k > 1]; by=v -> av.rank[v])
    comps = [[_Component(Dict{Any, Any}(), f.matrix)] for f in factors]
    expanded, conditioned, rules = Any[], Any[], Any[]
    how = Dict{Any, Symbol}()
    for v in shared
        split = _split_phases(comps, vars, v, av)
        exact = split !== nothing && _exact(av.laws[v], split.quadratic)
        matched = exact && av.frequency_rule ? _matched_plan(av, v, split) : nothing
        if matched !== nothing
            how[v] = :matched
            push!(conditioned, v)
            push!(rules, matched)
        elseif exact && split.growth <= av.m
            how[v] = :expanded
            push!(expanded, v)
            for (i, out) in split.new
                comps[i] = out
            end
        else
            how[v] = :conditioned
            push!(conditioned, v)
            push!(rules, _rule(av, v, "it is in several gates, and neither its exact expansion " *
                                      "nor a matched rule is available in at most " *
                                      "quadrature=$(av.m) chains"))
        end
    end
    nchains = prod((Float64(length(first(r))) for r in rules); init=1.0) *
              prod((Float64(length(c)) for c in comps); init=1.0)
    return (; vars, uses, shared, comps, expanded, conditioned, rules, how, nchains)
end

# Appends the averaged summands of `coeff * factors[end] ⋯ factors[1] |start⟩` to terms.
function _average_chain!(terms, av::_Averaging, factors, coeff, start, nout)
    isempty(_random_vars(av, coeff)) || throw(ArgumentError(
        "averaging needs coefficients that are not random, got $(coeff)"))
    (; vars, uses, shared, comps, expanded, conditioned, rules, how, nchains) = _plan(av, factors)
    for v in shared
        _report!(av, v, how[v])
    end
    length(terms) + nchains <= av.max_summands || throw(ArgumentError(
        "the averaged state would have $(_count_string(length(terms) + nchains)) summands, " *
        "more than max_summands=$(av.max_summands): lower `quadrature` or raise `max_summands`"))
    # the weights of the matched rules: numbers, or terms solved at run time
    rules = [how[v] === :matched ? _matched_rule(av, v, r) : r for (v, r) in zip(conditioned, rules)]

    ops = [QCSym.GateOn(nout, f.qubits) for f in factors]
    locals = [Any[v for v in vs if uses[v] == 1] for vs in vars]
    conditions(vs) = any(v -> any(isequal(v), conditioned), vs)
    # the components of factors without conditioned variables are the same in every scenario
    fixed = [conditions(vars[i]) ? nothing : Any[_average_local(av, c.matrix, locals[i]) for c in comps[i]]
             for i in eachindex(factors)]
    for idx in Iterators.product((eachindex(first(r)) for r in rules)...)
        subs = Dict{Any, Any}(v => first(r)[j] for (v, r, j) in zip(conditioned, rules, idx))
        # _mul, as a matched rule's weights may be expressions
        weight = foldl((acc, (r, j)) -> _mul(acc, last(r)[j]), zip(rules, idx); init=1.0)
        mats = [fixed[i] !== nothing ? fixed[i] :
                Any[_average_local(av, _substitute_matrix(c.matrix, subs), locals[i]) for c in comps[i]]
                for i in eachindex(factors)]
        c0 = _mul(coeff, weight)
        for choice in Iterators.product((eachindex(c) for c in comps)...)
            c = c0
            for v in expanded
                α, β = 0, 0
                for (i, k) in enumerate(choice)
                    key = get(comps[i][k].phases, v, nothing)
                    key === nothing && continue
                    α, β = _add(α, key[1]), _add(β, key[2])
                end
                c = _mul(c, something(_expect_phase(av.laws[v], (α, β))))
            end
            c = _fold(c)
            _isexactzero(c) && continue
            gates = nothing
            for (i, k) in enumerate(choice)
                gates = _GateList(ops[i], mats[i][k], gates)
            end
            push!(terms, _Term(c, gates, start))
        end
    end
    return terms
end

# The components of every factor that depends on the shared variable v, split into terms
# `M_k exp(i(α_k v² + β_k v))`: by factor, the components that would replace its own (`new`),
# the factor by which that multiplies the number of chains (`growth`), whether a phase is
# quadratic in v (`quadratic`), and, if av.frequency_rule, the distinct phases (α_k, β_k) of
# every factor over all its components (`keysets`, for the distinct frequencies); nothing if a
# component is not such a sum or a phase depends on a random variable (the phases end up in
# the coefficients or the weights, which must not be random). Changes nothing: _plan puts
# `new` into comps if it expands v.
function _split_phases(comps, vars, v, av::_Averaging)
    new = Dict{Int, Vector{_Component}}()
    keysets = Vector{Any}[]
    growth = 1.0
    quadratic = false
    for (i, vs) in enumerate(vars)
        any(isequal(v), vs) || continue
        out = _Component[]
        seen = Dict{Any, Nothing}()
        for c in comps[i]
            F = _phase_matrix(c.matrix, v)
            F === nothing && return nothing
            for k in _phase_keys(F)
                (isempty(_random_vars(av, k[1])) && isempty(_random_vars(av, k[2]))) || return nothing
                quadratic |= !_isexactzero(k[1])
                av.frequency_rule && (seen[k] = nothing)
                push!(out, _Component(merge(c.phases, Dict{Any, Any}(v => k)),
                                      _tidy(map(p -> get(p, k, 0), F))))
            end
        end
        growth *= length(out) / length(comps[i])
        new[i] = out
        av.frequency_rule && push!(keysets, collect(Any, keys(seen)))
    end
    return (; new, growth, quadratic, keysets)
end

# M averaged over the variables vs, each only in this gate, one after the other.
function _average_local(av::_Averaging, M, vs)
    for v in vs
        M = _average_over(av, M, v)
    end
    return M
end

function _average_over(av::_Averaging, M, v)
    memo = IdDict()
    any(e -> _depends(e, v, memo), M) || return M
    L = av.laws[v]
    F = _phase_matrix(M, v)
    if F !== nothing
        quadratic = any(p -> any(k -> !_isexactzero(k[1]), keys(p)), F)
        if _exact(L, quadratic)
            _report!(av, v, quadratic ? :gaussian : :cf)
            return _tidy(map(p -> _expectation(L, p), F))
        end
    end
    xs, ws = _rule(av, v, "its gate is not a trigonometric polynomial in it that its " *
                          "characteristic function covers")
    _report!(av, v, :quadrature)
    return _weighted_sum(ws, [_substitute_matrix(M, Dict{Any, Any}(v => x)) for x in xs])
end

function _rule(av::_Averaging, v, why)
    L = av.laws[v]
    r = _quadrature(L, av.m)
    r === nothing && throw(ArgumentError(
        "cannot average over $(L.term): $(why), and there is no Gauss rule for it. Gauss " *
        "rules exist for Normal, Uniform, Exponential and Laplace, for Gamma and Chisq " *
        "with a numeric shape and for Beta with numeric shapes"))
    return r
end

# --- the matched rule (distinct frequencies) ----------------------------------------

# The plan of v's matched rule from _split_phases' result: `(nodes, gauss_weights,
# frequencies)`, if its frequencies (the distinct sums of one phase per factor, up to
# av.frequency_tol) are few enough that its nodes make fewer chains than expanding v and at
# most av.m, and the law has a Gauss rule; nothing otherwise. The frequencies are counted
# only up to that bound.
function _matched_plan(av::_Averaging, v, split)
    bound = min(split.growth - 1, av.m)
    F = _distinct_frequencies(split.keysets, bound, av.frequency_tol)
    F === nothing && return nothing
    L = av.laws[v]
    # a Laplace rule has two nodes per Laguerre node, at least |F| in all
    r = _quadrature(L, L.family === Distributions.Laplace ? cld(length(F), 2) : length(F))
    r === nothing && return nothing
    nodes, gauss = r
    length(nodes) < split.growth && length(nodes) <= av.m || return nothing
    return (nodes, gauss, F)
end

# The distinct sums k_1 + ⋯ + k_r of one phase key (α, β) from each of the sets keysets[i],
# or nothing once there are more than `bound` of them. Sums are compared by their linear
# forms (_frequency_form: numeric coefficients of monomials in the symbols), not by the
# values the parameters give them: two are one if every coefficient differs by at most
# `tol` times the largest magnitude of that coefficient among the sums of this step (0:
# equal coefficients). A sum stands for those merged into it, and only its own expression is
# kept. Merging after every factor keeps the sets small; deviations of merged sums can add up
# over the steps, to about r * tol times the largest coefficient. The number of sums never
# drops as factors are added, so the bound holds at every step.
function _distinct_frequencies(keysets, bound, tol)
    bound >= 1 || return nothing
    sums = Any[(0, 0)]
    forms = [Dict{Any, Float64}()]
    for K in keysets
        kforms = [_frequency_form(k) for k in K]
        cands = [(i, j, _add_forms(forms[i], kforms[j])) for i in eachindex(sums) for j in eachindex(K)]
        scale = Dict{Any, Float64}()
        for (_, _, form) in cands, (t, c) in form
            scale[t] = max(get(scale, t, 0.0), abs(c))
        end
        # a sum close to another has a close fingerprint, a random-weighted sum of its
        # coefficients: only those are compared coefficient by coefficient (the slack covers
        # the rounding of the fingerprints, which add up in Dict order)
        window = (tol + 64 * eps()) * sum((c * _fingerprint_weight(t) for (t, c) in scale); init=0.0)
        next, nextforms, prints = Any[], Dict{Any, Float64}[], Float64[]
        for (i, j, form) in cands
            fp = _fingerprint(form)
            any(r -> abs(prints[r] - fp) <= window && _close_forms(nextforms[r], form, scale, tol),
                eachindex(prints)) && continue
            k = K[j]
            push!(next, (_key(_add(sums[i][1], k[1])), _key(_add(sums[i][2], k[2]))))
            push!(nextforms, form)
            push!(prints, fp)
            length(next) > bound && return nothing
        end
        sums, forms = next, nextforms
    end
    return sums
end

# A phase key (α, β) as one linear form, the monomials of α tagged 1 and those of β tagged 2.
function _frequency_form(k)
    form = Dict{Any, Float64}()
    for (tag, x) in ((1, k[1]), (2, k[2])), (t, c) in _linear_form(x)
        form[(tag, t)] = c
    end
    return form
end

_add_forms(a, b) = filter!(p -> !iszero(last(p)), mergewith(+, a, b))

function _close_forms(a, b, scale, tol)
    for (t, c) in a
        abs(c - get(b, t, 0.0)) <= tol * scale[t] || return false
    end
    for (t, c) in b
        haskey(a, t) || abs(c) <= tol * scale[t] || return false
    end
    return true
end

_fingerprint_weight(t) = 1 + (hash(t) % UInt(1024)) / 1024
_fingerprint(form) = sum((c * _fingerprint_weight(t) for (t, c) in form); init=0.0)

# A real expression x as Σ_t c_t t, `Dict(t => c_t)`: numeric coefficients c_t of monomials
# t, the products of a term's factors that are not constants (1 for a constant term), after
# `expand` and with constant factors such as `π^2` folded to numbers. So the same value
# written in two ways, `(π - x1) * x2` and `π * x2 - x1 * x2`, has one form, and forms
# that differ by rounding, `0.1x1 + 0.2x1` and `0.3x1`, differ by rounding. By construction
# Σ_t c_t t is x; a term it does not take apart (a quotient `x2 / η`, a non-real constant) is
# a monomial with coefficient 1.
function _linear_form(x)
    form = Dict{Any, Float64}()
    x = _entry(x)
    x isa Number || (x = _fold(SymbolicUtils.expand(x)))
    terms = x isa SymbolicUtils.BasicSymbolic && SymbolicUtils.iscall(x) &&
            SymbolicUtils.operation(x) === (+) ? SymbolicUtils.arguments(x) : (x,)
    for term in terms
        c, t = _coefficient_monomial(_fold(term))
        form[t] = get(form, t, 0.0) + c
    end
    return filter!(p -> !iszero(last(p)), form)
end

function _coefficient_monomial(term)
    term isa Real && return Float64(term), 1
    if term isa SymbolicUtils.BasicSymbolic && SymbolicUtils.iscall(term) &&
       SymbolicUtils.operation(term) === (*)
        c, factors = 1.0, Any[]
        for a in SymbolicUtils.arguments(term)
            a = _fold(a)
            a isa Number && !(a isa Real) && return 1.0, term
            a isa Real ? (c *= a) : push!(factors, a)
        end
        isempty(factors) && return c, 1
        return c, length(factors) == 1 ? only(factors) : _entry(prod(factors))
    end
    return 1.0, term
end

# The nodes and weights of v's matched rule, planned as (nodes, Gauss weights, frequencies):
# numbers if the frequencies, nodes and expectations are, else, as they depend on symbols,
# terms that solve for them when they are evaluated (_MatchedWeights). Made once per
# variable and frequencies (av.matched).
function _matched_rule(av::_Averaging, v, (nodes, gauss, F))
    get!(av.matched, (v, F)) do
        L = av.laws[v]
        φ = Any[something(_expect_phase(L, f)) for f in F]
        data = Any[Any[f[1] for f in F]; Any[f[2] for f in F]; nodes; φ]
        nf, nx = length(F), length(nodes)
        all(d -> d isa Number, data) && return (nodes, _matched_weights(data, nf, nx, gauss))
        args = sort!(collect(Any, _free_symbols!(Set{Any}(), data, IdDict())); by=string)
        values! = _build_values!(data, args)
        # constant expressions that did not fold to numbers
        if isempty(args)
            numbers = zeros(ComplexF64, length(data))
            values!(numbers, Float64[])
            return (nodes, _matched_weights(numbers, nf, nx, gauss))
        end
        w = _MatchedWeights(values!, nf, nx, Vector{Float64}(gauss))
        weight(j, part) = SymbolicUtils.term(w, j, part, args...; type=Real,
                                             shape=SymbolicUtils.ShapeVecT())
        return (nodes, Any[_complex(weight(j, 1), weight(j, 2)) for j in 1:nx])
    end
end

# The weights w_j of the nodes x_j that integrate exp(i(α_f D² + β_f D)) exactly for each of
# the nf frequencies f: Σ_j w_j exp(i(α_f x_j² + β_f x_j)) = φ_f, the expectations, with
# data = [α; β; x; φ] (nx nodes). They are the Gauss weights plus the least-norm correction
# that makes them exact, from a pivoted QR (a rank-revealing least-squares solve like LAPACK's
# xGELSY). Frequencies that are equal or nearly equal for these parameters make the system
# singular or nearly so, but their expectations are equal or nearly equal too, so it stays
# consistent, and its residual, which is what the result's error depends on, stays at
# rounding level; where the Gauss rule is nearly exact already, the correction is small. The
# result's error is about eps * Σ_j |w_j| (measured: 2e-15 Σ_j |w_j|): nodes that resolve the
# frequencies poorly (wide distributions, high frequencies) make large weights, as a square
# system leaves no freedom to keep them small.
function _matched_weights(data, nf, nx, gauss)
    V = Matrix{ComplexF64}(undef, nf, nx)
    for j in 1:nx, f in 1:nf
        x = real(data[2nf + j])
        V[f, j] = cis(real(data[f]) * x^2 + real(data[nf + f]) * x)
    end
    φ = ComplexF64[data[2nf + nx + f] for f in 1:nf]
    r = φ .- V * gauss
    return gauss .+ LinearAlgebra.qr!(V, LinearAlgebra.ColumnNorm()) \ r
end

# The weights of a matched rule that depend on symbols, as the operation of the terms
# `w(j, 1, a...)` and `w(j, 2, a...)`: the real and imaginary part of weight j for the values
# `a` of the symbols the rule's data depend on (in the order of the terms' arguments), which
# `data!(out, collect(a))` evaluates to [α; β; x; φ] in `out` (in place: the out-of-place
# function of build_function builds its array slowly). The weights are solved by the first
# call for a parameter vector and cached for the calls of the other weights, which
# coeff_values (or SymbolicBackend) makes for the same vector next; the cache is per task, so
# that the tasks of a batch evolve! each solve for their own vector. Mutable, so that it is
# compared and hashed by identity in an expression.
mutable struct _MatchedWeights{F}
    const data!::F
    const nf::Int
    const nx::Int
    const gauss::Vector{Float64}
end

Base.show(io::IO, ::_MatchedWeights) = print(io, "matched_weight")
# what @register_symbolic would say: a real scalar, also when a substitution that leaves some
# of its arguments symbolic rebuilds the term
SymbolicUtils.promote_symtype(::_MatchedWeights, _...) = Real
SymbolicUtils.promote_shape(::_MatchedWeights, ::SymbolicUtils.ShapeT...) = SymbolicUtils.ShapeVecT()

function (w::_MatchedWeights)(j::Integer, part::Integer, a::Real...)
    cache = get!(() -> IdDict{Any, Any}(), task_local_storage(), :QCSym_matched_weights)::IdDict{Any, Any}
    hit = get(cache, w, nothing)
    if hit === nothing || !isequal(first(hit), a)
        # one entry per rule; a task that sees many lowered states starts over now and then
        length(cache) >= 64 && empty!(cache)
        data = Vector{ComplexF64}(undef, 3w.nf + w.nx)
        w.data!(data, collect(promote(a...)))
        hit = (a, _matched_weights(data, w.nf, w.nx, w.gauss))
        cache[w] = hit
    end
    z = last(hit)[j]
    return part == 1 ? real(z) : imag(z)
end

# --- matrices of expressions --------------------------------------------------------

# A matrix of numbers as Matrix{ComplexF64}, anything else as Matrix{Any}.
_tidy(M) = all(x -> x isa Number, M) ? Matrix{ComplexF64}(M) : Matrix{Any}(M)

_substitute_matrix(M::AbstractMatrix{<:Number}, _) = M
_substitute_matrix(M, subs) = _tidy(map(M) do e
    e isa SymbolicUtils.BasicSymbolic ? _entry(SymbolicUtils.substitute(e, subs; fold=Val(true))) : e
end)

function _weighted_sum(ws, Ms)
    A = Matrix{Any}(undef, size(first(Ms)))
    for e in eachindex(A)
        acc = 0
        for (w, M) in zip(ws, Ms)
            acc = _add(acc, _mul(w, M[e]))
        end
        A[e] = _fold(acc)
    end
    return _tidy(A)
end

_conj_matrix(M::AbstractMatrix{<:Number}) = conj(M)
_conj_matrix(M) = _tidy(map(_conj, M))

_adjoint_matrix(M::AbstractMatrix{<:Number}) = Matrix(M')
_adjoint_matrix(M) = _tidy(permutedims(map(_conj, M)))

# kron(A, B), B acting on the last qubits
function _kron(A, B)
    A isa AbstractMatrix{<:Number} && B isa AbstractMatrix{<:Number} && return kron(A, B)
    da, db = size(A, 1), size(B, 1)
    K = Matrix{Any}(undef, da * db, da * db)
    for r in 1:da, rp in 1:db, s in 1:da, sp in 1:db
        K[(r - 1) * db + rp, (s - 1) * db + sp] = _mul(A[r, s], B[rp, sp])
    end
    return _tidy(K)
end

# kron(M, conj(M)), conj(M) acting on the gate's last qubits
_kron_conj(M) = _kron(M, _conj_matrix(M))

_count_string(x::Real) = x < 1e15 ? string(round(Int, x)) : string(Float64(x))

# --- expressions --------------------------------------------------------------------

_add(a, b) = _isexactzero(a) ? b : _isexactzero(b) ? a : _entry(a + b)
_mul(a, b) = (_isexactzero(a) || _isexactzero(b)) ? 0 :
    _isexactone(a) ? b : _isexactone(b) ? a : _entry(a * b)
_neg(a) = _isexactzero(a) ? 0 : _entry(-a)

function _complex(re, im)
    re, im = _entry(re), _entry(im)
    re isa Number && im isa Number && return complex(re, im)
    _isexactzero(im) && return re
    return Symbolics.unwrap(complex(Symbolics.wrap(re), Symbolics.wrap(im)))
end

_cis(x) = (x = _entry(x); x isa Number ? cis(x) : _complex(cos(x), sin(x)))

_isreal(x) = x isa Real || (x isa SymbolicUtils.BasicSymbolic && SymbolicUtils.symtype(x) <: Real)

# conj(x), pushed into the expression, so that what is left is a function of real symbols
# that _phases can take apart. SymbolicUtils' own conj fails on `complex(re, im)`.
function _conj(x)
    x = _entry(x)
    x isa Number && return conj(x)
    _isreal(x) && return x
    x isa SymbolicUtils.BasicSymbolic && SymbolicUtils.iscall(x) || return conj(x)
    op, args = SymbolicUtils.operation(x), map(_entry, SymbolicUtils.arguments(x))
    op === complex && all(_isreal, args) && return _complex(args[1], _neg(args[2]))
    op === (+) && return reduce(_add, map(_conj, args))
    op === (*) && return reduce(_mul, map(_conj, args))
    op === (/) && return _entry(_conj(args[1]) / _conj(args[2]))
    op === (^) && _isreal(args[2]) && return _entry(_conj(args[1])^args[2])
    op === exp && return _entry(exp(_conj(args[1])))
    return conj(x)
end

# Does x depend on the symbol v? Memoized over the DAG.
function _depends(x, v, memo::IdDict)
    x isa SymbolicUtils.BasicSymbolic || return false
    get!(memo, x) do
        SymbolicUtils.iscall(x) ? any(a -> _depends(a, v, memo), SymbolicUtils.arguments(x)) :
                                  isequal(x, v)
    end::Bool
end

_at(x, v, value) = _entry(SymbolicUtils.substitute(x, Dict{Any, Any}(v => value); fold=Val(true)))

# Phase keys: an exact zero is the Int 0, since isequal(0.0, -0.0) is false.
_key(x) = _isexactzero(x) ? 0 : x

# x as Σ c exp(i(α v² + β v)) with c, α, β free of v, as Dict((α, β) => c); nothing if x is
# not of that form (as far as its expression shows).
function _phases(x, v, memo::IdDict=IdDict())
    x = _entry(x)
    _depends(x, v, memo) || return Dict{Any, Any}((0, 0) => x)
    SymbolicUtils.iscall(x) || return nothing   # v itself
    op, args = SymbolicUtils.operation(x), SymbolicUtils.arguments(x)
    if op === (+)
        out = Dict{Any, Any}()
        for a in args
            F = _phases(a, v, memo)
            F === nothing && return nothing
            _addto!(out, F)
        end
        return out
    elseif op === (*)
        out = Dict{Any, Any}((0, 0) => 1)
        for a in args
            F = _phases(a, v, memo)
            F === nothing && return nothing
            out = _convolve(out, F)
        end
        return out
    elseif op === (/)
        _depends(args[2], v, memo) && return nothing
        F = _phases(args[1], v, memo)
        F === nothing && return nothing
        d = _entry(args[2])
        return Dict{Any, Any}(k => _entry(c / d) for (k, c) in F)
    elseif op === (^)
        k = _entry(args[2])
        k isa Real && isinteger(k) && k >= 0 || return nothing
        F = _phases(args[1], v, memo)
        F === nothing && return nothing
        out = Dict{Any, Any}((0, 0) => 1)
        for _ in 1:Int(k)
            out = _convolve(out, F)
        end
        return out
    elseif op === cos || op === sin
        q = _quadratic(args[1], v)
        q === nothing && return nothing
        α, β, γ = q
        p, n = _cis(γ), _cis(_neg(γ))
        out = Dict{Any, Any}()
        if op === cos
            _addto!(out, Dict{Any, Any}((α, β) => _mul(p, 0.5)))
            _addto!(out, Dict{Any, Any}((_neg(α), _neg(β)) => _mul(n, 0.5)))
        else
            _addto!(out, Dict{Any, Any}((α, β) => _mul(p, -0.5im)))
            _addto!(out, Dict{Any, Any}((_neg(α), _neg(β)) => _mul(n, 0.5im)))
        end
        return out
    elseif op === complex
        Fre, Fim = _phases(args[1], v, memo), _phases(args[2], v, memo)
        (Fre === nothing || Fim === nothing) && return nothing
        out = copy(Fre)
        _addto!(out, Dict{Any, Any}(k => _mul(c, 1.0im) for (k, c) in Fim))
        return out
    end
    return nothing
end

# Adds the terms of F to out, dropping those that cancel exactly: exp(i v) written as
# cos(v) + i sin(v) has a term exp(-i v) with coefficient 1/2 - 1/2.
function _addto!(out, F)
    for (k, c) in F
        s = haskey(out, k) ? _add(out[k], c) : c
        _isexactzero(s) ? delete!(out, k) : (out[k] = s)
    end
    return out
end

function _convolve(A, B)
    out = Dict{Any, Any}()
    for (ka, ca) in A, (kb, cb) in B
        c = _mul(ca, cb)
        _isexactzero(c) && continue
        _addto!(out, Dict{Any, Any}((_key(_add(ka[1], kb[1])), _key(_add(ka[2], kb[2]))) => c))
    end
    return out
end

# arg as α v² + β v + γ, with α, β, γ free of v, or nothing.
function _quadratic(arg, v)
    arg = _entry(arg)
    _isreal(arg) || return nothing
    a, b, islinear = Symbolics.linear_expansion(arg, v)
    islinear && return (0, _key(_fold(Symbolics.unwrap(a))), _fold(Symbolics.unwrap(b)))
    d1 = Symbolics.unwrap(Symbolics.derivative(arg, v))
    α = _fold(Symbolics.unwrap(Symbolics.derivative(d1, v)) / 2)
    _depends(α, v, IdDict()) && return nothing
    β, γ = _at(d1, v, 0), _at(arg, v, 0)
    # that is Taylor's theorem, which a function that is not a polynomial (abs, …) can fool
    rest = _fold(SymbolicUtils.expand(arg - (α * v^2 + β * v + γ)))
    _isexactzero(rest) || return nothing
    return (_key(α), _key(β), γ)
end

# The phase keys of a matrix of _phases, in the order of its entries.
function _phase_keys(F)
    seen = Dict{Any, Nothing}()
    out = Any[]
    for p in F, k in keys(p)
        haskey(seen, k) && continue
        seen[k] = nothing
        push!(out, k)
    end
    return out
end

function _phase_matrix(M, v)
    memo = IdDict()
    F = Matrix{Any}(undef, size(M))
    for i in eachindex(M)
        p = _phases(M[i], v, memo)
        p === nothing && return nothing
        F[i] = p
    end
    return F
end

# --- expectations -------------------------------------------------------------------

# E[Σ c exp(i(α v² + β v))]
function _expectation(L::_Law, p)
    acc = 0
    for (k, c) in p
        acc = _add(acc, _mul(c, something(_expect_phase(L, k))))
    end
    return _fold(acc)
end

# E[exp(i(α D² + β D))] for D ~ L, or nothing if there is no closed form here.
function _expect_phase(L::_Law, (α, β))
    _isexactzero(α) && _isexactzero(β) && return 1
    _isexactzero(α) && return _cf(L, β)
    L.family === Distributions.Normal && return _gaussian(L, α, β)
    return nothing
end

const _EXPLICIT_CF = (Distributions.Normal, Distributions.Laplace, Distributions.Cauchy,
                      Distributions.Exponential, Distributions.Gamma, Distributions.Chisq)

# Can every expectation be computed exactly, with quadratic phases or only affine ones?
_exact(L::_Law, quadratic::Bool) =
    quadratic ? L.family === Distributions.Normal : _has_cf(L)

_has_cf(L::_Law) = any(F -> L.family === F, _EXPLICIT_CF) || _runtime_cf_type(L) !== nothing

# The concrete type Distributions.cf is called with at run time, or nothing if it has no
# method for it (or the distribution's parameters are symbolic fields of a struct).
function _runtime_cf_type(L::_Law)
    if SymbolicUtils.isconst(L.term)
        all(x -> x isa Number, L.params) || return nothing
        T = typeof(SymbolicUtils.unwrap_const(L.term))
    else
        T = try
            L.family{Float64}
        catch
            return nothing
        end
    end
    return hasmethod(Distributions.cf, Tuple{T, Float64}) ? T : nothing
end

# The characteristic function E[exp(i t D)], or nothing.
function _cf(L::_Law, t)
    F, p = L.family, L.params
    if F === Distributions.Normal
        μ, σ = p
        return _mul(_entry(exp(-(σ * t)^2 / 2)), _cis(μ * t))
    elseif F === Distributions.Laplace
        μ, θ = p
        return _mul(_entry(1 / (1 + (θ * t)^2)), _cis(μ * t))
    elseif F === Distributions.Cauchy
        μ, σ = p
        return _mul(_entry(exp(-σ * abs(t))), _cis(μ * t))
    elseif F === Distributions.Exponential
        θ = only(p)
        d = 1 + (θ * t)^2
        return _complex(1 / d, θ * t / d)
    elseif F === Distributions.Gamma || F === Distributions.Chisq
        α, θ = F === Distributions.Gamma ? (p[1], p[2]) : (_entry(p[1] / 2), 2)
        return _mul(_entry((1 + (θ * t)^2)^(-α / 2)), _cis(α * atan(θ * t)))
    end
    _runtime_cf_type(L) === nothing && return nothing
    d = SymbolicUtils.isconst(L.term) ? SymbolicUtils.unwrap_const(L.term) : L.term
    t isa Number && d isa Distributions.Distribution && return Distributions.cf(d, t)
    return _complex(_cf_re(d, t), _cf_im(d, t))
end

# Distributions.cf at run time, split into real and imaginary part so that each is a real
# symbolic function. It also covers the families whose closed form is 0/0 at t = 0 (Uniform,
# Logistic), which a frequency that depends on the data can hit.
_cf_re(d, t) = real(Distributions.cf(d, t))
_cf_im(d, t) = imag(Distributions.cf(d, t))
Symbolics.@register_symbolic _cf_re(d::Distributions.Distribution, t::Real)
Symbolics.@register_symbolic _cf_im(d::Distributions.Distribution, t::Real)
_takes_distribution(::Union{typeof(_cf_re), typeof(_cf_im)}) = true

# E[exp(i(α D² + β D))] for D ~ Normal(μ, σ): with s² = σ², d = 1 + 4α²s⁴,
#   exp((iαμ² + iβμ - β²s²/2) / (1 - 2iαs²)) / sqrt(1 - 2iαs²),
# in real and imaginary parts.
function _gaussian(L::_Law, α, β)
    μ, σ = L.params
    s2 = _entry(σ^2)
    d = 1 + 4 * α^2 * s2^2
    nr = -β^2 * s2 / 2
    ni = α * μ^2 + β * μ
    R = (nr - 2 * α * s2 * ni) / d
    I = (ni + 2 * α * s2 * nr) / d + atan(2 * α * s2) / 2
    return _mul(_entry(d^(-1 / 4) * exp(R)), _cis(I))
end

# --- Gauss rules --------------------------------------------------------------------

# Nodes and weights of the Gauss rule of the Jacobi matrix with diagonal a and off-diagonal
# b, for the measure normalized to 1 (Golub–Welsch).
function _golub_welsch(a, b)
    t, V = LinearAlgebra.eigen(LinearAlgebra.SymTridiagonal(a, b))
    return t, V[1, :] .^ 2
end

_hermite(m) = _golub_welsch(zeros(m), [sqrt(k / 2) for k in 1:m-1])            # exp(-t²)
_legendre(m) = _golub_welsch(zeros(m), [k / sqrt(4k^2 - 1) for k in 1:m-1])     # 1 on [-1, 1]
_laguerre(m, a=0.0) =                                                            # t^a exp(-t)
    _golub_welsch([2k - 1 + a for k in 1:m], [sqrt(k * (k + a)) for k in 1:m-1])

# (1 - t)^a (1 + t)^b on [-1, 1]; the k = 0 and k = 1 coefficients with their 0/0 cancelled
function _jacobi(m, a, b)
    s = a + b
    diag = [k == 0 ? (b - a) / (s + 2) : (b^2 - a^2) / ((2k + s) * (2k + s + 2)) for k in 0:m-1]
    off = [k == 1 ? sqrt(4 * (1 + a) * (1 + b) / ((2 + s)^2 * (3 + s))) :
           sqrt(4k * (k + a) * (k + b) * (k + s) / ((2k + s)^2 * (2k + s + 1) * (2k + s - 1)))
           for k in 1:m-1]
    return _golub_welsch(diag, off)
end

# Nodes (expressions in the distribution's parameters) and weights of a Gauss rule with m
# nodes (2m for Laplace) for E over L, or nothing.
function _quadrature(L::_Law, m)
    F, p = L.family, L.params
    if F === Distributions.Normal
        (t, w), (μ, σ) = _hermite(m), p
        return Any[_entry(μ + sqrt(2) * t_i * σ) for t_i in t], w
    elseif F === Distributions.Uniform
        (t, w), (a, b) = _legendre(m), p
        return Any[_entry(a + (b - a) * (t_i + 1) / 2) for t_i in t], w
    elseif F === Distributions.Exponential
        (t, w), θ = _laguerre(m), only(p)
        return Any[_entry(t_i * θ) for t_i in t], w
    elseif F === Distributions.Laplace
        (t, w), (μ, θ) = _laguerre(m), p
        return Any[[_entry(μ + t_i * θ) for t_i in t]; [_entry(μ - t_i * θ) for t_i in t]], [w ./ 2; w ./ 2]
    elseif F === Distributions.Gamma || F === Distributions.Chisq
        α, θ = F === Distributions.Gamma ? (p[1], p[2]) : (_entry(p[1] / 2), 2)
        α isa Real || return nothing
        t, w = _laguerre(m, α - 1)
        return Any[_entry(t_i * θ) for t_i in t], w
    elseif F === Distributions.Beta
        a, b = p
        a isa Real && b isa Real || return nothing
        t, w = _jacobi(m, b - 1, a - 1)
        return Any[(1 + t_i) / 2 for t_i in t], w
    end
    return nothing
end
