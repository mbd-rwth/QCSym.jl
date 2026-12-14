module Simulation
# Statevector simulation of gate-level trees: lower_state turns a tree of GateOn factors
# into gate chains, evolve! runs them on a backend (ReferenceBackend here, LENSBackend in
# the package extension that `using LENS` loads). lower_mean and lower_second_moment average
# over the random variables (distributions) of a tree, lower_expectation and
# lower_probability average expectation values and probabilities.
import LinearAlgebra
import Distributions
import Symbolics
import SymbolicUtils
import ..QCSym

include("Simulation/lower_state.jl")
include("Simulation/evolve.jl")
include("Simulation/moments.jl")
include("Simulation/expectations.jl")
end
