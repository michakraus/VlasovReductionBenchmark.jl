using ExplicitImports
using VlasovReductionBenchmark
using Test

# `GeometricIntegratorsBase.solutionstep`, which steps a run one solution step at a time as
# VlasovMethods' own scripts do, is not public.
# ForwardDiff declares no public names; `jacobian`, `Dual` and `value` are its documented API.
# `VlasovMethods.VlasovHamiltonian`, the energy of a particle run, is not public either, nor is
# `VlasovMethods.LowRankFields1D1V`, the documented workspace of the fields of a DLRA step.
test_explicit_imports(VlasovReductionBenchmark;
    all_explicit_imports_are_public = (; ignore = (:solutionstep,)),
    all_qualified_accesses_are_public = (;
        ignore = (:jacobian, :Dual, :value, :VlasovHamiltonian, :LowRankFields1D1V)))
