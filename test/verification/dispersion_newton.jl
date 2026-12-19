using VlasovReductionBenchmark
using Test

include("../helpers/thrown.jl")

# `dispersion_root` solves with GeometricSolvers' `Newton` on the complex number; these tests
# check the options that it passes to the solve.
@testset "Iteration cap of dispersion_root" begin
    # the cube root of unity e^{2πi/3} from 0.5 + 0.5i takes 10 Newton steps: within the default
    # cap it converges, and a cap of 5 ends the solve before the root
    @test dispersion_root(ω -> ω^3 - 1, 0.5 + 0.5im) ≈ cispi(2 / 3) rtol=1e-14
    e = thrown(() -> dispersion_root(ω -> ω^3 - 1, 0.5 + 0.5im; maxiter = 5))
    @test e isa ErrorException
    @test occursin(
        r"^Newton's iteration did not converge in 5 steps from ω = 0\.5 \+ 0\.5im$", e.msg)
end

@testset "Step test of dispersion_root" begin
    # the step test is |Δω| ≤ tol · max(1, |ω|). At the root 1e-10 / (1 + √(1 + 1e-10)) of
    # (ω + 1)² - 1 - 1e-10, ω + 1 rounds to a multiple of eps() = 2.2e-16, so ω is known to
    # about 1e-16 only, far above tol · |ω| = 5e-24: the absolute part tol decides
    root = dispersion_root(ω -> (ω + 1)^2 - 1 - 1e-10, 0.01 + 0.0im)
    @test root ≈ 1e-10 / (1 + sqrt(1 + 1e-10)) atol=1e-15
end

@testset "A solve that ends without SUCCESS" begin
    # at the double root 0.01i Newton's iteration converges linearly, with rate 1/2: its step
    # test holds before its rate test, so the solve ends STALLED, and that throws
    e = thrown(() -> dispersion_root(ω -> (ω - 0.01im)^2, 0.02 + 0.01im))
    @test e isa ErrorException
    @test occursin(
        r"^Newton's iteration did not converge in 50 steps from ω = 0\.02 \+ 0\.01im$", e.msg)
end
