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

@testset "A solve that ends STALLED within the step tolerance" begin
    # at a double root Newton's iteration converges linearly, with rate 1/2, so the error after
    # the last step is about that step, at most tol · max(1, |ω|): the step test holds before the
    # rate test, the solve ends STALLED, and the root is returned. At 0.01i the absolute part of
    # the step tolerance decides, at 100 the relative part: there the last step is 7.3e-12
    # (measured), above tol = 1e-13
    @test dispersion_root(ω -> (ω - 0.01im)^2, 0.02 + 0.01im) ≈ 0.01im atol=2e-13
    @test dispersion_root(ω -> (ω - 100)^2, 101.0 + 0.0im) ≈ 100 atol=2e-11
    # a step that underflows to zero ends the solve STALLED with the step norm 0, which is within
    # the tolerance: the iterate 1.0 is the root 1 - 1e-330 in Float64
    @test dispersion_root(ω -> 1e-310 + 1e20 * (ω - 1), 1.0 + 0.0im) == 1.0
end

@testset "A Float32 guess solves in ComplexF64, a BigFloat guess in BigFloat" begin
    # the central difference and a Float64 residual give Float64 values, so the solve starts
    # from the guess promoted with Float64
    root = dispersion_root(ω -> ω^2 + 1, 0.1f0 + 0.8f0im)
    @test root isa ComplexF64
    @test root ≈ 1.0im atol=1e-14
    root = dispersion_root(ω -> dielectric_maxwellian(ω, 0.5), ComplexF32(1.4, -0.15))
    @test root isa ComplexF64
    @test root ≈ landau_root(0.5) rtol=1e-12
    root = two_stream_root(0.5; guess = 0.25f0im)
    @test root isa ComplexF64
    @test root ≈ two_stream_root(0.5) rtol=1e-12
    # a wider type keeps its width
    root = dispersion_root(ω -> ω^2 + 1, big"0.1" + big"0.8" * im)
    @test root isa Complex{BigFloat}
    @test root ≈ 1.0im atol=1e-14
end

@testset "A solve that ends without SUCCESS or STALLED" begin
    # from 0.1 + 0.01i the first step of ω² + 1 lands near -5, where this residual is not finite:
    # the solve ends NONFINITE (measured), and that throws the error of a solve that does not
    # converge
    blowup(ω) = abs(ω) > 2 ? complex(NaN) : ω^2 + 1
    e = thrown(() -> dispersion_root(blowup, 0.1 + 0.01im))
    @test e isa ErrorException
    @test occursin(
        r"^Newton's iteration did not converge in 50 steps from ω = 0\.1 \+ 0\.01im$", e.msg)
    # a residual that is not finite at the start ends the solve NONFINITE with no step, whose
    # step norm 0 is within the step tolerance: only STALLED takes that test, so it throws
    e = thrown(() -> dispersion_root(ω -> complex(NaN), 1.0 + 0.0im))
    @test e isa ErrorException
    @test occursin(
        r"^Newton's iteration did not converge in 50 steps from ω = 1\.0 \+ 0\.0im$", e.msg)
end
