"""
    VlasovReductionBenchmark

The 1D1V Vlasov–Poisson benchmark of reduced models: the test cases, the full-order runs of
VlasovMethods' grid scheme that produce their data, the dispersion-relation oracle of their
linear rates, and the POD and PSD Galerkin baselines with their metrics.
It also holds the two symplectic autoencoders and their manifold Galerkin models.

The particle half: a PIC run of nonlinear Landau damping, the POD mode counts of its labelled
and sorted snapshots, and the particle frontends of GeometricMachineLearning's
`SymmetricSymplecticAutoencoder` trained on them.

The verdict: one Markdown page, written from the result files of all of these runs.

The reconstruction probes: the reconstruction error of each reduction, with no reduced
dynamics, on long runs and on the passive advection of a bump, in sample and in extrapolation
in time.

The input channels: the reconstruction error of the multi-modal network through its grid
channel at every split of its modes, through its DLRA channel, and through both at once.

The latent dynamics: a G-SympNet trained on the latent trajectory of a reduction and rolled out
over the whole run, with its errors in sample and in extrapolation and the drifts of its
invariants.

The latent-dynamics comparison: PSD, PSD without the x-average, dual PSD and the weight-tied
network on the long runs, each with a SympNet and, except dual PSD, with its Galerkin model, as
one CSV file and one page.
"""
module VlasovReductionBenchmark

using ForwardDiff: ForwardDiff
using GeometricBase: initialstate, integrate!, reset!
using GeometricEquations: ODEProblem, functions, parameters
using GeometricIntegrators: ImplicitMidpoint, RK4
using GeometricIntegratorsBase: GeometricIntegrator, solutionstep
using GeometricMachineLearning: GeometricMachineLearning, Batch, BilinearStiefelLayer, CPU,
                                CharbonnierRelativeLoss, DataLoader, GSympNet,
                                LeftInverseSymplecticAutoencoder, LowRankStiefelLayer,
                                MultiModalSymplecticAutoencoder, NeuralNetwork, PSDArch,
                                SymmetricSymplecticAutoencoder, SymplecticAutoencoder,
                                assign_q_and_p, train!
using GeometricOptimizers: Adam, CompositeMethod, FactoredStiefelAdam, TrainingOptimizer,
                           optimization_step!, solve!
using GeometricSolvers: Newton, NonlinearProblem, STALLED, SUCCESS, solve
using HDF5: attrs, h5open
using LinearAlgebra: Diagonal, I, cond, dot, mul!, norm, opnorm, qr, svd, svdvals
using ParticleMethods: ParticleTrajectory
using PoissonSolvers: FFTWBasis, Potential
using PoissonSolvers: PeriodicBasisSpline
using Printf: @printf, @sprintf
using QuadGK: quadgk
using Random: Xoshiro, default_rng, seed!
using ReducedBasisMethods: CotangentLiftSVD, PODSVD, ReducedBasis
using ReducedComplexityModeling: Parameter, ParameterSpace
using Serialization: deserialize, serialize
using SpecialFunctions: erfcx
using TOML: TOML
using VlasovMethods: VlasovMethods, GridDistribution, VlasovPoisson
using VlasovMethods: ParticleDistribution, SplittingMethod, run!
using VlasovMethods: AugmentedBUG, LowRankDistribution, lowrank_step!
using Zygote: Zygote

"The velocity interval ``[v_a, v_b]`` of every grid."
const VDOMAIN = (-6.0, 6.0)

"The default step size of every network training run."
const TRAINING_STEP_SIZE = 1e-3

include("initial_conditions.jl")
include("dispersion.jl")
include("full_order.jl")
include("parity.jl")
include("metrics.jl")
include("reduction.jl")
include("linear_baselines.jl")
include("autoencoders.jl")
include("dlra.jl")
include("particles.jl")
include("verdict.jl")
include("reconstruction.jl")
include("channels.jl")
include("latent_dynamics.jl")
include("dual_psd.jl")
include("latent_comparison.jl")

export VlasovCase, grid, initial_condition, linear_landau, maxwellian, nonlinear_landau,
       two_stream, two_stream_profile, vlasov_model
export dielectric_maxwellian, dielectric_quadrature, dielectric_two_stream, dispersion_root,
       landau_root, plasma_dispersion, two_stream_derivative, two_stream_root
export check_rate, growth_rate_fit, landau_rate_fit, run_case, run_full_order, write_run
export background, parity_join, parity_snapshots, parity_split
export fitted_rate, l1_norm, max_drift, relative_l2_errors, trajectory_metrics
export check_pod_optimality, checked_projection_errors, decode, encode, full_order_field,
       galerkin_field, pod_reduction, psd_basis, psd_reduction, relative_projection_error,
       run_reduced
export run_linear_baselines
export AutoencoderReduction, ManifoldGalerkinField, canonical_flow_comparison,
       decoder_jacobian, run_autoencoders, train_untied, train_weight_tied
export dlra_state_size, full_rank_agreement, run_dlra, run_dlra_benchmark
export pod_error, pod_modes, run_particles, run_pic, sample_particles, sorted_snapshots,
       train_frontend, write_particle_run
export write_verdict
export advection_profile, advection_snapshots, advection_times, long_run_cases,
       run_reconstruction, time_split, two_stream_beams_profile
export run_channels
export latent_rollout, latent_run, latent_snapshots, qp_split, train_latent_sympnet
export DualReduction, dual_psd_reduction, latent_pairing, pairing_condition,
       psd_nonzero_reduction
export latent_comparison_mode, latent_comparison_rows, write_latent_page

end
