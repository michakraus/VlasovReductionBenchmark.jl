# Changelog

All notable changes to VlasovReductionBenchmark.jl are recorded here. Nothing here is registered,
so `[Unreleased]` has no target version.

## [Unreleased]

### New Features

- The project, its tests (Aqua and ExplicitImports in the suite) and the shared git hooks and CI.
  VlasovMethods 0.6 comes from the General registry; it binds ReducedComplexityModeling 0.6 and
  ReducedBasisMethods 0.5, GeometricIntegrators 0.21 and PoissonSolvers 0.12.
- The three test cases on the grid $x \in [0, 4\pi)$, $v \in [-6, 6]$: linear Landau damping
  (`linear_landau`, $\alpha = 0.01$, $t \le 40$), nonlinear Landau damping (`nonlinear_landau`,
  $\alpha = 0.5$, $t \le 60$) and the two-stream instability (`two_stream`, $\alpha = 0.05$,
  $t \le 60$), with `vlasov_model` to build VlasovMethods' grid model of each on a given grid.
- The oracle of the linear rates: the roots of the dielectric function of the Maxwellian
  (`landau_root`, through the plasma dispersion function on the Landau contour) and of the
  two-stream profile (`two_stream_root`, through the plasma dispersion function or by quadrature
  over the real line).
- `scripts/full_order.jl --runs-dir <d> --results-dir <r> [--smoke]`: the full-order data on
  $64 \times 128$ (smoke: $32 \times 64$), one HDF5 file per run, with the snapshots every 0.5,
  the field energy and $|E_1|$ every step, the drifts of the mass, the energy, the $L^2$ norm and
  the entropy, and the train/test label of the amplitude sweep. The script asserts the mass to
  $10^{-12}$ and the energy to $10^{-4}$ relative in every run, checks the fitted rates of linear
  Landau damping and of the two-stream instability against the oracle, and writes the cost per
  step, measured in a fresh process, to `<r>/full_order_cost.toml`. The test suite runs its smoke
  mode, and its full mode in the `slow` group.
- The velocity-parity split (`parity_split`, `parity_join`): the fluctuation $f - f_0$ around the
  spatial average $f_0(v)$ (`background`) as the canonical vector $(q, p)$, the odd and the even
  part in $v$ on the nodes with $v > 0$.
- The linear baselines: POD-Galerkin in grid coordinates (`pod_reduction`, ReducedBasisMethods'
  `PODSVD`) and the cotangent-lift PSD-Galerkin in parity coordinates (`psd_reduction`,
  `CotangentLiftSVD` on the stacked parity snapshots), each reducing VlasovMethods' Arakawa
  vector field around $f_0$ and integrated with `ImplicitMidpoint` (`run_reduced`). A run whose
  Newton solve does not converge, or whose state is not finite, stops with its status. With a
  full orthogonal basis both reproduce a full-order `ImplicitMidpoint` run to $10^{-10}$; the
  `slow` group checks this on $32 \times 64$.
- The metrics of a reduced run (`trajectory_metrics`, `fitted_rate`): the relative $L^2$ error at
  each snapshot and its maximum, the fitted damping or growth rate, and the drifts of the
  discrete energy, of the $L^1$ and $L^2$ norms and of the entropy, with the count of nodes where
  $f \le 0$. Each error is relative to $f$ and also relative to the fluctuation $f - f_0$: where
  the fluctuation is small against $f$, only the second shows that a reduced model lost it.
- `scripts/linear_baselines.jl --runs-dir <d> --results-dir <r> [--smoke]`: POD and PSD at
  $n \in \{4, 8, 16, 32\}$ (smoke: $\{4, 8\}$) on the three data runs of `scripts/full_order.jl`
  and on the amplitude sweep, one row each in `<r>/linear_baselines.csv`, with every error both
  relative to $f$ and relative to the fluctuation (`max_l2_error_fluct`, `l2_error_fluct`). It
  asserts that the POD projection error of the fluctuation snapshots does not rise with $n$ and is
  at most the PSD error, and it records the
  online cost per reduced step, measured in a fresh process, as a ratio to the full-order cost.
  A Landau fit that finds too few maxima in a reduced run leaves the rate empty, with the reason
  in the row's `rate_status`. The test suite runs its smoke mode in the `slow` group.
- ReducedBasisMethods, ReducedComplexityModeling (for `ParameterSpace`), GeometricEquations (for
  the vector field of VlasovMethods' integrator) and GeometricSolvers (for the status of a step
  and the Newton solve of `dispersion_root`) are direct dependencies.
- The two symplectic autoencoders (`train_untied`, `train_weight_tied`): GeometricMachineLearning's
  untied `SymplecticAutoencoder(128, n)` on the 128 leading coordinates of the PSD basis, and a
  `MultiModalSymplecticAutoencoder` with one grid modality, `BilinearStiefelLayer(nx, nv, m_x,
  m_v)` with $m_x m_v = n$ and the weight-tied core
  `LeftInverseSymplecticAutoencoder(2n, n; n_ambient_layers = 0)`, started from the layer's
  `solve!` and from `PSDArch(2n, n)` `solve!` for the core's lift. Both map a grid state to $z$
  and back through `encode` and `decode` (`AutoencoderReduction`), so the metrics of the linear
  baselines apply unchanged. Each trains with `CompositeMethod(; manifold =
  FactoredStiefelAdam(), array = Adam())` at step size $10^{-3}$ on the Charbonnier relative
  reconstruction loss; a loss that becomes non-finite ends the training with its step.
- The manifold Galerkin projection $\dot z = (\nabla\Psi)^{+} F(f_0 + \Psi(z))$ of VlasovMethods'
  vector field through the decoder $\Psi$ (`ManifoldGalerkinField`), a least-squares solve
  against the decoder's Jacobian from ForwardDiff (`decoder_jacobian`), integrated with
  `ImplicitMidpoint`. A Jacobian of numerical rank below $n$ ends the run with the status
  `failed at step <s>: rank-deficient decoder`; a Jacobian with a value that is not finite is
  left to the step's solve, and the run ends with the status `failed at step <s>`.
- `canonical_flow_comparison`: the cosine and the norm ratio between the canonical flow of the
  discrete energy in parity coordinates and VlasovMethods' vector field, the record that the
  parity split is not canonical for Vlasov–Poisson.
- `scripts/autoencoders.jl --runs-dir <d> --results-dir <r> [--smoke]`: both networks at
  $n \in \{4, 8, 16, 32\}$ with seeds 42, 43 and 44 and 2000 training steps (smoke: $\{4, 8\}$,
  seed 42, 100 steps) on the three data runs and on the amplitude sweep, one row each in
  `<r>/autoencoders.csv` with every metric of the linear baselines, the loss before and after
  training and the training time; the online cost per reduced step, measured in a fresh process,
  in `<r>/autoencoders_cost.toml`; and the energy comparison of the linear Landau run at $t = 0$ in
  `<r>/autoencoders_hamiltonian.toml`. A training whose last loss is not below its first is a
  row with the status `failed: the loss did not fall (<first> → <last>)`, and the script goes on
  and counts it. The test
  suite runs its smoke mode in the `slow` group. GeometricMachineLearning 0.10 comes from the
  General registry; GeometricOptimizers, ForwardDiff and Zygote are direct dependencies.
- DLRA runs (`run_dlra`) on VlasovMethods 0.6: the factored state $X S V^{\mathsf T}$ of
  VlasovMethods' `LowRankDistribution`, from its factorisation of the initial condition at rank $r$
  with no fixed modes, stepped by its `AugmentedBUG()` (the rank-adaptive BUG of Ceruti, Kusch and
  Lubich, truncated back to rank $r$) with an RK4 step per substep, on the Arakawa grid and the
  Poisson solve of the full-order runs, at their time step 0.05. The full-order runs check it: at
  full rank in $x$ a DLRA run agrees with the full-order run to $10^{-10}$ over 20 steps
  (`full_rank_agreement`), and the full-order run and the DLRA run of rank 16 meet the 2 % rate
  check of linear Landau damping on $64 \times 128$.
- `scripts/dlra.jl --runs-dir <d> --results-dir <r> [--smoke]`: the DLRA runs at
  $r \in \{4, 8, 16, 32\}$ (smoke: $\{4, 8\}$) on the three data runs and the two test amplitudes
  of the sweep, after the checks of the DLRA runs, one row each in `<r>/dlra.csv` with the metrics
  of the linear baselines, the drift of the mass, the state size $r(N_x + N_v) + r^2$, and the
  online cost per step, measured in a fresh process, as a ratio to the cost of a full-order step
  of the same length. A run that blows up is a row with its status. The test suite runs the
  checks of the DLRA runs in the `core` group, and the smoke and the full mode of the script in
  the `slow` group.
- Random is a direct dependency, for the seeded `Xoshiro` draws of the particles and of the
  network parameters, and for the `seed!` of the default RNG that shuffles the minibatches of the
  latent dynamics.
- `scripts/particles.jl --runs-dir <d> --results-dir <r> [--smoke]`: a PIC run of nonlinear Landau
  damping ($\alpha = 0.5$, $k = 0.5$) with VlasovMethods' `SplittingMethod` on a periodic cubic
  B-spline potential with 32 cells. It draws 4096 particles (smoke: 512) by inverse-CDF sampling
  with `Xoshiro(42)` and steps them with $\Delta t = 0.05$ over $[0, 40]$ (smoke: $[0, 10]$). It
  writes the wrapped positions and velocities every 0.5, the weights, $|E_1|$ at every step,
  and the drifts of the energy and the momentum to `<d>/particles_nonlinear_landau.h5`. It asserts
  the energy to $10^{-3}$ relative and prints the momentum drift without asserting it.
- `<r>/particle_pod_modes.csv` gives the POD modes reaching 99 % and 99.99 % of the snapshot
  energy, for the labelled and the position-sorted snapshots of all particles.
  `<r>/particle_frontends.csv` gives the relative reconstruction error of
  `SymmetricSymplecticAutoencoder` with the `:sort`, `:slot` and `:pairwise` frontends, beside
  POD with $n$ modes of the same particles, sorted in each snapshot (`pod`) and with their labels
  (`pod_labelled`). `--labelled-pod` writes the `pod_labelled` rows into an existing
  `particle_frontends.csv` from the stored run, with no training. The frontends train on the
  256 particles of smallest initial position (smoke: 64) at $n \in \{4, 8, 16, 32\}$
  (smoke: $\{4, 8\}$), for 2000 steps (smoke: 100) at seeds 42, 43 and 44 (smoke: 42), with
  a Charbonnier relative loss, `FactoredStiefelAdam`/`Adam` at step size $10^{-3}$. A run
  whose loss or gradient is not finite is marked `failed at step <s>`, and the script prints the
  count of such runs. `<r>/particle_cost.toml` gives the wall time per PIC step of a `run!` of
  100 steps in a fresh process, with the HDF5 write of each step included. The test suite runs
  the smoke mode of the script in the `slow` group; the full mode is a script run, outside the
  suite.
- `<r>/dlra.csv` has the columns `full_rank_l2_error_max` and `max_l2_error_fluct_full_rank`,
  against the reference of the row, which is the full-order run itself: the first is `0.0`, and
  the second, the largest error of the DLRA run of rank $r$ relative to the fluctuation, equals
  `max_l2_error_fluct`. The DLRA runs and the full-order runs share one discretisation, so the
  error against the full-order run is the error of the rank alone.
- Every value of `<r>/dlra.csv` and `<r>/dlra_cost.toml` changes against the verdict's DLRA
  inputs, `results/verdict-9e104ec/dlra.csv`, which the benchmark's own augmented BUG wrote on
  $64 \times 128$. The solver is VlasovMethods' `AugmentedBUG()`; the discretisation is the
  Arakawa grid of the full-order runs, in place of the spectral derivative in $x$ and centred
  differences in $v$; the step is 0.05, in place of 0.025; and the reference is the full-order
  run, in place of the full-rank run of the old discretisation, so `full_rank_l2_error_max`
  becomes `0.0` and `max_l2_error_fluct_full_rank` equals `max_l2_error_fluct`. At $r = 16$ the
  verdict's DLRA error, `max_l2_error_fluct_full_rank`, goes from $2.131 \times 10^{-4}$ to
  $1.177 \times 10^{-3}$ in linear Landau damping, from 0.2469 to 0.2175 in nonlinear Landau
  damping, from 0.6182 to 0.5877 in the two-stream instability, and in the sweep from
  $2.144 \times 10^{-4}$ to $1.277 \times 10^{-3}$ at $\alpha = 0.015$ and from
  $2.178 \times 10^{-4}$ to $1.263 \times 10^{-3}$ at $\alpha = 0.03$; the rate of linear Landau
  damping at $r = 16$ goes from −0.1544 to −0.1551. All 20 rows of the new run have the status
  `ok`. The verdict page regenerated with the new `dlra.csv`: the answer stays No.
- `scripts/verdict.jl --results-dir <r>... --out <file>`: one Markdown page from the result files
  of the full modes of the other scripts, which names each input file and the commit in the path
  of its directory. For each case (the three data cases and the sweep) and each criterion (the
  error relative to the fluctuation, the rate, the drifts of the energy and of the $L^1$, $L^2$
  and entropy Casimirs, the out-of-sample error and the online cost per unit of simulated time)
  it gives, at each $n$, POD, PSD, DLRA (by `max_l2_error_fluct_full_rank`, its error against the
  full-rank run of its own discretisation, which is the full-order run) and the median and range
  over the seeds of each autoencoder, the best baseline, and whether each autoencoder is
  better; an autoencoder beats the best baseline when it is better at three of the four $n$. A
  row whose status is not `ok` enters no median and is listed. The page also gives the particle
  half, the findings of the runs, and as its last line whether part G of the plan goes on: yes
  when an autoencoder beats the best baseline on the error criterion in a case and meets both the
  rate bound and the compression bound. A missing input file stops the script with its name.
- `scripts/reconstruction.jl --runs-dir <d> --results-dir <r> [--smoke]`: the reconstruction
  error of POD, PSD, the untied and the weight-tied network and the rank-$r$ truncated SVD of each
  test snapshot, with no reduced dynamics, on five datasets: the passive advection of a Gaussian
  bump (`advection_snapshots`, from the closed form `advection_profile`) over half and over one
  recurrence time $2\pi / (k\, \Delta v)$ of the grid (`advection_times`), and the long runs of
  `long_run_cases` to $t = 100$ (smoke: 40), the two-stream instability with the $v^2$ profile and
  with two beams (`two_stream_beams_profile`, thermal width 0.5 at $v = \pm 1.5$) and nonlinear
  Landau damping, checked as the full-order runs are and written to `<d>`. Each dataset is
  measured in sample and in extrapolation in time (`time_split`: train on $t \le T/2$) at
  $n \in \{4, 8, 16, 32\}$ (smoke: $\{4, 8\}$), the untied network with seeds 42, 43 and 44 and the
  weight-tied network with seed 42 (smoke: seed 42), for 2000 training steps (smoke: 100). The
  script writes one row per dataset, split, method, $n$ and seed with the aggregate and the
  per-snapshot errors to `<r>/reconstruction.csv`, the singular values of each dataset and its
  mode counts at 99 % and 99.99 % of $\sum \sigma_i^2$ to `<r>/singular_values.csv`, and the
  medians, the ranges over the seeds and the mode counts to `<r>/reconstruction.md`. A test
  snapshot with no fluctuation stops the script with its dataset and index. The test suite runs
  its checks in the `core` group and its smoke mode in the `slow` group; the full mode is a script
  run, outside the suite.
- `scripts/channels.jl --runs-dir <d> --results-dir <r> [--smoke]`: the reconstruction error of
  the weight-tied multi-modal network through its input channels, in sample, on the five datasets
  of the reconstruction probes, whose long runs it reads from `<d>` where a file there holds the
  same grid, amplitude and end time, and otherwise runs and writes there. For every split
  $m_x m_v = n$ of the grid channel (`grid_splits`, 18 at $n \in \{4, 8, 16, 32\}$; smoke: 7 at
  $\{4, 8\}$) it writes the error of
  the Tucker frontend and its inverse, the Stage I error of the untrained network
  (`channel_network`, the setup of `weight_tied_network` at any split), and the error after 2000
  training steps (smoke: 100) at the split of `PARITY_MODES` and at the split of the smallest
  Stage I error, to `<r>/channel_splits.csv`. The DLRA channel, a `LowRankStiefelLayer` with the
  bases of the trained grid network copied in (`dlra_network`), encodes the truncated SVD of each
  snapshot at the input ranks 4, 8 and 16 (smoke: 4) into the same core; its errors against the
  fluctuation and against its input go to `<r>/channel_dlra.csv`, with the decode rank. A network
  with both channels, its DLRA bases from the Tucker `solve!` on the dense rank-8 states (smoke:
  rank 4), trains on the sum of the two `CharbonnierRelativeLoss` terms (`joint_loss`); the errors
  of each channel and of both translations go to `<r>/channel_joint.csv`. Every error is the
  aggregate and the largest per-snapshot relative error, and `<r>/channels.md` tabulates them. A
  snapshot with no fluctuation stops the script with its dataset and index
  (`channel_fluctuations`). The checks without training run in the `core` group, the checks of
  the rows and the smoke mode in the `channels` group; the full mode is a script run, outside the
  suite.
- The two-channel network of `scripts/channels.jl` also trains its translations: for each dataset
  and $n$, `<r>/channel_joint.csv` holds a row with `cross = false`, trained on `joint_loss` as
  before, and one with `cross = true`, trained with the same seed and steps on `joint_loss` plus
  `cross_loss`, the two `CrossModalLoss` terms `(:grid, :dlra)` and `(:dlra, :grid)` with both
  weights $1/\|G\|_F^2$, so that each cross term is a squared relative error (40 joint rows in
  full mode; smoke: 20). The page's table of the two-channel network gains the column `cross`.
  The by-value check of the `cross = true` row trains its reference on GeometricMachineLearning's
  losses, not on `joint_loss`, so it also catches a wrong joint loss (closes K27).
- The latent dynamics of a reduction: `latent_snapshots` encodes the snapshots of a run as its
  latent trajectory, and `qp_split` splits a trajectory $[q; p]$, `q` first, as the PSD
  reductions and the weight-tied network write it. `train_latent_sympnet` trains a
  GeometricMachineLearning `GSympNet` of 4 layers and upscaling $2n$ on the one-step pairs of
  the first `m_train` latent snapshots, with Adam and `Batch(32)`; the same seed gives the same
  network and loss history, and the global random number generator keeps its state.
  `latent_rollout` rolls a network out from a latent vector, and `latent_run` decodes the rollout
  from the first snapshot and returns its errors relative to the fluctuation, as the root mean
  square over the training snapshots and over the rest, the drifts of the energy, $L^1$, $L^2$
  and mass on the grid of the case, and the status `"diverged"` with the first non-finite column
  for a rollout that leaves the finite numbers. The tests run in the `core` group.
- Dual PSD, a linear reduction whose latent coordinates are canonical for the Vlasov bracket
  linearised at the background, and its matched control. `psd_nonzero_reduction` is PSD on the
  parity snapshots with their x-average removed, so its basis holds no $k = 0$ content.
  `latent_pairing(r, k)` is the matrix of the discrete linearised pairing
  $-h_x h_v \sum f_0' (D_x m) m'$ of the latent coordinate functionals of a parity reduction, with
  the spectral $D_x$ and a second-order $f_0'$. `dual_psd_reduction(S, f0, n, k)` returns a
  `DualReduction`: PSD without the x-average with its odd (`q`) latent block mapped by the inverse
  of the odd–even block of that pairing, so that its pairing is $[0\; I; -I\; 0]$; its even (`p`)
  block and its reconstruction are those of PSD without the x-average. `pairing_condition` gives
  the condition number of the odd–even block. A block of round-off, whose 2-norm is at most
  $10^{-10}$ times a scale of the pairing (as for a basis whose modes all hold $\cos(kx)$ and none
  $\sin(kx)$), and a block whose condition number exceeds $1/(100\,\varepsilon)$ are an
  `ArgumentError`. The odd–even block of a PSD basis is antisymmetric, so it is singular for
  every $n$ with an odd $n/2$. A column of the basis of `psd_nonzero_reduction` with an
  x-average above $10^{-12}$ in a velocity row, as when $n/2$ exceeds the rank of the snapshots
  without their x-average, is an `ArgumentError` too.
- `scripts/latent_dynamics.jl --runs-dir <d> --results-dir <r> [--smoke]`: the latent dynamics
  of PSD, PSD without the x-average, dual PSD and the weight-tied network on the three long runs
  to $t = 100$, at $n \in \{4, 8, 16, 32\}$ (smoke: $t = 40$, $n = 4$). Each reduction is built
  on the snapshots with $t \le 50$ only (`latent_comparison_mode` gives `m_train = 101`; smoke:
  41), and each is advanced by a G-SympNet per seed (42, 43, 44; 2000 epochs; smoke: seed 42,
  20 epochs) and, except dual PSD, whose subspace is that of PSD without the x-average, by its
  Galerkin model. `latent_comparison_rows` returns one row per run, $n$, reduction, dynamics and
  seed, with the errors in sample and in extrapolation, the drifts of the energy, $L^1$, $L^2$
  and mass, the `pairing_condition` of dual PSD, the `k0_fraction` of the training fluctuations,
  the offline time and the SympNet losses; it reads a long run from `<d>` only where the file's
  grid, amplitude and end time match. A dual PSD whose pairing block `dual_psd_reduction` rejects
  as singular or round-off is a row of status `singular` with the condition number of that
  block; any other error of the build of dual PSD stops the script. A `DualReduction` gives the
  `nx`, `nv` and `f0` of its PSD reduction without the x-average as properties, which
  `latent_run` reads. `write_latent_page` writes `<r>/latent_dynamics.md`, per run the medians
  over the seeds and the counts of diverged, failed and singular rows, where a failed row is one
  whose status starts with `failed`: a Galerkin run or a weight-tied training that failed. The
  checks run in the `core` group, the smoke mode in the `slow` group; the full mode is a script
  run, outside the suite.

### Changed

- The project moves to GeometricIntegratorsBase 0.8 and GeometricSolvers, and drops
  SimpleSolvers. The floors are Julia 1.13, GeometricIntegratorsBase 0.8, GeometricIntegrators
  0.21, VlasovMethods 0.6 and GeometricSolvers 0.1.8, with the floors that VlasovMethods 0.6.0
  and GeometricSolvers 0.1.8 need: GeometricBase 0.15.7, GeometricEquations 0.21.9,
  ReducedComplexityModeling 0.6.1, PoissonSolvers 0.12, SpecialFunctions 2.2, ParticleMethods
  0.3 and ForwardDiff 1.4; Zygote 0.7.7 is the first 0.7 that loads on Julia 1.13. Every direct
  dependency resolves at its floor together.
- `run_pic` reads the states of its run from the `ParticleTrajectory` of ParticleMethods, which
  VlasovMethods 0.6 writes in place of the dataset `z`; ParticleMethods is a direct dependency.
  The run returns the same arrays as before, of the same sizes and times; the states differ by
  round-off, at most `1.4e-14` in the positions of a run of 512 particles up to `t = 1`.
- A step of `run_reduced`, of a linear and of an autoencoder reduction, is converged exactly when
  the GeometricSolvers status that `integrate!` returns for it has the code `SUCCESS`. A step
  that ends `MAXITERS`, `STALLED`, `LINESEARCH_FAILED`, `NONFINITE`, `SINGULAR` or `NOBRACKET`
  ends the run with the status `"failed at step <s>"`, as GeometricIntegratorsBase counts it a
  failed step. Before, the run asked SimpleSolvers' `isconverged` of the solver state, and caught
  its `NonlinearSolverException`, which GeometricIntegratorsBase 0.8 no longer throws. The
  autoencoder's run still catches a `RankDeficientDecoder`, and any other exception of a step
  propagates.
- The Newton solve of a reduced step, of a linear and of an autoencoder reduction, stops at the
  residual norm `REDUCED_F_ABSTOL = 3e-11`, which `reduced_integrator` passes in place of the
  default of GeometricIntegratorsBase, `max(8, solversize) * eps()`; `f_reltol = 0` and the other
  defaults stay. The residual of a step stops at a round-off floor that grows with the reduced
  state `|q|`, and crosses 8 eps: the autoencoder row "untied, `two_stream_alpha0.05.h5`, n = 8,
  seed 42" of the smoke mode of `scripts/autoencoders.jl` failed on three CI jobs, and with
  `MAXITERS` at a residual of 1.0 to 1.5 times 8 eps in 12 of 41 networks trained on snapshots
  perturbed by 1e-15. `scripts/residual_floor.jl` measures the floor with `f_abstol = 0` over
  every reduced run of the test suite and of the scripts' smoke modes and over those 41 networks:
  at most `7.0e-14` (315 eps) for the linear reductions and `2.3e-14` (103 eps) for the
  autoencoders. With `--full` it measures every reduced run of the scripts' full modes on
  $64 \times 128$, at every n and seed: at most `2.266e-12` for the linear reductions (PSD
  without the x-average on `two_stream_long`, n = 32, `|q| ≤ 185`) and `1.162e-12` for the
  autoencoders (weight-tied, `two_stream_alpha0.05.h5`, n = 32, seed 44, `|q| ≤ 136`). The
  tolerance is 10 times the largest floor, rounded up: `1e-12` from the smoke modes alone, and
  `3e-11` with the full modes.
  `reduced_integrator` passes its keyword arguments to `GeometricIntegrator`, after
  `f_abstol`, which they override.
- `dispersion_root` solves with GeometricSolvers' `Newton` on the complex number, with the
  central-difference derivative, the step tolerance `tol · max(1, |ω|)`, no residual tolerance
  and at most `maxiter` steps. Its signature and its error message do not change; its roots
  differ by round-off, at most `3.0e-15` in `landau_root(0.5)`, and `two_stream_root(0.5)` does
  not change. It returns the root on `SUCCESS`, and on `STALLED` where the last step is within
  the step tolerance, as at a double root, where the iteration converges only linearly and the
  step test holds before the rate test; any other status throws that error.

### Bug Fixes

- The `[compat]` entry of VlasovMethods is `"0.6"`. With `"0.3"`, a fresh `Pkg.instantiate()`
  failed with an empty intersection. A 0.3 cannot resolve at all: the only registered one, 0.3.0,
  binds ReducedComplexityModeling 0.1.
- GeometricMachineLearning comes from the General registry, with no `[sources]` entry. Its bound
  is `"0.10"`, the first line that binds ReducedComplexityModeling 0.6, as VlasovMethods 0.6 does;
  0.10 requires GeometricOptimizers 0.10, which is the floor of GeometricOptimizers.

### Tests

- CI runs the tests as the groups `core`, `slow` and `channels`, one job each, listed in
  `test/ci-groups.toml`. The channel oracles and the smoke mode of `scripts/channels.jl` run in
  their own group `channels`, so that no group job runs much longer than an hour.
  `Pkg.test()` still runs all three groups, and the section *Tests* of the README names the new
  group. `.github/workflows/CI.yml`, `codecov.yml` and the git hooks in `.githooks/` follow the
  Harness template, which runs one CI job per group and checks the group files.
- **Test allocation checks take the minimum of five warm readings through `min_allocated`.**
  `test/helpers/allocations.jl` defines `min_allocated([n = 5,] f, args...; kw...)`, and
  `test/reduction.jl` delegates its `allocations` barrier to `min_allocated` under the existing
  `check_bounds != 1` guard alongside unit tests for the helper. Tests only: no source file
  changes.
