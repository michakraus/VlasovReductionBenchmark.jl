# The residual floor of the Newton solve of a reduced ImplicitMidpoint step, the measurement behind
# REDUCED_F_ABSTOL. Each reduced run integrates its model with the integrator of
# reduced_integrator, but with f_abstol = 0, max_iterations = 1000 and the round-off stop of
# GeometricSolvers (a solve ends STALLED at the first step whose rate is at least 1 after one whose
# rate is below 1), and records the residual norm at the end of every step's solve. The floor of a
# run is the largest of them. Run from the repository root:
#
#   julia --project scripts/residual_floor.jl --runs-dir <d> [--check] [--full] <group> \
#       [<first> <last>]
#
# With --check it runs run_reduced on each run instead, with the options of reduced_integrator,
# and prints its status and the number of runs of status "ok".
#
# <d> holds the 32 × 64 full-order runs; a missing one is run and written there. Each group is a
# list of jobs, and <first> <last> select the jobs of that range (the variants by k); a job
# measures one or more runs. Without --full the groups are the reduced runs of the test suite and
# of the scripts' smoke modes:
#
#   linear       POD and PSD (test/reduction.jl, test/verification/galerkin_oracles.jl, the smoke
#                mode of scripts/linear_baselines.jl)
#   autoencoder  both networks (test/verification/autoencoder_oracles.jl, the smoke mode of
#                scripts/autoencoders.jl)
#   latent       the Galerkin rows of test/latent_comparison.jl and of the smoke mode of
#                scripts/latent_dynamics.jl, linear and weight-tied
#   variants     the row "untied, two_stream_alpha0.05.h5, n = 8, seed 42" of the autoencoders'
#                smoke mode, trained on the snapshots times 1 + 1e-15 randn(Xoshiro(k)) for k in
#                <first>:<last> (k = 0 unperturbed): networks that other machines train
#
# With --full the groups are the reduced runs of the scripts' full modes on 64 × 128, and the
# full-order runs that they read; <d> then holds the 64 × 128 runs, and a missing one stops the job:
#
#   runs         the full-order runs that the other groups read, one job per run: the seven of
#                scripts/full_order.jl (jobs 1–7) and the three long runs to t = 100 of
#                scripts/latent_dynamics.jl (jobs 8–10); a stored run of this grid, amplitude
#                and end time is kept
#   linear       scripts/linear_baselines.jl: jobs 1–24 the data rows, by run (linear Landau,
#                nonlinear Landau, two-stream), method (POD, PSD) and n (4, 8, 16, 32); jobs
#                25–32 the sweep, by method and n, each with both test amplitudes
#   autoencoder  scripts/autoencoders.jl, 2000 training steps: jobs 1–72 the data rows, by run,
#                network (untied, weight-tied), n and seed (42, 43, 44); jobs 73–96 the sweep, by
#                network, n and seed, each with both test amplitudes
#   latent       the Galerkin rows of scripts/latent_dynamics.jl, each long run to t = 100 with
#                the 101 snapshots of t ≤ 50: jobs 1–12 PSD and PSD without the x-average, by run
#                (two_stream_long, two_stream_beams_long, nonlinear_landau_long) and n; jobs
#                13–48 the weight-tied network after 2000 steps, by run, n and seed
#
# The variants have no full mode; the full mode of their row is the autoencoder job 52.
#
# It prints one line per run: its kind, its label, the codes of its steps, its floor, the largest
# iteration count and the largest |q|, and at the end the largest floor of each kind. With --full
# a training that fails is a line with its status and no run.

using VlasovReductionBenchmark
using VlasovReductionBenchmark: GridCoordinates, LinearReduction, ParityCoordinates,
                                TIMESTEP, VlasovCase, read_run, reduced_integrator, run_file
using GeometricBase: integrate!, reset!
using HDF5: attrs, h5open
using LinearAlgebra: norm, qr
using Printf: @printf
using Random: Xoshiro

const V = VlasovReductionBenchmark
const NX, NV = 32, 64
const FLOOR_OPTIONS = (f_abstol = 0.0, max_iterations = 1000, roundoff = true)

# The run of `case` on 32 × 64 from `runs_dir`, run and written there where it is missing.
function smoke_run(runs_dir, case)
    path = joinpath(runs_dir, run_file(case))
    isfile(path) && return read_run(path)
    run_case(case, NX, NV; runs_dir)
    return read_run(path)
end

# Whether `runs_dir` holds the run of `case` on 64 × 128, with its amplitude and end time.
function stored_full(runs_dir, case)
    path = joinpath(runs_dir, run_file(case))
    return isfile(path) && h5open(path) do file
        a = attrs(file)
        (a["nx"], a["nv"], a["alpha"], a["tend"]) ==
        (V.FULL_MODE.grid..., case.α, case.tend)
    end
end

# The snapshots of the run of `case` on 64 × 128 from `runs_dir`, read as channel_datasets reads
# them. A missing run stops the job, so that jobs that run at once never write the same file.
function full_snapshots(runs_dir, case)
    path = joinpath(runs_dir, run_file(case))
    stored_full(runs_dir, case) ||
        error("$path is not the 64 × 128 run of $(case.name) to t = $(case.tend): " *
              "run the group runs with --full first")
    return h5open(file -> read(file, "snapshots"), path)
end

# Whether a run is the check of run_reduced, with the options of reduced_integrator, in place of
# the measurement of its floor.
const CHECK = Ref(false)

# The floor of the reduced run of `r` for `case` from `f_init`: every step to t_end, whatever its
# code, unless its state is not finite. Under `CHECK` the status of `run_reduced` instead.
function floor_run(kind, label, r, case, f_init)
    if CHECK[]
        status = run_reduced(r, case, size(f_init)..., f_init).status
        @printf("%s | %s | run_reduced: %s\n", kind, label, status)
        flush(stdout)
        return (kind = kind, floor = NaN, ok = status == "ok")
    end
    int, solstep = reduced_integrator(r, case, encode(r, f_init); FLOOR_OPTIONS...)
    nsteps = round(Int, case.tend / TIMESTEP)
    floor, iterations, qmax = 0.0, 0, 0.0
    codes = Dict{String, Int}()
    for s in 1:nsteps
        reset!(solstep, s * TIMESTEP)
        status = integrate!(solstep, int)
        all(isfinite, solstep.q) || (codes["nonfinite state"] = s; break)
        codes[string(status.code)] = get(codes, string(status.code), 0) + 1
        floor = max(floor, status.fnorm)
        iterations = max(iterations, Int(status.iterations))
        qmax = max(qmax, norm(solstep.q))
    end
    @printf("%s | %s | %d steps | %s | floor %.3e = %.2f eps | iterations ≤ %d | |q| ≤ %.2f\n",
        kind, label, nsteps, join(sort(["$k $v" for (k, v) in codes]), ", "), floor,
        floor / eps(), iterations, qmax)
    flush(stdout)
    return (kind = kind, floor = floor, ok = true)
end

f0_of(S) = background(S[:, :, 1])

# The runs of the files of DATA_RUNS.
function data_runs(runs_dir)
    runs = [smoke_run(runs_dir, case)
            for case in (linear_landau(), nonlinear_landau(), two_stream())]
    @assert Tuple(run_file(run.case) for run in runs) == V.DATA_RUNS
    return runs
end

# The snapshots of the training runs of the sweep together, their background, and the test runs.
function sweep_runs(runs_dir)
    train = [smoke_run(runs_dir, linear_landau(α)) for α in V.TRAIN_AMPLITUDES]
    tests = [smoke_run(runs_dir, linear_landau(α)) for α in V.TEST_AMPLITUDES]
    S = cat((r.snapshots for r in train)...; dims = 3)
    return S, background(train[1].snapshots[:, :, 1]), tests
end

# Each group is a list of jobs, numbered from 1 (the variants by k); a job measures one or more
# runs and returns their floors.
function linear_jobs(runs_dir)
    jobs = Function[]
    # test/reduction.jl, "Reduced run"
    push!(jobs,
        () -> begin
            short = run_case(VlasovCase("linear_landau", maxwellian, 0.01, 0.5, 5.0), NX, NV)
            S = short.snapshots
            case = VlasovCase("linear_landau", maxwellian, 0.01, 0.5, 1.0)
            [floor_run("linear", "test/reduction.jl $name n = 8", build(S, f0_of(S), 8),
                 case, S[:, :, 1])
             for (name, build) in V.LINEAR_METHODS]
        end)
    # test/verification/galerkin_oracles.jl: a full orthogonal basis, five steps
    oracle = VlasovCase("linear_landau", maxwellian, 0.01, 0.5, 0.25)
    for coordinates in (GridCoordinates(), ParityCoordinates())
        push!(jobs,
            () -> begin
                f = initial_condition(oracle, grid(oracle, NX, NV)...)
                M = NX * NV ÷ (coordinates isa GridCoordinates ? 1 : 2)
                Φ = Matrix(qr(randn(Xoshiro(42), M, M)).Q)
                basis = coordinates isa GridCoordinates ? Φ : [Φ zero(Φ); zero(Φ) Φ]
                [floor_run("linear", "galerkin oracle $(nameof(typeof(coordinates)))",
                    LinearReduction(coordinates, basis, background(f), NX, NV), oracle, f)]
            end)
    end
    # scripts/linear_baselines.jl --smoke: the data rows of each run, then the sweep
    for i in eachindex(V.DATA_RUNS)
        push!(jobs,
            () -> begin
                run = data_runs(runs_dir)[i]
                S = run.snapshots
                [floor_run("linear", "$name $(run_file(run.case)) n = $n",
                     build(S, f0_of(S), n), run.case, S[:, :, 1])
                 for (name, build) in V.LINEAR_METHODS for n in V.BASELINE_SIZES.smoke]
            end)
    end
    push!(jobs,
        () -> begin
            S, f0, tests = sweep_runs(runs_dir)
            [floor_run("linear", "$name sweep α = $(run.case.α) n = $n", build(S, f0, n),
                 run.case, run.snapshots[:, :, 1])
             for (name, build) in V.LINEAR_METHODS for n in V.BASELINE_SIZES.smoke
             for run in tests]
        end)
    return collect(enumerate(jobs))
end

function autoencoder_jobs(runs_dir)
    jobs = Function[]
    # test/verification/autoencoder_oracles.jl: both networks at n = 4 after 20 steps
    push!(jobs,
        () -> begin
            case = linear_landau()
            x, v = grid(case, NX, NV)
            S = stack(t -> maxwellian.(v') .* (1 .+ 0.05 .* cos.(0.5 .* x .- t .* v')),
                range(0, 10; length = 41))
            short = VlasovCase(case.name, case.profile, case.α, case.k, 1.0)
            [floor_run("autoencoder", "oracle $name n = 4",
                 build(S, f0_of(S), 4; seed = 42, steps = 20).reduction, short, S[:, :, 1])
             for (name, build) in V.NETWORKS]
        end)
    # scripts/autoencoders.jl --smoke: the data rows of each run and network, then the sweep
    mode = V.autoencoder_mode(true)
    for i in eachindex(V.DATA_RUNS), (name, build) in V.NETWORKS

        push!(jobs,
            () -> begin
                run = data_runs(runs_dir)[i]
                S = run.snapshots
                floors = []
                for n in mode.ns, seed in mode.seeds

                    trained = build(S, f0_of(S), n; seed, steps = mode.steps)
                    trained.training.status == "ok" || continue
                    push!(floors,
                        floor_run("autoencoder",
                            "$name $(run_file(run.case)) n = $n seed $seed",
                            trained.reduction, run.case, S[:, :, 1]))
                end
                floors
            end)
    end
    for (name, build) in V.NETWORKS
        push!(jobs,
            () -> begin
                S, f0, tests = sweep_runs(runs_dir)
                floors = []
                for n in mode.ns, seed in mode.seeds

                    trained = build(S, f0, n; seed, steps = mode.steps)
                    trained.training.status == "ok" || continue
                    for run in tests
                        push!(floors,
                            floor_run("autoencoder",
                                "$name sweep α = $(run.case.α) n = $n seed $seed",
                                trained.reduction, run.case, run.snapshots[:, :, 1]))
                    end
                end
                floors
            end)
    end
    return collect(enumerate(jobs))
end

# The cases of the Galerkin rows: test/latent_comparison.jl's two-stream run to t = 6 with 7
# training snapshots and the seeds 42 and 43 after 5 steps, and the three long runs of the smoke
# mode of scripts/latent_dynamics.jl.
function latent_cases()
    mode = latent_comparison_mode(true)
    long = [(case, mode.m_train, mode.seeds, mode.autoencoder_steps)
            for case in long_run_cases(mode.long_tend)]
    short = VlasovCase("two_stream_long", two_stream_profile, 0.05, 0.5, 6.0)
    return [(short, 7, (42, 43), 5); long]
end

function latent_jobs(runs_dir)
    jobs = map(latent_cases()) do (case, m_train, seeds, steps)
        () -> begin
            S = run_case(case, NX, NV).snapshots
            train, f0 = S[:, :, 1:m_train], f0_of(S)
            linear = (("psd", psd_reduction), ("psd_nonzero", psd_nonzero_reduction))
            floors = [floor_run("linear", "latent $name $(case.name) n = 4",
                          build(train, f0, 4), case, S[:, :, 1])
                      for (name, build) in linear]
            for seed in seeds
                trained = train_weight_tied(train, f0, 4; seed, steps)
                trained.training.status == "ok" || continue
                push!(floors,
                    floor_run("autoencoder",
                        "latent weight-tied $(case.name) n = 4 seed $seed steps $steps",
                        trained.reduction, case, S[:, :, 1]))
            end
            floors
        end
    end
    return collect(enumerate(jobs))
end

function variant_floor(runs_dir, k)
    run = smoke_run(runs_dir, two_stream())
    S0 = run.snapshots
    S = k == 0 ? copy(S0) : S0 .* (1 .+ 1e-15 .* randn(Xoshiro(k), size(S0)))
    trained = train_untied(S, f0_of(S), 8; seed = 42, steps = 100)
    return [floor_run("autoencoder", "variant $k", trained.reduction, run.case, S[:, :, 1])]
end

variant_jobs(runs_dir) = [k => () -> variant_floor(runs_dir, k) for k in 0:40]

const GROUPS = Dict("linear" => linear_jobs, "autoencoder" => autoencoder_jobs,
    "latent" => latent_jobs, "variants" => variant_jobs)

# The runs of the data rows of scripts/linear_baselines.jl and scripts/autoencoders.jl, in the
# order of DATA_RUNS.
data_cases() = (linear_landau(), nonlinear_landau(), two_stream())

# The full-order runs of the full modes, one job each; a stored 64 × 128 run is kept, so that a
# job that ran out of time can run again.
function full_runs_jobs(runs_dir)
    sweep = [linear_landau(α) for α in (V.TRAIN_AMPLITUDES..., V.TEST_AMPLITUDES...)]
    cases = [unique(run_file, [data_cases()...; sweep]);
             long_run_cases(latent_comparison_mode(false).long_tend)...]
    jobs = map(cases) do case
        () -> begin
            stored = stored_full(runs_dir, case)
            stored || run_case(case, V.FULL_MODE.grid...; runs_dir)
            println("runs | $(run_file(case)) | ", stored ? "kept" : "written")
            flush(stdout)
            []
        end
    end
    return collect(enumerate(jobs))
end

function full_linear_jobs(runs_dir)
    ns = V.BASELINE_SIZES.full
    jobs = Function[]
    for case in data_cases(), (name, build) in V.LINEAR_METHODS, n in ns
        push!(jobs,
            () -> begin
                S = full_snapshots(runs_dir, case)
                [floor_run("linear", "$name $(run_file(case)) n = $n",
                    build(S, f0_of(S), n), case, S[:, :, 1])]
            end)
    end
    for (name, build) in V.LINEAR_METHODS, n in ns

        push!(jobs,
            () -> begin
                S, f0, tests = full_sweep(runs_dir)
                r = build(S, f0, n)
                [floor_run("linear", "$name sweep α = $(case.α) n = $n", r, case, f_init)
                 for (case, f_init) in tests]
            end)
    end
    return collect(enumerate(jobs))
end

# The snapshots of the training runs of the sweep on 64 × 128 together, their background, and
# each test case with its initial state.
function full_sweep(runs_dir)
    train = [full_snapshots(runs_dir, linear_landau(α)) for α in V.TRAIN_AMPLITUDES]
    tests = [(linear_landau(α), full_snapshots(runs_dir, linear_landau(α))[:, :, 1])
             for α in V.TEST_AMPLITUDES]
    return cat(train...; dims = 3), background(train[1][:, :, 1]), tests
end

# The floors of the network `build` trained on `S` around `f0` at `n` with `seed` and `steps`,
# on each (suffix, case, f_init) of `runs`; none where the training fails.
function trained_floors(label, build, S, f0, n, seed, steps, runs)
    trained = build(S, f0, n; seed, steps)
    if trained.training.status != "ok"
        println("autoencoder | $label | training: $(trained.training.status)")
        flush(stdout)
        return []
    end
    return [floor_run("autoencoder", "$label$suffix", trained.reduction, case, f_init)
            for (suffix, case, f_init) in runs]
end

function full_autoencoder_jobs(runs_dir)
    mode = V.autoencoder_mode(false)
    jobs = Function[]
    for case in data_cases(), (name, build) in V.NETWORKS, n in mode.ns, seed in mode.seeds
        push!(jobs,
            () -> begin
                S = full_snapshots(runs_dir, case)
                trained_floors("$name $(run_file(case)) n = $n seed $seed", build, S,
                    f0_of(S), n, seed, mode.steps, [("", case, S[:, :, 1])])
            end)
    end
    for (name, build) in V.NETWORKS, n in mode.ns, seed in mode.seeds
        push!(jobs,
            () -> begin
                S, f0, tests = full_sweep(runs_dir)
                runs = [(" α = $(case.α)", case, f_init) for (case, f_init) in tests]
                trained_floors(
                    "$name sweep n = $n seed $seed", build, S, f0, n, seed, mode.steps, runs)
            end)
    end
    return collect(enumerate(jobs))
end

function full_latent_jobs(runs_dir)
    mode = latent_comparison_mode(false)
    cases = long_run_cases(mode.long_tend)
    jobs = Function[]
    linear = (("psd", psd_reduction), ("psd_nonzero", psd_nonzero_reduction))
    for case in cases, n in mode.ns

        push!(jobs,
            () -> begin
                S = full_snapshots(runs_dir, case)
                train, f0 = S[:, :, 1:(mode.m_train)], f0_of(S)
                [floor_run("linear", "latent $name $(case.name) n = $n",
                     build(train, f0, n), case, S[:, :, 1])
                 for (name, build) in linear]
            end)
    end
    for case in cases, n in mode.ns, seed in mode.seeds
        push!(jobs,
            () -> begin
                S = full_snapshots(runs_dir, case)
                trained_floors("latent weight-tied $(case.name) n = $n seed $seed",
                    train_weight_tied, S[:, :, 1:(mode.m_train)], f0_of(S), n, seed,
                    mode.autoencoder_steps, [("", case, S[:, :, 1])])
            end)
    end
    return collect(enumerate(jobs))
end

const FULL_GROUPS = Dict("runs" => full_runs_jobs, "linear" => full_linear_jobs,
    "autoencoder" => full_autoencoder_jobs, "latent" => full_latent_jobs)

const USAGE = "usage: julia --project scripts/residual_floor.jl --runs-dir <d> [--check] " *
              "[--full] (linear | autoencoder | latent | variants | runs) [<first> <last>], " *
              "variants without --full, runs with --full"

function main(args)
    length(args) ≥ 2 && args[1] == "--runs-dir" || throw(ArgumentError(USAGE))
    runs_dir, rest = args[2], args[3:end]
    CHECK[] = "--check" in rest
    groups = "--full" in rest ? FULL_GROUPS : GROUPS
    rest = filter(∉(("--check", "--full")), rest)
    length(rest) in (1, 3) && haskey(groups, rest[1]) || throw(ArgumentError(USAGE))
    mkpath(runs_dir)
    jobs = groups[rest[1]](runs_dir)
    if length(rest) == 3
        first, last = parse(Int, rest[2]), parse(Int, rest[3])
        jobs = filter(j -> first ≤ j[1] ≤ last, jobs)
    end
    floors = reduce(vcat, [job() for (_, job) in jobs]; init = [])
    for kind in unique(f.kind for f in floors)
        these = [f for f in floors if f.kind == kind]
        if CHECK[]
            @printf("%s: %d of %d runs ok\n", kind, count(f -> f.ok, these), length(these))
        else
            largest = maximum(f.floor for f in these)
            @printf("largest floor, %s: %.3e = %.2f eps\n", kind, largest, largest / eps())
        end
    end
    return floors
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
