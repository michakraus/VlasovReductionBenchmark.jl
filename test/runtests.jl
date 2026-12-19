using SafeTestsets

const GROUPS = isempty(ARGS) ? ["core", "slow", "channels"] : ARGS

if "core" in GROUPS
    @safetestset "Aqua" include("quality/aqua.jl")
    @safetestset "ExplicitImports" include("quality/explicit_imports.jl")
    @safetestset "Dispersion relations" include("dispersion.jl")
    @safetestset "Newton solve of dispersion_root" include("verification/dispersion_newton.jl")
    @safetestset "Full-order runs" include("full_order.jl")
    @safetestset "Parity split" include("parity.jl")
    @safetestset "Metrics" include("metrics.jl")
    @safetestset "POD and PSD reduction" include("reduction.jl")
    @safetestset "Autoencoders" include("autoencoders.jl")
    @safetestset "DLRA solver" include("dlra.jl")
    @safetestset "Particle half" include("particles.jl")
    @safetestset "Verdict" include("verdict.jl")
    @safetestset "Reconstruction probes" include("reconstruction.jl")
    @safetestset "Input channels" include("channels.jl")
    @safetestset "Latent dynamics" include("latent_dynamics.jl")
    @safetestset "Dual PSD" include("dual_psd.jl")
    @safetestset "Latent-dynamics comparison" include("latent_comparison.jl")
end

if "slow" in GROUPS
    @safetestset "Full-order script, full mode" include("integration/full_order_script.jl")
    @safetestset "Galerkin oracles" include("verification/galerkin_oracles.jl")
    @safetestset "Linear baselines script, smoke mode" include("integration/linear_baselines_script.jl")
    @safetestset "Autoencoder oracles" include("verification/autoencoder_oracles.jl")
    @safetestset "Autoencoders script, smoke mode" include("integration/autoencoders_script.jl")
    @safetestset "DLRA script, smoke and full mode" include("integration/dlra_script.jl")
    @safetestset "Particle script, smoke mode" include("integration/particles_smoke.jl")
    @safetestset "Reconstruction script, smoke mode" include("integration/reconstruction_script.jl")
    @safetestset "Latent-dynamics script, smoke mode" include("integration/latent_dynamics_script.jl")
end

if "channels" in GROUPS
    @safetestset "Channel oracles" include("verification/channel_oracles.jl")
    @safetestset "Channels script, smoke mode" include("integration/channels_script.jl")
end
