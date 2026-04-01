
"""
    WorkingMemoryFluctuations(subject_indices, y, cos_t, sin_t, A, B, C, Z)


Hierarchical Beta-regression cosinor model for within-person fluctuations in a
bounded response (e.g., working-memory accuracy ∈ (0,1)). The model captures:

1. **Mean level (on logit scale)** with subject-specific random intercepts and optional
   time-stable covariates `A`.
2. **Precision (via Beta concentration)** with subject-specific random intercepts and optional
   time-stable covariates `B`.
3. **Circadian modulation (cosinor)** with subject-specific amplitudes for
   cosine (`α`) and sine (`δ`) components and optional time-stable covariates `C`.
4. **Time-varying covariates** `Z` that shift the logit-mean per observation.
5. **Beta likelihood** with fused log-likelihood evaluation for numerical efficiency.

# Arguments

- `subject_indices::AbstractVector{<:Int}`  
  1-based subject index for each observation (`length(subject_indices) == length(y)`).
  `maximum(subject_indices)` gives the number of subjects.

- `y::AbstractVector{<:Real}`  
  Responses in `(0, 1)`.

- `cos_t::AbstractVector{<:Real}`
  Precomputed cos at each observation time for cosinor modulation. Same length as `y`.

- `sin_t::AbstractVector{<:Real}`
  Precomputed sin at each observation time for cosinor modulation. Same length as `y`.

- `A::AbstractMatrix{<:Real}`  
  Subject-level, time-stable covariates for the **mean level** (logit scale).
  Shape: `n_subjects × p_B`. If `p_B == 0`, the model omits these fixed effects.

- `B::AbstractMatrix{<:Real}`  
  Subject-level, time-stable covariates for the **precision** (log scale).
  Shape: `n_subjects × p_A`. If `p_A == 0`, the model omits these fixed effects.

- `C::AbstractMatrix{<:Real}`  
  Subject-level, time-stable covariates for the **cosinor parameters** (logit scale).
  Shape: `n_subjects × p_B`. If `p_B == 0`, the model omits these fixed effects.

- `Z::AbstractMatrix{<:Real}`  
  Observation-level, time-varying covariates shifting the **mean** on the logit scale.
  Shape: `n_obs × p_Z`. If `p_Z == 0`, the model omits these effects.

# Returns

A Turing model object. When sampled, it defines posterior draws for:
`μ_θ, γ_θ, σ_θ, θ, μ_φ, γ_φ, σ_φ, φ, μ_α, μ_δ, γ_α, γ_δ, α, δ, β` (as present),
and the fused log-likelihood via `Turing.@addlogprob!`.
"""
@model function WorkingMemoryFluctuations(subject_indices, y, cos_t, sin_t, A, B, C, Z)
    # baseline fraction (around 50% of ceiling)
    μ_θ ~ Normal(logit(0.5), 1)

    if size(A, 2) > 0
        # time-stable effects on mean level
        γ_θ ~ filldist(Normal(0, 1), size(A, 2))
    else
        γ_θ = Float64[]
    end

    # precision (standard deviation around 0.1 at μ = 0.5)
    μ_φ ~ Normal(log(24), 1)

    if size(B, 2) > 0
        # time-stable effects on precision
        γ_φ ~ filldist(Normal(0, 1), size(B, 2))
    else
        γ_φ = Float64[]
    end

    # cosinor modulation
    μ_α ~ Normal(0, 1)
    μ_δ ~ Normal(0, 1)

    if size(C, 2) > 0
        # time-stable effects on cosinor modulation
        γ_δ ~ filldist(Normal(0, 1), size(C, 2))
        γ_α ~ filldist(Normal(0, 1), size(C, 2))
    else
        γ_δ = Float64[]
        γ_α = Float64[]
    end

    if size(Z, 2) > 0
        # time-varying effects
        β ~ filldist(Normal(0, 1), size(Z, 2))
    else
        β = Float64[]
    end

    σ_θ ~ truncated(Normal(0, 1); lower = 0)
    σ_φ ~ truncated(Normal(0, 1); lower = 0)

    # subject-level random effects
    θ ~ MvNormal(μ_θ .+ A * γ_θ, σ_θ^2 * I)
    φ ~ MvNormal(μ_φ .+ B * γ_φ, σ_φ^2 * I)
    α ~ MvNormal(μ_α .+ C * γ_α, 0.4^2 * I)
    δ ~ MvNormal(μ_δ .+ C * γ_δ, 0.8^2 * I)

    @inbounds η = θ[subject_indices]
    @inbounds ϕ = exp.(φ)[subject_indices]

    # time-varying covariate effects
    if size(Z, 2) > 0
        η = η .+ Z * β
    end

    # subject-specific cosinor modulation
    @inbounds η = η .+ α[subject_indices] .* cos_t .+ δ[subject_indices] .* sin_t

    # back-transform
    μ = logistic.(η)

    # guard against numerical drift to exactly 0 or 1
    μ = clamp.(μ, 1e-6, 1 - 1e-6)

    # fused log-likelihood
    a = μ .* ϕ
    b = (1 .- μ) .* ϕ

    Turing.@addlogprob! sum(logpdf.(Beta.(a, b), y))
end

"""
    fit_model(df, name; a = [], b = [], c = [], z = [], iterations = 1000, n_chains = 5)

Fit the `WorkingMemoryFluctuations` probabilistic model to the data in `df`, using
NUTS with reverse-mode AD and threaded MCMC, then save the posterior chains to
a JLD2 file under `models/<name>.jld2`.

This helper:
1. Prepares model inputs via `prepare_data(df; a, b, c, z)`,
2. Samples from `WorkingMemoryFluctuations(s, y, cos_t, sin_t, A, B, C, Z)` using
   `NUTS(adtype=AutoReverseDiff(compile=true))` with `MCMCThreads()` across `n_chains`,
3. Saves the resulting `chains` object to disk (creating directories if needed).

A fixed RNG (`StableRNG(1)`) is used for reproducibility.

# Arguments

- `df::DataFrame`
  Input table containing at least `:Subject`, `:WorkingMemoryScore`, `:TimeInHours`,
  and all columns referenced in `a`, `b`, `c` and `z`.

- `name::AbstractString`
  Base filename (without extension) used to save results into `models/<name>.jld2`.

# Keyword Arguments

- `a::Vector{Symbol}=[]`
  Time-stable, subject-level covariate specification for the **mean level**.

- `b::Vector{Symbol}=[]`
  Time-stable, subject-level covariate specification for the **precision** (log-concentration).
  
- `c::Vector{Symbol}=[]`
  Time-stable, subject-level covariate specification for **cosinor amplitudes**
  (affecting both cosine `α` and sine `δ` components).

- `z::Vector{Symbol}=[]`
  Time-varying, observation-level covariate specification affecting the **logit-mean**.

- `iterations::Int=1000`
  Total iterations per chain passed to `sample`.

- `n_chains::Int=5`
  Number of MCMC chains to run in parallel via `MCMCThreads()`.
"""
function fit_model(
        df::DataFrame, name::AbstractString;
        a = [], b = [], c = [], z = [], iterations = 1000, n_chains = 5
)
    rng = StableRNG(1)

    s, y, cos_t, sin_t, A, B, C, Z = prepare_data(df; a, b, c, z)

    chains = sample(
        rng,
        WorkingMemoryFluctuations(s, y, cos_t, sin_t, A, B, C, Z),
        NUTS(; adtype = AutoReverseDiff(; compile = true)),
        MCMCThreads(),
        iterations,
        n_chains
    )

    filename = joinpath("models", name * ".jld2")

    mkpath(dirname(filename))
    jldsave(filename; chains)

    @info "Saved model to " * filename
end