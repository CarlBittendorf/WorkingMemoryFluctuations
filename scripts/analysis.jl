include("../startup.jl")

####################################################################################################
# CONVERGENCE CHECKS
####################################################################################################

rhat_values = []
ess_values = []

filenames = string.(vcat(TIME_STABLE_COVARIATES, TIME_VARYING_COVARIATES)) .* ".jld2"

for filename in filenames
    chains = load(joinpath("models", filename), "chains")

    append!(rhat_values, rhat(chains).nt.rhat)
    append!(ess_values, ess(chains).nt.ess)
end

maximum(rhat_values)
median(rhat_values)
median(ess_values)
minimum(ess_values)

####################################################################################################
# CORE PARAMETER INFERENCES
####################################################################################################

@chain "models/Core.jld2" begin
    load("chains")

    # convert Chains object to DataFrame, where the parameters are columns and the iterations are rows
    DataFrame

    select("μ_θ", "μ_φ", "μ_α", "μ_δ")

    transform(
        :μ_θ => ByRow(logistic) => :θ,
        :μ_φ => ByRow(exp) => :ϕ,
        [:μ_α, :μ_δ] => ByRow((α, δ) -> sqrt(α^2 + δ^2)) => :r,
        [:μ_α, :μ_δ] => ByRow((α, δ) -> mod(atan(-δ, α) * (24 / (2 * π)), 24)) => :ψ
    )
    transform(:ϕ => ByRow(x -> 0.5 / sqrt(1 + x)) => :σ)

    # convert DataFrame back to Chains
    Chains(Array(_), names(_))

    get_parameters

    stack([:Median, :Lower, :Upper])
    unstack(:Parameter, :value)
    rename(:variable => :Variable)
end

####################################################################################################
# EFFECTS OF TIME-STABLE COVARIATES
####################################################################################################

df_params = DataFrame()

for variable in string.(TIME_STABLE_COVARIATES)
    df = @chain variable begin
        _ * ".jld2"
        joinpath("models", _)
        load("chains")

        get_parameters

        subset(:Parameter => ByRow(x -> x in ["γ_θ[1]", "γ_φ[1]"]))
        transform(
            :Parameter => ByRow(x -> variable),
            :Parameter =>
                ByRow(x -> x == "γ_θ[1]" ? "Mean Level" : "Precision") => :Outcome;
            renamecols = false
        )
    end

    df_params = vcat(df_params, df)
end

figure = @chain df_params begin
    transform(
        :Parameter => (x -> replace(x,
            "WorkingMemoryLaboratory" => "Working Memory (Laboratory)",
            "CardiorespiratoryFitness" => "Cardiorespiratory Fitness (Laboratory)",
            "WorkAbilityIndex" => "Work Ability Index",
            "SelfEfficacy" => "Self-Efficacy",
            "OpennessToExperience" => "Openness to Experience"
        )),
        [:Lower, :Median] => ByRow((x, m) -> m - x) => :Lower,
        [:Upper, :Median] => ByRow((x, m) -> x - m) => :Upper;
        renamecols = false
    )

    draw(
        mapping([0]) * visual(VLines; color = :darkgray, linestyle = :dash) +
        data(_) *
        mapping(
            :Median => "",
            :Parameter => sorter(["Age", "Working Memory (Laboratory)",
                "Cardiorespiratory Fitness (Laboratory)",
                "Work Ability Index", "Self-Efficacy", "Loneliness",
                "Neuroticism", "Extraversion", "Openness to Experience",
                "Agreeableness", "Conscientiousness"]);
            col = :Outcome => presorted
        ) *
        (
            mapping(:Lower, :Upper) *
            visual(Errorbars; whiskerwidth = 5, direction = :x) +
            mapping()
        );
        facet = (; linkxaxes = :none),
        axis = (; width = 400, height = 550, ylabel = "", yreversed = true)
    )
end

save("figures/Time-Stable Effects.png", figure; px_per_unit = 8)
save("figures/Time-Stable Effects.eps", figure; px_per_unit = 8)

chains = load("models/Age.jld2", "chains")

μ_α = vec(chains[Symbol("μ_α")])[:]
μ_δ = vec(chains[Symbol("μ_δ")])[:]

γ_α = vec(chains[Symbol("γ_α[1]")])[:]
γ_δ = vec(chains[Symbol("γ_δ[1]")])[:]

r² = hypot.(μ_α, μ_δ)

# per-1 SD derivatives
dr_dx = (μ_α .* γ_α .+ μ_δ .* γ_δ) ./ r²
dψ_dx = (μ_α .* γ_δ .- μ_δ .* γ_α) ./ r² .^ 2 * 24 / (2 * π)

MCMCChains.hpd(Chains(dr_dx); alpha = 0.05)
MCMCChains.hpd(Chains(dψ_dx); alpha = 0.05)

####################################################################################################
# EFFECTS OF TIME-VARYING COVARIATES
####################################################################################################

df_params = DataFrame()

for variable in string.(TIME_VARYING_COVARIATES)
    df = @chain variable begin
        _ * ".jld2"
        joinpath("models", _)
        load("chains")

        get_parameters

        subset(:Parameter => ByRow(isequal("β[1]")))
        transform(
            :Parameter => ByRow(x -> variable),
            :Parameter => ByRow(x -> "Working Memory Performance") => :Outcome;
            renamecols = false
        )
    end

    df_params = vcat(df_params, df)
end

figure = @chain df_params begin
    transform(
        :Parameter => (x -> replace(x,
            "SubjectiveSleepQuality" => "Subjective Sleep Quality",
            "PhysicalActivity" => "Physical Activity",
            "SubjectiveCognitiveStrain" => "Subjective Cognitive Strain",
            "PerceivedStress" => "Perceived Stress"
        )),
        [:Lower, :Median] => ByRow((x, m) -> m - x) => :Lower,
        [:Upper, :Median] => ByRow((x, m) -> x - m) => :Upper;
        renamecols = false
    )

    draw(
        mapping([0]) * visual(VLines; color = :darkgray, linestyle = :dash) +
        data(_) *
        mapping(
            :Median => "",
            :Parameter => sorter([
                "Subjective Sleep Quality", "Physical Activity", "Affect",
                "Subjective Cognitive Strain", "Perceived Stress"]);
            col = :Outcome
        ) *
        (
            mapping(:Lower, :Upper) *
            visual(Errorbars; whiskerwidth = 5, direction = :x) +
            mapping()
        );
        axis = (; width = 400, height = 250, ylabel = "", yreversed = true)
    )
end

save("figures/Time-Varying Effects.png", figure; px_per_unit = 8)
save("figures/Time-Varying Effects.eps", figure; px_per_unit = 8)