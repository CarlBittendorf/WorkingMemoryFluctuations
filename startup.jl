using Chain, DataToolkit, DataFrames, Turing, ReverseDiff, MCMCChains, StableRNGs, JLD2,
    AlgebraOfGraphics, CairoMakie
using StatsFuns: logistic, logit
using Dates, LinearAlgebra, Statistics

include("src/utils.jl")
include("src/models.jl")
include("src/figures.jl")

set_aog_theme!()

const TIME_STABLE_COVARIATES = [
    :Age, :WorkingMemoryLaboratory, :CardiorespiratoryFitness,
    :WorkAbilityIndex, :SelfEfficacy, :Loneliness,
    :Neuroticism, :Extraversion, :OpennessToExperience, :Agreeableness, :Conscientiousness
]

const TIME_VARYING_COVARIATES = [
    :SubjectiveSleepQuality, :PhysicalActivity, :Affect,
    :SubjectiveCognitiveStrain, :PerceivedStress
]