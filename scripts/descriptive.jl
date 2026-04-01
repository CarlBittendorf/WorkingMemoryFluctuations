include("../startup.jl")

df = d"Dataset"
df_fluctuations = d"EMiA Fluctuations"

####################################################################################################
# COMPLIANCE
####################################################################################################

@chain df_fluctuations begin
    subset(:Participant => ByRow(x -> x in unique(df.Participant)))
    nrow
    nrow(df) / _
end

####################################################################################################
# TIME-STABLE VARIABLES
####################################################################################################

@chain df_fluctuations begin
    dropmissing(:WorkingMemoryScore)
    dropmissing([TIME_STABLE_COVARIATES..., TIME_VARYING_COVARIATES...])

    groupby(:Participant)
    subset(:DateTime => (x -> length(x) > 1))

    groupby(:Participant)
    combine(
        TIME_STABLE_COVARIATES .=> first,
        [:WorkingMemoryScore, TIME_VARYING_COVARIATES...] .=> mean ∘ skipmissing;
        renamecols = false
    )

    select(Not(:Participant))
    describe(:mean, :std, :min, :max)

    transform(Not(:variable) .=> ByRow(x -> round(x; digits = 2)); renamecols = false)

    println
end