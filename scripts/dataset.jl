function (; var"data#EMiA Fluctuations")
    df = @chain var"data#EMiA Fluctuations" begin
        transform(:DateTime => ByRow(x -> Dates.value(Time(x)) / (1000 * 1000 * 1000 * 60 * 60)) => :TimeInHours)

        dropmissing(:WorkingMemoryScore)
        dropmissing([TIME_STABLE_COVARIATES..., TIME_VARYING_COVARIATES...])

        groupby(:Participant)
        subset(:DateTime => (x -> length(x) > 1))

        sort([:Participant, :DateTime])

        groupby(:Participant)
        transform(
            :WorkingMemoryScore => squash,
            TIME_VARYING_COVARIATES .=> z_standardize;
            renamecols = false
        )
    end

    df_stable = @chain df begin
        groupby(:Participant)
        combine(TIME_STABLE_COVARIATES .=> first; renamecols = false)

        transform(TIME_STABLE_COVARIATES .=> z_standardize; renamecols = false)
    end

    @chain df begin
        select(:Participant, :DateTime, :TimeInHours,
            :WorkingMemoryScore, TIME_VARYING_COVARIATES...)

        leftjoin(df_stable; on = :Participant)
        dropmissing

        groupby(:Participant)
        transform(groupindices => :Subject)
    end
end