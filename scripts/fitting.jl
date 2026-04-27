include("../startup.jl")

df = d"Dataset"

models = [
    "Core" => (;),
    "Age" => (; a = [:Age], b = [:Age], c = [:Age]),
    "WorkingMemoryLaboratory" => (;
        a = [:WorkingMemoryLaboratory, :Age], b = [:WorkingMemoryLaboratory, :Age]),
    "CardiorespiratoryFitness" => (;
        a = [:CardiorespiratoryFitness, :Age], b = [:CardiorespiratoryFitness, :Age]),
    "SubjectiveSleepQuality" => (; z = [:SubjectiveSleepQuality]),
    "PhysicalActivity" => (; z = [:PhysicalActivity, :SubjectiveSleepQuality]),
    "Affect" => (; z = [:Affect, :SubjectiveSleepQuality, :PhysicalActivity]),
    "SubjectiveCognitiveStrain" => (; z = [:SubjectiveCognitiveStrain]),
    "PerceivedStress" => (; z = [:PerceivedStress, :SubjectiveSleepQuality])
]

for (name, kwargs) in models
    fit_model(df, name; kwargs...)
end