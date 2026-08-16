include("../startup.jl")

df = d"Dataset"

models = [
    "Core" => (;),
    "Age" => (; a = [:Age], b = [:Age], c = [:Age]),
    "WorkingMemoryLaboratory" => (;
        a = [:WorkingMemoryLaboratory, :Age],
        b = [:WorkingMemoryLaboratory, :Age]
    ),
    "CardiorespiratoryFitness" => (;
        a = [:CardiorespiratoryFitness, :Age],
        b = [:CardiorespiratoryFitness, :Age]
    ),
    "SubjectiveSleepQuality" => (; z = [:SubjectiveSleepQuality]),
    "PhysicalActivity" => (; z = [:PhysicalActivity, :SubjectiveSleepQuality]),
    "Affect" => (; z = [:Affect, :SubjectiveSleepQuality, :PhysicalActivity]),
    "SubjectiveCognitiveStrain" => (; z = [:SubjectiveCognitiveStrain]),
    "PerceivedStress" => (; z = [:PerceivedStress, :SubjectiveSleepQuality]),
    "WorkAbilityIndex" => (; a = [:WorkAbilityIndex], b = [:WorkAbilityIndex]),
    "SelfEfficacy" => (; a = [:SelfEfficacy], b = [:SelfEfficacy]),
    "Loneliness" => (; a = [:Loneliness], b = [:Loneliness]),
    "Neuroticism" => (; a = [:Neuroticism], b = [:Neuroticism]),
    "Extraversion" => (; a = [:Extraversion], b = [:Extraversion]),
    "OpennessToExperience" => (; a = [:OpennessToExperience], b = [:OpennessToExperience]),
    "Agreeableness" => (; a = [:Agreeableness], b = [:Agreeableness]),
    "Conscientiousness" => (; a = [:Conscientiousness], b = [:Conscientiousness])
]

for (name, kwargs) in models
    fit_model(df, name; kwargs...)
end