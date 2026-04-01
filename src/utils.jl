
"""
    squash(y; lower=0.0, upper=100.0, offset=0.5)

Linearly transform a vector `y` into the open interval `(0,1)` while guarding
against boundary values.

This function is useful when converting bounded measurements (e.g., percentages)
into a form suitable for models that require values strictly between 0 and 1,
such as Beta regression.

# Arguments
- `y::AbstractVector{<:Real}`: A number or array of numbers to be rescaled.

# Keyword Arguments
- `lower::Real=0.0`: The nominal lower bound of the original scale.
- `upper::Real=100.0`: The nominal upper bound of the original scale.
- `offset::Real=0.5`: A small padding value added to both bounds to avoid mapping data exactly to 0 or 1.

# Returns
- A number or array of numbers on the interval `(0,1)`, computed as  
  `(y - lower + offset) / (upper - lower + 2*offset)`.
"""
function squash(y; lower = 0.0, upper = 100.0, offset = 0.5)
    (y .- lower .+ offset) ./ (upper - lower + 2 * offset)
end

"""
    z_standardize(x) -> Vector{<:Real}

Z‑standardize a numeric vector `x`, returning values with mean 0 and standard
deviation 1. If `x` has zero variance (all elements equal), a vector of zeros of
the same length is returned instead to avoid division by zero.

# Arguments
- `x::AbstractVector{<:Real}`: A numeric vector.

# Returns
A vector where each element is `(x - mean(x)) / std(x)` if the variance is
positive; otherwise a zero vector of equal length.
"""
function z_standardize(x)
    if var(x) > 0
        return (x .- mean(x)) ./ std(x)
    else
        return zeros(length(x))
    end
end

"""
    prepare_time_stable_covariates(df, cols) -> Matrix{Float64}


Extract time‑stable (subject‑level) covariates from a long-format DataFrame and
return them as a numeric design matrix suitable for use in hierarchical models.

This function:
1. Groups the data by `:Subject`,
2. Takes the first row of each subject (assuming time‑stable covariates do not vary over time),
3. Selects `:Subject` and the specified columns `cols`,
4. Converts the result to a `Matrix{Float64}`,
5. Drops the first column (the subject identifier), returning only covariate values.

# Arguments
- `df::DataFrame`: A tidy dataframe that must contain a column `:Subject`
  and the covariate columns referenced in `cols`.
- `cols::AbstractVector{Symbol}`: A collection of column identifiers (symbols or strings) specifying the
  time‑stable covariates to extract (e.g., `[:Age]`). Column order in `cols` is preserved in the output.

# Returns
- `Matrix{Float64}`: A dense matrix with one row per subject and one column per covariate in `cols`.
"""
function prepare_time_stable_covariates(df, cols)
    @chain df begin
        groupby(:Subject)
        combine(first; renamecols = false)

        select(:Subject, cols...)
        Matrix{Float64}(_)
        _[:, 2:end]
    end
end

"""
    prepare_data(df::DataFrame; a = [], b = [], c = [], z = [])

Prepare vectors and design matrices required by the `WorkingMemoryFluctuations`
model from a long-format DataFrame.

This helper performs:

1. **Index & response extraction**
   - `subject_indices`: subject identifier per row (used to map observations to subjects).
   - `y`: bounded response variable `:WorkingMemoryScore` (expected in `(0,1)`).

2. **Cosinor phase construction**
   - Computes angular time `ωt = 2π * TimeInHours / 24` (radians) in a new column `:TimeOfDay`.
   - Builds `cos_t = cos.(ωt)` and `sin_t = sin.(ωt)`.

3. **Time-stable covariates (subject-level)**
   - `A, B, C` via `prepare_time_stable_covariates(df, cols)` for columns listed in
     keyword arguments `a`, `b`, `c` respectively.

4. **Time-varying covariates (observation-level)**
   - `Z`: selects `:Subject` and `z...` from `df`, converts to `Matrix{Float64}`, and drops the
     first column (subject id), returning only covariate columns.

# Arguments
- `df::DataFrame`:
  Long-format dataset containing at least the columns:
  - `:Subject` (subject id per observation),
  - `:WorkingMemoryScore` (bounded response),
  - `:TimeInHours` (time of day in hours; used to compute the cosinor phase).
  Additional columns may be included for covariates.

# Keyword Arguments
- `a::AbstractVector{Symbol}=[]`:
  Column selectors (symbols/strings) for **subject-level, time-stable covariates** affecting the
  **mean level** (design matrix `A`).
- `b::AbstractVector{Symbol}=[]`:
  Column selectors for **subject-level, time-stable covariates** affecting the **precision**
  (log-concentration; design matrix `B`).
- `c::AbstractVector{Symbol}=[]`:
  Column selectors for **subject-level, time-stable covariates** affecting **cosinor amplitudes**
  (`α`, `δ`; design matrix `C`).
- `z::AbstractVector{Symbol}=[]`:
  Column selectors for **observation-level, time-varying covariates** (design matrix `Z`).


# Returns
A tuple `(subject_indices, y, cos_t, sin_t, A, B, C, Z)` where:
- `subject_indices::AbstractVector` — length `N`, maps each observation to a subject id.
- `y::AbstractVector{<:Real}` — length `N`, response in `(0,1)`.
- `cos_t::Vector{Float64}`, `sin_t::Vector{Float64}` — length `N`, cosinor regressors.
- `A::Matrix{Float64}`, `B::Matrix{Float64}`, `C::Matrix{Float64}` — size `S × p_*`, subject-level
  design matrices built by `prepare_time_stable_covariates` (can have 0 columns).
- `Z::Matrix{Float64}` — size `N × p_Z`, observation-level design matrix (can have 0 columns).
"""
function prepare_data(df::DataFrame; a = [], b = [], c = [], z = [])
    subject_indices = df.Subject
    y = df.WorkingMemoryScore

    ωt = @chain df begin
        transform(:TimeInHours => ByRow(x -> 2 * π / 24 * x) => :TimeOfDay)
        getproperty(:TimeOfDay)
    end

    cos_t = cos.(ωt)
    sin_t = sin.(ωt)

    A = prepare_time_stable_covariates(df, a)
    B = prepare_time_stable_covariates(df, b)
    C = prepare_time_stable_covariates(df, c)

    Z = @chain df begin
        select(:Subject, z...)
        Matrix{Float64}(_)
        _[:, 2:end]
    end

    return subject_indices, y, cos_t, sin_t, A, B, C, Z
end

"""
    get_parameters(chains) -> DataFrame

Summarize posterior samples from a `Turing`/`MCMCChains.Chains` object by
combining the **median** and the **highest posterior density (HPD) interval**
for each parameter into a tidy `DataFrame`.

The function:
1. Computes HPD intervals for all parameters (`Lower`, `Upper` bounds).
2. Computes the median across draws for each parameter.
3. Merges both summaries into one long-format table with one row per parameter.

# Arguments
- `chains::MCMCChains.Chains`: An `MCMCChains.Chains` object (e.g., from `Turing.sample`),
  containing posterior samples of model parameters. All parameter names are taken from
  `chains.name_map.parameters`.

# Returns
A `DataFrame` with columns:
- `:Parameter::String` — the parameter name.
- `:Median::Float64` — the posterior median.
- `:Lower::Float64` — lower bound of the HPD interval.
- `:Upper::Float64` — upper bound of the HPD interval.

# Details
- **HPD interval** is computed via `MCMCChains.hpd`, which returns the narrowest
  credible interval containing the desired mass (defaults to 95% unless the
  global setting is changed).
- Medians are computed column-wise after converting `chains` to a `DataFrame`,
  selecting only model parameter columns (`chains.name_map.parameters`), and
  then stacking into a long format to align with HPD output.
- Parameter names are coerced to `String` to ensure a stable join key.
"""
function get_parameters(chains)
    parameter_names = chains.name_map.parameters

    df = @chain chains begin
        # calculate the highest posterior density interval for each parameter
        hpd

        DataFrame

        rename([:Parameter, :Lower, :Upper])
        transform(:Parameter => ByRow(string); renamecols = false)
    end

    @chain chains begin
        # convert Chains object to DataFrame, where the parameters are columns and the iterations are rows
        DataFrame

        # calculate the median for each parameter
        select(parameter_names)
        combine(All() .=> median; renamecols = false)

        # stack the DataFrame so that each parameter and its median correspond to one row
        stack
        rename([:Parameter, :Median])

        # add hightest posterior density intervals
        leftjoin(df; on = :Parameter)
        dropmissing
    end
end