
"""
    draw_chains(chains, indices)

Plot MCMC trace plots and marginal densities for selected parameters.

# Arguments
- `chains`: A `MCMCChains.Chains` object.
- `indices`: A vector of indices specifying which parameters to plot.

# Description

For each selected parameter, this function creates:
- A trace plot (parameter value vs. iteration) for each chain.
- A marginal density estimate for the sampled values.

The function assembles the plots into a vertically stacked `Figure`
with two columns: trace plot on the left, density on the right.

# Returns
A `Figure` object containing all generated plots.
"""
function draw_chains(chains, indices)
    params = string.(chains.name_map.parameters)[indices]
    iterations = size(chains.value, 1)
    n = size(chains.value, 3)

    figure = Figure(; size = (800, 250 * length(params)))

    for (i, (index, label)) in enumerate(zip(indices, params))
        df = DataFrame(
            :X => repeat(collect(1:iterations), n),
            :Y => vec(chains.value[:, index, :]),
            :Chain => repeat(string.(collect(1:n)); inner = iterations)
        )

        draw!(
            figure[i, 1],
            data(df) * mapping(:X => "", :Y => ""; color = :Chain) * visual(Lines);
            axis = (; title = label)
        )
        draw!(
            figure[i, 2],
            data(df) * mapping(:Y => ""; color = :Chain) * AlgebraOfGraphics.density();
            axis = (; title = label, ylabel = "")
        )
    end

    return figure
end

"""
    draw_chains(chains, n::Int=10)

Convenience method for `draw_chains` that plots the first `n` parameters.

# Arguments
- `chains`: A `MCMCChains.Chains` object.
- `n`: Number of leading parameters to plot (default: 10).

# Returns
A `Figure` containing trace and density plots for parameters `1:n`.
"""
draw_chains(chains, n::Int = 10) = draw_chains(chains, 1:n)

"""
    draw_pdf(distribution, x)

Plot the probability density function of a distribution.

# Arguments
- `distribution`: A `Distribution` object supporting `pdf`.
- `x`: A vector of input points at which to evaluate and plot the PDF.

# Description
Evaluates the PDF of `distribution` at points `x` and plots it together with
a light band from `y = 0` to `pdf(x)`, producing a filled density curve.

# Returns
A rendered plot object showing the PDF curve and shaded band.
"""
function draw_pdf(distribution, x)
    y = pdf.(distribution, x)
    z = zeros(length(x))

    draw(
        mapping(x, z, y) * visual(Band; alpha = 0.1) +
        mapping(x, y) * visual(Lines)
    )
end