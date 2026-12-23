```@meta
CurrentModule = KernelDensityEstimation
```

# Linear Binning in ISJ to Resolve Discretization Sensitivity

```@contents
Pages = ["isj_linearbinning.md"]
Depth = 2:2
```

## Situation

Most plotting packages provide a histogram plot capability, but they tend to use a fixed number of bins by default;
changing and updating the number (and extents) of the bins manually can be tedious when interactively exploring a data
set.
Helpfully, the problem of automatically determining appropriate bin sizes given the distribution and quantity of data
is a central feature of the kernel density estimation process, so we can make use of the [`HistogramBinning`](@ref)
method to produce histograms with automatically determined bins.
```@example isj_linearbinning
import KernelDensityEstimation as KDE
using .KDE

function histogram(x; kws...)
    # use histogram binning method with bin widths equal to the bandwidth
    return kde(x; method = KDE.HistogramBinning(), bwratio = 1.0, kws...)
end
nothing  #hide
```
When this helper was applied to a particular data set derived from an iteratively refined calculation, the result was
a histogram similar to the one shown in Figure 1 — the histogram was "jagged" in a way that suggested that the chosen
bin sizes were too small and not averaging over the sampling noise inherent in the data.

```@figure; htmllabel = "Figure 1", latexlabel = "fig:isj_linearbinning:rv_gamma_dsc_hist"
![](rv_gamma_dsc_hist.svg)

Histogram of a hypothetical iterative-refinement simulation dataset, built using the [`HistogramBinning`](@ref) density
estimation method.
Consistent with the default bandwidth estimator parameters for package versions v0.3–v0.8.4, the ISJ bandwidth
estimator is run with parameters `ISJBandwidth(binning = HistogramBinning(), bwratio = 2.0, niter = 7)`.
```

This page describes why the jagged histogram was generated in prior package versions and what has been changed
since v0.8.5 to fix the issue.

## Reproduction

The first problem to address was the data size.
In the motivating case, the sample vector had order of $10^5$ samples, so simple statistical fluctuations in a given
bin were insufficient to explain the behavior (as there were more than sufficient sample density to explore the
distribution).
Investigation revealed that the data in the motivating case exhibited a pattern of (approximate) discreteness in it,
which could plausibly be linked to the iterative refinement process inherent in the calculation --- a particular
scale (and fractions/multiples of it) are inherent in the derived data.

We can generate a qualitatively similar data set to demonstrate the problem.
Let us draw $N$ random deviates from a
[Gamma](https://en.wikipedia.org/wiki/Gamma_distribution) distribution
with shape parameter $α = \tfrac{7}{2}$ and scale parameter $θ = \tfrac{2}{7}$.

```@example isj_linearbinning
using Distributions
using StableRNGs

N = 250_000
dist = Gamma(7/2, 2/7)
rng = StableRNG(1)
raw = rand(rng, dist, N)
nothing  #hide
```

Then to artificially add a discretization-like artifact in the sample data, let there be some discretization scale $δ$
characteristic of the simulation process.
Then further assume that that some fraction $w$ of the data clusters not at this **fine** scale but at a larger
**coarse** scale that is a small integer multiple $b$ of the scale.
(We will also retain some relative fraction $ϵ$ of the difference between the original sample and its discretized value,
representing other non-discretized contributions in the hypothetical process.)

```@example isj_linearbinning
function discretize(raw, δ; w = 0.25, b = 4, ϵ = 0.2)
    rng = StableRNG(2)
    return map(raw) do z
        # assign to coarse bucket with chance ``w``
        c = rand(rng) < w ? b : 1
        # coarse or fine discretization scale
        s = δ * c
        # round to desired scale ``δc`` (centered on ``δ``-width bins)
        t = s * round((z - δ / 2) / s) + δ / 2
        # add back some small fraction of random jitter
        return t + ϵ * (z - t)
    end
end

δ = 1.3463e-3
dsc = discretize(raw, δ)
nothing  #hide
```

Figure 2 plots the results of this data generation process as histograms of the raw and discretized data,
**where the bin size has been chosen to be the same as the discretization scale** to make the contrast between the
two version more clear.

```@figure; htmllabel = "Figure 2", latexlabel = "fig:isj_linearbinning:rv_gamma_detail"
![](rv_gamma_detail.svg)

Histograms of the raw data (blue) and discretized (yellow) samples, built with the bin width equal to the fine
discretization scale $δ$ to make the impact obvious.
Also shown is a "wide" binning of the discretized data (magenta) which uses bin widths at the coarse scale of $bδ$,
demonstrating that the overall distribution is well maintained (i.e. it closely follows the raw data histogram).
Because $δ$ is much smaller than the axis spans, the visual impact of discretization is an apparent broadining of the
scatter in the histogram bin heights.

The inset zoom-in shows the small boxed region near the mode of the distribution which makes individual bins visible.
Note the $b$-bin periodicity in the discretized data that comes from the coarse rounding.
It's also more clear in the zoom-in that the wide binning of the descretized data is an average of the $b$ fine bins
and closely follows the raw data.
```

!!! details "Plotting Code"
    ```@example isj_linearbinning
    using CairoMakie

    Hraw = histogram(raw, bounds = dist, bandwidth = δ)
    Hdsc = histogram(dsc, bounds = dist, bandwidth = δ)
    Hwide = histogram(dsc, bounds = dist, bandwidth = 4δ)

    fig = Figure(size = (600, 400))

    ax = Axis(fig[2, 1], xlabel = "value", ylabel = "density")
    l2 = stairs!(ax, Hdsc, label = "discretized", color = Cycled(2))
    l1 = stairs!(ax, Hraw, label = "raw", color = Cycled(1), linewidth = 1.0)
    l3 = stairs!(ax, Hwide, label = "discretized (wide)", color = Cycled(4), linewidth = 1.)
    zbox = Rect(0.665, 0.45, 0.05, 1.25)
    lines!(ax, zbox, color = (:black, 0.75), linewidth = 1.0)
    xlims!(ax, -0.03 * 3.4, 3.4 * 1.03)
    ylims!(ax, -0.08, 1.8)

    Legend(fig[1, 1],
        [l1, l2, l3], [l1.label[], l2.label[], l3.label[]],
        orientation = :horizontal, framevisible = false
    )
    rowgap!(fig.layout, 1, Fixed(2))

    ax_inset = Axis(fig[2, 1],
        alignmode = Outside(), width = Relative(0.45), height = Relative(0.6),
        halign = 0.9, valign = 0.9,
        title = "zoomed view", titlefont = :regular,
        xticklabelsize = 12, yticklabelsize = 12,
    )
    translate!(ax_inset.blockscene, 0, 0, 150)
    stairs!(ax_inset, Hraw, color = Cycled(1))
    stairs!(ax_inset, Hdsc, color = Cycled(2))
    stairs!(ax_inset, Hwide, color = Cycled(4))
    limits!(ax_inset, zbox)

    save("rv_gamma_detail.svg", fig, backend = CairoMakie)  # hide
    nothing  # hide
    ```

Finally, we can verify that our generated example reproduces the reported automatic histogram problem.
Since its introduction in version v0.3, the [`ISJBandwidth`](@ref) bandwidth estimator has been the default for
univariate data, and (until v0.8.5) internally used the [`HistogramBinning`](@ref) method in its calculation.
Compare the ISJ bandwidth estimate of the raw and discretized data when using the `HistogramBinning` binning setting:

```@example isj_linearbinning
bounds = (0.0, Inf, KDE.ClosedLeft)
isj_hist = KDE.ISJBandwidth(binning = KDE.HistogramBinning(), niter = 7, bwratio = 2.0)

bw_raw_hist = KDE.bandwidth(isj_hist, raw, bounds)
bw_dsc_hist = KDE.bandwidth(isj_hist, dsc, bounds)
nothing  #hide
```
```@eval isj_linearbinning
using Markdown

bw_raw_hist_s = "\$$(round(bw_raw_hist, sigdigits = 3))\$"
bw_dsc_hist_s = "\$$(round(bw_dsc_hist, sigdigits = 3))\$"
bw_hist_r = "\$\\sim$(round(bw_raw_hist / bw_dsc_hist, digits = 1))×\$"

Markdown.parse("""
|   Dataset   | ISJ Binning |    Bandwidth   |    Ratio   |
|:-----------:|:-----------:|:--------------:|:----------:|
|     raw     |  histogram  | $bw_raw_hist_s |      —     |
| discretized |  histogram  | $bw_dsc_hist_s | $bw_hist_r |
""")
```

We see that the discretized data has a bandwidth estimate several times smaller than the raw data despite (on average)
having the same distribution.
Furthermore, Figure 1 was created by plotting the discretized data with the `HistogramBinning`-derived ISJ bandwidth
estimate.

## Solution

The periodicity of the histogram provides a clue to the cause (and a possible solution).
The ISJ algorithm uses Gaussian convolutions of the derivative of the [discrete] distribution, and it is not
unreasonable to suspect that a high-frequency component from the small-scale periodicity may be amplified by the
derivatives and lead to the ISJ algorithm not converging correctly.

If the theory is that the periodicity of the histogram is the cause of the low bandwidth estimates, then breaking or
reducing the periodicity in the histogram should help.
We can do so by using [`LinearBinning`](@ref) instead of `HistogramBinning`, which distributes the count of each sample
between adjacent bins in proportion to their distances from each bin center.
Given the residual jitter which was left in our example data (and existed naturally in the motivating case), we can
suspect that running the ISJ algorithm with its internal binning using linear binning instead should help.

```@example isj_linearbinning
isj_linr = KDE.ISJBandwidth(binning = KDE.LinearBinning(), niter = 7, bwratio = 2.0)

bw_dsc_linr = KDE.bandwidth(isj_linr, dsc, bounds)
nothing  #hide
```
```@eval isj_linearbinning
bw_dsc_linr_s = "\$$(round(bw_dsc_linr, sigdigits = 3))\$"
bw_linr_r = "\$\\sim$(round(bw_raw_hist / bw_dsc_linr, digits = 1))×\$"

Markdown.parse("""
|   Dataset   | ISJ Binning |    Bandwidth   |    Ratio   |
|:-----------:|:-----------:|:--------------:|:----------:|
|     raw     |  histogram  | $bw_raw_hist_s |      —     |
| discretized |  histogram  | $bw_dsc_hist_s | $bw_hist_r |
| discretized |    linear   | $bw_dsc_linr_s | $bw_linr_r |
""")
```

For the given example, we see that the ISJ estimate for the discretized data using linear binning much more closely
matches the raw data.
And indeed, the automatic histogramming of the example data is improved, as shown in Figure 3.

```@figure; htmllabel = "Figure 3", latexlabel = "fig:isj_linearbinning:rv_gamma_dsc_linr"
![](rv_gamma_dsc_linr.svg)

Compared to Figure 1 which showed small-scale oscillations in the histogram, the discretized data (yellow) closely
matches the unaffected data set (blue).
```

!!! details "Plotting Code"
    ```@example isj_linearbinning
    # generates both Figure 1 and 3
    for (bwestim, name) in zip([isj_hist, isj_linr], ["hist", "linr"])
        showraw = name == "linr"  # solution case

        local H = histogram(raw, bounds = dist, bandwidth = bwestim)
        local H′ = histogram(dsc, bounds = dist, bandwidth = bwestim)

        local fig = Figure(size = (600, 400))

        local ax = Axis(fig[1 + showraw, 1], xlabel = "value", ylabel = "density")
        if showraw
            stairs!(ax, H, label = "raw")
        end
        stairs!(ax, H′, label = "discretized")
        xlims!(ax, -0.03 * 3.4, 3.4 * 1.03)

        if showraw
            Legend(fig[1, 1], ax, orientation = :horizontal, framevisible = false)
            rowgap!(fig.layout, 1, Fixed(2))
        end
        save("rv_gamma_dsc_$name.svg", fig, backend = CairoMakie)  # hide
    end
    nothing  # hide
    ```

Before concluding, we can go one step farther and demonstrate that this is a robust solution over a range of
discretization scales.
We discretize the same raw data, but sweeping $δ$ over the range $[\tfrac{1}{4}, 4] \cdot 10^{-3}$ and calculate the
ISJ bandwidth using both histogram and linear binning.
(The reference example $δ$ used above is also indicated.)

```@figure; htmllabel = "Figure 4", latexlabel = "fig:isj_linearbinning:sweep_delta"
![](sweep_delta.svg)

The ISJ bandwidth estimates of the same raw data set discretized across a sweep of scales with internal use of the
histogram (blue) and linear (yellow) binning of the data set.
The histogram case shows great sensitivity to the discretization scale through the middle of the plot, swinging rapidly
by a factor of a few between steps.
In contrast, the linear case produces results that hardly differ across the entire sweep.
The choice of $δ$ used throughout this page is also indicated (magenta dot).
```

!!! details "Plotting Code"
    ```@example isj_linearbinning
    function generate_sweep(raw)
        sweep = 2.0 .^ range(-2, 2, 751)
        isj_hist = KDE.ISJBandwidth(binning = KDE.HistogramBinning(), niter = 7, bwratio = 2.0)
        isj_linr = KDE.ISJBandwidth(binning = KDE.LinearBinning(), niter = 7, bwratio = 2.0)
        bounds = (0.0, Inf, KDE.ClosedLeft)
        bws = map(sweep) do s
            data = discretize(raw, 1e-3s)
            (
                KDE.bandwidth(isj_hist, data, bounds),
                KDE.bandwidth(isj_linr, data, bounds),
            )
        end
        hist = getindex.(bws, 1)
        linr = getindex.(bws, 2)
        return (; sweep, hist, linr)
    end
    sweep_scale, bw_sweep_δ_hist, bw_sweep_δ_linr = generate_sweep(raw)

    fig = Figure()
    ax = Axis(fig[1, 1];
        xscale = log2, xminorticksvisible = true, xminorticks = IntervalsBetween(10),
        xlabel = "discretization scale", ylabel = "bandwidth",
    )
    lbl = Label(fig[1, 1, BottomRight()], rich("×10", superscript("-3")), valign = :top)

    lines!(ax, sweep_scale, bw_sweep_δ_hist, label = "histogram")
    lines!(ax, sweep_scale, bw_sweep_δ_linr, label = "linear")
    scatter!(ax, δ / 1e-3, bw_dsc_hist, label = "example δ", color = Cycled(4))

    Legend(fig[0, 1], ax, orientation = :horizontal, framevisible = false)
    rowgap!(fig.layout, 0, Fixed(2))

    save("sweep_delta.svg", fig, backend = CairoMakie)  # hide
    nothing  #hide
    ```

We see that ISJ with histogram binning is susceptible to sporadic and difficult-to-predict jumps in its bandwidth
estimate, whereas the ISJ with linear binning case is far more consistent (with barely-noticeable fluctuations near
the top right).

!!! info

    Figure 4 explains where the choice of $δ$ introduced at the beginning of the previous section came from --- it has
    been hand-picked to make the instability quite obvious.

    In the original motivating case, it was only a case of very poor luck that revealed the instability, as relatively
    small adjustments to any step of the calculation (number of samples, number of refinements, initial scale, etc)
    led to significantly different results.

## Conclusion

The default binning parameter for the [`ISJBandwidth`](@ref) struct has been changed in the v0.8.5 release of this
package to be [`LinearBinning`](@ref) instead of `HistogramBinning` in order to better avoid the sensitivity to
periodicity in the underlying data set.
