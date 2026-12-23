using FFTW
using LinearAlgebra: I
using Random: Random, randn
using StableRNGs
using Statistics: std
using Unitful

gaussian(x, σ) = exp.(-x .^ 2 ./ 2σ^2) ./ sqrt(2oftype(σ, π) * σ^2)

# do this only once, and take subsets as needed
rv_norm_σ = 2.1
rv_norm_long = rv_norm_σ .* randn(Random.seed!(Random.default_rng(), 1234), Int(1e8))


# The norm of convolved derivatives can be analytically expressed when a Gaussian is
# convolving a Gaussian.
#
#=

Let ``σ`` be the standard deviation of the target distribution and ``h`` be the
bandwidth of the Gaussian convolution kernel.
The target distribution ``d(x) = e^{-x^2/2σ^2} / \sqrt{2πσ^2}`` is known to have a
Fourier transform which is ``\mathcal{F}[d(x)](k) = e^{-2π^2 σ^2 k^2}``, which we can
directly plug in for the ``\hat{d}(k)`` term:

```math
\begin{align*}
    \left\lVert \tilde{d}_h^{(j)} \right\rVert^2
    &= \int_{-∞}^∞ \left\lVert \hat{d}(k) \right\rVert^2 (2πk)^{2j} e^{-4π^2 h^2 k^2} \,dk
    \\
    &= \int_{-∞}^∞ (2πk)^{2j} e^{-4π^2 (σ^2 + h^2) k^2} \,dk
    \\
    &= \frac{1}{2π} \sqrt{\frac{π}{σ^2 + h^2}}
        \frac{(2j - 1)!!}{2^j \, (σ^2 + h^2)^j}
\end{align*}
```
(trivially for ``j > 0``, and for ``j == 0`` when extended to negative odd integers such
that ``(2j - 1)!! = -1!! = 1``).
=#
function norm_G_conv_djK_dxj(σ, h, j)
    σ, h = promote(σ, h)
    F = reduce(*, 1:2:(2j - 1))
    v2 = σ^2 + h^2
    let π = oftype(σ, π)
        return sqrt(π / v2) * F / (2π * (2v2)^j)
    end
end

# The norm of a Gaussian derivative can be directly calculated by simply setting the
# convolution kernel's width to 0 (equivalent to convolving with a Dirac delta
# function), and therefore we can reuse the previous function to get the norm of
# any arbitrary derivative as well.
norm_djG_dxj(σ, j) = norm_G_conv_djK_dxj(σ, zero(σ), j)

# From Eqn 38 in Appendix A of Botev et al (2010), the Asymptotic Mean Integrated
# Squared Error (AMISE) for a Gaussian kernel estimator has a bandwidth which
# approaches
#
#=
Let ``f`` be a Gaussian of standard deviation ``σ``. Then the AMISE is

\begin{align*}
    h = \left( \frac{1}{2ν √π \lVert f'' \rVert^2} \right)^{1/5}
\end{align*}

where it should be noted that h = √t_* as written in Botev et al.
=#
#
function G_amise(ν, σ)
    return inv(2ν * sqrt(oftype(σ, π)) * norm_djG_dxj(σ, 2)) ^ (1 // 5)
end

@testset "Silverman Bandwidth" begin
    estim = KDE.SilvermanBandwidth()

    v = view(rv_norm_long, 1:1_000_000)
    u = ones(length(v))
    σ = rv_norm_σ
    σ̂ = std(v, corrected = false)

    lo(n) = ntuple(_ -> -10σ, n)
    hi(n) = ntuple(_ -> +10σ, n)
    open(n) = ntuple(_ -> KDE.Open, n)

    @testset "Variance Estimation" begin
        # Check the implementation of the standard deviation and effective sample size
        # calculation
        neff1, var1 = @inferred KDE._neff_covar((v,), lo(1), hi(1), nothing)
        @test neff1 == length(v)
        @test var1 ≈ σ̂^2
        # weights = nothing is same as uniform (all ones)
        neff2, var2 = @inferred KDE._neff_covar((v,), lo(1), hi(1), fill(1.0, length(v)))
        @test neff2 == neff1
        @test var2 == var1

        # 1D is special-cased
        #   It should not allocate
        if VERSION >= v"1.12.0-beta3"
            @test (@allocated KDE._neff_covar((v,), lo(1), hi(1), nothing)) == 0
        else
            @test_broken (@allocated KDE._neff_covar((v,), lo(1), hi(1), nothing)) == 0
        end
        # 1D is special cased — verify that the general case matches
        gensig = Tuple{#=coords=# Tuple{Vararg{AbstractVector,N}},
                       #=lo=# Tuple{Vararg{Any,N}},
                       #=hi=# Tuple{Vararg{Any,N}},
                       #=weights=# Nothing
                       } where N
        neff3, var3 = invoke(KDE._neff_covar, gensig, (v,), lo(1), hi(1), nothing)
        @test neff3 == neff1
        @test var3 isa AbstractMatrix{Float64}
        @test only(var3) == var1


        # multidimensional covariances

        # using the same data multiple times is perfect correlation, so all entries
        # in the covariance matrix are identical (and equal to the variance of the data)
        #   2x2
        neff, covar = KDE._neff_covar((v, v), lo(2), hi(2), nothing)
        @test neff == length(v)
        @test covar == var1 .* ones(2, 2)
        #   3x3
        neff, covar = KDE._neff_covar((v, v, v), lo(3), hi(3), nothing)
        @test neff == length(v)
        @test covar == var1 .* ones(3, 3)
        # circularly-shifting one of the inputs decorrelates the inputs, so then the
        # covariance matrix should be approximately diagonal
        w = circshift(v, -1)
        #   2x2
        neff, covar = KDE._neff_covar((v, w), lo(2), hi(2), nothing)
        @test neff == length(v)
        @test covar ≈ var1 * I  atol=16/sqrt(length(v))
        #   3x3 (not diagonal)
        neff, covar = KDE._neff_covar((v, v, w), lo(3), hi(3), nothing)
        @test neff == length(v)
        Σ = [1 1 0
             1 1 0
             0 0 1] .* var1
        @test covar ≈ Σ  atol=16/sqrt(length(v))
    end

    # Test that the estimator approximately matches the asymptotic behavior for a
    # the known Gaussian distribution behavior.
    #   N.B. use very large numbers to reduce sample variance
    @testset "AMISE with N = $N" for N in Int.((1e6, 1e7, 1e8))
        atol = (sqrt(eps(1.0)) / N) ^ (1 // 5)  # scale error similarly to AMISE
        r = view(rv_norm_long, 1:N)
        t = G_amise(N, σ)
        h = KDE.bandwidth(estim, r, (-6σ, 6σ, KDE.Open))
        @test t ≈ h atol=atol
    end

    # Verify that the bandwidth estimator respects the lo/hi limits and excludes
    # out-of-bounds elements
    r = view(rv_norm_long, 1:256)
    h₀ = KDE.bandwidth(estim, r, (-6σ, 6σ, KDE.Closed))
    h₁ = KDE.bandwidth(estim, r, (0.0, 6σ, KDE.Closed))
    let z = r, γ = (4 // 3length(z))^(1 // 5)
        @test h₀ ≈ γ * std(z, corrected = false)
    end
    let z = filter(>=(0), r), γ = (4 // 3length(z))^(1 // 5)
        @test h₁ ≈ γ * std(z, corrected = false)
    end

    @testset "Non-float input types" begin
        # integer inputs are promoted to floats
        xi = round.(Int, 100 .* randn(500))
        bounds = (-600, 600, KDE.Open)
        @test (@inferred KDE.bandwidth(estim, xi, bounds)) isa Float64
        @test KDE.bandwidth(estim, xi, bounds) == KDE.bandwidth(estim, Float64.(xi), bounds)
    end

    @testset "Unitful numbers" begin
        σ′ = Quantity(rv_norm_σ, u"m")
        r′ = Quantity.(view(rv_norm_long, 1:100), u"m")
        @test (@inferred KDE.bandwidth(estim, r′, (-6σ′, 6σ′, KDE.Open))) isa Float64
    end

    # Test behavior under degenerate / exceptional cases
    @testset "Degenerate Cases" begin
        _, vvar = KDE._neff_covar((v,), lo(1), hi(1), nothing)
        z = true  # placeholder for identically-zero elements due to begin LowerTriangular

        # for uniform data where the the variance is zero...
        neff1, uvar1 = KDE._neff_covar((u,), lo(1), hi(1), nothing)
        @test neff1 == length(u)
        @test iszero(uvar1)
        # ...the bandwidth estimator always returns a non-zero value instead so that
        # a finite gaussian can be generated
        h = KDE.bandwidth(estim, u, (0.0, 2.0, KDE.Open))
        @test h > 0
        # and similar for 2x2 (where the covariance matrix is singular, with zero row/col
        # corresponding to the uniform data)
        neff, covar = KDE._neff_covar((u, v), lo(2), hi(2), nothing)
        @test [0  0  ;
               0 vvar] == covar
        H = KDE.bandwidth(estim, (u, v), (zip(lo(2), hi(2), open(2))...,))
        @test [true   z  ;
               true false] == isapprox.(H.L, 0.0, atol=sqrt(eps(1.0)))

        # the covariance is singular as well when the data is perfectly correlated
        # (as identical columns mean loss of rank)
        #   2x2
        neff, covar = KDE._neff_covar((v, v), lo(2), hi(2), nothing)
        @test [vvar vvar;
               vvar vvar] == covar
        H = KDE.bandwidth(estim, (v, v), (zip(lo(2), hi(2), open(2))...,))
        @test [false  z  ;
               false true] == isapprox.(H.L, 0.0, atol=sqrt(eps(1.0)))
        #   3x3
        neff, covar = KDE._neff_covar((v, u, v), lo(3), hi(3), nothing)
        @test [vvar 0 vvar;
                0   0   0 ;
               vvar 0 vvar] == covar
        H = KDE.bandwidth(estim, (v, u, v), (zip(lo(3), hi(3), open(3))...,))
        @test [false  z    z  ;
               true  true  z  ;
               false true true] == isapprox.(H.L, 0.0, atol=sqrt(eps(1.0)))
    end
end # Silverman Bandwidth

@testset "ISJ Bandwidth" begin
    import .KDE: ISJBandwidth, SilvermanBandwidth

    @testset "Internals" begin
        # Check that the implementation of ISJ.∂ʲ agrees with the analytic answer we
        # can derive for a Gaussian distribution
        h₀, σ₀, npts = 1.0, 2.1, 512  # arbitrary
        x = range(-6σ₀, 6σ₀, length = npts)
        Δx, g = step(x), gaussian(x, σ₀)
        # scale everything to effectively be Δx == 1, to match the internal assumption of the
        # implementation of ∂ʲ
        f̂ = FFTW.r2r(g, FFTW.REDFT10) .* Δx
        h, σ = h₀ / Δx, σ₀ / Δx
        for j in 0:7
            @test KDE.ISJ.∂ʲ(f̂, h, j) ≈ norm_G_conv_djK_dxj(σ, h, j) atol=sqrt(eps(1.0))
        end
    end

    # Test that the estimator approximately matches the asymptotic behavior for a
    # the known Gaussian distribution behavior.
    #   N.B. use very large numbers to reduce sample variance
    @testset "AMISE with N = $N" for N in Int.((1e6, 1e7, 1e8))
        atol = (sqrt(eps(1.0)) / N) ^ (1 // 5)  # scale error similarly to AMISE
        σ, v = rv_norm_σ, view(rv_norm_long, 1:N)
        t = G_amise(N, σ)
        h = KDE.bandwidth(ISJBandwidth(), v, (-6σ, 6σ, KDE.Open))
        @test t ≈ h atol=atol
    end

    # Given a bounded (truncated) distribution, the estimator should give a bandwidth
    # smaller if the boundary is incorrectly declared as open versus [half-]closed.
    let σ = rv_norm_σ
        v = filter(>(0), view(rv_norm_long, 1:20_000))
        open_h = KDE.bandwidth(ISJBandwidth(), v, (0.0, 6.0σ, KDE.Open))
        close_h = KDE.bandwidth(ISJBandwidth(), v, (0.0, 6.0σ, KDE.ClosedLeft))
        @test 4.5open_h < close_h
    end

    # The ISJ estimator fails in some cases. Easy examples are:
    #   1. Very small data sets.
    args = ([1.0, 1.1], (0.0, 2.0, KDE.Open))
    @test KDE.bandwidth(ISJBandwidth(fallback = true), args...) ==
          KDE.bandwidth(SilvermanBandwidth(), args...)
    @test_throws(ErrorException("ISJ estimator failed to converge. More data is needed."),
                 KDE.bandwidth(ISJBandwidth(fallback = false), args...))
    #   2. A uniform distribution on a finite interval.
    args = (collect(0.0:0.1:1.0), (0.0, 1.0, KDE.Closed))
    @test KDE.bandwidth(ISJBandwidth(fallback = true), args...) ==
          KDE.bandwidth(SilvermanBandwidth(), args...)
    @test_throws(ErrorException("ISJ estimator failed to converge. More data is needed."),
                 KDE.bandwidth(ISJBandwidth(fallback = false), args...))

    @testset "Non-float input types" begin
        # integer inputs are promoted to floats
        xi = round.(Int, 100 .* randn(500))
        estim = KDE.ISJBandwidth(fallback = false)
        bounds = (-600, 600, KDE.Open)
        @test (@inferred KDE.bandwidth(estim, xi, bounds)) isa Float64
        @test KDE.bandwidth(estim, xi, bounds) == KDE.bandwidth(estim, Float64.(xi), bounds)
    end

    @testset "Unitful numbers" begin
        σ = Quantity(rv_norm_σ, u"m")
        v = Quantity.(view(rv_norm_long, 1:100), u"m")
        @test (@inferred KDE.bandwidth(KDE.ISJBandwidth(fallback = false), v, (-6σ, 6σ, KDE.Open))) isa Float64
    end

    @testset "Partially Discretized Data" begin
        silv = KDE.SilvermanBandwidth()
        isjh = KDE.ISJBandwidth(binning = KDE.HistogramBinning())
        isjl = KDE.ISJBandwidth(binning = KDE.LinearBinning())

        # choose a large number so that the distribution is well sampled
        N = 200_000
        rng = StableRNG(1)
        # Sample
        #   x ~ Gamma(α = 7/2, θ = 2/7)
        # without Distributions.jl. Let ν = 7 so that α = ν/2, θ = 2/ν:
        #   x ~ Gamma(ν/2, 2/ν)
        # Multiply the scale factor by ν to eliminate it
        #  νx ~ Gamma(ν/2, 2)
        # which is a special case related to the Chisq distribution:
        #  νx ~ Chisq(ν)
        #   x ~ Chisq(ν) / ν
        # Finally, Chisq is the sum of squared random deviates:
        #   x ~ sum(abs2, randn(ν)) / ν
        α = 7 // 2
        ν = Int(2α)
        X = [sum(abs2, randn(rng, ν)) / ν for _ in 1:N]

        bounds = (0.0, Inf, KDE.ClosedLeft)
        bw_silv = KDE.bandwidth(silv, X, bounds)
        bw_isjh = KDE.bandwidth(isjh, X, bounds)
        bw_isjl = KDE.bandwidth(isjl, X, bounds)
        # the silverman bandwidth is greater than the ISJ bandwidth estimate, but the ISJ
        # bandwidth is still roughly bounded to a similar magnitude
        @test 0.6bw_silv < bw_isjh < bw_silv
        # and the histogramming and linear binning are approximately the same
        @test bw_isjh ≈ bw_isjl  rtol = 0.01

        function discretize(raw, δ = 1e-3; w = 0.25, b = 4, ϵ = 0.2)
            local rng = StableRNG(2)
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

        #=
        function generate_sweep(raw)
            sweep = 2.0 .^ range(-2, 2, 1500)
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
        scale, bw_hist, bw_linr = generate_sweep(X)
        =#
        # then plot bw_hist and bw_linr to choose a δ that gives a representatively-low estimate
        δ = 1.7145760557683323e-3
        # perodicity (relative to scale) and fraction in the coarse scale
        b, w = 4, 0.25
        # retained jitter within the bin scale
        ϵ = 0.2

        Y = discretize(X, δ; w, b, ϵ)

        # with the rounding biases, the histogram binning will shrink to much smaller
        # bandwidth from the comb-like pattern in the histogram
        bw_isjh_dsc = KDE.bandwidth(isjh, Y, bounds)
        @test bw_isjh_dsc < bw_isjh / 4
        @test bw_isjh_dsc < bw_isjl / 4
        # in contrast, the linear binning will smooth over the discretization and recover an
        # approximately comparable bandwidth as the unadjusted data
        bw_isjl_dsc = KDE.bandwidth(isjl, Y, bounds)
        @test bw_isjl_dsc ≈ bw_isjh  rtol = 1e-2
        @test bw_isjl_dsc ≈ bw_isjl  rtol = 1e-3

        # the default is to use linear binning for the more invariant effect it has
        @test KDE.bandwidth(KDE.ISJBandwidth(), Y, bounds) ≈ bw_isjl_dsc
    end
end  # ISJ Bandwidth


# "normal" estimators have a bias that scales like O(h^2); the histogramming steps are
# given a sentinel of 0 in order to indicate them as fundamentally different, but the
# difference has no impact on the automatic bandwidth.
@test KDE.estimator_order(KDE.HistogramBinning) == 0
@test KDE.estimator_order(KDE.LinearBinning) == 0
@test KDE.estimator_order(KDE.BasicKDE) == 1
@test KDE.estimator_order(KDE.LinearBoundaryKDE) == 1

# The bandwidth in the initialization step is made wider for the MultiplicativeBiasKDE
# method due to it being a higher-order estimator.
@test KDE.estimator_order(KDE.MultiplicativeBiasKDE) == 2
let N = 1_000, σ = rv_norm_σ, v = view(rv_norm_long, 1:N),
    bandwidth = KDE.SilvermanBandwidth(), bounds = (-6σ, 6σ, KDE.Open)
    h₀ = KDE.bandwidth(bandwidth, v, bounds)
    h₁ = KDE.init(KDE.MultiplicativeBiasKDE(), (v,); bandwidth, bounds)[3].bandwidth[1]
    @test h₁ / h₀ ≈ N ^ (1//5 - 1//9)
end
