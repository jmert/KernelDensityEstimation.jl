import LinearAlgebra: Cholesky, I, ldiv!, rdiv!, rmul!
import Logging: @warn
@static if VERSION < v"1.9"
    import Base: invokelatest
end


function bounds(::Any, spec::Any)
    throw(ArgumentError("Unknown how to interpret bounds `$spec` as interval and boundary condition"))
end

"""
    BoundsSpec = Tuple{Union{<:Number,Nothing},
                       Union{<:Number,Nothing},
                       Union{Boundary.T,Symbol,Nothing}}

A "complete" specification of the bounds of a dimension, providing the lower/left
and upper/right limits and the corresponding boundary condition(s).

See also: [`BoundsLims`](@ref), [`Boundary`](@ref)
"""
const BoundsSpec = Tuple{Union{<:Number,Nothing},
                         Union{<:Number,Nothing},
                         Union{Boundary.T,Symbol,Nothing}}

"""
    BoundsLims = Tuple{Union{<:Number,Nothing},
                       Union{<:Number,Nothing}}

An "incomplete" specification of the bounds of a dimension, providing only the lower/left
and upper/right limits.
The unspecified boundary condition is assumed to be [`Open`](@ref Boundary).

See also: [`BoundsSpec`](@ref)
"""
const BoundsLims = Tuple{Union{<:Number,Nothing}, Union{<:Number,Nothing}}

"""
    BoundsArgs = Union{Nothing, BoundsSpec, BoundsLims}

Either of the incomplete/complete bounds specifications [`BoundsLims`](@ref) and
[`BoundsSpec`](@ref), respectively, or the "missing" specification `nothing` which is
interpreted as the inferred open interval `(nothing, nothing, Open)`.

See also: [`BoundsSpec`](@ref), [`BoundsLims`](@ref), [`Boundary`](@ref)
"""
const BoundsArgs = Union{Nothing, BoundsSpec, BoundsLims}

"""
    specs′ = bounds(data::Tuple{Vararg{AbstractVector,N}},
                    specs::Tuple{Vararg{BoundsSpec,N}}) where {N}

In 1D where `data = (x,)` and `specs = ((lo, hi, bc),)`, refine the interval `lo` to `hi`
and boundary condition `bc` to replace values of `nothing` with appropriate values based on
the data in vector `x`.

- If either `lo` or `hi` are nothing, the extrema are used to refine to finite bounds.

- If `boundary` is nothing, the values of `lo` and hi` are used to infer the boundary
  conditions — a finite value corresponds to a closed boundary condition, whereas an
  appropriately-signed infinity implies an open boundary.

The boundary condition cannot be `nothing` if either of the interval endpoints are as well.

In higher dimensions, each element in the `data` and `specs` tuples are processed as a pair
in the same manner as for 1D.

## Examples
```jldoctest; setup = :(import .KDE: bounds; using .KDE.Boundary)
julia> # lo and hi are inferred from data vector
       bounds((-1:0.1:1,), ((nothing, nothing, :closed),))
((-1.0, 1.0, Closed),)

julia> # only hi is inferred from the data
       bounds((-1:0.1:1,), ((0, nothing, :closedleft),))
((0.0, 1.0, ClosedLeft),)

julia> # open intervals are inferred given the infinities
       bounds((-1:0.1:1,), ((-Inf, Inf, nothing),))
((-1.0, 1.0, Open),)

julia> # two dimensional case
       bounds((-1:0.1:1, 0:0.5:5.0), ((nothing, nothing, :open), (nothing, nothing, :closed)))
((-1.0, 1.0, Open), (0.0, 5.0, Closed))
```
"""
function bounds(data::Tuple{Vararg{AbstractVector,N}},
                specs::Tuple{Vararg{BoundsSpec,N}}
                ) where {N}
    return ntuple(Val(N)) do ii
        x = data[ii]
        lo, hi, boundary = specs[ii]
        T = float(eltype(x))

        isvalid(v, neg) = isnothing(v) || isfinite(v) || (isinf(v) && signbit(v) == neg)
        isvalid(lo, true)  || throw(ArgumentError("Invalid lower bound: `lo = $lo`"))
        isvalid(hi, false) || throw(ArgumentError("Invalid upper bound: `hi = $hi`"))

        # infer the boundary condition if it is not explicitly given
        if isnothing(boundary)
            if isnothing(lo) || isnothing(hi)
                throw(ArgumentError("Cannot infer boundary conditions with unspecified limits `lo = $lo`, `hi = $hi`"))
            end
            bc = (isfinite(lo) && isfinite(hi)) ? Closed :
                 (isfinite(lo) && isinf(hi)) ? ClosedLeft :
                 (isfinite(hi) && isinf(lo)) ? ClosedRight :
                 Open
        else
            bc = convert(Boundary.T, boundary)
        end

        # now normalize ±∞ as `nothing` to infer limits from the data
        lo = !isnothing(lo) && isinf(lo) ? nothing : lo
        hi = !isnothing(hi) && isinf(hi) ? nothing : hi

        # refine missing values of lo, hi where necessary
        if isnothing(lo) || isnothing(hi)
            a = b = first(x)
            for xi in x
                a = min(a, xi)
                b = max(b, xi)
            end
            # refine limits where necessary
            lo′ = isnothing(lo) ? T(a) : T(lo)
            hi′ = isnothing(hi) ? T(b) : T(hi)
        else
            lo′, hi′ = T(lo), T(hi)
        end
        return (lo′, hi′, bc)::Tuple{T,T,Boundary.T}
    end
end

# accept and fill in incomplete specifications
function bounds(data::Tuple{Vararg{AbstractVector,N}},
                spec::Tuple{Vararg{BoundsArgs,N}}) where {N}
    spec′ = ntuple(Val(N)) do ii
        s = spec[ii]
        return s isa Nothing ? (nothing, nothing, Open) :
               s isa BoundsSpec ? s : (s..., Open)
    end
    return bounds(data, spec′)
end
# and similar for the base where nothing is provided
"""
    domain = bounds(data::Tuple{Vararg{AbstractVector,N}}, ::Nothing) where {N}

Infers the domain over all dimensions in `data` assuming open intervals.
"""
function bounds(data::Tuple{Vararg{AbstractVector,N}}, ::Nothing) where {N}
    return bounds(data, ntuple(_ -> nothing, Val(N)))
end

# special cases for 1D
"""
    bounds(data::Tuple{AbstractVector}, spec::Union{BoundsLims,BoundsSpec})

Special case of [`bounds`](@ref bounds(::NTuple{N,AbstractVector}, ::Tuple{Vararg{BoundsSpec,N}}) where {N})
for univariate data which accepts a bounds specification without the wrapping tuple.

## Examples
```jldoctest; setup = :(import .KDE: bounds)
julia> bounds(([1.0, 2.0],), (0.0, nothing))
((0.0, 2.0, KernelDensityEstimation.Boundary.Open),)
```
"""
bounds(data::Tuple{AbstractVector}, spec::Union{BoundsLims,BoundsSpec}) = bounds(data, (spec,))

"""
    bounds(data::AbstractVector, spec::Union{BoundsLims,BoundsSpec})

Special case of [`bounds`](@ref bounds(::NTuple{N,AbstractVector}, ::Tuple{Vararg{BoundsSpec,N}}) where {N})
for univariate data which accepts the arguments without the wrapping tuples.

## Examples
```jldoctest; setup = :(import .KDE: bounds)
julia> bounds([1.0, 2.0], (0.0, nothing))
((0.0, 2.0, KernelDensityEstimation.Boundary.Open),)
```
"""
bounds(data::AbstractVector, spec::Union{BoundsLims,BoundsSpec}) = bounds((data,), (spec,))


"""
    neff = effective_samples(
        data::Tuple{Vararg{AbstractVector,N}},
        bounds::Tuple{Vararg{BoundsSpec,N}},
        weights::Union{Nothing,AbstractVector} = nothing
    ) where {N}

Calculate the effective sample size of the given `weights` using the Kish effective
sample size definition

```math
    n_\\mathrm{eff} = \\frac{\\left(\\sum_i w_i\\right)^2}{\\sum_i w_i^2}
```

where weights corresponding to `data` not within the given `bounds` are skipped.

## Extended help

See also:
- <https://search.r-project.org/CRAN/refmans/svyweight/html/eff_n.html>
- <https://en.wikipedia.org/wiki/Weighted_arithmetic_mean#Reliability_weights>
"""
function effective_samples(data::Tuple{Vararg{AbstractVector,N}},
                           bounds::Tuple{Vararg{BoundsSpec,N}},
                           weights::Union{Nothing,AbstractVector} = nothing) where {N}
    Z = ntuple(identity, Val(N))
    eltypes = map(_unitless ∘ eltype, data)
    U = typeof(mapreduce(oneunit, *, eltypes))

    I = eachindex(data...)
    if !isnothing(weights)
        I = eachindex(I, weights)
    end
    wsum = zero(U)
    wsqr = zero(U)
    for ii in I
        indomain = mapreduce(&, Z) do j
            (bounds[j][1] ≤ @inbounds(data[j][ii]) ≤ bounds[j][2])::Bool
        end
        indomain || continue
        wsum += isnothing(weights) ? one(wsum) : weights[ii]
        wsqr += isnothing(weights) ? one(wsqr) : weights[ii]^2
    end
    return wsum^2 / wsqr
end


"""
    MultivariateKDE{T, N, R<:Tuple{Vararg{AbstractRange,N}, V<:AbstractVector{T}} <: AbstractKDE{T, N}

## Fields

- `axes::R`: An `N`-tuple of the locations (bin centers) along the axes of the density
  estimate. Each axis is a range type with uniform [`step`](@extref `Base.step`) size.
- `density::V`: An `N`-dimensional array with element type `T` of the density estimate values.

See also [`UnivariateKDE`](@ref) and [`BivariateKDE`](@ref).
"""
struct MultivariateKDE{T, N, R<:Tuple{Vararg{AbstractRange,N}}, V<:AbstractArray{T,N}} <: AbstractKDE{T, N}
    axes::R
    density::V
end

multivariate_type_from_axis_eltypes(eltypes::Type...) = _mvtype_eltypes(eltypes)
function _mvtype_eltypes(eltypes::P) where {N, P<:NTuple{N,Type}}
    T = _invunit(typeof(mapreduce(oneunit ∘ float, *, eltypes)))
    R = map(eltypes) do Ti
        Tf = float(Ti)
        typeof(zero(Tf):oneunit(Tf):zero(Tf))
    end
    V = Array{T,N}
    return MultivariateKDE{T,N,Tuple{R...},V}
end

function _show_mvtype(io, K::MultivariateKDE{T, N}) where {T, N}
    print(io, MultivariateKDE, '{', T, ", ", N, '}')
end
_show_mvaxes(io, K::MultivariateKDE) = show(io, K.axes)
function Base.show(io::IO, K::MultivariateKDE{T,N}) where {T,N}
    if get(io, :compact, false)::Bool
        _show_mvtype(io, K)
        print(io, "(…)")
    else
        if get(io, :limit, false)::Bool
            io′ = IOContext(io, :compact => true)

            _show_mvtype(io, K)
            print(io, "(")
            _show_mvaxes(io′, K)
            print(io, ", ")
            show(io′, K.density)
            print(io, ')')
        else
            invoke(show, Tuple{typeof(io), Any}, io, K)
        end
    end
end

Base.:(==)(K1::MultivariateKDE, K2::MultivariateKDE) = K1.axes == K2.axes && K1.density == K2.density
Base.hash(K::MultivariateKDE, h::UInt) = hash(K.density, hash(K.axes, hash(:MultivariateKDE, h)))


"""
    UnivariateKDE{T, R, V} = MultivariateKDE{T, 1, Tuple{R}, V}

A simplifying alias of a 1-dimensional [`MultivariateKDE`](@ref) structure.

## Properties

The following properties are defined to supplement the fields of the underlying
[`MultivariateKDE`](@ref) struct.

- `x`: An alias for the first (and only) axis; i.e. `K.x == K.axes[1]`
- `f`: An alias for the name `density` (for backwards compatibility).
"""
const UnivariateKDE{T,R,V} = MultivariateKDE{T,1,Tuple{R},V}

function UnivariateKDE(x::Tuple{AbstractRange}, v::AbstractVector)
    T = eltype(v)
    R = typeof(x)
    V = typeof(v)
    return MultivariateKDE{T,1,R,V}(x, v)
end
UnivariateKDE(x::AbstractRange, v::AbstractVector) = UnivariateKDE((x,), v)

Base.propertynames(::UnivariateKDE) = (fieldnames(UnivariateKDE)..., :x, :f)
function Base.getproperty(K::UnivariateKDE, sym::Symbol)
    sym == :x && return getfield(K, :axes)[1]
    sym == :f && return getfield(K, :density)
    return getfield(K, sym)
end
function _show_mvtype(io, K::UnivariateKDE{T, N}) where {T, N}
    if isdefined(Base, :ispublic)
        print(io, UnivariateKDE, '{', T, '}')
    else
        print(io, MultivariateKDE, '{', T, ", 1}")
    end
end
_show_mvaxes(io, K::UnivariateKDE{T}) where {T} = show(io, K.x)

# define basic iteration syntax to destructure the contents of a UnivariateKDE;
#   note that property destructuring syntax should be preferred, but that is not available
#   until Julia 1.8, so include this for more convenient use in older Julia versions
Base.iterate(estim::UnivariateKDE) = iterate(estim, Val(:x))
Base.iterate(estim::UnivariateKDE, ::Val{:x}) = (estim.x, Val(:f))
Base.iterate(estim::UnivariateKDE, ::Val{:f}) = (estim.f, Val(:done))
Base.iterate(estim::UnivariateKDE, ::Val{:done}) = nothing


"""
    BivariateKDE{T, R, V} = MultivariateKDE{T, 2, R, V}

A simplifying alias of a 2-dimensional [`MultivariateKDE`](@ref) structure.

## Properties

The following properties are defined to supplement the fields of the underlying
[`MultivariateKDE`](@ref) struct.

- `x`: An alias for the first axis; i.e. `K.x == K.axes[1]`
- `y`: An alias for the first (and last) axis; i.e. `K.y == K.axes[2]`
- `f`: An alias for the name `density` (for consistency with `UnivariateKDE`)
"""
const BivariateKDE{T,R,V} = MultivariateKDE{T,2,R,V}

function BivariateKDE(xy::Tuple{AbstractRange,AbstractRange}, v::AbstractMatrix)
    T = eltype(v)
    R = typeof(xy)
    V = typeof(v)
    return MultivariateKDE{T,2,R,V}(xy, v)
end
BivariateKDE(x::AbstractRange, y::AbstractRange, v::AbstractMatrix) = BivariateKDE((x, y), v)

Base.propertynames(::BivariateKDE) = (fieldnames(BivariateKDE)..., :x, :y, :f)
function Base.getproperty(K::BivariateKDE, sym::Symbol)
    sym == :x && return getfield(K, :axes)[1]
    sym == :y && return getfield(K, :axes)[2]
    sym == :f && return getfield(K, :density)
    return getfield(K, sym)
end
function _show_mvtype(io, K::BivariateKDE{T, N}) where {T, N}
    if isdefined(Base, :ispublic)
        print(io, BivariateKDE, '{', T, '}')
    else
        print(io, MultivariateKDE, '{', T, ", 2}")
    end
end
_show_mvaxes(io, K::BivariateKDE{T}) where {T} = (show(io, K.x); print(io, ", "); show(io, K.y))

Base.iterate(estim::BivariateKDE) = iterate(estim, Val(:x))
Base.iterate(estim::BivariateKDE, ::Val{:x}) = (estim.x, Val(:y))
Base.iterate(estim::BivariateKDE, ::Val{:y}) = (estim.y, Val(:f))
Base.iterate(estim::BivariateKDE, ::Val{:f}) = (estim.f, Val(:done))
Base.iterate(estim::BivariateKDE, ::Val{:done}) = nothing


"""
    MultivariateKDEInfo{U,N} <: AbstractKDEInfo{U,N}

Information about the density estimation process, providing insight into both the
entrypoint parameters and some internal state variables.

# Extended help

## Type parameters

- `U`: A unitless element type compatible with the density estimate.
- `N`: The dimensionality of the density estimate.

## Fields

- `method::`[`AbstractKDEMethod`](@ref):
  The estimation method used to generate the KDE.

- `bounds::Any`:
  The bounds specification of the estimate as passed to [`init()`](@ref), prior to making
  it concrete via calling [`bounds()`](@ref).

- `domain::Union{Nothing, Tuple{Vararg{Tuple{Ei,Ei,Boundary.T} where Ei,N}}}`:
  A tuple of the concrete range and boundary conditions of the density estimate axes after
  calling [`bounds()`](@ref) with the value of the `.bounds` field **before** adding any
  requisite padding for open boundary conditions.

- `bwratio::Union{Nothing, NTuple{N,U}}`:
  The ratio between the bandwidth and the width of a histogram bin for each axis, used only
  when the number of bins is not explicitly provided.

- `nbins::Union{Nothing,NTuple{N,Int}}`:
  The number of requested bins along each axis.
  If `nothing`, then the number of bins is calculated using the padded domain of the
  density estimate, the bandwidth, and the ratio `.bwratio`.

- `neffective::U`:
  Kish's effective sample size of the data, which equals the number of samples for
  uniformly weighted data.

- `bandwidth_alg::Union{Nothing,`[`AbstractBandwidthEstimator`](@ref)`}`:
  Algorithm used to estimate an appropriate bandwidth, if a concrete value was not
  provided to the estimator, otherwise `nothing`.

- `bandwidth::Union{Nothing,U,<:AbstractMatrix{U}}`:
  The bandwidth of the convolution `kernel`.

- `kernel::Union{Nothing,`[`MultivariateKDE`](@ref)`{U,N}}`:
  The convolution kernel used to smooth the density estimate.
"""
mutable struct MultivariateKDEInfo{U,N,
                                   D<:Tuple{Vararg{Tuple{Ei,Ei,Boundary.T} where Ei,N}},
                                   B<:Union{U, Cholesky{U, <:AbstractMatrix{U}}},
                                   K<:MultivariateKDE{U,N}
                                  } <: AbstractKDEInfo{U,N}
    method::AbstractKDEMethod
    bounds::Any
    domain::Union{Nothing,D}
    bwratio::Union{Nothing,NTuple{N,U}}
    nbins::Union{Nothing,NTuple{N,Int}}
    neffective::U
    bandwidth_alg::Union{Nothing,AbstractBandwidthEstimator}
    bandwidth::Union{Nothing,B}
    kernel::Union{Nothing,K}
end
function MultivariateKDEInfo{U,N,D,B,K}(method::AbstractKDEMethod) where {U,N,D,B,K}
    return MultivariateKDEInfo{U,N,D,B,K}(
            method, #=bounds=#nothing, #=domain=#nothing, #=bwratio=#nothing,
            #=nbins=#nothing, #=neffective=#NaN, #=bandwidth_alg=#nothing,
            #=bandwidth=#nothing, #=kernel=#nothing)
end

multivariateinfo_basetype(::Type{<:MultivariateKDEInfo{U}}) where {U} = U

multivariateinfo_type_from_axis_eltypes(eltypes::Type...) = _mvtypeinfo_eltypes(eltypes)

# change the storage type of the cholesky factorization
function multivariateinfo_type_with_choltype(
        ::Type{<:MultivariateKDEInfo{U, N, D, B, K}},
        ::Type{<:Cholesky{U, M}}
    ) where {U, N, D, B, K, T, M<:AbstractMatrix{T}}
    return MultivariateKDEInfo{U, N, D, Cholesky{U, M}, K}
end

function _mvtypeinfo_eltypes(eltypes::P) where {N,P<:NTuple{N,Type}}
    # calculate the combined (unitful) type of the density
    T = _invunit(typeof(mapreduce(oneunit, *, eltypes)))
    # and then use that to get a common unitless type
    U = _unitless(T)
    # domains are axis-dependent
    D = map(eltypes) do Ei
        Tuple{Ei, Ei, Boundary.T}
    end
    # the bandwidth matrix and kernel are unitless
    B = N == 1 ? U : Cholesky{U, Matrix{U}}
    K = multivariate_type_from_axis_eltypes(ntuple(_ -> U, Val(N))...)
    return MultivariateKDEInfo{U,N,Tuple{D...},B,K}
end
@static if VERSION < v"1.8"
    # For Julia v1.9, the above definition infers a concrete return type, but it does not
    # for earlier versions. Specifically, the compiler appears to give up on maintaining
    # a precise type for `Tuple{D...}` (where `D <: Tuple`).
    #
    # To ensure type stability for the most common cases, add special-case definitions for
    # the univariate and bivariate cases.

    function _mvtypeinfo_eltypes((E1,)::Tuple{Type})
        T = _invunit(E1)
        U = _unitless(T)
        D = Tuple{Tuple{E1, E1, Boundary.T}}
        B = U
        K = multivariate_type_from_axis_eltypes(U)
        return MultivariateKDEInfo{U,1,D,B,K}
    end
    function _mvtypeinfo_eltypes((E1, E2)::Tuple{Type, Type})
        T = _invunit(typeof(oneunit(E1) * oneunit(E2)))
        U = _unitless(T)
        D = Tuple{Tuple{E1, E1, Boundary.T}, Tuple{E2, E2, Boundary.T}}
        B = Cholesky{U, Matrix{U}}
        K = multivariate_type_from_axis_eltypes(U, U)
        return MultivariateKDEInfo{U,2,D,B,K}
    end
end


function _show_mvinfotype(io, info::MultivariateKDEInfo{T,N}) where {T,N}
    print(io, MultivariateKDEInfo, '{', T, ", ", N, '}')
end

function Base.show(io::IO, info::MultivariateKDEInfo)
    if get(io, :compact, false)::Bool
        _show_mvinfotype(io, info)
        print(io, "(…)")
    else
        if get(io, :limit, false)::Bool
            _show_mvinfotype(io, info)
            first = true
            print(io, '(')
            for fld in fieldnames(typeof(info))
                !first && print(io, ", ")
                print(io, fld, " = ")
                show(io, getfield(info, fld))
                first = false
            end
            print(io, ')')
        else
            invoke(show, Tuple{typeof(io), Any}, io, info)
        end
    end
end

let wd = maximum(map(length ∘ string, fieldnames(MultivariateKDEInfo)))
    function Base.show(io::IO, ::MIME"text/plain", info::MultivariateKDEInfo)
        _show_mvinfotype(io, info)
        println(io, ':')

        for fld in fieldnames(typeof(info))
            print(io, lpad(fld, wd + 2), ": ")
            show(io, getproperty(info, fld))
            println(io)
        end
    end
end

"""
    UnivariateKDEInfo{U, D, B, K} = MultivariateKDEInfo{U, 1, D, B, K}

A simplifying alias of a 1-dimensional [`MultivariateKDEInfo`](@ref) structure.
"""
const UnivariateKDEInfo{U,D,B,K} = MultivariateKDEInfo{U,1,D,B,K}

function _show_mvinfotype(io, info::UnivariateKDEInfo{U}) where {U}
    if isdefined(Base, :ispublic)
        print(io, UnivariateKDEInfo, '{', U, '}')
    else
        print(io, MultivariateKDEInfo, '{', U, ", 1}")
    end
end

"""
    BivariateKDEInfo{U, D, B, K} = MultivariateKDEInfo{U, 1, D, B, K}

A simplifying alias of a 2-dimensional [`MultivariateKDEInfo`](@ref) structure.
"""
const BivariateKDEInfo{U,D,B,K} = MultivariateKDEInfo{U,2,D,B,K}

function _show_mvinfotype(io, info::BivariateKDEInfo{U}) where {U}
    if isdefined(Base, :ispublic)
        print(io, BivariateKDEInfo, '{', U, '}')
    else
        print(io, MultivariateKDEInfo, '{', U, ", 2}")
    end
end



@noinline function _warn_unused(kwargs)
    @nospecialize
    @warn "Unused keyword argument(s)" kwargs=kwargs
    return nothing
end

"""
    data, weights, info = init(
            method::AbstractKDEMethod,
            data::Tuple{Vararg{AbstractVector,N}},
            weights::Union{Nothing,<:AbstractVector} = nothing;
            bounds::Any = nothing,
            bwratio::Union{Nothing,Tuple{Vararg{Real,N}}} = nothing,
            nbins::Union{Nothing,Tuple{Vararg{Integer,N}}} = nothing,
            bandwidth::Union{<:Real,<:Cholesky,<:AbstractBandwidthEstimator} = ISJBandwidth(),
            kwargs...
        ) where {K<:AbstractKDEMethod, N}
"""
function init(
        method::AbstractKDEMethod,
        data::Tuple{Vararg{AbstractVector, N}},
        weights::Union{Nothing, <:AbstractVector} = nothing;
        bounds::Any = nothing,
        bwratio::Union{Nothing, Tuple{Vararg{Real, N}}} = nothing,
        nbins::Union{Nothing, Tuple{Vararg{Integer, N}}} = nothing,
        bandwidth::Union{<:Real, <:Cholesky, <:AbstractBandwidthEstimator} = SilvermanBandwidth(),
        kwargs...
    ) where {N}
    @nospecialize method bounds

    # Warn if we received any parameters which should have been consumed earlier in
    # the pipeline
    if length(kwargs) > 0
        invokelatest(_warn_unused, kwargs)::Nothing
    end

    # refine to the concrete type of `domain` from the unspecialized `bounds::Any`
    D = ntuple(Val(N)) do i
        Ei = float(eltype(data[i]))
        Tuple{Ei, Ei, Boundary.T}
    end
    domain = KernelDensityEstimation.bounds(data, bounds)::Tuple{D...}

    return _init(method, data, weights, bounds, domain, bwratio, nbins, bandwidth)
end

function _init(
        method::AbstractKDEMethod,
        data::Tuple{Vararg{AbstractVector, N}},
        weights::Union{Nothing, <:AbstractVector},
        bounds::Any,
        domain::Tuple{Vararg{Tuple{Ei, Ei, Boundary.T} where Ei, N}},
        bwratio::Union{Nothing, Tuple{Vararg{Real, N}}},
        nbins::Union{Nothing, Tuple{Vararg{Integer, N}}},
        bandwidth::Union{<:Real, <:Cholesky, <:AbstractBandwidthEstimator},
    ) where {N}
    @nospecialize method

    mvitype = multivariateinfo_type_from_axis_eltypes(map(eltype, data)...)
    U = multivariateinfo_basetype(mvitype)

    if N == 1
        bandwidth isa Cholesky && throw(ArgumentError("univariate bandwidth must be a real scalar"))
    elseif bandwidth isa Real
        bandwidth = Cholesky(U(bandwidth) * I(N), 'L', 0)
        mvitype = multivariateinfo_type_with_choltype(mvitype, typeof(bandwidth))
    elseif bandwidth isa Cholesky
        if eltype(bandwidth) != U
            bandwidth = convert(Cholesky{U}, bandwidth)
        end
        mvitype = multivariateinfo_type_with_choltype(mvitype, typeof(bandwidth))
    end

    info = mvitype(method)
    info.bounds = bounds
    info.bwratio = isnothing(bwratio) ? ntuple(_ -> 8one(U), Val(N)) : bwratio
    info.domain = domain
    info.nbins = nbins
    info.neffective = neff = effective_samples(data, domain, weights)

    # Estimate bandwidth from data, as necessary
    if bandwidth isa AbstractBandwidthEstimator
        info.bandwidth_alg = bandwidth
        bw = KernelDensityEstimation.bandwidth(bandwidth, data, domain, weights)
        m = estimator_order(typeof(method))
        # Use a larger bandwidth for higher-order estimators which achieve lower bias
        # See Lewis (2019) Eqn 32, 41 and Footnote 10 (N.B. Eqn 41 and Footnote 10 use
        # different expressions) and also Hansen (2009) Sec 2.11 (which helps clarify).
        if m > 1
            # p = 1 // (4 + N) - 1 // (4m + N)
            p = inv(U(4 + N)) - inv(U(4m + N))
            if N == 1
                bw *= neff ^ p
            else
                rmul!(bw.UL, neff ^ p)
            end
        end
        info.bandwidth = bw
    else
        info.bandwidth = bandwidth
    end

    return data, weights, info
end


function _bandwidth_bbox(info::MultivariateKDEInfo{U,N}) where {U,N}
    # Extract the bandwidth, in a form useful to expanding the ranges of the coordinate
    # axes. For the univariate case, this is trivial, but for multivariate densities, we
    # must interpret the Gaussian covariance and project to the coordinate axes.

    bandwidth = something(info.bandwidth)
    bbox = if N == 1
        # univariate case is a scalar
        (bandwidth,)
    elseif N == 2
        # special-case 2D version of general case
        L = bandwidth.L
        (L[1, 1], hypot(L[2, 1], L[2, 2]))
    else
        # the bounding box coordinates {x_i} that contains the 1σ contour of the Gaussian
        # is given by the expression
        #   x_i = \sqrt{Σ_ii} = \sqrt{l_i ⋅ l_i}
        # where l_i = L{ji} is the i-th row of the Cholesky lower factor matrix
        let L = bandwidth.L
            ntuple(Val(N)) do ii
                sqrt(sum(abs2, @view L[ii, :]))
            end
        end
    end
    return bandwidth, bbox
end

function _domain_to_edgeranges(info::MultivariateKDEInfo{U,N}) where {U,N}
    domain = something(info.domain)
    bwratio = something(info.bwratio)
    nbins = info.nbins
    _, bbox = _bandwidth_bbox(info)
    return _domain_to_edgeranges(domain, bwratio, nbins, bbox)
end
function _domain_to_edgeranges(
        domain::Tuple{Vararg{Tuple{Any, Any, Boundary.T}, N}},
        bwratio::Tuple{Vararg{U, N}},
        nbins::Union{Tuple{Vararg{Int, N}}, Nothing},
        bbox::Tuple{Vararg{U, N}},
    ) where {U, N}
    return ntuple(Val(N)) do ii
        lo, hi, bc = domain[ii]
        bw = bbox[ii] * oneunit(lo)
        ratio = bwratio[ii]

        # Expand the bounds if the bound(s) are open
        lo -= (bc == Closed || bc == ClosedLeft) ? zero(lo) : 8bw
        hi += (bc == Closed || bc == ClosedRight) ? zero(hi) : 8bw

        # Calculate the number of bins to use in the histogram
        if isnothing(nbins)
            nbins′ = max(1, round(Int, ratio * (hi - lo) / bw))
        else
            nbins′ = Int(nbins[ii])
            nbins′ > 0 || throw(ArgumentError("nbins must be a positive integer"))
        end

        return LinRange(lo, hi, nbins′ + 1)
    end
end

function _edgerange_to_centers(edges::Tuple{Vararg{AbstractRange,N}}) where {N}
    return ntuple(Val(N)) do ii
        edge = edges[ii]
        lo, hi = first(edge), last(edge)
        if lo == hi
            return range(lo, lo, length = 1)
        else
            nbins = length(edge) - 1
            Δ = (hi - lo) / nbins / 2
            return range(lo + Δ, hi - Δ, length = nbins)
        end
    end
end

function estimate(M::AbstractKDEMethod, data::Tuple{Vararg{AbstractVector}}, weights = nothing; kwargs...)
    return estimate(M, init(M, data, weights; kwargs...)...)
end


estimator_order(::Type{<:AbstractBinningKDE}) = 0

function estimate(method::AbstractBinningKDE,
                  data::Tuple{Vararg{AbstractVector, N}},
                  weights::Union{Nothing, <:AbstractVector},
                  info::MultivariateKDEInfo{U,N}) where {U,N}
    edges = _domain_to_edgeranges(info)
    f = Histogramming._histogram(method, data, edges; weights)
    centers = _edgerange_to_centers(edges)

    # store the histogram as a density estimate
    eltypes = map(eltype, data)
    estim_type = multivariate_type_from_axis_eltypes(eltypes...)
    estim = estim_type(centers, f)

    # populate the info with a kronecker-delta kernel
    eltypes_u = map(_unitless, eltypes)
    kernel_type = multivariate_type_from_axis_eltypes(eltypes_u...)
    kernel_axes = map(R -> range(zero(R), zero(R), length = 1), eltypes_u)
    info.kernel = kernel_type(kernel_axes, ones(eltype(kernel_type), ntuple(_ -> 1, Val(N))...))

    return estim, info
end


# specialized 1D case
function kernel_gaussian((x,)::Tuple{StepRangeLen}, σ::Real)
    # N.B. Mathematically normalizing the kernel with the expected factor of
    #          Δx / σ / sqrt(2T(π))
    #      breaks down when σ << Δx. Instead of trying to work around that, take the easy
    #      route and just post-normalize an unnormalized calculation.
    s = zero(σ)

    # N.B. Given x[ii] must be calculated, benchmarking shows it's faster to compute and
    #      store in g and then follow-up with actually calculating the Gaussian, seemingly
    #      because this version vectorizes calculating x[ii] (whereas the next loop's
    #      exp() prevents vectorization).
    g = copyto!(similar(x), x)
    n = length(g)
    σ⁻¹ = inv(σ)

    # reflected symmetry over the midpoint, so calculate only half of the entries (since
    # exp() is non-trivial)
    nodd = n & 1 == 1
    nhalf = n ÷ 2 + nodd
    ncmp = nodd ? (<) : (≤)
    for ii in 1:nhalf
        g[ii] = z = exp(-(g[ii] * σ⁻¹)^2 / 2)
        if ncmp(ii, nhalf)
            g[n - ii + 1] = z
            s += 2z
        else
            s += z
        end
    end

    rmul!(g, inv(s))  # normalize to sum(g) == 1
    return g
end

# specialied 2D case
function kernel_gaussian(axes::Tuple{StepRangeLen,StepRangeLen}, Σ::Cholesky)
    size(Σ) == (2, 2) || throw(DimensionMismatch())

    n = map(length, axes)
    G = Array{eltype(Σ)}(undef, n)
    s = zero(eltype(Σ))
    fill!(G, s)

    L = Σ.L
    il₁₁ = inv(L[1, 1])  # N.B. Cholesky already requires (l₁₁, l₂₂) ≠ 0
    l₂₁ = L[2, 1]
    il₂₂ = inv(L[2, 2])

    # reflected symmetry over the axis, so calculate only half of the entries (since
    # exp() is non-trivial)
    nodd = n[1] & 1 == 1
    nhalf = n[1] ÷ 2 + nodd
    ncmp = nodd ? (<) : (≤)
    for jj in 1:n[2]
        x₂ = axes[2][jj]
        for ii in 1:nhalf
            x₁ = axes[1][ii]

            # inlined 2x2 `y = L \ x`
            y₁ = x₁ * il₁₁
            y₂ = (x₂ - l₂₁ * y₁) * il₂₂

            g = exp(-(y₁^2 + y₂^2) / 2)
            G[ii, jj] = g
            if ncmp(ii, nhalf)
                G[n[1] - ii + 1, n[2] - jj + 1] = g
                s += 2g
            else
                s += g
            end
        end
    end

    rmul!(G, inv(s))  # normalize to sum(G) == 1
    return G
end

# generic N-D case
function kernel_gaussian(axes::Tuple{Vararg{StepRangeLen,N}}, Σ::Cholesky) where N
    size(Σ) == (N, N) || throw(DimensionMismatch())

    n = map(length, axes)
    G = Array{eltype(Σ)}(undef, n)   # output Gaussian
    s = zero(eltype(Σ))              # sum, for normalization

    x = Vector{eltype(Σ)}(undef, N)  # coordinate vector
    L = Σ.L
    for I in CartesianIndices(G)
        for ii in 1:N
            x[ii] = axes[ii][I[ii]]
        end
        ldiv!(L, x)
        # g = exp(-x'x / 2)
        g = exp(-sum(abs2, x) / 2)

        s += g
        G[I] = g
    end
    rmul!(G, inv(s))  # normalize to sum(G) == 1
    return G
end


"""
    BasicKDE{M<:AbstractBinningKDE} <: AbstractKDEMethod

A baseline density estimation technique which convolves a binned dataset with a Gaussian
kernel truncated at its ``±4σ`` bounds.

## Fields and Constructor Keywords

- `binning::`[`AbstractBinningKDE`](@ref): The binning type to apply to a data vector as the
  first step of density estimation.
  Defaults to [`HistogramBinning()`](@ref).
"""
Base.@kwdef struct BasicKDE{M<:AbstractBinningKDE} <: AbstractKDEMethod
    binning::M = HistogramBinning()
end

estimator_order(::Type{<:BasicKDE}) = 1

function estimate(method::BasicKDE,
                  data::Tuple{Vararg{AbstractVector,N}},
                  weights::Union{Nothing, <:AbstractVector},
                  info::MultivariateKDEInfo{U,N}) where {U,N}
    binned, info = estimate(method.binning, data, weights, info)
    return estimate(method, binned, info)
end

function estimate(::BasicKDE, binned::MultivariateKDE{T,N}, info::MultivariateKDEInfo{U,N}) where {T,U,N}
    ax = binned.axes
    f = binned.density

    bw, bbox = _bandwidth_bbox(info)
    xx = ntuple(Val(N)) do ii
        Δx = step(ax[ii]) * oneunit(_invunit(eltype(ax[ii])))
        nn = ceil(Int, 4bbox[ii] / Δx)
        range(-nn * Δx, nn * Δx, step = Δx)
    end

    kernel = kernel_gaussian(xx, bw)
    info.kernel = MultivariateKDE(xx, kernel)

    f̂ = conv(f, kernel, ConvShape.SAME)
    estim = MultivariateKDE(ax, f̂)
    return estim, info
end


"""
    LinearBoundaryKDE{M<:AbstractBinningKDE} <: AbstractKDEMethod

A method of KDE which applies the linear boundary correction of [Jones1996](@citet) as
described in [Lewis2019](@citet) after [`BasicKDE`](@ref) density estimation.
This correction primarily impacts the KDE near a closed boundary (see [`Boundary`](@ref)) and
has the effect of improving any non-zero gradient at the boundary (when compared to
normalization corrections which tend to leave the boundary too flat).

## Fields and Constructor Keywords

- `binning::`[`AbstractBinningKDE`](@ref): The binning type to apply to a data vector as the
  first step of density estimation.
  Defaults to [`HistogramBinning()`](@ref).
"""
Base.@kwdef struct LinearBoundaryKDE{M<:AbstractBinningKDE} <: AbstractKDEMethod
    binning::M = HistogramBinning()
end

estimator_order(::Type{<:LinearBoundaryKDE}) = 1

function estimate(method::LinearBoundaryKDE,
                  data::Tuple{Vararg{AbstractVector,N}},
                  weights::Union{Nothing, <:AbstractVector},
                  info::MultivariateKDEInfo{U,N}) where {U,N}
    binned, info = estimate(method.binning, data, weights, info)
    return estimate(method, binned, info)
end
function estimate(method::LinearBoundaryKDE, binned::UnivariateKDE, info::UnivariateKDEInfo)
    h = binned.f
    (x, f), info = estimate(BasicKDE(method.binning), binned, info)

    # apply a linear boundary correction
    # see Eqn 12 & 16 of Lewis (2019)
    #   N.B. the denominator of A₀ should have [W₂]⁻¹ instead of W₂
    kx, K = something(info.kernel)
    K = copy(K)
    KI = eachindex(K)
    R = eltype(K)
    K̂ = plan_conv(f, K)

    # W₀ = K_h * B, in text following Eqn 13
    Θ = fill!(similar(f, R), one(R))
    W₀ = conv(Θ, K̂, ConvShape.SAME)

    # W₁^i = K_h^i * B, in text following Eqn 13
    # and
    # f_i^(1) implied in Eqn 12
    @simd for ii in KI
        @inbounds K[ii] *= kx[ii]
    end
    replan_conv!(K̂, K)
    W₁ = conv(Θ, K̂, ConvShape.SAME)
    f′ = conv(h, K̂, ConvShape.SAME)

    # W₂^ij = K_h^ij * B, in text following Eqn 13
    @simd for ii in KI
        @inbounds K[ii] *= kx[ii]
    end
    replan_conv!(K̂, K)
    W₁₁ = conv(Θ, K̂, ConvShape.SAME)

    # Function to force f̂ to be positive — see Eqn. 17 of Lewis (2019)
    # N.B. Mathematically f from basic KDE is strictly non-negative, but numerically we
    #      frequently find small negative values. The following only works when it is truly
    #      non-negative.
    maxratio = -log(sqrt(eps(one(eltype(f)))))
    @simd for ii in eachindex(f)
        @inbounds begin
            f₀ = max(f[ii], zero(eltype(f)))
            f̄ = f₀ / W₀[ii]
            f̂ = (W₁₁[ii] * f[ii] - W₁[ii] * f′[ii]) / (W₀[ii] * W₁₁[ii] - W₁[ii]^2)
            f[ii] = iszero(f̄) ? f̄ : f̄ * exp(min(f̂ / f̄, maxratio) - one(f̄))
        end
    end

    return UnivariateKDE(x, f), info
end

function estimate(method::LinearBoundaryKDE, binned::BivariateKDE, info::BivariateKDEInfo)
    h = binned.density
    basic, info = estimate(BasicKDE(method.binning), binned, info)
    xs, f = basic.axes, basic.density

    # apply a linear boundary correction
    # see Eqn 12 & 16 of Lewis (2019)
    #   N.B. the denominator of A₀ should have [W₂]⁻¹ instead of W₂
    kernel = something(info.kernel)
    kxs, K = kernel.axes, kernel.density
    KI = CartesianIndices(K)
    R = eltype(kernel)
    K̂ = plan_conv(f, K)

    # W₀ = K_h * B, in text following Eqn 13
    Θ = fill!(similar(f, R), one(R))
    W₀ = conv(Θ, K̂, ConvShape.SAME)

    # W₁^i = K_h^i * B, in text following Eqn 13
    # and
    # f_i^(1) implied in Eqn 12
    zipped = ntuple(Val(2)) do i
        kxi = kxs[i]
        Ki = copy(K)
        @simd for I in KI
            @inbounds Ki[I] *= kxi[I[i]]
        end
        replan_conv!(K̂, Ki)
        conv(Θ, K̂, ConvShape.SAME), conv(h, K̂, ConvShape.SAME)
    end
    W₁, W₂ = map(first, zipped)
    f₁, f₂ = map(last, zipped)

    # W₂^ij = K_h^ij * B, in text following Eqn 13
    dims = ((1, 1), (1, 2), (2, 2))
    W₁₁, W₁₂, W₂₂ = ntuple(Val(3)) do k
        i, j = dims[k]
        kxi = kxs[i]
        kxj = kxs[j]
        Kij = copy(K)
        @simd for I in KI
            @inbounds Kij[I] *= kxi[I[i]] * kxj[I[j]]
        end
        replan_conv!(K̂, Kij)
        conv(Θ, K̂, ConvShape.SAME)
    end

    # TODO: sort out if this is the correct way to set an automatic scale
    maxratio = -log(sqrt(eps(one(eltype(f)))))
    for I in CartesianIndices(f)
        f₀ = max(f[I], zero(eltype(f)))
        f̄ = f₀ / W₀[I]
        D = W₀[I] * (W₁₁[I] * W₂₂[I] - W₁₂[I]^2) - W₁[I]^2 * W₂₂[I] - W₂[I]^2 * W₁₁[I] + 2 * W₁[I] * W₂[I] * W₁₂[I]
        A₀ = (W₁₁[I] * W₂₂[I] - W₁₂[I]^2)
        A₁ = (W₂[I] * W₁₂[I] - W₁[I] * W₂₂[I])
        A₂ = (W₁[I] * W₁₂[I] - W₂[I] * W₁₁[I])
        f̂ = (A₀ * f[I] + A₁ * f₁[I] + A₂ * f₂[I]) / D
        f[I] = iszero(f̄) ? f̄ : f̄ * exp(min(f̂ / f̄, maxratio) - one(f̄))
    end

    return typeof(binned)(xs, f), info
end

function estimate(method::LinearBoundaryKDE, binned::MultivariateKDE{<:Any,N}, info::MultivariateKDEInfo{<:Any,N}) where {N}
    basic, info = estimate(BasicKDE(method.binning), binned, info)
    xs, f = basic.axes, basic.density

    # apply only the normalization part of the linear boundary condition
    # TODO: implement the full linear boundary correction in higher dimensions
    kernel = something(info.kernel)

    # W₀ = K_h * B, in text following Eqn 13
    R = eltype(kernel)
    Θ = fill!(similar(f, R), one(R))
    K̂ = plan_conv(f, kernel.density)
    W₀ = conv(Θ, K̂, ConvShape.SAME)

    for I in CartesianIndices(f)
        f[I] = max(f[I], zero(eltype(f))) / W₀[I]
    end

    return typeof(binned)(xs, f), info
end


"""
    MulitplicativeBiasKDE{B<:AbstractBinningKDE,M<:AbstractKDEMethod} <: AbstractKDEMethod

A method of KDE which applies the multiplicative bias correction described in
[Lewis2019](@citet).
This correction is designed to reduce the broadening of peaks inherent to kernel
convolution by using a pilot KDE to flatten the distribution and run a second iteration
of density estimation (since a perfectly uniform distribution cannot be broadened further).

## Fields and Constructor Keywords

- `binning::`[`AbstractBinningKDE`](@ref): The binning type to apply to a data vector as the
  first step of density estimation.
  Defaults to [`HistogramBinning()`](@ref).

- `method::`[`AbstractKDEMethod`](@ref): The KDE method to use for the pilot and iterative
  density estimation.
  Defaults to [`LinearBoundaryKDE()`](@ref).

Note that if the given `method` has a configurable binning type, it is ignored in favor
of the explicit `binning` chosen.
"""
Base.@kwdef struct MultiplicativeBiasKDE{B<:AbstractBinningKDE,M<:AbstractKDEMethod} <: AbstractKDEMethod
    binning::B = HistogramBinning()
    method::M = LinearBoundaryKDE()
end

estimator_order(::Type{<:MultiplicativeBiasKDE}) = 2

function estimate(method::MultiplicativeBiasKDE,
                  data::Tuple{Vararg{AbstractVector,N}},
                  weights::Union{Nothing, <:AbstractVector},
                  info::MultivariateKDEInfo{U,N}) where {U,N}
    binned, info = estimate(method.binning, data, weights, info)
    return estimate(method, binned, info)
end
function estimate(method::MultiplicativeBiasKDE, binned::MultivariateKDE{<:Any,N}, info::MultivariateKDEInfo{<:Any,N}) where {N}
    # generate pilot KDE
    pilot, info = estimate(method.method, binned, info)
    I = eachindex(pilot.density)

    T = _invunit(eltype(binned))
    # use the pilot KDE to flatten the unsmoothed histogram
    @inline nonzero(x) = iszero(x) ? one(x) : x * oneunit(T)
    @simd for ii in I
        @inbounds binned.density[ii] /= nonzero(pilot.density[ii])
    end

    # then run KDE again on the flattened distribution
    iter, _ = estimate(method.method, binned, info)

    # unflatten and return
    @simd for ii in I
        @inbounds iter.density[ii] *= nonzero(pilot.density[ii])
    end
    return iter, info
end


@noinline function _warn_bounds_override(bounds, lo, hi, boundary)
    @nospecialize
    @warn("Keyword `bounds` is overriding non-nothing `lo`, `hi`, and/or `boundary`.",
          bounds = bounds, lo = lo, hi = hi, boundary = boundary)
    return nothing
end

"""
    estim = kde(data...;
                weights = nothing, method = MultiplicativeBiasKDE(),
                lo = nothing, hi = nothing, boundary = :open, bounds = nothing,
                bandwidth = ISJBandwidth(), bwratio = 8 nbins = nothing)

Calculate a discrete kernel density estimate (KDE) `estim` from samples `data`, optionally
weighted by a corresponding vector of `weights`.

The default `method` of density estimation uses the [`MultiplicativeBiasKDE`](@ref)
pipeline, which includes corrections for boundary effects and peak broadening which should
be an acceptable default in many cases, but a different [`AbstractKDEMethod`](@ref) can
be chosen if necessary.

The interval of the density estimate can be controlled by either the set of `lo`, `hi`, and
`boundary` keywords or the `bounds` keyword, where the former are conveniences for setting
`bounds = (lo, hi, boundary)`.
The minimum and maximum of `v` are used if `lo` and/or `hi` are `nothing`, respectively.
See [`bounds`](@ref) for a complete description of acceptable boundary conditions.

The KDE is constructed by first histogramming the input `v` into `nbins` many bins with
outermost bin edges spanning `lo` to `hi`. The span of the histogram may be expanded outward
based on `boundary` condition, dictating whether the boundaries are open or closed.
The `bwratio` parameter is used to calculate `nbins` when it is not given and corresponds
(approximately) to the ratio of the bandwidth to the width of each histogram bin.

The histogram is then convolved with a Gaussian distribution with standard deviation
`bandwidth`.
The default bandwidth estimator is the Improved Sheather-Jones ([`ISJBandwidth`](@ref)) if
no explicit bandwidth is given.
"""
function kde end

function kde(data::AbstractVector;
             weights = nothing, method::AbstractKDEMethod = MultiplicativeBiasKDE(),
             lo = nothing, hi = nothing, boundary = nothing, bounds = nothing,
             bandwidth = ISJBandwidth(), bwratio = nothing, nbins = nothing,
            )
    # Warn if the bounds argument is going to override any values provided in lo, hi, or
    # boundary
    if !isnothing(bounds) && (!isnothing(lo) || !isnothing(hi) || !isnothing(boundary))
        invokelatest(_warn_bounds_override, bounds, lo, hi, boundary)
        lo = hi = boundary = nothing
    end

    # Consolidate high-level keywords for (; lo, hi, boundary) into the lower-level
    # interface's (; bounds) keyword.
    if isnothing(bounds)
        bounds = (lo, hi, isnothing(boundary) ? Open : boundary)
    end
    estim, _ = estimate(method, (data,), weights; bounds, bandwidth,
                        nbins = isnothing(nbins) ? nothing : (nbins,),
                        bwratio = isnothing(bwratio) ? nothing : (bwratio,))

    # The pipeline is not perfectly norm-preserving, so renormalize before returning to
    # the user.
    rdiv!(estim.f, sum(estim.f) * step(estim.x))
    return estim
end

function kde(x1::AbstractVector, xn::AbstractVector...;
             weights = nothing, method::AbstractKDEMethod = MultiplicativeBiasKDE(),
             bounds = nothing, bandwidth = SilvermanBandwidth(), bwratio = nothing,
             nbins = nothing)
    !isnothing(weights) && checkbounds(x1, eachindex(weights))
    !isempty(xn) && checkbounds(x1, eachindex(xn...))

    estim, _ = estimate(method, (x1, xn...), weights; bounds, bandwidth, nbins, bwratio)
    # The pipeline is not perfectly norm-preserving, so renormalize before returning to
    # the user.
    rdiv!(estim.density, sum(estim.density) * mapreduce(step, *, estim.axes))
    return estim
end
