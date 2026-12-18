export NonMonotoneReference, GLL, ZH, reference, acceptance, initialize!, update!

"""
    NonMonotoneReference{T}

A structure to manage non-monotone acceptance criteria. A custom
reference must implement `initialize!(nm, obj)`, `reference(nm)`, and `update!(nm, obj)`.
A missing method throws when that operation is called.
"""
abstract type NonMonotoneReference{T <: Real} end

"""
    initialize!(nm, obj)

Start the reference `nm` from the initial objective `obj`.
"""
function initialize!(nm::NonMonotoneReference{T}, ::T) where {T}
  throw(ArgumentError("$(typeof(nm)) must implement initialize!(nm, obj)"))
end

"""
    reference(nm)

Value the step acceptance test compares against.
"""
function reference(nm::NonMonotoneReference)
  throw(ArgumentError("$(typeof(nm)) must implement reference(nm)"))
end

"""
    update!(nm, obj)

Record the objective `obj` of an accepted step in `nm`.
The reference does not accept or reject steps: the solver applies its own acceptance
test and calls `update!` only for the steps it accepts.
"""
function update!(nm::NonMonotoneReference{T}, ::T) where {T}
  throw(ArgumentError("$(typeof(nm)) must implement update!(nm, obj)"))
end

"""
    GLL(T, m)
    GLL(nlp, m)

Grippo–Lampariello–Lucidi window of length `m ≥ 1`. The reference is the largest
value stored in the `hist` attribute. `m == 1` means that the acceptance criterion is monotone.
`hist` holds the last accepted objective.
Rejected steps are not recorded.
`m < 1` throws an `ArgumentError`.
`nlp` is an `AbstractNLPModel`; its element type is used in place of `T`.
"""
mutable struct GLL{T <: Real} <: NonMonotoneReference{T}
  hist::Vector{T}
  pos::Int
end

function GLL(::Type{T}, m::Int) where {T <: Real}
  m ≥ 1 || throw(ArgumentError("GLL window length must be ≥ 1"))
  return GLL{T}(fill(T(-Inf), m), 1)
end

GLL(nlp::AbstractNLPModel{T}, m::Int) where {T <: Real} = GLL(T, m)

# Clear the window and store obj.
function initialize!(nm::GLL{T}, obj::T) where {T}
  fill!(nm.hist, T(-Inf))
  nm.pos = 1
  nm.hist[1] = obj
  return nm
end

reference(nm::GLL) = maximum(nm.hist)

# Write obj in the next window entry.
function update!(nm::GLL{T}, obj::T) where {T}
  nm.pos = mod1(nm.pos + 1, length(nm.hist))
  nm.hist[nm.pos] = obj
  return nm
end

"""
    ZH(T, τ)
    ZH(nlp, τ)

Zhang–Hager reference, the fixed-τ version: Cₖ = τ f(xₖ) + (1 - τ) Cₖ₋₁, with C₀ = f(x₀).
`τ` must be in (0, 1]: `τ = 1` is the monotone reference, and `τ = 0` would keep C₀ forever.
`τ` outside (0, 1] throws an `ArgumentError`.
`nlp` is an `AbstractNLPModel`; its element type is used in place of `T`.
"""
mutable struct ZH{T <: Real} <: NonMonotoneReference{T}
  C::T
  τ::T
end

function ZH(::Type{T}, τ::Real) where {T <: Real}
  0 < τ ≤ 1 || throw(ArgumentError("τ must be in (0, 1]"))
  return ZH{T}(zero(T), T(τ))
end

ZH(nlp::AbstractNLPModel{T}, τ::Real) where {T <: Real} = ZH(T, τ)

# Set C = obj.
function initialize!(nm::ZH{T}, obj::T) where {T}
  nm.C = obj
  return nm
end

reference(nm::ZH) = nm.C

# C ← (1 - τ) C + τ obj.
function update!(nm::ZH{T}, obj::T) where {T}
  nm.C = (1 - nm.τ) * nm.C + nm.τ * obj
  return nm
end

"""
    acceptance(T, m, τ)

Accepts `m ≥ 1` and `τ` in (0, 1].
`m > 1` selects [`GLL`](@ref) of length `m`, and `τ` is ignored.
Otherwise `τ != 1` selects [`ZH`](@ref). Otherwise the reference is monotone, [`GLL`](@ref) of length 1.
`m < 1`, or `m == 1` with `τ` outside (0, 1], throws an `ArgumentError`.
"""
function acceptance(::Type{T}, m::Int, τ::Real) where {T <: Real}
  m ≥ 1 || throw(ArgumentError("m must be ≥ 1"))
  if m > 1
    return GLL(T, m)
  elseif τ != 1
    return ZH(T, τ)
  else
    return GLL(T, 1)
  end
end
