export Nmref, GLL, ZH, reference, acceptance, set_nm!, update_nm!

"""
    Nmref{T}

Acceptance reference. [`GLL`](@ref) and [`ZH`](@ref) are provided. A custom
reference must implement `set_nm!(nm, obj)`, `reference(nm)`, and `update_nm!(nm, obj)`.
A missing method throws when that operation is called.
"""
abstract type Nmref{T <: Real} end

# Abstract methods used if user don't provide them.
# Throws when called.
function set_nm!(nm::Nmref, ::Real)
  throw(ArgumentError("$(typeof(nm)) must implement set_nm!(nm, obj)"))
end

function reference(nm::Nmref)
  throw(ArgumentError("$(typeof(nm)) must implement reference(nm)"))
end

function update_nm!(nm::Nmref, ::Real)
  throw(ArgumentError("$(typeof(nm)) must implement update_nm!(nm, obj)"))
end

"""
    GLL(T, m)
    GLL(nlp, m)

Grippo–Lampariello–Lucidi window of length `m`. The reference is the largest
value stored in `hist`. A length of 1 is the monotone reference: `hist` holds
the last accepted objective. Rejected steps are not recorded.
`nlp` is an `AbstractNLPModel`; its element type is used in place of `T`.
"""
mutable struct GLL{T <: Real} <: Nmref{T}
  hist::Vector{T}
  pos::Int
end

"""
    ZH(T, τ)
    ZH(nlp, τ)

Zhang–Hager reference, the fixed-τ version: Cₖ = τ f(xₖ) + (1 - τ) Cₖ₋₁, with C₀ = f(x₀).
`nlp` is an `AbstractNLPModel`; its element type is used in place of `T`.
"""
mutable struct ZH{T <: Real} <: Nmref{T}
  C::T
  τ::T
end

function GLL(::Type{T}, m::Int) where {T <: Real}
  m ≥ 1 || throw(ArgumentError("GLL window length must be ≥ 1"))
  return GLL{T}(fill(T(-Inf), m), 1)
end

GLL(nlp::AbstractNLPModel{T}, m::Int) where {T <: Real} = GLL(T, m)

function ZH(::Type{T}, τ::Real) where {T <: Real}
  0 ≤ τ ≤ 1 || throw(ArgumentError("τ must be in [0, 1]"))
  return ZH{T}(zero(T), T(τ))
end

ZH(nlp::AbstractNLPModel{T}, τ::Real) where {T <: Real} = ZH(T, τ)

"""
    acceptance(T, m, τ)

`m > 1` selects [`GLL`](@ref) of length `m`. Otherwise `τ != 1` selects [`ZH`](@ref).
Otherwise the reference is monotone, [`GLL`](@ref) of length 1.
"""
function acceptance(::Type{T}, m::Int, τ::Real) where {T <: Real}
  m ≥ 1 || throw(ArgumentError("m must be ≥ 1"))
  if m > 1
    return GLL(T, m)
  elseif τ != 1
    0 ≤ τ ≤ 1 || throw(ArgumentError("τ must be in [0, 1]"))
    return ZH(T, τ)
  else
    return GLL(T, 1)
  end
end

"""
    set_nm!(nm, obj)

Start the reference from the initial objective `obj`. `GLL` clears the window
and stores `obj`. `ZH` sets `C = obj`.
"""
function set_nm!(nm::GLL{T}, obj::Real) where {T}
  fill!(nm.hist, T(-Inf))
  nm.pos = 1
  nm.hist[1] = T(obj)
  return nm
end

function set_nm!(nm::ZH{T}, obj::Real) where {T}
  nm.C = T(obj)
  return nm
end

"""
    reference(nm)

Value the step acceptance test compares against.
"""
reference(nm::GLL) = maximum(nm.hist)
reference(nm::ZH) = nm.C

"""
    update_nm!(nm, obj)

Record an accepted objective `obj`. `GLL` writes the next window entry.
`ZH` updates `C`.
"""
function update_nm!(nm::GLL{T}, obj::Real) where {T}
  nm.pos = mod1(nm.pos + 1, length(nm.hist))
  nm.hist[nm.pos] = T(obj)
  return nm
end

function update_nm!(nm::ZH{T}, obj::Real) where {T}
  nm.C = (1 - nm.τ) * nm.C + nm.τ * T(obj)
  return nm
end
