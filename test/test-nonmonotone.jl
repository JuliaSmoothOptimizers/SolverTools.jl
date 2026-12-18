# GLL and ZH keep a reference for step acceptance.
# The solver calls update! only for the steps it accepts.

@testset "window and convex combination" begin
  window = GLL(Float64, 3)
  initialize!(window, 10.0)
  @test reference(window) == 10
  update!(window, 8.0)
  @test window.hist == [10, 8, -Inf]
  @test reference(window) == 10
  update!(window, 7.0)
  update!(window, 6.0)
  @test window.hist == [6, 8, 7]
  @test reference(window) == 8

  monotone = GLL(Float64, 1)
  initialize!(monotone, 3.0)
  update!(monotone, 1.0)
  @test reference(monotone) == 1

  zhref = ZH(Float64, 0.5)
  initialize!(zhref, 10.0)
  update!(zhref, 8.0)
  @test reference(zhref) == 9

  # The objective must have the element type of the reference.
  @test_throws MethodError initialize!(GLL(Float64, 2), 1)
  @test_throws MethodError update!(ZH(Float32, 0.5), 1.0)
end


@testset "construct from a model and from keywords" begin
  nlp = ADNLPModel(x -> sum(abs2, x), ones(2))
  from_model = GLL(nlp, 4)
  @test eltype(from_model.hist) == eltype(nlp.meta.x0)
  @test length(from_model.hist) == 4
  @test ZH(nlp, 0.2).τ == eltype(nlp.meta.x0)(0.2)

  @test acceptance(Float64, 5, 0.2) isa GLL
  @test length(acceptance(Float64, 5, 0.2).hist) == 5
  @test acceptance(Float64, 1, 0.25) isa ZH
  @test acceptance(Float64, 1, 1) isa GLL
  @test length(acceptance(Float64, 1, 1).hist) == 1

  @test_throws ArgumentError GLL(Float64, 0)
  @test_throws ArgumentError ZH(Float64, 2)
  @test_throws ArgumentError ZH(Float64, -0.1)
  @test_throws ArgumentError ZH(Float64, 0)
  @test ZH(Float64, 1).τ == 1
  @test_throws ArgumentError acceptance(Float64, 1, 0)
  @test_throws ArgumentError acceptance(Float64, 0, 1)
end

struct BareReference <: NonMonotoneReference{Float64} end

@testset "a custom reference must implement the three methods" begin
  bare = BareReference()
  @test_throws ArgumentError initialize!(bare, 0.0)
  @test_throws ArgumentError reference(bare)
  @test_throws ArgumentError update!(bare, 0.0)
end
