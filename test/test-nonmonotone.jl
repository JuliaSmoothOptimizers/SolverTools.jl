# GLL and ZH keep a reference for step acceptance.
# A rejected trial must not call update_nm!.

@testset "window and convex combination" begin
  window = GLL(Float64, 3)
  set_nm!(window, 10)
  @test reference(window) == 10
  update_nm!(window, 8)
  @test window.hist == [10, 8, -Inf]
  @test reference(window) == 10
  update_nm!(window, 7)
  update_nm!(window, 6)
  @test window.hist == [6, 8, 7]
  @test reference(window) == 8

  monotone = GLL(Float64, 1)
  set_nm!(monotone, 3)
  update_nm!(monotone, 1)
  @test reference(monotone) == 1

  zhref = ZH(Float64, 0.5)
  set_nm!(zhref, 10)
  update_nm!(zhref, 8)
  @test reference(zhref) == 9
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
  @test_throws ArgumentError acceptance(Float64, 0, 1)
end

@testset "line searches compare with the reference" begin
  # h(t) = (0.1 - t)^2 increases at t = 1, so a monotone search backtracks.
  # A reference of 1 accepts that step.
  nlp = ADNLPModel(x -> x[1]^2, [0.1])
  lm = LineModel(nlp, nlp.meta.x0, [-1.0])
  slope = grad(lm, 0.0)
  g = zeros(1)
  h₀ = obj(lm, 0.0)

  nm = GLL(Float64, 2)
  set_nm!(nm, 1.0)
  t, _, ht, nbk, nbW = armijo_wolfe(lm, nm, slope, g)
  @test t == 1
  @test nbk == 0
  @test nbW == 0
  @test nm.hist[2] == ht
  @test reference(nm) == 1

  tmono, _, _, nbkmono, _ = armijo_wolfe(lm, h₀, slope, g)
  @test nbkmono > 0
  @test tmono < 1

  nmfail = GLL(Float64, 2)
  set_nm!(nmfail, h₀)
  hist = copy(nmfail.hist)
  armijo_wolfe(lm, nmfail, slope, g; bk_max = 0)
  @test nmfail.hist == hist
  @test nmfail.pos == 1

  nm = GLL(Float64, 2)
  set_nm!(nm, 1.0)
  t, ht, nbk, nbG = armijo_goldstein(lm, nm, slope)
  @test t == 1
  @test nbk == 0
  @test nbG == 0
  @test nm.hist[2] == ht

  nmfail = GLL(Float64, 2)
  set_nm!(nmfail, h₀)
  hist = copy(nmfail.hist)
  armijo_goldstein(lm, nmfail, slope; bk_max = 0)
  @test nmfail.hist == hist
  @test nmfail.pos == 1
end

@testset "update_nm = false leaves the reference to the caller" begin
  nlp = ADNLPModel(x -> x[1]^2, [0.1])
  lm = LineModel(nlp, nlp.meta.x0, [-1.0])
  slope = grad(lm, 0.0)
  g = zeros(1)

  nm = GLL(Float64, 2)
  set_nm!(nm, 1.0)
  hist = copy(nm.hist)
  t, _, ht, _, _ = armijo_wolfe(lm, nm, slope, g; update_nm = false)
  @test t == 1
  @test nm.hist == hist
  @test nm.pos == 1
  t, ht, _, _ = armijo_goldstein(lm, nm, slope; update_nm = false)
  @test t == 1
  @test nm.hist == hist
  @test nm.pos == 1
  # Same step as the h₀ method with h₀ = reference(nm).
  @test armijo_wolfe(lm, nm, slope, g; update_nm = false) == armijo_wolfe(lm, reference(nm), slope, g)
  @test armijo_goldstein(lm, nm, slope; update_nm = false) == armijo_goldstein(lm, reference(nm), slope)
end

struct BareNmref <: Nmref{Float64} end

@testset "a custom reference must implement the three methods" begin
  bare = BareNmref()
  @test_throws ArgumentError set_nm!(bare, 0.0)
  @test_throws ArgumentError reference(bare)
  @test_throws ArgumentError update_nm!(bare, 0.0)
end
