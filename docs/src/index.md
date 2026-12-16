# [Crop irrigation under water scarcity](@id irrigation)

## Introduction

A crop is watered during a season ``[0, T]`` with a limited quota of water. When should the
water be given so that the biomass at harvest is as large as possible? The model below is due
to Boumaza, Kalboussi, Rapaport, Roux and Sinfort [^1]. The state is made of the relative
humidity ``S`` of the soil in the root zone, the biomass ``B`` of the crop and the volume ``V``
of water already used; the control ``u`` is the flow of water, normalised by its largest value:
```math
\begin{cases}
  B(T) \to \max,\\
  \dot{S} = k_1 \left( -\varphi(t) K_S(S) - (1-\varphi(t)) K_R(S) + k_2 u \right),\\
  \dot{B} = \varphi(t) K_S(S) f(B),\\
  \dot{V} = u, \quad u \in [0,1], \quad t \in [0,T],\\
  S(0) = 1, \quad B(0) = B_0, \quad V(0) = 0, \quad V(T) = \bar{V}.
\end{cases}
```
The soil loses water by transpiration of the plant, the term in ``K_S``, and by evaporation, the
term in ``K_R``. The function ``\varphi`` increases from ``0`` to ``1`` and stands for the part of
the soil covered by the canopy. Both ``K_S`` and ``K_R`` are piecewise linear: ``K_S`` vanishes up
to the wilting point ``S_w``, then increases to reach ``1`` at the threshold ``S^\star``, above which
the plant transpires, and grows, at its full rate; ``K_R`` increases from ``0`` at the hygroscopic
point ``S_h`` to ``1``.

Two questions are treated. With a linear growth, ``f = 1``, we ask what rain changes to the
best irrigation, and what is lost when the rain is not known in advance. With a logistic growth,
the optimal humidity stays for a while *at the corner* ``S^\star`` of ``K_S``, where the dynamics is
not differentiable: we smooth the corner, solve the smooth problem by shooting, and let the
smoothing vanish.

This page is a port to [OptimalControl.jl](https://control-toolbox.org/OptimalControl.jl) of
notebooks of the former [ct gallery](https://ct.gitlabpages.inria.fr/gallery/):
[irrigation](https://ct.gitlabpages.inria.fr/gallery/irrigation/irrigation.html),
[irrigation and rainfall](https://ct.gitlabpages.inria.fr/gallery/irrigation_and_rainfall/irrigation_and_rainfall.html),
and [singular arc and non-smooth dynamics](https://ct.gitlabpages.inria.fr/gallery/irrigation_hybrid/hybrid.html)
by Olivier Cots (2022), from which the second part is taken.

```@example main
using OptimalControl
using NLPModelsIpopt
using OrdinaryDiffEq
using NonlinearSolve
using ForwardDiff
using Plots
using Printf
nothing # hide
```

## Smoothing the model

Replacing the corners of ``K_S`` by smooth ones is done with the function
``\sigma_n(x) = \log(1 + \mathrm{e}^{nx})/n``, which tends to ``\max(x, 0)`` when ``n`` tends to
infinity. The line joining ``0`` at ``S_w`` to ``1`` at ``S^\star`` is cut from below, then from above.
The humidity stays above ``S_h``, so that ``K_R`` is just a linear function.

```@example main
const Sstar, Sw, Sh = 0.7, 0.4, 0.2      # S⋆, wilting point, hygroscopic point
const t0, T = 0.0, 1.0

σ(x, n) = x / 2 + log(2cosh(n * x / 2)) / n               # log(1 + exp(n x)) / n, without overflow
KS(S, n) = 1 - σ(1 - σ((S - Sw) / (Sstar - Sw), n), n)
KR(S) = (S - Sh) / (1 - Sh)

plot(; xlabel="S", legend=:topleft, size=(700, 320))
for n in (10, 20, 350)
    plot!(S -> KS(S, n), 0.2, 1; label="K_S, n = $n", lw=2)
end
plot!(KR, Sh, 1; label="K_R", color=:black, linestyle=:dash)
```

With ``n = 350`` the smooth function cannot be told from the piecewise linear one on the figure.
This is the value used for the direct method below.

## Linear growth: irrigation and rain

In this part ``f = 1``, ``\varphi(t) = t``, and the rain adds a known function ``p(t)`` to the water
received by the soil. The volume ``V`` is not normalised here, so ``\dot{V} = F_{\max} u``, and the
growth contains a small quadratic term in the control, ``-\beta u^2``, which makes the solution
unique on the arcs where the control takes intermediate values.

```@example main
const nb = 350
rain_at(t, rain) = sum(a * (ta ≤ t ≤ tb) for (ta, tb, a) in rain)    # rain: showers (begin, end, intensity)

function crop(rain; s0=t0, x0=[1, 0.001, 0])
    k1, k2, Fmax, β, Q = 3.0, 5.0, 1.2, 1e-3, 0.1
    ocp = @def begin
        t ∈ [s0, T], time
        x = (S, B, V) ∈ R³, state
        u ∈ R, control
        x(s0) == x0
        V(T) == Q
        0 ≤ S(t) ≤ 1
        B(t) ≥ 0
        0 ≤ u(t) ≤ 1
        ∂(S)(t) == k1 * (-t * KS(S(t), nb) - (1 - t) * KR(S(t)) + k2 * Fmax * u(t) + rain_at(t, rain))
        ∂(B)(t) == t * KS(S(t), nb) - β * u(t)^2
        ∂(V)(t) == Fmax * u(t)
        B(T) → max
    end
    return ocp
end

dry = ((0.0, 1.0, 0.0),)
wet = ((0.45, 0.55, 2.0), (0.65, 0.85, 0.5))         # a heavy shower, then a light one
opts = (scheme=:midpoint, tol=1e-10, max_iter=3000, mu_strategy="adaptive", display=false)

sol_dry = solve(crop(dry); grid_size=500, opts...)
sol_wet = solve(crop(wet); grid_size=500, opts...)
println("no rain:    B(T) = ", round(objective(sol_dry); digits=6), "  ", successful(sol_dry))
println("known rain: B(T) = ", round(objective(sol_wet); digits=6), "  ", successful(sol_wet))
```

The notebook, with the same discretisation in Bocop, gives ``0.390230`` without rain and
``0.500460`` with rain.

### Rain that is not forecast

Suppose now that the farmer ignores that rain will come, and reacts to a shower with some delay. As in
the notebook, the showers that begin at ``0.45`` and ``0.65`` are taken into account from the times ``0.5``
and ``0.7`` on, with their intensity and their end, and the farmer goes back to a forecast without rain at
``0.6`` and ``0.85``. At each of these four times a new problem is solved, from the current state, with the
water that is left. The rain that falls before the farmer reacts is neglected.

```@example main
function adaptive(rain, restarts; N=500)
    times = [t0; restarts; T]
    x0, pieces = [1, 0.001, 0.0], []
    for i in 1:(length(times) - 1)
        s0, s1 = times[i], times[i + 1]
        known = isodd(i) ? dry : (rain[i ÷ 2],)        # odd pieces: no rain in the model
        s = solve(crop(known; s0=s0, x0=x0); grid_size=max(60, round(Int, N * (T - s0))), opts...)
        successful(s) || error("no convergence from t = $s0")
        push!(pieces, (s0, s1, state(s), control(s)))
        x0 = state(s)(s1)
    end
    return pieces, x0[2]
end

pieces, B_adaptive = adaptive(wet, [0.5, 0.6, 0.7, 0.85])
println("rain discovered as it comes: B(T) = ", round(B_adaptive; digits=6))
```

```@example main
plt = plot(; layout=(3, 1), size=(850, 700), legend=:outerright)
for (ta, tb, _) in wet, i in 1:3
    vspan!(plt[i], [ta, tb]; color=:lightblue, alpha=0.4, label="")
end
for (s, name, c) in ((sol_dry, "no rain", 1), (sol_wet, "known rain", 2))
    ts = time_grid(s)
    plot!(plt[1], ts, t -> state(s)(t)[1]; label=name, color=c, ylabel="S")
    plot!(plt[2], ts, t -> state(s)(t)[2]; label=name, color=c, ylabel="B")
    plot!(plt[3], ts, t -> control(s)(t); label=name, color=c, ylabel="u", xlabel="t")
end
for (k, (s0, s1, x, u)) in enumerate(pieces)
    ts, name = range(s0, s1; length=200), k == 1 ? "rain not forecast" : ""
    plot!(plt[1], ts, t -> x(t)[1]; label=name, color=3)
    plot!(plt[2], ts, t -> x(t)[2]; label=name, color=3)
    plot!(plt[3], ts, t -> u(t); label=name, color=3)
end
hline!(plt[1], [Sstar]; color=:black, linestyle=:dot, label="S⋆")
```

*Humidity, biomass and control in the three cases; the showers are the shaded intervals. When the
rain is known, a small flow from the beginning of the season keeps the humidity above ``S^\star``; it stops just
before the first shower, which fills the soil, and starts again after it. When it is not, the soil dries until a
short irrigation at full flow brings the humidity to ``S^\star``, just before the first shower: the biomass is
late by then, and the final one lies between that of the two other cases.*

!!! note
    The notebook gives ``0.457873`` for the adaptive irrigation. It passes to the next problem
    the state of a grid point lying up to ``0.01`` after the restart time, so that the state gets
    slightly ahead of time. The state is passed at the exact time here, hence a smaller value;
    with the handover of the notebook, the model above gives ``0.4583``.

    The delay matters. If the first shower is taken into account from its beginning, at ``0.45``, the
    problem has no solution: the soil is then at ``S \simeq 0.7``, and so much rain makes ``S`` exceed ``1``
    even without irrigation. When the rain is known in advance, the soil is left to dry before the shower.

## Logistic growth: a singular arc at a corner

The growth is now ``f(B) = rB(1 - B/B_{\max})``, the canopy follows ``\varphi(t) = t^\alpha``, and
``V`` is normalised as in the introduction.

```@example main
const k1, k2, α, r, Bmax, B0, Vbar = 2.1, 5.0, 4, 25.0, 1.0, 0.0005, 0.1 / 1.2

φ(t) = t^α
dS0(t, S, n) = -k1 * (φ(t) * KS(S, n) + (1 - φ(t)) * KR(S))      # Ṡ without irrigation
dB0(t, S, B, n) = φ(t) * KS(S, n) * r * B * (1 - B / Bmax)

function problem(n)
    ocp = @def begin
        t ∈ [t0, T], time
        x = (S, B, V) ∈ R³, state
        u ∈ R, control
        x(t0) == [1, B0, 0]
        V(T) == Vbar
        0 ≤ S(t) ≤ 1
        0 ≤ u(t) ≤ 1
        ∂(S)(t) == dS0(t, S(t), n) + k1 * k2 * u(t)
        ∂(B)(t) == dB0(t, S(t), B(t), n)
        ∂(V)(t) == u(t)
        B(T) → max
    end
    return ocp
end
nothing # hide
```

### Direct method

```@example main
opts = (scheme=:midpoint, max_iter=3000, mu_strategy="adaptive", display=false)
n0 = 20
sol_smooth = solve(problem(n0); grid_size=500, opts...)
sol_sharp = solve(problem(nb); grid_size=500, opts...)
for (n, s) in ((n0, sol_smooth), (nb, sol_sharp))
    println("n = ", n, ": B(T) = ", round(objective(s); digits=6), "  ", successful(s))
end
```

```@example main
plt = plot(; layout=(2, 1), size=(850, 450), legend=:outerright)
for (n, s) in ((n0, sol_smooth), (nb, sol_sharp))
    plot!(plt[1], time_grid(s), t -> state(s)(t)[1]; label="n = $n", ylabel="S")
    plot!(plt[2], time_grid(s), t -> control(s)(t); label="n = $n", ylabel="u", xlabel="t")
end
hline!(plt[1], [Sstar]; color=:black, linestyle=:dot, label="S⋆")
```

The structure is clear: no water, then full flow, then an arc with intermediate values of the control
along which ``S`` is almost constant, then no water. On this third arc the control of the
direct method oscillates from one step to the next, as often happens on singular arcs. An indirect method
gives a precise answer.

### The singular control

Let ``H = H_0 + u H_1`` be the pseudo-Hamiltonian. Since the control enters the dynamics linearly,
the maximising control is ``0`` when ``H_1 < 0`` and ``1`` when ``H_1 > 0``, where
```math
H_1 = k_1 k_2\, p_S + p_V.
```
A singular arc is an arc along which ``H_1`` vanishes. There, the derivative of ``H_1`` along the
extremal, ``H_{01} = -k_1 k_2\, \partial H_0/\partial S``, vanishes too, and so does the derivative of
``H_{01}``, which is affine in the control. Writing ``\{\cdot,\cdot\}`` for the Poisson bracket, we get
the singular control
```math
u_s = -\frac{\partial_t H_{01} + \{H_0, H_{01}\}}{\{H_1, H_{01}\}} \cdot
```
All these derivatives are computed by automatic differentiation.

```@example main
H1(p) = k1 * k2 * p[1] + p[3]

# functions of z = (t, S, B, V, p_S, p_B, p_V)
H0(z, n) = z[5] * dS0(z[1], z[2], n) + z[6] * dB0(z[1], z[2], z[3], n)
H01(z, n) = -k1 * k2 * ForwardDiff.derivative(S -> H0([z[1]; S; z[3:7]], n), z[2])

function singular(t, x, p, n)
    z = [t; x; p]
    a, b = ForwardDiff.gradient(z -> H0(z, n), z), ForwardDiff.gradient(z -> H01(z, n), z)
    H001 = sum(a[4 + i] * b[1 + i] - a[1 + i] * b[4 + i] for i in 1:3)
    H101 = k1 * k2 * b[2] + b[4]
    return -(b[1] + H001) / H101
end

# the three flows: u = 0, u = 1, u singular
function flows(n)
    ocp, tols = problem(n), (abstol=1e-10, reltol=1e-10)
    f0 = Flow(ocp, (t, x, p) -> 0; tols...)
    f1 = Flow(ocp, (t, x, p) -> 1; tols...)
    fs = Flow(ocp, (t, x, p) -> singular(t, x, p, n); hamiltonian_type=:partial, tols...)
    return f0, f1, fs
end
nothing # hide
```

### Shooting from the end of the singular arc

Integrating forwards from ``t = 0`` is delicate: ``B`` starts very small and grows exponentially. We
start instead from the end ``t_3`` of the singular arc, where ``V = \bar{V}`` is known and where
``H_1 = 0`` gives ``p_S``. The seven unknowns are ``S``, ``B``, ``p_B`` and ``p_V`` at ``t_3``, and the
three switching times ``t_1 < t_2 < t_3``. The seven equations are ``p_S(T) = 0`` and ``p_B(T) = 1`` at
the end of the season, ``H_{01} = 0`` at ``t_3``, the three initial conditions, and ``H_1 = 0`` at ``t_1``.

```@example main
start(y) = [y[1], y[2], Vbar], [-y[4] / (k1 * k2), y[3], y[4]]      # (x, p) at t₃

function shooting(n)
    f0, f1, fs = flows(n)
    return function (y, _)
        t1, t2, t3 = y[5:7]
        x3, p3 = start(y)
        _, pT = f0(t3, x3, p3, T; unsafe=true)
        x2, p2 = fs(t3, x3, p3, t2; unsafe=true)
        x1, p1 = f1(t2, x2, p2, t1; unsafe=true)
        xi, _ = f0(t1, x1, p1, t0; unsafe=true)
        return [pT[1], pT[2] - 1, H01([t3; x3; p3], n), xi[1] - 1, xi[2] / B0 - 1, xi[3], H1(p1)]
    end
end

function newton(n, y)
    try
        s = NonlinearSolve.solve(NonlinearProblem(shooting(n), y), SimpleNewtonRaphson(); abstol=1e-9, reltol=1e-9, maxiters=15)
        return s.u, maximum(abs, shooting(n)(s.u, nothing))
    catch                 # the integration may fail far from the solution
        return y, Inf
    end
end
nothing # hide
```

The direct solution for ``n = 20`` gives the initial guess. The costate is divided by ``p_B(T)``,
so that ``p_B(T) = 1``.

```@example main
ts = time_grid(sol_smooth)
us = [control(sol_smooth)(t) for t in ts]
on = findall(>(0.9), us)
t1, t2, t3 = ts[first(on)], ts[last(on)], ts[findlast(>(0.02), us)]
x3 = state(sol_smooth)(t3)
p3 = costate(sol_smooth)(t3) / costate(sol_smooth)(T)[2]
y0 = [x3[1], x3[2], p3[2], p3[3], t1, t2, t3]
y, res = newton(n0, y0)
@printf("n = %d: residual %.1e, t₁ = %.4f, t₂ = %.4f, t₃ = %.4f\n", n0, res, y[5:7]...)
```

### Letting the smoothing vanish

We now follow the solution when ``\varepsilon = 1/n`` decreases from ``1/20`` to ``1/350``. Each step is a
prediction along the secant, corrected by Newton's method; the step is reduced when the correction
fails.

```@example main
harvest(ε, y) = flows(1 / ε)[1](y[7], start(y)..., T)[1][2]       # B(T)

function continuation(ε, y, εmin)
    path, ρ = [(ε, y)], 0.85                             # ε is multiplied by ρ at each step
    while path[end][1] > εmin * (1 + 1e-12)
        ε, y = path[end]
        εnew = max(ρ * ε, εmin)
        guess = length(path) == 1 ? y : y + (εnew - ε) / (ε - path[end - 1][1]) * (y - path[end - 1][2])
        ynew, res = newton(1 / εnew, guess)
        if res < 1e-7
            push!(path, (εnew, ynew))
            ρ = max(0.7, ρ^1.3)
        else
            ρ = sqrt(ρ)
            ρ > 0.999 && error("the continuation stops at ε = $ε")
        end
    end
    return path
end

path = continuation(1 / n0, y, 1 / nb)
vals = [(ε, [y[5:7]; harvest(ε, y)]) for (ε, y) in path]

# limit ε → 0, by quadratic extrapolation of the last three points
function limit(P)
    e, v = first.(P), last.(P)
    return sum(v[i] * prod(e[j] / (e[j] - e[i]) for j in 1:3 if j ≠ i) for i in 1:3)
end
lim = limit(vals[(end - 2):end])

println("               t₁        t₂        t₃        B(T)")
for (ε, v) in vals[unique([1:4:end; end])]
    @printf("n = %5.1f   %.5f   %.5f   %.5f   %.7f\n", 1 / ε, v...)
end
@printf("n → ∞       %.5f   %.5f   %.5f   %.7f\n", lim...)
```

The notebook optimises the switching times directly on the non-smooth problem, with ``S = S^\star``
imposed on the third arc. It finds ``t_1 = 0.5962``, ``t_2 = 0.6304``, ``t_3 = 0.9451`` and
``B(T) = 0.0389155``. The limit of the smooth problems, in which nothing is imposed on this arc,
agrees.

```@example main
function trajectory(n, y)
    f0, f1, fs = flows(n)
    t1, t2, t3 = y[5:7]
    arc(f, z, a, b) = [t == a ? z : f(a, z..., t) for t in range(a, b; length=60)]
    z3 = start(y)
    last_arc = arc(f0, z3, t3, T)
    sing = arc(fs, z3, t3, t2)
    full = arc(f1, sing[end], t2, t1)
    first_arc = arc(f0, full[end], t1, t0)
    return (first=first_arc, full=full, sing=sing, last=last_arc)
end

grid(a, b) = range(a, b; length=60)
hum(arc) = [z[1][1] for z in arc]                      # S along an arc
chosen = map(path[[1, length(path) ÷ 2, end]]) do (ε, y)
    n, tr = 1 / ε, trajectory(1 / ε, y)
    u = [singular(s, z..., n) for (s, z) in zip(grid(y[7], y[6]), tr.sing)]
    @printf("n = %5.1f: S in [%.4f, %.4f] and u in [%.4f, %.4f] on the singular arc\n",
        n, extrema(hum(tr.sing))..., extrema(u)...)
    (n, y[5:7], tr, u)
end
nothing # hide
```

```@example main
plt = plot(; layout=(1, 2), size=(800, 350), xlabel="t", legend=[:topleft :topright])
for (n, (t1, t2, t3), tr, u) in chosen
    t = [grid(t1, t0); NaN; grid(t2, t1); NaN; grid(t3, t2); NaN; grid(t3, T)]
    plot!(plt[1], t, [hum(tr.first); NaN; hum(tr.full); NaN; hum(tr.sing); NaN; hum(tr.last)];
        label="n = $(round(Int, n))", ylabel="S", xlims=(0.55, 1), ylims=(0.35, 0.85))
    plot!(plt[2], [t0; t1; t1; t2; t2; reverse(grid(t3, t2)); t3; T], [0; 0; 1; 1; u[end]; reverse(u); 0; 0];
        label="n = $(round(Int, n))", ylabel="u", xlims=(0.55, 1))
end
hline!(plt[1], [Sstar]; color=:black, linestyle=:dot, label="S⋆")
```

*Humidity and control given by shooting along the continuation, from ``t = 0.55``. The humidity on the
singular arc gets closer and closer to ``S^\star``, the corner of ``K_S``: the plant is kept exactly at the
threshold where its growth is not limited by water.*

The last check concerns the maximisation condition on the bang arcs, for ``n = 350``.

```@example main
tr = trajectory(nb, path[end][2])
println("H₁ < 0 on the first arc:  ", all(H1(z[2]) < 0 for z in tr.first[2:end]))
println("H₁ > 0 on the second arc: ", all(H1(z[2]) > 0 for z in tr.full[2:(end - 1)]))
println("H₁ < 0 on the last arc:   ", all(H1(z[2]) < 0 for z in tr.last[2:end]))
```

## Reproducibility

```@setup main
using Pkg
using InteractiveUtils
```

```@example main
using Markdown # hide
Markdown.parse(join([ # hide
    "| Download | Contents |", # hide
    "| :--- | :--- |", # hide
    "| [`Project.toml`](assets/Project.toml) | the packages this documentation depends on directly |", # hide
    "| [`Manifest.toml`](assets/Manifest.toml) | the exact version of every package in the resolved dependency tree |", # hide
], "\n")) # hide
```

::: details Environment used to build this documentation

**Julia version and operating system**

```@example main
versioninfo() # hide
```

**Direct dependencies**

```@example main
Pkg.status() # hide
```

**Full dependency tree**

```@example main
Pkg.status(; mode = PKGMODE_MANIFEST) # hide
```

:::

## References

[^1]: Boumaza, K.; Kalboussi, N.; Rapaport, A.; Roux, S.; Sinfort, C. Optimal control of a crop irrigation model under water scarcity. *Optimal Control Appl. Methods* **42** (2021), no. 6, 1612-1631. [doi:10.1002/oca.2749](https://doi.org/10.1002/oca.2749), [hal-01991296](https://hal.science/hal-01991296).
