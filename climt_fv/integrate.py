"""Explicit RK3 integrators over array pytrees (spec §5.8).

``rhs(state) -> (tendency, flux)``; each integrator returns the new state and
the step flux, the stage-flux combination such that
uⁿ⁺¹ = uⁿ + Δt·(tendency built from step_flux) to round-off, for a tendency
linear in the flux. ``ws_rk3`` can also advance fast (acoustic) terms by
sub-steps inside each stage; the update then has the slow tendency as well as
the step flux (see its docstring)."""

from numbers import Integral

from climt_fv._xp import tree_map


def ssp_rk3(state, rhs, dt):
    """Shu–Osher SSP-RK3; step_flux = ⅙F(uⁿ) + ⅙F(u¹) + ⅔F(u²)."""
    L0, F0 = rhs(state)
    u1 = tree_map(lambda u, tend: u + dt * tend, state, L0)
    L1, F1 = rhs(u1)
    u2 = tree_map(lambda u, v, tend: 0.75 * u + 0.25 * (v + dt * tend), state, u1, L1)
    L2, F2 = rhs(u2)
    new = tree_map(lambda u, v, tend: u / 3.0 + (2.0 / 3.0) * (v + dt * tend), state, u2, L2)
    step_flux = tree_map(lambda a, b, c: (a + b) / 6.0 + (2.0 / 3.0) * c, F0, F1, F2)
    return new, step_flux


def ws_rk3_substeps(n_substeps):
    """Acoustic sub-steps of each WS-RK3 stage: ``((count, Δτ/Δt), ...)``.

    With n = ``n_substeps``, the number of sub-steps in the final stage: one
    sub-step of Δt/3, then n/2 of Δt/n, then n of Δt/n. The second stage ends
    at Δt/2, so n must be even. Rule: Wicker & Skamarock (2002, MWR 130,
    2088), §2d; Skamarock et al., WRF-ARW Version 4 technical note
    (NCAR/TN-556+STR), §3.1.3 and Fig. 3.1, with the even ratio in §3.3.2."""
    if not isinstance(n_substeps, Integral) or n_substeps < 2 or n_substeps % 2:
        raise ValueError(
            "n_substeps, the number of acoustic sub-steps in the final WS-RK3 stage, "
            f"must be an even integer >= 2 (the second stage takes half of them); got {n_substeps!r}"
        )
    n = int(n_substeps)
    return (1, 1.0 / 3.0), (n // 2, 1.0 / n), (n, 1.0 / n)


def ws_rk3(state, rhs, dt, *, fast_step=None, n_substeps=None, after_stage=None):
    """Wicker–Skamarock RK3; step_flux = F(u**).

    With ``fast_step``, each stage is split-explicit. ``rhs(state) ->
    (slow, aux)`` is evaluated once, at the stage's state (uⁿ, u*, u**), and
    the stage advances from uⁿ by repeated calls ``fast_step(y, slow, aux,
    dtau) -> (y, flux)`` with ``slow`` and ``aux`` held fixed. ``fast_step``
    adds ``dtau * slow`` itself. ``aux`` is whatever it needs from the stage's
    state, such as linearisation coefficients, and is passed on untouched.
    ``n_substeps`` is the number of sub-steps in the final stage, an even
    integer; ``ws_rk3_substeps`` gives the other stages. It sets the length of
    Python loops, so under ``jax.jit`` it must be static.

    The step flux is then the mean of ``flux`` over the sub-steps of the final
    stage. ``flux`` is a tree of arrays or scalars; a ``fast_step`` without one
    returns 0.0 or (), not None. If each sub-step changes a field by
    Δτ·(slow − ∇·flux), the step changes it by Δt·(slow(u**) − ∇·step_flux) to
    round-off. Tracers moved with the step's mass flux therefore stay
    consistent with the mass only if ``flux`` is the whole mass flux, and any
    mass tendency held in ``slow`` must be applied to the tracers too.

    ``after_stage(start, stage, new, flux, length) -> new`` runs at the end of
    each stage and may change its result ``new``, for example move tracers once
    with all that the stage moved. ``start`` is uⁿ, ``stage`` the state at which
    ``rhs`` was evaluated, ``flux`` that of the stage (the mean over its
    sub-steps, or without them the flux of ``rhs``) and ``length`` its Δt/3,
    Δt/2 or Δt. The next stage starts from what it returns."""
    if after_stage is None:
        def after_stage(start, stage, new, flux, length):
            return new

    if fast_step is None:
        if n_substeps is not None:
            raise ValueError("n_substeps was given without fast_step; acoustic sub-steps need both")
        stage = state
        for length in (dt / 3.0, dt / 2.0, dt):
            tendency, flux = rhs(stage)
            new = tree_map(lambda u, tend: u + length * tend, state, tendency)
            stage = after_stage(state, stage, new, flux, length)
        return stage, flux

    stage = state
    for count, fraction in ws_rk3_substeps(n_substeps):
        slow, aux = rhs(stage)
        new, total = fast_step(state, slow, aux, fraction * dt)
        for _ in range(count - 1):
            new, flux = fast_step(new, slow, aux, fraction * dt)
            total = tree_map(lambda a, b: a + b, total, flux)
        mean = tree_map(lambda a: a / count, total)
        stage = after_stage(state, stage, new, mean, count * fraction * dt)
    return stage, mean
