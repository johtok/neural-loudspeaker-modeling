"""Neural ODE for loudspeaker dynamics: dx/dt = f_θ(x, u)."""
from __future__ import annotations
import diffrax
import equinox as eqx
import jax
import jax.nn as jnn
import jax.numpy as jnp


class ScaledMLP(eqx.Module):
    """MLP with learnable output scaling."""
    mlp: eqx.nn.MLP
    scale_out: jax.Array

    def __init__(self, in_size: int, out_size: int, width: int, depth: int,
                 scale_init: float | jax.Array = 1.0, *, key: jax.Array):
        self.mlp = eqx.nn.MLP(in_size, out_size, width, depth, activation=jnn.gelu, key=key)
        self.scale_out = jnp.ones(out_size) * scale_init if isinstance(scale_init, (int, float)) else jnp.asarray(scale_init)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.scale_out * self.mlp(x)


class FastNeuralODE(eqx.Module):
    """Neural ODE with ScaledMLP vector field."""
    mlp: ScaledMLP
    n_states: int = eqx.field(static=True)
    solver: str = eqx.field(static=True)
    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)

    def __init__(self, n_states: int, width: int = 32, depth: int = 2,
                 solver: str = "dopri5", rtol: float = 1e-3, atol: float = 1e-6, *, key: jax.Array):
        self.n_states = n_states
        self.solver = solver
        self.rtol = rtol
        self.atol = atol
        self.mlp = ScaledMLP(n_states + 1, n_states, width, depth, scale_init=1.0, key=key)

    def __call__(self, ts: jax.Array, y0: jax.Array, u: jax.Array) -> jax.Array:
        coeffs = diffrax.backward_hermite_coefficients(ts, u)
        u_interp = diffrax.CubicInterpolation(ts, coeffs)
        
        def vf(t, y, _):
            return self.mlp(jnp.concatenate([y, jnp.atleast_1d(u_interp.evaluate(t))]))
        
        solver = _get_solver(self.solver)
        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(vf), solver, ts[0], ts[-1], ts[1] - ts[0], y0,
            stepsize_controller=diffrax.PIDController(rtol=self.rtol, atol=self.atol),
            saveat=diffrax.SaveAt(ts=ts), max_steps=200_000, throw=False)
        return sol.ys


def _get_solver(name: str):
    solvers = {"euler": diffrax.Euler(), "tsit5": diffrax.Tsit5(), "dopri5": diffrax.Dopri5(),
               "dopri8": diffrax.Dopri8(), "kvaerno3": diffrax.Kvaerno3(), "kvaerno5": diffrax.Kvaerno5()}
    return solvers.get(name, diffrax.Dopri5())
