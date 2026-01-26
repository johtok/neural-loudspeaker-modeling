#!/usr/bin/env python3
"""Train Neural ODE, LSTM, or CfC on loudspeaker datasets."""
import os
os.environ["XLA_FLAGS"] = "--xla_cpu_use_thunk_runtime=false"

import argparse
import json
import time
from pathlib import Path

import diffrax as dfx
import equinox as eqx
import h5py
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optax

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).parent.parent
DATA_DIR = REPO_ROOT / "data"

DATASETS = {
    "libratone": {"file": "libratone.h5", "sample_rate": 8000},
    "purifi": {"file": "purifi.h5", "sample_rate": 8000},
}


# =============================================================================
# Models
# =============================================================================

class ScaledMLP(eqx.Module):
    """MLP with learnable output scaling."""
    mlp: eqx.nn.MLP
    scale_out: jax.Array

    def __init__(self, in_size, out_size, width, depth, scale_init, *, key):
        self.mlp = eqx.nn.MLP(in_size, out_size, width, depth, activation=jax.nn.gelu, key=key)
        self.scale_out = jnp.array(scale_init) if hasattr(scale_init, '__iter__') else jnp.ones(out_size) * scale_init

    def __call__(self, x):
        return self.scale_out * self.mlp(x)


class NeuralODE(eqx.Module):
    """Neural ODE: dx/dt = f_θ(x, u)."""
    mlp: ScaledMLP
    n_states: int = eqx.field(static=True)

    def __init__(self, n_states, width=32, depth=2, *, key):
        self.n_states = n_states
        self.mlp = ScaledMLP(n_states + 1, n_states, width, depth, 1.0, key=key)

    def __call__(self, ts, y0, u_coeffs):
        u_interp = dfx.CubicInterpolation(ts, u_coeffs)
        def vf(t, y, _):
            return self.mlp(jnp.concatenate([y, jnp.atleast_1d(u_interp.evaluate(t))]))
        sol = dfx.diffeqsolve(
            dfx.ODETerm(vf), dfx.Dopri5(), ts[0], ts[-1], ts[1]-ts[0], y0,
            stepsize_controller=dfx.PIDController(rtol=1e-4, atol=1e-6),
            saveat=dfx.SaveAt(ts=ts), max_steps=200_000, throw=False)
        return sol.ys.T  # (states, time)


class LSTMCell(eqx.Module):
    """Standard LSTM cell."""
    input_kernel: jax.Array
    recurrent_kernel: jax.Array
    bias: jax.Array
    hidden_size: int = eqx.field(static=True)

    def __init__(self, input_size, hidden_size, *, key):
        self.hidden_size = hidden_size
        k1, k2 = jr.split(key)
        scale_in = jnp.sqrt(2.0 / (input_size + hidden_size))
        scale_rec = jnp.sqrt(2.0 / (2 * hidden_size))
        self.input_kernel = jr.normal(k1, (input_size, 4 * hidden_size)) * scale_in
        self.recurrent_kernel = jr.normal(k2, (hidden_size, 4 * hidden_size)) * scale_rec
        self.bias = jnp.zeros((4 * hidden_size,))

    def __call__(self, x, h, c):
        z = x @ self.input_kernel + h @ self.recurrent_kernel + self.bias
        i, f, o, g = jnp.split(z, 4, axis=-1)
        i, f, o = jax.nn.sigmoid(i), jax.nn.sigmoid(f + 1.0), jax.nn.sigmoid(o)
        g = jnp.tanh(g)
        c_new = f * c + i * g
        h_new = o * jnp.tanh(c_new)
        return h_new, c_new


class LSTM(eqx.Module):
    """LSTM for sequence prediction."""
    cell: LSTMCell
    output: eqx.nn.Linear
    n_states: int = eqx.field(static=True)
    hidden_size: int = eqx.field(static=True)

    def __init__(self, n_states, hidden_size=64, *, key):
        k1, k2 = jr.split(key)
        self.cell = LSTMCell(1, hidden_size, key=k1)
        self.output = eqx.nn.Linear(hidden_size, n_states, key=k2)
        self.n_states = n_states
        self.hidden_size = hidden_size

    def __call__(self, ts, y0, u_coeffs):
        u_interp = dfx.CubicInterpolation(ts, u_coeffs)
        h = jnp.zeros(self.hidden_size)
        c = jnp.zeros(self.hidden_size)
        def step(carry, t):
            h, c = carry
            u = jnp.atleast_1d(u_interp.evaluate(t))
            h_new, c_new = self.cell(u, h, c)
            return (h_new, c_new), self.output(h_new)
        _, outputs = jax.lax.scan(step, (h, c), ts)
        return outputs.T


class CfCCell(eqx.Module):
    """Closed-form Continuous-time cell (Hasani et al.)."""
    backbone: eqx.nn.MLP
    ff1: eqx.nn.Linear
    ff2: eqx.nn.Linear
    time_a: eqx.nn.Linear
    time_b: eqx.nn.Linear
    hidden_size: int = eqx.field(static=True)

    def __init__(self, input_size, hidden_size, backbone_units=64, *, key):
        self.hidden_size = hidden_size
        keys = jr.split(key, 5)
        self.backbone = eqx.nn.MLP(input_size + hidden_size, backbone_units, backbone_units, 1, 
                                    activation=jax.nn.gelu, key=keys[0])
        self.ff1 = eqx.nn.Linear(backbone_units, hidden_size, key=keys[1])
        self.ff2 = eqx.nn.Linear(backbone_units, hidden_size, key=keys[2])
        self.time_a = eqx.nn.Linear(backbone_units, hidden_size, key=keys[3])
        self.time_b = eqx.nn.Linear(backbone_units, hidden_size, key=keys[4])

    def __call__(self, x, h, dt):
        dt = jnp.atleast_1d(dt)
        z = self.backbone(jnp.concatenate([x, h], axis=-1))
        ff1 = jnp.tanh(self.ff1(z))
        ff2 = jnp.tanh(self.ff2(z))
        t_interp = jax.nn.sigmoid(self.time_a(z) * dt + self.time_b(z))
        return ff1 * (1.0 - t_interp) + t_interp * ff2


class CfC(eqx.Module):
    """CfC for sequence prediction."""
    cell: CfCCell
    output: eqx.nn.Linear
    n_states: int = eqx.field(static=True)
    hidden_size: int = eqx.field(static=True)

    def __init__(self, n_states, hidden_size=64, *, key):
        k1, k2 = jr.split(key)
        self.cell = CfCCell(1, hidden_size, key=k1)
        self.output = eqx.nn.Linear(hidden_size, n_states, key=k2)
        self.n_states = n_states
        self.hidden_size = hidden_size

    def __call__(self, ts, y0, u_coeffs):
        u_interp = dfx.CubicInterpolation(ts, u_coeffs)
        h = jnp.zeros(self.hidden_size)
        dt = ts[1] - ts[0]
        def step(h, t):
            u = jnp.atleast_1d(u_interp.evaluate(t))
            h_new = self.cell(u, h, dt)
            return h_new, self.output(h_new)
        _, outputs = jax.lax.scan(step, h, ts)
        return outputs.T


# =============================================================================
# Data loading
# =============================================================================

def load_realization(f, path):
    grp = f[path]
    ys, us = [], []
    for key in sorted(grp.keys()):
        sample = grp[f'{key}/sample_000001']
        ys.append(jnp.array(sample['states'][:]))
        us.append(jnp.array(sample['input_signal'][:]))
    return jnp.stack(ys), jnp.stack(us), sorted(grp.keys())


def nrmse(pred, target):
    return jnp.sqrt(jnp.mean((pred - target)**2)) / (jnp.std(target) + 1e-8)


# =============================================================================
# Training
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["libratone", "purifi"])
    parser.add_argument("--model", choices=["node", "lstm", "cfc"], default="node")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.06)
    parser.add_argument("--window", type=int, default=4000, help="Training window size")
    parser.add_argument("--hidden", type=int, default=32, help="Hidden size (MLP width or RNN hidden)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = DATASETS[args.dataset]
    data_path = DATA_DIR / cfg["file"]
    ckpt_dir = REPO_ROOT / "checkpoints" / args.dataset
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Training {args.model.upper()} on {args.dataset.upper()} ===")

    # Load data
    with h5py.File(data_path, 'r') as f:
        ys_train, us_train, _ = load_realization(f, 'nonlinear_loudspeaker/pinknoise_5s/realization_1')
        ys_test, us_test, _ = load_realization(f, 'nonlinear_loudspeaker/pinknoise_5s/realization_2')

    n_train, n_time, n_states = ys_train.shape
    n_test = ys_test.shape[0]
    dt = 1.0 / cfg["sample_rate"]

    # Normalize
    sigma_s = jnp.array([float(jnp.std(ys_train[:, :, i])) for i in range(n_states)])
    sigma_u = float(jnp.std(us_train))
    ys_train_n = ys_train / sigma_s
    ys_test_n = ys_test / sigma_s
    us_train_n = us_train / sigma_u
    us_test_n = us_test / sigma_u

    # Window
    n_win = min(args.window, n_time)
    ts = jnp.arange(n_win) * dt
    ys_train_win = ys_train_n[:, :n_win].transpose(0, 2, 1)  # (batch, states, time)
    us_train_win = us_train_n[:, :n_win]
    ys_test_win = ys_test_n[:, :n_win].transpose(0, 2, 1)
    us_test_win = us_test_n[:, :n_win]

    coeffs_train = jax.vmap(lambda u: dfx.backward_hermite_coefficients(ts, u))(us_train_win)
    coeffs_test = jax.vmap(lambda u: dfx.backward_hermite_coefficients(ts, u))(us_test_win)

    print(f"Train: {n_train} trajectories, Test: {n_test} trajectories")
    print(f"Window: {n_win} pts ({n_win*dt*1000:.0f}ms), States: {n_states}")
    print(f"Normalization: sigma_s={sigma_s}, sigma_u={sigma_u:.4f}")

    # Model
    key = jr.PRNGKey(args.seed)
    if args.model == "node":
        model = NeuralODE(n_states, width=args.hidden, depth=2, key=key)
    elif args.model == "lstm":
        model = LSTM(n_states, hidden_size=args.hidden * 2, key=key)
    elif args.model == "cfc":
        model = CfC(n_states, hidden_size=args.hidden * 2, key=key)

    n_params = sum(x.size for x in jax.tree.leaves(eqx.filter(model, eqx.is_array)))
    print(f"Model: {args.model.upper()}, params: {n_params}")

    # Optimizer
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(args.lr))
    opt_state = opt.init(eqx.filter(model, eqx.is_array))
    y0 = jnp.zeros(n_states)

    @eqx.filter_jit
    def make_step(model, opt_state):
        def loss_fn(m):
            def solve_one(i):
                pred = m(ts, y0, jax.tree.map(lambda c: c[i], coeffs_train))
                return jnp.mean((pred - ys_train_win[i])**2)
            return jnp.mean(jax.vmap(solve_one)(jnp.arange(n_train)))
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
        updates, new_state = opt.update(grads, opt_state, eqx.filter(model, eqx.is_array))
        return eqx.apply_updates(model, updates), new_state, loss

    @eqx.filter_jit
    def eval_nrmse(model, coeffs, targets, n):
        def single(i):
            pred = model(ts, y0, jax.tree.map(lambda c: c[i], coeffs))
            return nrmse(pred, targets[i])
        return jnp.mean(jax.vmap(single)(jnp.arange(n)))

    # Training loop
    best_nrmse, best_model, best_step = float('inf'), model, 0
    losses = []
    t_start = time.time()

    print(f"\nTraining: {args.epochs} epochs, lr={args.lr}")
    for epoch in range(args.epochs):
        model, opt_state, loss = make_step(model, opt_state)
        losses.append(float(loss))
        
        if (epoch + 1) % 100 == 0:
            test_nrmse = float(eval_nrmse(model, coeffs_test, ys_test_win, n_test))
            if test_nrmse < best_nrmse:
                best_nrmse, best_model, best_step = test_nrmse, model, epoch + 1
            print(f"Epoch {epoch+1}: loss={loss:.6f}, test={test_nrmse*100:.2f}% (best={best_nrmse*100:.2f}%)")

    t_train = time.time() - t_start

    # Evaluate on full 1s
    n_1s = min(8000, n_time)
    ts_1s = jnp.arange(n_1s) * dt
    coeffs_1s = jax.vmap(lambda u: dfx.backward_hermite_coefficients(ts_1s, u))(us_test_n[:, :n_1s])
    ys_test_1s = ys_test_n[:, :n_1s].transpose(0, 2, 1)

    @eqx.filter_jit
    def eval_1s(m):
        def single(i):
            pred = m(ts_1s, y0, jax.tree.map(lambda c: c[i], coeffs_1s))
            return nrmse(pred, ys_test_1s[i])
        return jnp.mean(jax.vmap(single)(jnp.arange(n_test)))

    nrmse_1s = float(eval_1s(best_model))

    print(f"\n=== Results ===")
    print(f"Window NRMSE: {best_nrmse*100:.2f}%")
    print(f"1s NRMSE: {nrmse_1s*100:.2f}%")
    print(f"Training time: {t_train:.1f}s")
    print(f"Best step: {best_step}")

    # Save checkpoint
    ckpt_name = f"{args.model}_best.eqx"
    eqx.tree_serialise_leaves(ckpt_dir / ckpt_name, best_model)
    
    results = {
        "dataset": args.dataset,
        "model": args.model,
        "window_nrmse": best_nrmse,
        "ode_nrmse": nrmse_1s,
        "training_time_s": t_train,
        "best_step": best_step,
        "sigma_states": [float(s) for s in sigma_s],
        "sigma_u": sigma_u,
        "config": {"epochs": args.epochs, "lr": args.lr, "window": args.window, 
                   "hidden": args.hidden, "seed": args.seed}
    }
    with open(ckpt_dir / f"{args.model}_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot
    c0 = jax.tree.map(lambda x: x[0], coeffs_1s)
    pred = np.array(best_model(ts_1s, y0, c0))
    true = np.array(ys_test_1s[0])
    
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    for i, (ax, name) in enumerate(zip(axes, ["Displacement", "Velocity", "Current"])):
        ax.plot(np.array(ts_1s)*1000, true[i], 'b-', lw=1, label='True')
        ax.plot(np.array(ts_1s)*1000, pred[i], 'r--', lw=1, label='Pred')
        ax.set_ylabel(name)
        ax.legend(loc='upper right')
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time [ms]")
    fig.suptitle(f"{args.model.upper()} on {args.dataset} (1s NRMSE: {nrmse_1s*100:.2f}%)")
    plt.tight_layout()
    plt.savefig(ckpt_dir / f"{args.model}_prediction.png", dpi=150)
    plt.close()

    print(f"Saved: {ckpt_dir}")


if __name__ == "__main__":
    main()
