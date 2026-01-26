#!/usr/bin/env python3
"""Evaluate Neural ODE on loudspeaker datasets."""
import os
os.environ["XLA_FLAGS"] = "--xla_cpu_use_thunk_runtime=false"

import argparse
import json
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

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).parent.parent
DATA_DIR = REPO_ROOT / "data"
DATASETS = {
    "libratone": {"file": "libratone.h5", "sample_rate": 8000},
    "purifi": {"file": "purifi.h5", "sample_rate": 8000},
}


class ScaledMLP(eqx.Module):
    """MLP with learnable output scaling."""
    mlp: eqx.nn.MLP
    scale_out: jax.Array
    
    def __init__(self, in_size, out_size, width, depth, scale_init, *, key):
        self.mlp = eqx.nn.MLP(in_size, out_size, width, depth, activation=jax.nn.gelu, key=key)
        self.scale_out = jnp.array(scale_init)
    
    def __call__(self, x):
        return self.scale_out * self.mlp(x)


def load_realization(f, path):
    """Load all vrms levels from a realization."""
    grp = f[path]
    ys, us = [], []
    for key in sorted(grp.keys()):
        sample = grp[f'{key}/sample_000001']
        ys.append(jnp.array(sample['states'][:]))
        us.append(jnp.array(sample['input_signal'][:]))
    return jnp.stack(ys), jnp.stack(us), sorted(grp.keys())


def solve(mlp, y0, coeffs, ts):
    """Integrate Neural ODE."""
    u_interp = dfx.CubicInterpolation(ts, coeffs)
    def vf(t, y, _):
        return mlp(jnp.concatenate([y, jnp.atleast_1d(u_interp.evaluate(t))]))
    return dfx.diffeqsolve(
        dfx.ODETerm(vf), dfx.Dopri5(), ts[0], ts[-1], ts[1]-ts[0], y0,
        stepsize_controller=dfx.PIDController(rtol=1e-6, atol=1e-7),
        saveat=dfx.SaveAt(ts=ts), max_steps=200_000, throw=False).ys


def nrmse(pred, target):
    return jnp.sqrt(jnp.mean((pred - target)**2)) / (jnp.std(target) + 1e-8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["libratone", "purifi"])
    parser.add_argument("--n-eval", type=int, default=8000)
    args = parser.parse_args()
    
    cfg = DATASETS[args.dataset]
    data_path = DATA_DIR / cfg["file"]
    ckpt_dir = REPO_ROOT / "checkpoints" / args.dataset
    out_dir = REPO_ROOT / "out" / f"eval_{args.dataset}"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"=== Evaluating on {args.dataset.upper()} ===")
    
    # Load data
    with h5py.File(data_path, 'r') as f:
        ys_train, us_train, _ = load_realization(f, 'nonlinear_loudspeaker/pinknoise_5s/realization_1')
        ys_test, us_test, vrms = load_realization(f, 'nonlinear_loudspeaker/pinknoise_5s/realization_2')
    
    n_states, dt = 3, 1.0 / cfg["sample_rate"]
    
    # Load normalization from checkpoint or compute
    results_path = ckpt_dir / "node_results.json"
    if results_path.exists():
        with open(results_path) as f:
            res = json.load(f)
        if "sigma_states" in res:
            sigma_s = jnp.array(res["sigma_states"])
            sigma_u = float(res["sigma_u"])
        else:
            sigma_s = jnp.array([float(jnp.std(ys_train[:,:,i])) for i in range(n_states)])
            sigma_u = float(jnp.std(us_train))
    else:
        sigma_s = jnp.array([float(jnp.std(ys_train[:,:,i])) for i in range(n_states)])
        sigma_u = float(jnp.std(us_train))
    
    # Normalize and subsample
    n_eval = min(args.n_eval, ys_test.shape[1])
    ts = jnp.arange(n_eval) * dt
    ys_norm = (ys_test / sigma_s)[:, :n_eval]
    us_norm = (us_test / sigma_u)[:, :n_eval]
    coeffs = jax.vmap(lambda u: dfx.backward_hermite_coefficients(ts, u))(us_norm)
    
    # Load model
    mlp = ScaledMLP(4, 3, 32, 2, jnp.ones(3), key=jr.PRNGKey(0))
    mlp = eqx.tree_deserialise_leaves(ckpt_dir / "node_best.eqx", mlp)
    
    # Evaluate
    @eqx.filter_jit
    def eval_all(m):
        def single(i):
            c = jax.tree.map(lambda x: x[i], coeffs)
            return nrmse(solve(m, jnp.zeros(3), c, ts), ys_norm[i])
        return jax.vmap(single)(jnp.arange(ys_test.shape[0]))
    
    nrmses = np.array(eval_all(mlp))
    mean = float(np.mean(nrmses))
    print(f"Mean NRMSE: {mean*100:.2f}%")
    print(f"Per-level: {[f'{x*100:.1f}%' for x in nrmses]}")
    
    # Plot first sample
    c0 = jax.tree.map(lambda x: x[0], coeffs)
    pred = np.array(solve(mlp, jnp.zeros(3), c0, ts))
    true = np.array(ys_norm[0])
    
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    for i, (ax, name) in enumerate(zip(axes, ["Displacement", "Velocity", "Current"])):
        ax.plot(np.array(ts)*1000, true[:, i], 'b-', lw=1.2, label='True')
        ax.plot(np.array(ts)*1000, pred[:, i], 'r--', lw=1.2, label='Pred')
        ax.set_ylabel(name)
        ax.legend(loc='upper right')
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time [ms]")
    fig.suptitle(f"Neural ODE on {args.dataset.capitalize()} (NRMSE: {mean*100:.2f}%)")
    plt.tight_layout()
    plt.savefig(out_dir / "prediction.png", dpi=150)
    plt.close()
    
    with open(out_dir / "results.json", "w") as f:
        json.dump({"dataset": args.dataset, "mean_nrmse": mean, "per_level": nrmses.tolist()}, f, indent=2)
    
    print(f"Saved: {out_dir}")


if __name__ == "__main__":
    main()
