# Neural Loudspeaker Modeling

Neural ODE and recurrent models for loudspeaker dynamics identification.

## Quick Start

```bash
# Install dependencies
pixi install

# Evaluate pre-trained Neural ODE
pixi run eval-libratone
pixi run eval-purifi

# Train from scratch
pixi run train-node-libratone
pixi run train-lstm-libratone
pixi run train-cfc-libratone
```

## Pre-trained Checkpoints

Pre-trained models are included for all architectures:

```
checkpoints/
├── libratone/
│   ├── node_best.eqx, node_results.json
│   ├── lstm_best.eqx, lstm_results.json
│   ├── cfc_best.eqx, cfc_results.json
│   ├── ode_lstm_best.eqx, ode_lstm_results.json
│   ├── graybox_best.eqx, graybox_results.json
│   ├── narx_best.npz, narx_results.json
│   └── ica22_results.json
└── purifi/
    ├── node_best.eqx, node_results.json
    ├── lstm_best.eqx, lstm_results.json
    ├── cfc_best.eqx, cfc_results.json
    ├── ode_lstm_best.eqx, ode_lstm_results.json
    ├── narx_best.npz, narx_results.json
    ├── ica22_linear_best.npz, ica22_linear_results.json
    └── ica22_full_best.npz, ica22_full_results.json
```

## Data

The datasets are HDF5 files with loudspeaker measurement data:
- **Libratone**: 3-inch consumer speaker, 12 VRMS levels × 2 realizations
- **Purifi**: High-end transducer, 12 VRMS levels × 2 realizations

### Data Setup

1. Download the measurement data from [dtu-act/loudspeaker-measurements-data](https://github.com/dtu-act/loudspeaker-measurements-data/releases/download/v1.0/loudspeaker-measurements.zip)
2. Extract the ASDF files to `data/asdf/`:
   - `loudspeaker-measurements/purifi/processed/purifi_processed.asdf` → `data/asdf/purifi.asdf`
   - `loudspeaker-measurements/libratone/processed/libratone_processed.asdf` → `data/asdf/libratone.asdf`
3. Convert to HDF5:
   ```bash
   python scripts/data/convert_measurements.py asdf --input data/asdf/purifi.asdf --output data/purifi.h5
   python scripts/data/convert_measurements.py asdf --input data/asdf/libratone.asdf --output data/libratone.h5
   ```

### Data Format

```
HDF5 structure:
├── time                                    # (40001,) float64
└── nonlinear_loudspeaker/
    └── pinknoise_5s/
        ├── realization_1/                  # Training data
        │   ├── vrms_136mV/sample_000001/
        │   │   ├── input_signal           # (40001,) voltage [V]
        │   │   └── states                 # (40001, 3) [current, displacement, velocity]
        │   ├── vrms_272mV/...
        │   └── ... (12 VRMS levels)
        └── realization_2/                  # Test data
            └── ... (same structure)
```

## Data Generation

### Simulated Data (Julia)

Generate high-precision simulated data using Julia's `AdaptiveRadau` solver:

```bash
# Install Julia dependencies (first time only)
julia --project=. -e 'using Pkg; Pkg.instantiate()'

# Generate all systems (MSD, Duffing, Linear LS, Nonlinear LS)
pixi run generate-simulated

# Generate individual systems
pixi run generate-msd
pixi run generate-duffing
pixi run generate-linear-ls
pixi run generate-nonlinear-ls

# Custom generation
julia --project=. scripts/data/generate_dataset.jl \
    --systems msd,duffing \
    --n-samples 64 \
    --duration 5.0 \
    --sample-rate 8000 \
    --output data/custom_dataset.h5
```

Systems available:
- `msd`: Mass-spring-damper (f_n=25Hz, ζ=0.05, m=0.05kg)
- `duffing`: Duffing oscillator with hardening spring (α=2e7 N/m³)
- `linear`: Linear loudspeaker (constant Thiele-Small parameters)
- `nonlinear`: Nonlinear loudspeaker (displacement-dependent Bl, Le, Km)

### Convert Measurement Data (Python)

Convert ASDF measurement files to HDF5:

```bash
# Convert ASDF to partitioned HDF5
pixi run python scripts/data/convert_measurements.py asdf \
    --input measurements.asdf \
    --output data/speaker.h5 \
    --partition-variants \
    --force
```

## Training

Train any model from scratch:

```bash
# Neural ODE (best accuracy)
pixi run python examples/train.py libratone --model node --epochs 2000

# LSTM baseline
pixi run python examples/train.py libratone --model lstm --epochs 600 --lr 0.001

# CfC (time-aware RNN)
pixi run python examples/train.py libratone --model cfc --epochs 600

# Custom hyperparameters
pixi run python examples/train.py purifi --model node \
    --epochs 2000 --lr 0.06 --window 4000 --hidden 32 --seed 42
```

### Training Arguments

| Arg | Default | Description |
|-----|---------|-------------|
| `--model` | node | Model type: `node`, `lstm`, `cfc`, `ode_lstm` |
| `--epochs` | 2000 | Training epochs |
| `--lr` | 0.06 | Learning rate |
| `--window` | 4000 | Training window size (samples) |
| `--hidden` | 32 | Hidden size (MLP width / RNN hidden) |
| `--seed` | 42 | Random seed |

## Models

### Neural ODE
Learns `dx/dt = f_θ(x, u)` where:
- `x = [current, displacement, velocity]` (3 states)
- `u` = input voltage
- `f_θ` = ScaledMLP(4→32→32→3) with GELU

### LSTM
Standard LSTM cell processing input voltage sequence, with linear output layer.

### CfC (Closed-form Continuous-time)
Hasani et al. "Liquid Time-constant Networks" - uses time-dependent interpolation
for continuous-time dynamics without ODE integration.

### ODE-LSTM
Lechner et al. "Learning Long-Term Dependencies in Irregularly-Sampled Time Series" - 
combines LSTM hidden state with continuous-time ODE solver.

### ICA22 (Whitebox)
Physics-based model from Klippel's approach (ICA 2022) with Thiele-Small parameters
and optional polynomial nonlinearities (Bl(x), Km(x), Le(x,i)).

### Graybox
Neural ODE with physics-inspired structure enforcing electromechanical coupling
(Bl, Re, Le, Mm, Rm, Km parameters learnable with neural correction terms).

### NARX
Nonlinear AutoRegressive with eXogenous inputs - polynomial regression baseline.

## Project Structure

```
├── checkpoints/              # Pre-trained models (all architectures)
│   ├── libratone/
│   └── purifi/
├── data/                     # Dataset symlinks
│   ├── libratone.h5 -> ...
│   └── purifi.h5 -> ...
├── examples/
│   ├── train.py             # Unified training script
│   └── eval.py              # Evaluation script
├── models/
│   └── neural_ode.py        # Model definitions
├── scripts/
│   └── data/
│       ├── generate_dataset.jl    # Julia data generator
│       └── convert_measurements.py # ASDF→HDF5 converter
├── Project.toml             # Julia dependencies
├── pyproject.toml           # Python dependencies & tasks
└── README.md
```

## Citation

If you use this code, please cite:

```bibtex
@mastersthesis{toke2026datadriven,
  title={Data-driven modeling of nonlinear transducers},
  author={Toke, Johannes N{\o}rskov},
  year={2026},
  school={Technical University of Denmark}
}
```

## License

MIT
