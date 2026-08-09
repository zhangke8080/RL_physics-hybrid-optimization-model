# A hybrid physics-aware multi-objective analog integrated circuit design framework with deep reinforcement learning

This repository provides the reference implementation accompanying our work on **physics-aware, multi-objective analog circuit sizing** under the open-source **SkyWater 130 nm (SKY130)** process design kit. The framework couples (i) a **graph neural network (GNN)** representation of the circuit topology, (ii) a **closed-loop Ngspice** evaluation environment, and (iii) **deep reinforcement learning (DRL)** agents (DDPG / SAC), optionally augmented by a lightweight **artificial neural network (ANN)** that encodes operating-point priors.

---

## Overview

Analog sizing is cast as a sequential decision process. At each step, the agent proposes device parameters (e.g., transistor $W$, $L$, and multiplicity), Ngspice evaluates electrical metrics, and a multi-objective reward is computed against design specifications (gain, bandwidth, phase margin, CMRR, etc.). Circuit connectivity and device types are encoded as a heterogeneous graph and processed by relational / convolutional / attention-based GNN actors and critics (`RGCN`, `GCN`, `GAT`, or MLP baselines).

**Key components:**

- **Circuit graph abstraction** — topology and device hierarchy for OTA case studies (`ckt_graphs.py`)
- **Simulation-in-the-loop RL environment** — Gymnasium-compatible environment with Ngspice batch simulation (`ota.py`, `ota1.py`)
- **DRL agents** — DDPG and Soft Actor–Critic with GNN-based policy / value networks (`ddpg.py`, `sac.py`, `models.py`)
- **Physics-informed prior (optional)** — ANN trained on operating-point data to assist exploration (`initial_ann.py`, `ota1.py`)
- **SKY130 device parameter extraction** — mapping of Ngspice `.op` results to graph node features (`dev_params.py`)

---

## System Requirements

### Operating System and Hardware

| Item | Requirement |
|------|-------------|
| OS | Linux (Ubuntu recommended) |
| Python | **3.8.19** (reference conda environment) |
| Accelerator | Optional NVIDIA GPU; reference build uses **PyTorch 2.4.0 + CUDA 12.1** (CPU fallback supported) |

### Electronic Design Automation (EDA) Stack

| Tool | Role | Notes |
|------|------|--------|
| **Ngspice** | Circuit-level SPICE simulation | Validated with ngspice-43; version ≥ 40 recommended |
| **open_pdks / SkyWater SKY130** | Process design kit | Use the **sky130A** variant |
| **Magic** | Layout extraction (optional) | ≥ 8.3; used by auxiliary scripts |
| **Xschem** | Schematic capture (optional) | Netlists may be exported for use in this flow |

The PDK is expected under the conventional open_pdks install prefix:

```text
/usr/local/share/pdk/sky130A/
```

Alternative installations (e.g., Volare-managed PDKs) are supported provided that include paths in the SPICE netlists are updated accordingly.

### Python Environment

All software experiments in this repository were conducted in the Conda environment **`sky130_ldo_rl-main`**. Locked dependency files are provided for reproduction:

| File | Description |
|------|-------------|
| [`environment.yml`](environment.yml) | Conda environment specification (recommended) |
| [`requirements.txt`](requirements.txt) | Pip-compatible pinned package list |

#### Reference stack (from `sky130_ldo_rl-main`)

| Package | Version | Purpose |
|---------|---------|---------|
| Python | 3.8.19 | Runtime |
| `pytorch` / `torch` | 2.4.0 | Deep learning backend (`pytorch-cuda=12.1`) |
| `torchvision` | 0.19.0 | Vision utilities bundled with the PyTorch stack |
| `torchaudio` | 2.4.0 | Audio utilities bundled with the PyTorch stack |
| `torch-geometric` | 2.5.3 | GNN layers (`RGCNConv`, `GCNConv`, `GATConv`) |
| `gymnasium` | 0.28.1 | RL environment API (`sky130ota-v0`) |
| `numpy` | 1.24.3 | Array computation |
| `pandas` | 2.0.3 | Tabular data handling (ANN datasets) |
| `scipy` | 1.10.1 | Scientific routines |
| `scikit-learn` | 1.3.2 | Feature scaling / metrics for the ANN branch |
| `matplotlib` | 3.7.2 | Training and result visualization |
| `networkx` | 3.1 | Graph utilities (PyG / analysis stack) |
| `tabulate` | 0.9.0 | Tabular logging of design metrics |
| `tqdm` | 4.66.5 | Progress reporting |
| `Pillow` | 10.4.0 | Image I/O used by the matplotlib stack |
| `PyYAML` | 6.0.1 | Configuration parsing |
| `cloudpickle` | 3.0.0 | Serialization support (Gymnasium / RL) |
| `ipython` / `ipykernel` | 8.12.2 / 6.29.5 | Interactive training utilities |
| `psutil` | 6.0.0 | Process / resource monitoring |
| `memory-profiler` | 0.61.0 | Optional memory profiling during training |
| `joblib` | 1.4.2 | Parallel helpers (scikit-learn stack) |

#### Installation (recommended: Conda)

```bash
# Recreate the reference environment
conda env create -f environment.yml
conda activate sky130_ldo_rl-main
```

If the environment name already exists locally:

```bash
conda activate sky130_ldo_rl-main
# or update in place:
# conda env update -f environment.yml --prune
```

#### Installation (alternative: pip)

```bash
# Create a Python 3.8 virtual environment first, then:
pip install -r requirements.txt
```

Please ensure that `torch-geometric` is built against a compatible PyTorch / CUDA combination; see the [PyTorch Geometric installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html). For a CPU-only setup, install the corresponding PyTorch wheels before installing the remaining packages in `requirements.txt`.
---

## Process Design Kit (SKY130)

All reported experiments target the **SkyWater SKY130A** open PDK ([skywater-pdk](https://github.com/google/skywater-pdk), distributed via [open_pdks](https://github.com/RTimothyEdwards/open_pdks)). Primitive devices are instantiated from the `sky130_fd_pr` library. The OTA case study employs, among others:

| Device class | PDK primitive |
|--------------|---------------|
| NMOS | `sky130_fd_pr__nfet_g5v0d10v5` |
| PMOS | `sky130_fd_pr__pfet_g5v0d10v5` |
| MIM capacitor | `sky130_fd_pr__cap_mim_m3_1` |

Operating-point quantities (e.g., $g_m$, $I_D$, $V_{\mathrm{th}}$) are extracted from Ngspice `.op` analyses and attached to graph nodes. Because resistors in SKY130 are typically modeled as subcircuits, DC resistance parameters are not always directly available; resistor nodes are therefore omitted from the default graph hierarchy (see comments in `ckt_graphs.py`).

### PDK Include Paths

The reference netlist `simulations/ota.spice` includes typical-typical (tt) corners as follows:

```spice
.include /usr/local/share/pdk/sky130A/libs.tech/ngspice/corners/tt.spice
.include /usr/local/share/pdk/sky130A/libs.tech/ngspice/r+c/res_typical__cap_typical.spice
.include /usr/local/share/pdk/sky130A/libs.tech/ngspice/r+c/res_typical__cap_typical__lin.spice
.include /usr/local/share/pdk/sky130A/libs.tech/ngspice/corners/tt/specialized_cells.spice
```

If the PDK resides elsewhere, update these paths (and any absolute `.include` directives to `ota_vars.spice` / `ota_dev_params.spice`) before running simulations.

---

## Simulation Environment (Ngspice)

Each environment step invokes Ngspice in batch mode:

```bash
cd simulations
ngspice -b -o ota.log ota.spice
```

This call is issued programmatically from `ota.py` / `ota1.py`. The testbench performs DC operating-point, DC sweep, transient, and AC analyses. Representative outputs include:

| Analysis | Quantity | Output artifact (illustrative) |
|----------|----------|--------------------------------|
| `.op` | Device operating points | Parsed via `ota_dev_params.spice` / `DeviceParams` |
| DC sweep | Transfer characteristics | `ota_dc` |
| Transient | Load-related dynamics | `ota_load_reg` |
| AC | Gain, bandwidth, phase margin | `ota_gain`, `ota_bandwidth`, `ota_phase_margin` |
| AC | Differential / common-mode response | `ota_adm`, `ota_acm` |

**Prerequisites for a successful run:**

1. `ngspice` is available on `PATH` (`which ngspice`).
2. SKY130A corner and R/C model files are successfully included.
3. The working directory is writable so that log and `wrdata` files can be created.

Optional layout-oriented tooling: Magic technology files under  
`/usr/local/share/pdk/sky130A/libs.tech/magic/sky130A.tech` are referenced by auxiliary extraction scripts.

---

## Repository Layout

```text
.
├── main.py                 # DDPG training entry point
├── main2.py                # SAC training entry point
├── main3.py                # SAC + ANN (physics-informed) entry point
├── ota.py / ota1.py        # Gymnasium circuit environments
├── ckt_graphs.py           # Circuit graph definitions (GraphOTA, ...)
├── models.py               # Actor–Critic networks with GNN backbones
├── ddpg.py / sac.py        # Reinforcement learning algorithms
├── dev_params.py           # SKY130 device parameter extraction
├── utils.py                # Action normalization and SPICE output parsing
├── initial_ann.py          # Operating-point ANN prior
├── train_ann.py            # ANN training utilities
├── simulations/            # SPICE netlists and simulation artifacts
├── op_data/ / op_pth/      # ANN datasets and checkpoints
└── saved_*/                # Trained agents, weights, and reward buffers
```

---

## Getting Started

### 1. Install dependencies

Recreate and activate the reference Conda environment, then install Ngspice and the SKY130A PDK. Align all absolute paths in `simulations/*.spice` with the local installation.

```bash
conda env create -f environment.yml
conda activate sky130_ldo_rl-main
```


### 2. Validate the SPICE testbench

```bash
cd simulations
ngspice -b -o ota.log ota.spice
```

Confirm that the run completes without missing-model or include-path errors.

### 3. Launch training

```bash
# DDPG baseline
python main.py

# Soft Actor–Critic
python main2.py

# Soft Actor–Critic with ANN operating-point prior
python main3.py
```

Each script registers the Gymnasium environment `sky130ota-v0` and writes checkpoints / replay statistics under the corresponding `saved_*` directories.

---

## Reproducibility Notes

- Absolute paths embedded in netlists and some utility scripts are machine-specific and must be adapted after cloning.
- Large `.pkl` agent and memory dumps are excluded from version control by default (see `.gitignore` / Git LFS settings). Selected `.pth` weights and `.npy` reward traces may be provided separately due to size constraints.
- Design targets (e.g., gain, CMRR, phase margin, bandwidth) are configured in `ckt_graphs.py` and can be modified to study alternative multi-objective settings.

---

## License

This project is released under the [MIT License](LICENSE).

---

## Citation

If you use this code in academic work, please cite the accompanying paper (citation to be updated upon publication):

```bibtex
@article{ZHANG2026102838,
title = {A hybrid physics-aware multi-objective analog integrated circuit design framework with deep reinforcement learning},
journal = {Integration},
volume = {111},
pages = {102838},
year = {2026},
issn = {0167-9260},
doi = {https://doi.org/10.1016/j.vlsi.2026.102838},
url = {https://www.sciencedirect.com/science/article/pii/S0167926026001938},
author = {Ke Zhang and Ning Xu and Ying Hu and Lei Cai and Yong Zhang and Bo-Wen Jia},
keywords = {Analog integrated circuit design, Netlist optimization, Reinforcement learning, / method}
}
```

---

## Acknowledgments

This implementation builds upon the open-source SkyWater SKY130 PDK and the Ngspice circuit simulator. Graph neural network components rely on [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/).
