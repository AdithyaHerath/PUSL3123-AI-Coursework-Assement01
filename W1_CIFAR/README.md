# Assessment 1 – Set Exercises (CIFAR-10)

PUSL3123 Group 106. One Jupyter notebook per exercise, all sharing the same data split and training code.

## Project structure

```
W1_CIFAR/
├── README.md
├── requirements.txt
├── cifar_utils.py             shared code: data split, training loop, evaluation, plots
├── ex1_mlp.ipynb              Exercise 1 – 3-layer MLP
├── ex2_cnn.ipynb              Exercise 2 – 3-layer CNN and MLP vs CNN comparison
├── ex3_regularisation.ipynb   Exercise 3 – dropout, data augmentation, combined
├── ex4_width_depth.ipynb      Exercise 4 – CNN width and depth
├── data/                      CIFAR-10 (downloaded automatically, not in git)
└── outputs/                   split_config.json, results (*.json) and figures (*.png)
```

## Setup

Python 3.12 or later is recommended. The commands below are for Windows (PowerShell or the VS Code terminal); the comments show the macOS/Linux version.

```powershell
cd W1_CIFAR
python -m venv .venv             # macOS/Linux: python3 -m venv .venv
.venv\Scripts\activate           # macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks the activate script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command Prompt, where `.venv\Scripts\activate` works the same way.

For an NVIDIA GPU, install the CUDA build of PyTorch from <https://pytorch.org/get-started/locally/> before running `pip install`. The code picks the device automatically: CUDA, then Apple Silicon (MPS), then CPU.

## How to reproduce the results

Open the notebooks from inside `W1_CIFAR/` (or the repository root) and use **Run All**. Run them **in this order**, because later notebooks check their data against earlier results:

| Order | Notebook | Needs | Writes to `outputs/` | Approx. time (our GPU) |
|---|---|---|---|---|
| 1 | `ex1_mlp.ipynb` | – | `split_config.json`, `ex1_mlp_results.json`, plots | 6 min (GTX 1650) |
| 2 | `ex2_cnn.ipynb` | Ex 1 results | `ex2_cnn_results.json`, MLP vs CNN plot | 7 min (GTX 1650) |
| 3 | `ex3_regularisation.ipynb` | Ex 2 results | `ex3_*_results.json`, comparison plots | 23 min (RTX 3050) |
| 4 | `ex4_width_depth.ipynb` | Ex 1 and Ex 2 results | `ex4_*_results.json`, `ex4_summary.json`, plots | 35 min (Apple M1, MPS) |

- **Data:** the first run downloads CIFAR-10 (about 170 MB) into `data/`.
- **Fixed split:** `outputs/split_config.json` stores the stratified 40,000 / 10,000 train/validation split (seed 42) and the training-set normalisation statistics. It is included in the repository, so every exercise uses exactly the same split. Do not delete it if you want to reproduce our numbers.
- **Shared settings:** seed 42, batch size 64, 30 epochs, Adam (learning rate 0.001, no weight decay), cross-entropy loss. The checkpoint with the lowest validation loss is evaluated once on the 10,000-image test set.
- **Exercise 4 re-use:** `FORCE_RETRAIN = False` in the setup cell re-uses the saved `outputs/ex4_*_results.json` files. Set it to `True` to retrain all five models.
- **Model weights** (`*.pth`) are not stored in git. They are recreated when a notebook trains.

## Notes

- Small differences (well under 1 percentage point) are expected on different hardware. The Exercise 2 CNN reached 70.95% validation accuracy on CUDA and 70.92% when retrained on Apple MPS in Exercise 4.
- On Apple MPS, `cifar_utils.py` only uses non-blocking host-to-device copies on CUDA. Non-blocking copies on MPS can corrupt batches.
- Tested with PyTorch 2.10 (macOS, MPS) and PyTorch 2.15 (Windows, CUDA).
