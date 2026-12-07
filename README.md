# PUSL3123 AI and Machine Learning – Assessment 1

**Group 106 · Set Exercises: neural network image classification on CIFAR-10 (PyTorch)**

This repository contains our code and results for the four Assessment 1 exercises. We compare a multilayer perceptron with a convolutional neural network, test regularisation, and measure how CNN width and depth affect accuracy and computational cost. Every experiment uses the same data split and training settings, so the results can be compared directly.

## Exercises

| # | Notebook | What it investigates |
|---|---|---|
| 1 | [`ex1_mlp.ipynb`](W1_CIFAR/ex1_mlp.ipynb) | 3-layer MLP classifier: training, validation and test performance |
| 2 | [`ex2_cnn.ipynb`](W1_CIFAR/ex2_cnn.ipynb) | 3-layer CNN compared with the MLP: accuracy, loss and parameter count |
| 3 | [`ex3_regularisation.ipynb`](W1_CIFAR/ex3_regularisation.ipynb) | Dropout and data augmentation, each on its own and combined |
| 4 | [`ex4_width_depth.ipynb`](W1_CIFAR/ex4_width_depth.ipynb) | Three CNN widths and three depths: accuracy, overfitting, parameters and MACs |

## Results at a glance

Accuracy of the checkpoint with the lowest validation loss. The test set was used once per model.

| Exercise | Model | Trainable parameters | Validation acc. | Test acc. |
|---|---|---|---|---|
| 1 | MLP (3072 → 512 → 256 → 10) | 1,707,274 | 51.02% | 51.08% |
| 2 | CNN (32 → 64 kernels, 1 linear layer) | 60,362 | 70.95% | 69.95% |
| 3A | CNN + dropout (p = 0.5) | 60,362 | 75.13% | **75.08%** |
| 3B | CNN + data augmentation | 60,362 | 74.43% | 74.24% |
| 3C | CNN + dropout + augmentation | 60,362 | 73.30% | 72.65% |
| 4 | Best width/depth variant: 3 conv blocks (32 → 64 → 128) | 113,738 | 74.63% | 73.82% |

Main findings:
- **Convolutions beat dense layers:** the CNN is 18.9 points more accurate than the MLP with 28× fewer parameters.
- **Augmentation closes the generalisation gap:** the train–test gap falls from 12.1 to 2.6 points. Dropout gives the highest test accuracy. Using both at once over-regularises this small network.
- **Depth beats width:** a third conv block gains 3.7 points over the baseline, at half the compute of the widest model. A fourth block overfits from epoch 3.

Full tables, graphs and discussion are in the group report submitted on the DLE.

## Results in pictures

All figures are produced by the notebooks and saved in [`W1_CIFAR/outputs/`](W1_CIFAR/outputs).

### Exercise 1 – the MLP overfits early

![Exercise 1: MLP training vs validation loss](W1_CIFAR/outputs/ex1_mlp_loss_curve.png)

Validation loss is lowest at **epoch 6 (1.444)**, the checkpoint we keep, and then climbs to 3.20 while training loss keeps falling. Flattening the image throws away spatial structure, so the 1.7 M-parameter MLP memorises the training set and stays near **51% test accuracy**.

### Exercise 2 – a CNN with 28× fewer parameters is far more accurate

![Exercise 2: MLP vs CNN loss and accuracy curves](W1_CIFAR/outputs/ex1_ex2_mlp_vs_cnn_comparison.png)

With the same split, optimiser and number of trainable layers, the CNN (red) reaches **70.95% validation / 69.95% test accuracy**, against 51% for the MLP (blue), using only 60,362 parameters. Local 3×3 kernels and weight sharing let it learn edges and shapes wherever they appear in the image. Both models still overfit after epoch 6, which motivates Exercise 3.

### Exercise 3 – regularisation stops the overfitting

![Exercise 3: baseline vs dropout vs augmentation vs combined](W1_CIFAR/outputs/ex3_full_comparison.png)

- **Dropout (p = 0.5)** gives the best test accuracy, **75.08%** (+5.1 points over the baseline).
- **Data augmentation** (random crop, flip, small rotation) shrinks the train–test gap from **12.1 to 2.6 points**.
- **Both together** over-regularise this small network (72.65%).
- Every regularised model keeps improving until epoch 27–29, instead of peaking at epoch 6.

### Exercise 4 – depth beats width

![Exercise 4: accuracy vs width and depth](W1_CIFAR/outputs/ex4_accuracy_vs_width_depth.png)

Doubling the kernels from 32→64 to 64→128 adds only **+0.17 points**. Adding a third conv block adds **+3.71 points (74.63% validation)**, the best model in the width/depth study.

![Exercise 4: accuracy vs parameters and compute](W1_CIFAR/outputs/ex4_accuracy_vs_complexity.png)

More parameters do not guarantee more accuracy. The 3-block model beats the wide model with **28% fewer parameters and half the compute** (10.3 M vs 20.7 M multiply-accumulates per image).

![Exercise 4: training vs validation loss by study](W1_CIFAR/outputs/ex4_loss_curves_by_study.png)

Training loss (dashed) falls for every model, but validation loss (solid) turns upward earlier as models grow. The 4-block network overfits from **epoch 3**. Bigger models need the regularisation from Exercise 3.

## Repository structure

```
PUSL3123-AI-Coursework-Assement01/
├── README.md                  this file
├── .gitignore
└── W1_CIFAR/
    ├── README.md              setup, run order and reproduction steps
    ├── requirements.txt
    ├── cifar_utils.py         shared code: data split, training loop, evaluation, plots
    ├── ex1_mlp.ipynb
    ├── ex2_cnn.ipynb
    ├── ex3_regularisation.ipynb
    ├── ex4_width_depth.ipynb
    └── outputs/               split_config.json, results (*.json) and figures (*.png)
```

## Quick start

```bash
git clone https://github.com/AdithyaHerath/PUSL3123-AI-Coursework-Assement01.git
cd PUSL3123-AI-Coursework-Assement01/W1_CIFAR
pip install -r requirements.txt
jupyter notebook
```

Then run the notebooks **in order, 1 to 4**. CIFAR-10 downloads automatically on the first run. See [`W1_CIFAR/README.md`](W1_CIFAR/README.md) for the full reproduction steps, run times and hardware notes.

## Shared experimental protocol

| Setting | Value |
|---|---|
| Dataset | CIFAR-10: 40,000 train / 10,000 validation (stratified, seed 42) / 10,000 test |
| Normalisation | Per-channel mean and standard deviation, computed on the 40,000 training images only |
| Loss and optimiser | Cross-entropy; Adam, learning rate 0.001, no weight decay |
| Training | 30 epochs, batch size 64, seed 42 reset for every run |
| Model selection | Checkpoint with the lowest validation loss; test set evaluated once at the end |
| Hardware | NVIDIA GTX 1650 (Ex 1–2), NVIDIA RTX 3050 (Ex 3), Apple M1 GPU via MPS (Ex 4) |

The split is saved in `W1_CIFAR/outputs/split_config.json`, and each notebook checks it against earlier results before training.

## Branches

- `develop`: complete, reviewed work for all four exercises.
- `feature/*`: one branch per exercise, merged into `develop` through pull requests.
