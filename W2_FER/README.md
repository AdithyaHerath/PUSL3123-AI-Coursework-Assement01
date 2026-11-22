# Assessment 2 – Facial expression recognition (FER2013)

## Project structure

```
W2_FER/
├── README.md
├── requirements.txt
├── data/                          FER2013 train/ and test/ from the DLE (not in git)
├── notebooks/
│   ├── 01_data_pipeline.ipynb     Task 1 – data loading, class distribution, preprocessing
│   ├── 02_baseline_cnn.ipynb      Task 1 – baseline CNN, training and evaluation
│   └── 03_ablation_study.ipynb    Task 2 – improvement strategies and final model
├── src/
│   ├── data.py                    shared data split and preprocessing
│   ├── model.py                   CNN architecture
│   ├── train.py                   training and evaluation loop
│   └── webcam_app.py              Task 3 – real-time webcam application
└── outputs/                       figures, metrics, trained models (models not in git)
```
