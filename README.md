# EEG BCI Transformer Pipeline

Project developed for the *Computing Methods For Experimental Physics And Data Analysis* exam by **Maria Sonetto**.

---

## Overview

**EEG BCI Transformer Pipeline** is a deep learning framework designed for the **binary classification (left hand vs. right hand) of Motor Imagery (MI)** EEG signals in Brain-Computer Interface (BCI) applications.

The entire workflow, from EEG preprocessing and epoch extraction to model training and evaluation, is tailored for binary MI decoding. Within this shared binary pipeline, the project reproduces the **F_CTrans** architecture proposed by *Jin Xie et al. ("A Transformer-Based Approach Combining Deep Learning Network and Spatial-Temporal Information for Raw EEG Classification", IEEE TNSRE, 2022)* alongside a **modified architectural variant** (`F_CTrans_modified`).

---

## Dataset

The project uses the **[PhysioNet EEG Motor Movement/Imagery Dataset](https://doi.org/10.13026/C28G6P)** (Schalk, 2009):
- 109 subjects (Motor Imagery runs: `4, 8, and 12`)
- 64-channel EEG recordings
- Motor Imagery tasks (imagined left- vs. right-hand movement)
- Binary classification: Left Hand (`T1`) vs. Right Hand (`T2`)
- Sampling frequency: `160 Hz` (uniformly resampled)
- Data duration: Cue-locked epochs extracted from `tmin` to `tmax` (`4s` windows)

> **Dataset Citation:** Schalk, G. (2009). *EEG Motor Movement/Imagery Dataset* (version 1.0.0). PhysioNet. RRID:SCR_007345. [https://doi.org/10.13026/C28G6P](https://doi.org/10.13026/C28G6P)

---
## Architectures at a Glance

Both models process raw EEG epochs through parallel spatial and temporal Transformer streams, differing in feature pooling, normalization, and classification head design:

| Component | `F_CTrans` (Baseline — Xie et al., 2022) | `F_CTrans_modified` (Custom Variant) |
| :--- | :--- | :--- |
| **Feature Extraction** | Parallel Spatial & Temporal Conv + Transformer Encoders | Parallel Spatial & Temporal Conv + Transformer Encoders |
| **Stream Pooling** | Global Average Pooling (`Mean`) | Dual Global Pooling (`Mean + Max` concatenated) |
| **Pre-Fusion Normalization** | None | Independent `LayerNorm` on spatial and temporal features |
| **Classification Head** | Single Linear Layer | Multi-Layer Perceptron (`Linear -> ReLU -> Dropout -> Linear`) |

---

## Project Structure

```text
eeg-bci-transformer-pipeline/
├── .github/                                # GitHub Actions CI workflows
├── docs/                                   # Sphinx documentation source files
├── notebook/                               
│   └── train_val_F_CTrans/                 # Saved model weights and training checkpoints
│   └── eeg-bci-transformer-pipeline.ipynb  # Final notebooks with definitive results & evaluations    
├── roadtrip/                               
│   └── filter_F_CTrans/                    # Saved model weights and training checkpoints using the best configuration from    eeg-bci-transformer-pipeline.ipynb
│   └── filter_saved_models/                # Saved model weights and training checkpoints using the best configuration from    roadtrip.ipynb 
│   └── saved_models/                       # Saved model weights and training checkpoints from roadtrip.ipynb 
│   └── roadtrip.ipynb                      # Exploratory notebooks documenting design iterations
│   └── Sub-8-Hz-Band-Control.ipynb         # Control experiment analyzing model behavior below 8 Hz
├── src/
│   └── eeg_bci_transformer_pipeline/
│       ├── __init__.py
│       ├── datapreprocessing.py            # MNE preprocessing pipeline & PyTorch EEGDataset
│       ├── models.py                       # F_CTrans baseline & F_CTrans_modified architectures
│       └── train.py                        # EEGTrainer loop, validation & EarlyStopper
├── tests/                                  # Unit tests
│   ├── test_datapreprocessing.py
│   ├── test_models.py
│   ├── test_train.py
├── noxfile.py                              # Automated linting (Ruff, Pylint), tests & docs sessions
├── pyproject.toml                          # Package metadata & build configuration
├── requirements.txt                        # Python dependencies
└── README.md
```
### Notes on Notebooks & Experiments

* **`notebook/eeg-bci-transformer-pipeline.ipynb`**: Runs the **final setup** using a **0.5–30 Hz** bandpass filter and produces the definitive results and evaluations.
* **`roadtrip/`**: Groups exploratory work:
  * **`roadtrip.ipynb`**: Initial exploratory setup using an **8–30 Hz** bandpass filter .
  * **`Sub-8-Hz-Band-Control.ipynb`**: Control experiment investigating model behavior in the frequency band **below 8 Hz** 
---

## Installation

1. **Clone the repository and navigate into the project directory:**

```bash
git clone [https://github.com/mariasonetto01/eeg-bci-transformer-pipeline.git](https://github.com/mariasonetto01/eeg-bci-transformer-pipeline.git)
cd eeg-bci-transformer-pipeline
```

2. **Create and activate a virtual environment (recommended):**

```bash
python -m venv venv
source venv/bin/activate      
```
3. **Install the package in editable mode:**

```bash
pip install -e .
```

---
## Documentation

Full API references, architectural details, and usage guides are built with [Sphinx](https://www.sphinx-doc.org/) and hosted online:

- **Online Documentation:** [mariasonetto01.github.io/eeg-bci-transformer-pipeline](https://mariasonetto01.github.io/eeg-bci-transformer-pipeline/)

---
## Experimental Workflow Overview


First, raw EEG recordings are processed through the `EEGpreprocessing` module applying band-pass filtering in the sensorimotor rhythms (`\mu` and `\beta` bands), epoch extraction around cue annotations (``T1``, ``T2``) and partitioned via a **5-Fold `GroupKFold`** strategy grouped by subject ID. Mean and standard deviation for z-score normalization (`train_mean`, `train_std`) are computed exclusively on each training fold and applied strictly to unseen validation subjects.

The modeling phase evaluates two CNN-Transformer variants: the baseline `F_CTrans` architecture (Jin Xie et al., 2022) and a modified version (`F_CTrans_modified`).

Upon comparing both architectures and selecting the superior model, the workflow transitions to hyperparameter optimization.
To fine-tune the model hyperparameters, a systematic Grid Search over learning rate, weight decay, and dropout is conducted across two splits (Folds 1 and 4), prioritizing a balanced trade-off between validation accuracy and loss stability.bility.

Finally, using the optimal hyperparameter configuration, the selected model is trained across all **5 `GroupKFold` splits** via `EEGTrainer`, checkpointing the best-performing weights alongside the fold-specific normalization statistics.
Generalization performance is ultimately assessed on the test set through a **5-Fold Probability Ensemble**, averaging softmax predictions across all five models to reduce variance and produce robust final classifications.

---
## Experimental Results

### Final Model Configuration

The table below summarizes the architectural parameters and optimal hyperparameters selected via cross-validated grid search for the final 5-fold ensemble training:

| Category | Parameter | Value |
| :--- | :--- | :--- |
| **Architecture** | Selected Model | `F_CTrans` |
| | Input Channels (`num_channels`) | `64` |
| | Embedding Dimension (`d_model`) | `128` |
| | Attention Heads (`nhead`) | `8` |
| | Feed-Forward Dimension (`d_ff`) | `512` |
| | Transformer Layers (`num_layers`) | `3` |
| **Optimization** | Optimizer | `Adam`  |
| | Initial Learning Rate (`lr`) | `0.001` |
| | Weight Decay | `0.001 ` |
| | Dropout Rate | `0.3` |
| | Scheduler | `MultiStepLR` (`milestones=[10, 30]`, `gamma=0.1`) |
| | Batch Size / Epochs | `64` / `50` |
| **Evaluation** | Cross-Validation Strategy | 5-Fold `GroupKFold` (Subject-Independent) |
| | Inference Method | 5-Fold Softmax Probability Ensemble |

---

### Test Set Performance

![Test Set Classification Metrics (5-Fold Ensemble)](notebook/test_ensemble_metrics.png)


---

## References

## References

* J. Xie *et al.*, "A Transformer-Based Approach Combining Deep Learning Network and Spatial-Temporal Information for Raw EEG Classification," *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, vol. 30, pp. 2126–2136, 2022. DOI: [10.1109/TNSRE.2022.3194600](https://doi.org/10.1109/TNSRE.2022.3194600)
* A. Al-Saegh, S. A. Dawwd, and J. M. Abdul-Jabbar, "Deep Learning Techniques for Classification of Electroencephalogram (EEG) Motor Imagery (MI) Signals: A Review," *Neural Computing and Applications*, vol. 35, no. 1, 2021. DOI: [10.1007/s00521-021-06352-5](https://doi.org/10.1007/s00521-021-06352-5)
