# Breast Cancer Classification with PyTorch

This project implements a Feed-Forward Neural Network to classify breast tumors using the UCI Breast Cancer dataset.

## Neural Network Architecture
The model is a multi-layer perceptron (MLP) implemented in PyTorch:
* **Input Layer**: 30 features (Standardized)
* **Hidden Layer 1**: 256 units (ReLU)
* **Hidden Layer 2**: 64 units (ReLU)
* **Output Layer**: 1 unit (Sigmoid)

## Hyperparameters
| Parameter | Value |
| :--- | :--- |
| Learning Rate | 0.001 |
| Epochs | 100 |
| Optimizer | Adam |
| Loss Function | Binary Crossentropy (BCELoss) |

## Results
The dataset was split using an 80/20 ratio for training and testing. The model achieved high precision during its evaluation:

| Dataset | Accuracy |
| :--- | :--- |
| **Test Data** | **98.25%** |

## Implementation Steps
1. Data normalization using `StandardScaler`.
2. Tensor conversion and GPU acceleration (CUDA).
3. Training loop with accuracy and loss monitoring across 100 epochs.
