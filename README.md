# HCCGNet

#### This repository contains the code and data for "From Genes to rs-fMRI: A Hierarchical Causal Cascade Graph Network for Alzheimer's Disease Diagnosis". 

## Overview

HCCGNet is a multimodal graph neural network designed for Alzheimer's disease diagnosis by jointly modeling genetic variation, structural brain degeneration, and functional brain activity.

Unlike conventional multimodal fusion methods, HCCGNet explicitly models the biological causal cascade

> Gene → Brain Structure → Brain Function

through hierarchical cross-modal attention and graph convolution.

Besides accurate diagnosis, HCCGNet provides an interpretable Stage-wise Integrated Gradient framework for identifying disease-driving genes and brain regions across Alzheimer's disease progression.


## Framework

![Overview](Overview.jpg)

The complete framework consists of four major modules:

1. Dynamic multimodal graph construction
2. Hierarchical causal cascade learning
3. Graph representation learning
4. Stage-wise disease interpretation


## Requirements
- python == 3.7
- pytorch == 1.13.1
- dgl == 1.1.2
- pandas == 1.3.5
- numpy == 1.21.6
- scikit-learn == 1.0.2


# Repository Structure

```
HCCGNet/
│
├── DATA/
│   └── DATA.npz
│
├── model.py
├── train.py
├── utils.py
├── ig.py
│
├── README.md
└── Overview.jpg
```

# Dataset
The archived code and raw dataset are permanently available on Zenodo: https://doi.org/10.5281/zenodo.21661348.

The repository expects

```
DATA/
└── DATA.npz
```

The dataset should include

```
subjects_list

labels

gene_codes

smri_data

fmri_data

gene_list

roi_list
```

Each subject contains

| Modality |  Shape   |
|----------|----------|
| Gene     | 42 × 90  |
| sMRI     | 116 × 90 |
| rs-fMRI     | 116 × 90 |


# Training Strategy

The training pipeline follows

```
Train / Validation / Test
```

using

- 20% independent testing
- 5-fold Stratified Cross Validation on the remaining data

The best validation model is selected and evaluated on the independent test set.


# Evaluation Metrics

HCCGNet reports

- Accuracy
- Sensitivity
- Specificity
- Balanced Accuracy
- F1-score
- MCC
- AUC


# Output Files

Training generates

```
best_model.pth

results.txt

score.txt

score_report.txt
```


# Default hyperparameters

| Parameter       | Value |
|-----------------|-------|
| Learning Rate   | 1e-4  |
| Epoch           | 100   |
| Hidden Size     | 90    |
| Attention Heads | 6     |
| Dropout         | 0.2   |


### Run code
```python
python train.py

```

### Concat

Author:  Shuo Yu
Mail:  2814231622@qq.com

Corresponding author:  Xian-gan Chen
Mail:  chenxg@mail.scuec.edu.cn

Date: 2026-7-28

School of Biomedical Engineering, South-Central Minzu University, China
