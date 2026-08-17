Absolutely. Here is the **entire README.md in one single block**, ready to replace your current `README.md`. I also removed the staged-style fragmentation and kept the claims aligned with what we've actually completed.

````markdown
# GA3ZE Prediction — Minor Project

### Dynamic 3D Gaze Estimation from Afar using Temporal Eye–Head–Body Coordination

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-ee4c2c.svg)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.4-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![GPU](https://img.shields.io/badge/GPU-RTX%204060-76b900.svg)](https://www.nvidia.com/)
[![Status](https://img.shields.io/badge/Status-Baseline%20Working-success.svg)]()

> A computer vision minor project focused on estimating 3D gaze direction from distant camera views using temporal coordination between body, head, and gaze information.

---

## Overview

Traditional gaze estimation systems often rely heavily on visible eye regions. This becomes difficult when a person is captured from a distant camera, where the eyes may occupy only a few pixels or may be completely invisible.

This project explores an alternative approach:

> **Can a person's gaze direction be estimated from a distant camera without relying directly on visible eyes?**

Our project uses the **Dynamic 3D Gaze from Afar** framework as the baseline. The original work estimates gaze from distant views by exploiting temporal coordination between human body orientation, head orientation, and gaze direction.

Instead of treating each frame independently, the model processes a temporal sequence of frames and uses information about how the person's body and head move over time.

This repository contains our working baseline implementation, environment setup, pretrained model integration, evaluation pipeline, and an interactive demonstration that forms the foundation for the next stage of our minor project.

---

# Project Objectives

The main objectives of this project are:

- Understand gaze estimation from distant viewpoints.
- Reproduce and validate the GAFA baseline.
- Establish a reproducible GPU-based development environment.
- Run the pretrained GazeNet model.
- Understand the complete data preprocessing and inference pipeline.
- Visualize predicted gaze direction directly on input frames.
- Establish quantitative baseline results.
- Develop and evaluate project-specific improvements over the baseline.

---

# Current Status

| Component | Status |
|---|---|
| Repository setup | Complete |
| Python environment | Complete |
| GPU configuration | Complete |
| PyTorch + CUDA | Working |
| GAFA pretrained weights | Loaded |
| GazeNet inference | Working |
| Full baseline evaluation | Completed |
| Gaze visualization | Working |
| Interactive demo notebook | Working |
| Teacher demonstration | Ready |
| Dataset integration | Working |
| Project-specific extension | Next phase |

---

# System Pipeline

```text
                    GAFA Dataset
                         │
                         ▼
                  Camera Frames
                         │
                         ▼
                 Data Preprocessing
                         │
            ┌────────────┼────────────┐
            │            │            │
            ▼            ▼            ▼
        Body Image    Head Mask   Body Velocity
            │            │            │
            └────────────┼────────────┘
                         │
                         ▼
                  7-Frame Sequence
                         │
                         ▼
                    ┌─────────┐
                    │ GazeNet │
                    └─────────┘
                         │
              ┌──────────┴──────────┐
              ▼                     ▼
        Head / Body Features    Gaze Module
              │                     │
              └──────────┬──────────┘
                         ▼
                 3D Gaze Direction
                         │
                         ▼
                   2D Projection
                         │
                         ▼
                Gaze Visualization
````

---

# Baseline Model

The current baseline is **GazeNet** from the Dynamic 3D Gaze from Afar framework.

The model does not simply process a single image. It uses a temporal sequence of frames to exploit relationships between body motion, head orientation, and gaze.

For the current configuration:

```text
Temporal frames : 7
Image channels  : 3 RGB
Image size      : 256 × 192
Body velocity   : 2D
Output          : 3D gaze direction
```

The baseline contains two major conceptual stages:

### Head and Body Processing

Visual information is combined with head-location information and body movement information.

### Temporal Gaze Estimation

The model uses temporal head/body coordination to estimate the person's gaze direction.

The output contains:

* 3D gaze direction
* Gaze concentration/confidence represented by the model's `kappa` output

---

# Dataset

This project uses the **GAFA (Gaze From Afar)** dataset associated with the original Dynamic 3D Gaze from Afar research.

The dataset contains distant-camera observations of people across different environments together with gaze-related annotations.

The model pipeline uses the preprocessed representation expected by the repository's GAFA dataloader.

The dataset is **not included in this GitHub repository** because of its size and distribution requirements.

The dataset must be obtained separately and placed in the appropriate project directories.

---

# Dataset Representation

The current pipeline works with image frames and annotation files rather than requiring a video file as the direct model input.

A temporal sample consists of multiple consecutive frames.

For the current baseline:

```text
7 Frames
│
├── RGB body image
├── Head bounding-box information
├── Head mask
├── Head direction
├── Body direction
├── Gaze direction
└── Body velocity
```

The main dataset implementation is:

```text
dataloader/gafa.py
```

The preprocessing and dataset representation are based on the original project structure.

---

# Environment

The baseline was successfully configured and tested on Windows using:

```text
Operating System : Windows
Python            : 3.10.20
PyTorch           : 2.6.0+cu124
CUDA              : 12.4
GPU               : NVIDIA GeForce RTX 4060 Laptop GPU
```

The project uses a dedicated Conda environment:

```text
gafa
```

---

# Installation

## 1. Clone the repository

```bash
git clone https://github.com/jay7205/GA3ZE-prediction-minor-project.git
cd GA3ZE-prediction-minor-project
```

## 2. Create the Conda environment

```bash
conda create -n gafa python=3.10 -y
```

Activate it:

```bash
conda activate gafa
```

Verify Python:

```bash
python --version
```

Expected:

```text
Python 3.10.x
```

---

# PyTorch and GPU Verification

Verify that PyTorch can access the GPU:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT FOUND')"
```

Expected configuration:

```text
PyTorch: 2.6.0+cu124
CUDA: 12.4
CUDA available: True
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
```

---

# Pretrained Model

The baseline uses the pretrained GAFA checkpoint:

```text
gazenet_GAFA.pth
```

The checkpoint is intentionally **not included in this repository**.

Place it at:

```text
models/
└── weights/
    └── gazenet_GAFA.pth
```

The `models/weights/` directory is excluded through `.gitignore`.

This prevents the large checkpoint from being accidentally committed to GitHub.

---

# Running the Baseline

The baseline evaluation script is:

```text
eval.py
```

Run:

```bash
python eval.py --gpus 1
```

The evaluation uses the configured GAFA test sequences and reports:

```text
3D MAE — Front
2D MAE — Front
3D MAE — Back
2D MAE — Back
3D MAE — All
2D MAE — All
```

---

# Baseline Results

The complete baseline evaluation was successfully executed on:

```text
NVIDIA GeForce RTX 4060 Laptop GPU
```

The current measured results are:

| Metric           |      Result |
| ---------------- | ----------: |
| 3D MAE — Front   | **20.699°** |
| 2D MAE — Front   | **17.395°** |
| 3D MAE — Back    | **23.212°** |
| 2D MAE — Back    | **21.902°** |
| **3D MAE — All** | **21.690°** |

### Overall baseline

```text
3D MAE (All): 21.689882°
```

These values represent the result of our current local baseline execution.

They establish the reference point against which future modifications will be evaluated.

---

# Interactive Gaze Demonstration

The repository contains an interactive demonstration notebook:

```text
demo_gaze_steps.ipynb
```

The notebook demonstrates the complete inference pipeline step-by-step.

### Demonstration flow

```text
Load pretrained model
        │
        ▼
Load GAFA sequence
        │
        ▼
Select 7-frame temporal sample
        │
        ▼
Inspect input dimensions
        │
        ▼
Visualize input frame
        │
        ▼
Visualize head mask
        │
        ▼
Run GazeNet inference
        │
        ▼
Obtain 3D gaze direction
        │
        ▼
Project 3D direction onto image plane
        │
        ▼
Draw predicted gaze arrow
```

The final visualization displays the predicted gaze direction directly on the input image.

---

# Demonstration Output

The intended visualization represents the predicted gaze direction using an arrow originating from the estimated head position.

Conceptually:

```text
                 Person
                   │
                   │
                   ●──────────────►
                              Predicted gaze
```

The model internally predicts a 3D gaze direction. For visualization, the direction is projected onto the image plane.

---

# Repository Structure

```text
GA3ZE-prediction-minor-project/
│
├── dataloader/
│   ├── gafa.py
│   └── ...
│
├── models/
│   ├── gazenet.py
│   ├── hbnet.py
│   ├── loss.py
│   ├── utils.py
│   └── weights/
│       └── gazenet_GAFA.pth
│
├── data/
│   ├── dataset-demo.ipynb
│   ├── raw_data/
│   └── preprocessed/
│
├── demo.ipynb
├── demo_gaze_steps.ipynb
├── eval.py
├── conda.yaml
├── .gitignore
└── README.md
```

> **Note:** Dataset files and pretrained weights are excluded from version control and must be obtained separately.

---

# Reproducibility

Reproducibility is an important part of this project.

The repository tracks:

* Model source code
* Dataset loading code
* Preprocessing code
* Evaluation code
* Demonstration notebooks
* Environment configuration
* Project documentation

The following are intentionally excluded from Git:

```text
Dataset frames
Model checkpoints
Python cache
VS Code configuration
Backup files
Jupyter temporary files
```

This keeps the repository lightweight while allowing the project pipeline to be reconstructed.

---

# Compatibility Updates

The original project was released using an older Python, PyTorch, and PyTorch Lightning ecosystem.

Running the original code directly with the current environment required compatibility updates.

The baseline was adapted to work with the current local configuration while preserving the model architecture and checkpoint parameters.

The compatibility work includes:

* Current PyTorch checkpoint loading behavior
* Updated PyTorch Lightning evaluation interface
* Updated GPU trainer configuration
* Migration from deprecated `test_epoch_end` behavior
* Current mixed-precision configuration
* Windows-compatible execution

The objective of these modifications is to make the published baseline executable in the current development environment without changing the underlying model architecture.

---

# Why Temporal Information?

A key idea behind this project is that gaze is related to the coordinated movement of the body and head.

For a distant camera, direct eye information may be unreliable.

Instead of asking only:

```text
"Where are the eyes looking?"
```

the model can also consider:

```text
"How is the person's head moving?"

"How is the person's body oriented?"

"How are these signals changing over time?"
```

This temporal coordination provides additional information for estimating gaze when conventional eye-based gaze estimation becomes difficult.

---

# Baseline vs. Our Minor Project

The project is deliberately divided into two stages.

## Stage 1 — Baseline Reproduction

The first stage establishes a reliable baseline.

Completed:

* Environment setup
* Dataset integration
* Pretrained model loading
* GPU inference
* Evaluation
* Gaze visualization
* Baseline metric measurement

The current baseline provides:

```text
3D MAE = 21.690°
```

## Stage 2 — Project Development

The next stage focuses on developing and evaluating our own improvements.

Potential investigation areas include:

* Temporal modeling improvements
* Feature representation improvements
* Preprocessing improvements
* Robustness to different viewpoints
* Gaze visualization improvements
* Alternative temporal sampling strategies
* Model fine-tuning
* Baseline versus modified-model comparison

Any proposed modification will be evaluated against the established baseline rather than judged only visually.

---

# Experimental Methodology

Future experiments will follow a controlled comparison:

```text
                 Original GAFA Baseline
                         │
                         ▼
                   Baseline MAE
                         │
                         │
             ┌───────────┴───────────┐
             │                       │
             ▼                       ▼
       Proposed Method A       Proposed Method B
             │                       │
             ▼                       ▼
          Evaluation              Evaluation
             │                       │
             └───────────┬───────────┘
                         ▼
                  Compare Metrics
                         │
                         ▼
                Analyze Improvement
```

The main objective is not simply to make a visually appealing prediction.

The objective is to determine whether the proposed modification produces a measurable improvement in gaze estimation.

---

# Current Limitations

The current repository represents the **baseline stage** of the minor project.

At this stage:

* The pretrained GAFA model is being used.
* The original model architecture has not been replaced.
* The original preprocessing pipeline is largely retained.
* The current demo works with frame sequences.
* No novel model contribution is being claimed yet.
* The current 21.690° value is a baseline result.

The next development stage will focus on implementing and evaluating our own modification.

---

# Future Work

The planned development path is:

```text
Working Baseline
      │
      ▼
Architecture Analysis
      │
      ▼
Baseline Reproduction
      │
      ▼
Experiment Design
      │
      ├───────────────┐
      ▼               ▼
Temporal          Feature /
Improvements      Preprocessing
      │               │
      └───────┬───────┘
              ▼
       Model Training
              │
              ▼
          Evaluation
              │
              ▼
       Baseline Comparison
              │
              ▼
      Final Minor Project
```

The final system will be evaluated quantitatively against the current baseline.

---

# Technical Stack

| Category            | Technology                 |
| ------------------- | -------------------------- |
| Language            | Python                     |
| Deep Learning       | PyTorch                    |
| Model Framework     | PyTorch Lightning          |
| Computer Vision     | OpenCV                     |
| Numerical Computing | NumPy                      |
| Image Processing    | Albumentations             |
| Visualization       | Matplotlib                 |
| Dataset             | GAFA                       |
| GPU                 | NVIDIA RTX 4060 Laptop GPU |
| CUDA                | 12.4                       |
| Environment         | Conda                      |
| Development         | VS Code / Jupyter          |

---

# Original Research

This project is based on the research:

**Dynamic 3D Gaze From Afar: Deep Gaze Estimation From Temporal Eye-Head-Body Coordination**

Authors:

**Soma Nonaka, Shohei Nobuhara, and Ko Nishino**

Published at:

**IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022**

The original work investigates 3D gaze estimation from distant views using temporal coordination between eye, head, and body information.

---

# References

### Research Paper

Nonaka, S., Nobuhara, S., & Nishino, K.

**Dynamic 3D Gaze From Afar: Deep Gaze Estimation From Temporal Eye-Head-Body Coordination.**

CVPR 2022.

### Original Implementation

The baseline implementation was derived from the publicly available implementation released by the original authors.

---

# Acknowledgements

We acknowledge the authors of the original GAFA research and the Kyoto University Computer Vision Laboratory for making the research resources and implementation available.

This repository represents a student minor-project implementation and development environment built around the published work.

---

# Dataset and Model Notice

The dataset and pretrained model checkpoint are **not redistributed through this repository**.

Users should obtain the required resources through the original project's official distribution channels and comply with their respective terms of use.

---

# Project Status

### Baseline: Complete

```text
Environment Setup        ████████████████████ 100%
GPU Configuration        ████████████████████ 100%
Model Loading             ████████████████████ 100%
Dataset Integration       ████████████████████ 100%
Baseline Inference        ████████████████████ 100%
Evaluation                ████████████████████ 100%
Visualization             ████████████████████ 100%
Teacher Demonstration     ████████████████████ 100%
```

### Minor Project Extension

```text
Experiment Design         ████░░░░░░░░░░░░░░░░ In Progress
Model Modification        ░░░░░░░░░░░░░░░░░░░░ Planned
Training                   ░░░░░░░░░░░░░░░░░░░░ Planned
Comparison                 ░░░░░░░░░░░░░░░░░░░░ Planned
Final Evaluation           ░░░░░░░░░░░░░░░░░░░░ Planned
```

---

# Author

**Jay Patel**

Minor Project — Data Science / Artificial Intelligence

GitHub:

[https://github.com/jay7205](https://github.com/jay7205)

Project Repository:

[https://github.com/jay7205/GA3ZE-prediction-minor-project](https://github.com/jay7205/GA3ZE-prediction-minor-project)

````

### Then push it

Replace the contents of your `README.md` with the block above, save it, and run:

```cmd
git add README.md
git commit -m "Update project README"
git push
````

Then:

```cmd
git status
```

You want:

```text
nothing to commit, working tree clean
```

This version gives your repo a proper **research-project identity** while keeping the baseline and your future contribution clearly separated.
