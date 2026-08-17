# GA3ZE Prediction — Minor Project

### Dynamic 3D Gaze Estimation from Afar using Temporal Eye–Head–Body Coordination

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-ee4c2c.svg)]()
[![CUDA](https://img.shields.io/badge/CUDA-12.4-green.svg)]()
[![GPU](https://img.shields.io/badge/GPU-RTX%204060-76b900.svg)]()
[![Status](https://img.shields.io/badge/Status-Baseline%20Working-success.svg)]()

> A computer vision minor project for estimating the 3D gaze direction of a person from distant camera views using temporal body, head, and gaze coordination.

---

## Project Overview

Gaze estimation is commonly associated with eye-region analysis. However, in surveillance-style or distant camera views, the eyes may be too small, occluded, or completely invisible.

This project explores an alternative approach:

**Can we estimate where a person is looking without clearly seeing their eyes?**

Our starting point is the **Dynamic 3D Gaze from Afar** framework proposed by Nonaka, Nobuhara, and Nishino at CVPR 2022.

The original work estimates gaze from distant views by exploiting the temporal coordination between:

- Human body orientation
- Head orientation
- Gaze direction
- Body movement

Rather than depending primarily on eye appearance, the model uses temporal information to infer the person's gaze direction.

This repository contains our working baseline, environment setup, pretrained model integration, evaluation pipeline, and an interactive demonstration prepared as the foundation for our minor-project extensions.

---

# Objectives

The project is being developed around the following objectives:

1. Understand the problem of gaze estimation from distant viewpoints.
2. Reproduce and validate the published GAFA baseline.
3. Establish a reproducible local GPU environment.
4. Run pretrained GazeNet inference using the GAFA model.
5. Visualize predicted gaze direction on input frames.
6. Understand the complete data → preprocessing → model → prediction pipeline.
7. Extend the baseline toward our own minor-project contribution.

---

# Current Project Status

| Component | Status |
|---|---|
| Repository setup | Complete |
| Python environment | Complete |
| GPU configuration | Complete |
| PyTorch + CUDA | Working |
| GAFA pretrained weights | Loaded |
| GazeNet inference | Working |
| Full baseline evaluation | Completed |
| Interactive notebook demo | Working |
| Gaze visualization | Working |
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
          ┌───────────┼───────────┐
          │           │           │
          ▼           ▼           ▼
       Body Image  Head Mask  Body Velocity
          │           │           │
          └───────────┼───────────┘
                      │
                      ▼
               Temporal Window
                  7 Frames
                      │
                      ▼
                ┌──────────┐
                │  GazeNet │
                └──────────┘
                      │
             ┌────────┴────────┐
             ▼                 ▼
       Head / Body        Gaze Module
       Orientation             │
             │                 │
             └────────┬────────┘
                      ▼
              3D Gaze Direction
                      │
                      ▼
                2D Projection
                      │
                      ▼
             Visualized Gaze Arrow


Model

The baseline used in this project is GazeNet from the Dynamic 3D Gaze from Afar framework.

The model processes a temporal sequence rather than an isolated image.

For the current configuration:

Temporal frames:       7
Image channels:       3 RGB
Image resolution:     256 × 192
Body velocity:        2D
Output:               3D gaze direction

The model contains two major conceptual stages:

1. Head / Body Estimation

The model processes visual information together with the head mask and body-motion information.

2. Gaze Estimation

Temporal head and body orientation information is passed into the gaze module, which estimates the gaze direction.

The temporal formulation is important because gaze is not treated as an independent prediction at every frame. The model uses information across multiple frames to exploit the relationship between body, head, and gaze motion.

Dataset

The project uses the GAFA (Gaze From Afar) dataset associated with the original research.

The dataset contains distant-camera observations of people in indoor and outdoor environments with 3D gaze annotations.

The original research describes the dataset as surveillance-style footage captured across multiple environments, where the eyes are often not clearly visible.

For this project, the repository uses the preprocessed representation expected by the provided dataloader.

Important

The dataset itself is not stored in this GitHub repository because of its size and distribution constraints.

The dataset must be downloaded separately and placed in the expected directory structure.

Dataset Representation

The raw recordings are represented for model processing as image frames and associated annotations.

The model pipeline works with sequences of frames rather than requiring a single video file as its direct input.

A typical temporal sample contains:

7 frames
│
├── RGB body image
├── Head bounding-box mask
└── Body velocity

The preprocessing code is located in:

dataloader/gafa.py
Environment

The project was successfully configured and tested on:

Operating System : Windows
Python            : 3.10.20
PyTorch           : 2.6.0+cu124
CUDA              : 12.4
GPU               : NVIDIA GeForce RTX 4060 Laptop GPU

The project uses a dedicated Conda environment:

gafa
Installation
1. Clone the repository
git clone https://github.com/jay7205/GA3ZE-prediction-minor-project.git
cd GA3ZE-prediction-minor-project
2. Create the Conda environment
conda create -n gafa python=3.10 -y

Activate it:

conda activate gafa

Verify:

python --version

Expected:

Python 3.10.x
PyTorch / GPU Verification

Verify PyTorch:

python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT FOUND')"

Expected configuration:

PyTorch: 2.6.0+cu124
CUDA: 12.4
CUDA available: True
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
Pretrained Model

The current project uses the pretrained:

gazenet_GAFA.pth

The checkpoint is intentionally not included in this Git repository.

Place the downloaded checkpoint at:

models/
└── weights/
    └── gazenet_GAFA.pth

The repository ignores model weights through .gitignore.

This prevents the large checkpoint from being accidentally committed.

Running Baseline Evaluation

The evaluation script is:

eval.py

Run:

python eval.py --gpus 1

The evaluation uses the configured GAFA test sequences and reports:

MAE (3D front)
MAE (2D front)
MAE (3D back)
MAE (2D back)
MAE (3D all)
MAE (2D all)
Baseline Result

The baseline was successfully executed on an NVIDIA RTX 4060 Laptop GPU.

Current measured result:

3D MAE (all):     21.689882°
3D MAE (front):   20.699215°
3D MAE (back):    23.212145°


2D MAE (front):   17.394781°
2D MAE (back):    21.901920°
Summary
Metric	Result
3D MAE — Front	20.699°
2D MAE — Front	17.395°
3D MAE — Back	23.212°
2D MAE — Back	21.902°
3D MAE — All	21.690°

These values are the result obtained from our current local baseline execution.

Interactive Demonstration

The repository includes:

demo_gaze_steps.ipynb

The notebook demonstrates the complete inference process step-by-step.

Demonstration pipeline
1. Load pretrained model
        ↓
2. Load GAFA sequence
        ↓
3. Select temporal sample
        ↓
4. Inspect input dimensions
        ↓
5. Visualize input frame
        ↓
6. Visualize head mask
        ↓
7. Run GazeNet inference
        ↓
8. Obtain 3D gaze direction
        ↓
9. Project gaze to 2D
        ↓
10. Draw predicted gaze arrow

The final visualization shows the predicted gaze direction directly on the input frame.

Example Demonstration

The intended output is conceptually:

             Person
               │
               │
               ●──────────────►
                         Predicted gaze

The arrow represents the model's predicted gaze direction after projecting the estimated 3D gaze vector onto the image plane.

Repository Structure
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
│       └── gazenet_GAFA.pth     # Not tracked by Git
│
├── data/
│   ├── dataset-demo.ipynb
│   ├── raw_data/                # Dataset, not tracked
│   └── preprocessed/            # Dataset, not tracked
│
├── demo_gaze_steps.ipynb
├── demo.ipynb
├── eval.py
├── conda.yaml
├── .gitignore
└── README.md
Reproducibility

The project is being maintained with reproducibility in mind.

The following are intentionally kept outside Git:

Dataset frames
Model checkpoints
Python cache
VS Code configuration
Backup files
Jupyter temporary files

The source code, evaluation pipeline, preprocessing logic, and demonstration notebook are version controlled.

Compatibility Work

The original project was released using an older Python/PyTorch/PyTorch Lightning ecosystem.

To execute the baseline successfully in the current local environment, compatibility adjustments were required.

These include:

checkpoint loading with the appropriate torch.load behavior for the current PyTorch version
migration of deprecated PyTorch Lightning evaluation interfaces
replacement of deprecated trainer GPU configuration
migration from test_epoch_end to the current test-epoch hook mechanism
current CUDA GPU configuration
Windows-compatible execution

The goal of these changes is to preserve the original model behavior while allowing the baseline to execute in the current development environment.

Project Philosophy

This project is intentionally divided into two stages.

Stage 1 — Baseline Reproduction

First, we establish that the published GAFA approach can be executed reliably.

This includes:

environment setup
dataset preparation
pretrained model loading
inference
evaluation
visualization

The baseline is now working.

Stage 2 — Minor Project Development

After establishing the baseline, the project will investigate improvements and extensions to the existing pipeline.

Potential directions include:

improved gaze visualization
temporal modeling experiments
preprocessing improvements
robustness to different viewpoints
improved gaze estimation
alternative feature representations
comparison of baseline and modified models
quantitative evaluation of proposed changes

These extensions will be documented separately from the baseline so that experimental improvements can be measured fairly.

Current Limitations

The current repository represents the working baseline stage of the project.

At this stage:

The pretrained GAFA model is being used.
The original dataset preprocessing pipeline is retained.
The current demonstration operates on frame sequences.
The project has not yet introduced a new trained gaze-estimation architecture.
No claim is made that the current baseline represents a novel algorithm.

The next phase is focused on developing and evaluating our own project-specific contribution.

Future Work
Planned development
Baseline
   │
   ▼
Understand architecture
   │
   ▼
Establish reproducible evaluation
   │
   ▼
Experiment with modifications
   │
   ├── Temporal improvements
   ├── Feature improvements
   ├── Preprocessing improvements
   └── Robustness experiments
   │
   ▼
Train / evaluate modified model
   │
   ▼
Compare against baseline
   │
   ▼
Final minor-project system

The central objective is to demonstrate measurable improvement over the established baseline rather than simply modifying the code without quantitative evaluation.

Original Research

This project is based on:

Soma Nonaka, Shohei Nobuhara, and Ko Nishino

Dynamic 3D Gaze From Afar: Deep Gaze Estimation From Temporal Eye-Head-Body Coordination

Published at IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022.

The original work introduced a method and dataset for 3D gaze estimation from distant views by leveraging temporal coordination between gaze, head, and body orientation.

References
Paper

Nonaka, S., Nobuhara, S., Nishino, K.

Dynamic 3D Gaze From Afar: Deep Gaze Estimation From Temporal Eye-Head-Body Coordination.

CVPR 2022.

Original Project

Kyoto University Computer Vision Laboratory:

Dynamic 3D Gaze from Afar project.

Original Code

The baseline implementation was derived from the publicly available project released by the authors.

Acknowledgements

We acknowledge the authors of the original GAFA research and the Kyoto University Computer Vision Laboratory for making the research, dataset resources, and implementation available.

This repository is a student minor-project implementation and development environment built around the published work.

License / Dataset Notice

Please refer to the original project and dataset documentation for the applicable licenses and usage restrictions.

The dataset and pretrained checkpoint are intentionally not redistributed through this repository.

Project Status

Current status: Baseline successfully reproduced and demonstrated.

Environment       ████████████████████ 100%
Model loading     ████████████████████ 100%
GPU inference     ████████████████████ 100%
Evaluation        ████████████████████ 100%
Visualization     ████████████████████ 100%
Teacher demo      ████████████████████ 100%


Minor-project
extension         ████░░░░░░░░░░░░░░░░  In progress
Author

Jay Patel

Minor Project — Data Science / Artificial Intelligence

GitHub:
https://github.com/jay7205



### One thing I'd do before committing this README


I **wouldn't put screenshots into the README yet**. First replace the text with this version and commit it.


Then we'll make the README substantially stronger by adding a real **`assets/`** section:


```text
assets/
├── pipeline.png
├── input_frame.png
├── head_mask.png
└── gaze_prediction.png

That gives your GitHub landing page an actual visual demonstration instead of a wall of text.

And the most important distinction stays clear: 21.69° is our executed baseline result, not a newly claimed result from a novel model. The original paper reports the GAFA approach and dataset at CVPR 2022.